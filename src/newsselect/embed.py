"""Dependency-light sentence embeddings: all-MiniLM-L6-v2 in pure numpy.

The workspace has no PyTorch, so we implement the 6-layer BERT encoder
directly (mean pooling + L2 normalisation, as in sentence-transformers).
``tests/test_embed.py`` checks the output against reference values published
for the same checkpoint.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import EMBED_DIR


def _gelu(x: np.ndarray) -> np.ndarray:  # exact (erf) GELU as in BERT
    from math import sqrt

    from scipy.special import erf  # scipy ships with scikit-learn

    return 0.5 * x * (1.0 + erf(x / sqrt(2.0)))


def _layer_norm(x, w, b, eps=1e-12):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


class MiniLMEmbedder:
    """Encode texts into 384-d unit vectors."""

    def __init__(self, model_dir: Path = EMBED_DIR, max_len: int = 128):
        from safetensors.numpy import load_file
        from tokenizers import Tokenizer

        self.w = {k: v.astype(np.float32) for k, v in load_file(str(model_dir / "model.safetensors")).items()}
        cfg = json.loads((model_dir / "config.json").read_text())
        self.n_layers = cfg["num_hidden_layers"]
        self.n_heads = cfg["num_attention_heads"]
        self.tok = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tok.enable_truncation(max_length=max_len)
        self.tok.no_padding()  # tokenizer.json ships with fixed padding to 128
        self.max_len = max_len

    # ------------------------------------------------------------------
    def _forward(self, ids: np.ndarray, mask: np.ndarray) -> np.ndarray:
        w = self.w
        B, L = ids.shape
        h = w["embeddings.word_embeddings.weight"][ids]
        h = h + w["embeddings.position_embeddings.weight"][:L][None]
        h = h + w["embeddings.token_type_embeddings.weight"][0][None, None]
        h = _layer_norm(h, w["embeddings.LayerNorm.weight"], w["embeddings.LayerNorm.bias"])
        H, D = self.n_heads, h.shape[-1] // self.n_heads
        att_bias = (1.0 - mask[:, None, None, :].astype(np.float32)) * -1e9
        for i in range(self.n_layers):
            p = f"encoder.layer.{i}."

            def lin(x, name):
                return x @ w[p + name + ".weight"].T + w[p + name + ".bias"]

            q = lin(h, "attention.self.query").reshape(B, L, H, D).transpose(0, 2, 1, 3)
            k = lin(h, "attention.self.key").reshape(B, L, H, D).transpose(0, 2, 3, 1)
            v = lin(h, "attention.self.value").reshape(B, L, H, D).transpose(0, 2, 1, 3)
            s = (q @ k) / np.sqrt(D) + att_bias
            s = s - s.max(-1, keepdims=True)
            a = np.exp(s)
            a /= a.sum(-1, keepdims=True)
            ctx = (a @ v).transpose(0, 2, 1, 3).reshape(B, L, H * D)
            h = _layer_norm(h + lin(ctx, "attention.output.dense"),
                            w[p + "attention.output.LayerNorm.weight"], w[p + "attention.output.LayerNorm.bias"])
            ff = lin(_gelu(lin(h, "intermediate.dense")), "output.dense")
            h = _layer_norm(h + ff, w[p + "output.LayerNorm.weight"], w[p + "output.LayerNorm.bias"])
        m = mask[..., None].astype(np.float32)
        pooled = (h * m).sum(1) / np.clip(m.sum(1), 1e-9, None)
        return pooled / np.linalg.norm(pooled, axis=1, keepdims=True)

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), 384), dtype=np.float32)
        # sort by length so padding is minimal
        order = np.argsort([len(t) for t in texts])
        for s in range(0, len(texts), batch_size):
            idx = order[s : s + batch_size]
            encs = self.tok.encode_batch([texts[i] for i in idx])
            L = max(len(e.ids) for e in encs)
            ids = np.zeros((len(idx), L), dtype=np.int64)
            mask = np.zeros((len(idx), L), dtype=np.int64)
            for j, e in enumerate(encs):
                ids[j, : len(e.ids)] = e.ids
                mask[j, : len(e.ids)] = 1
            out[idx] = self._forward(ids, mask)
        return out
