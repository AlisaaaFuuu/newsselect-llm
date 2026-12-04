"""Step 2: embed every unique article (title + lead) with all-MiniLM-L6-v2.

Usage: python scripts/embed_articles.py
Output: data/processed/doc_emb.npy (row i = doc_id i), float16
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC  # noqa: E402
from newsselect.embed import MiniLMEmbedder  # noqa: E402


def main() -> None:
    arts = data.load("articles")
    docs = arts.drop_duplicates("doc_id").sort_values("doc_id")
    texts = docs["text"].tolist()
    print("docs to embed:", len(texts), flush=True)
    m = MiniLMEmbedder(max_len=128)
    out = np.zeros((len(texts), 384), dtype=np.float32)
    t0 = time.time()
    step = 2048
    for s in range(0, len(texts), step):
        out[s : s + step] = m.encode(texts[s : s + step])
        print(f"{s + step}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)
    np.save(DATA_PROC / "doc_emb.npy", out.astype(np.float16))


if __name__ == "__main__":
    main()
