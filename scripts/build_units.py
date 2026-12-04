"""Step 3: token costs (Qwen tokenizer) and entity relevance for every candidate.

Usage: python scripts/build_units.py
Adds columns ``unit`` (truncated text the LLM reads), ``cost`` and ``rel`` to
data/processed/articles.parquet and writes data/processed/profiles.npz.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from newsselect import data, pools  # noqa: E402
from newsselect.config import DATA_PROC, UNIT_MAX_TOKENS  # noqa: E402


def main(costs_only: bool = False) -> None:
    arts = data.load("articles")
    if "cost" not in arts or costs_only:
        cost, unit = pools.token_costs(arts["text"].tolist(), UNIT_MAX_TOKENS)
        arts["cost"], arts["unit"] = cost, unit
        print("cost: mean %.1f median %.0f p10 %.0f p90 %.0f" % (cost.mean(), np.median(cost),
              np.percentile(cost, 10), np.percentile(cost, 90)))
    if not costs_only:
        emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
        prof = pools.entity_profiles(arts, emb)
        P = np.stack([prof[t] for t in arts.ticker])
        arts["rel"] = (emb[arts.doc_id.values] * P).sum(1)
        np.savez(DATA_PROC / "profiles.npz", **prof)
        print(arts.groupby("primary").rel.describe().round(3))
        arts["about"] = pools.AboutnessModel(arts)(arts["rel"].values)
        print("P(about): primary %.3f vs body-only %.3f" % (arts.loc[arts.primary, "about"].mean(), arts.loc[~arts.primary, "about"].mean()))
    data.save(arts, "articles")


if __name__ == "__main__":
    main(costs_only="--costs-only" in sys.argv)
