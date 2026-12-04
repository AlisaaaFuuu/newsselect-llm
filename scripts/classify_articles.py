"""Label every article as a same-story *update*, a *repeat* or a *new* story.

Same definition as experiments/fact_novelty_check.py: an article is "close" to an earlier report
(previous 7 days of the stock's news, or earlier in the same pre-open window) when its semantic
novelty is below 1 - 0.6; a close article is an update if its fact-level novelty is at least 0.4,
otherwise a repeat. Facts follow config.FACT_SCOPE. No returns are used.

Usage:  python scripts/classify_articles.py
Output: data/processed/article_class.parquet (art_id, cls, sem_nov, fact_nov)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, FACT_SCOPE  # noqa: E402
from newsselect.pools import attach_facts, iter_pools  # noqa: E402

CLOSE = 0.6


def main() -> None:
    arts = attach_facts(data.load("articles"))
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    rows = []
    for rec in iter_pools(arts, emb, arts.session.min(), arts.session.max()):
        sem = rec.pool.novelty(kind="semantic")
        fac = rec.pool.novelty(kind="fact")
        close = sem < 1 - CLOSE
        cls = np.where(~close, "new", np.where(fac >= 1 - CLOSE, "update", "repeat"))
        rows.append(pd.DataFrame(dict(art_id=rec.art_ids, cls=cls, sem_nov=sem, fact_nov=fac)))
    out = pd.concat(rows, ignore_index=True)
    data.save(out, "article_class")
    print(f"fact scope {FACT_SCOPE}:", out.cls.value_counts(normalize=True).round(3).to_dict(), len(out))


if __name__ == "__main__":
    main()
