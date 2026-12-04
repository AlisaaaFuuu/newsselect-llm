"""Measured LLM cost: answer-slot scoring vs. generating a JSON answer, per article.

Usage: python experiments/cost_benchmark.py [--n 40] [--threads 2]
Output: results/cost_benchmark.csv, results/cost_benchmark_summary.json

Both modes read the same 40 random held-out articles (same truncation to UNIT_MAX_TOKENS = 160
article tokens) on the same CPU threads.  Generation asks for the minimal JSON
we would otherwise parse: {"event": <type>, "impact": <positive|negative|neutral>}.
Run with no other CPU-heavy job (contention on 2 vCPUs inflates times >10x).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import COMPANY_NAMES, RESULTS, SPLITS, UNIT_MAX_TOKENS  # noqa: E402
from newsselect.llm import EVENT_TYPES, SYSTEM, EventScorer, load_llm  # noqa: E402

GEN_PROMPT = ("<|im_start|>system\n" + SYSTEM + "\nAnswer ONLY with JSON: "
              '{{"event": <event type>, "impact": <positive|negative|neutral>}}<|im_end|>\n'
              "<|im_start|>user\nCompany: {name} ({ticker})\nArticle: {text}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    arts = data.load("articles")
    a = arts[arts.session >= SPLITS.test[0]].sample(args.n, random_state=7)
    llm = load_llm(n_threads=args.threads)
    scorer = EventScorer(llm, max_article_tokens=UNIT_MAX_TOKENS)
    tok = lambda s: llm.tokenize(s.encode(), add_bos=False)  # noqa: E731
    rows = []
    for r in a.itertuples():
        text = llm.detokenize(tok(r.unit)[:UNIT_MAX_TOKENS]).decode("utf-8", "ignore")
        t0 = time.perf_counter()
        sc = scorer.score(r.ticker, text)
        t_slot = time.perf_counter() - t0
        prompt = GEN_PROMPT.format(name=COMPANY_NAMES.get(r.ticker, r.ticker), ticker=r.ticker, text=text)
        llm.reset()
        t0 = time.perf_counter()
        out = llm.create_completion(prompt, max_tokens=48, temperature=0.0, stop=["<|im_end|>", "}"])
        t_gen = time.perf_counter() - t0
        raw = out["choices"][0]["text"] + "}"
        try:
            j = json.loads(raw[raw.index("{"):])
            ok = j.get("event") in EVENT_TYPES and j.get("impact") in ("positive", "negative", "neutral")
        except (ValueError, AttributeError):
            ok = False
        rows.append(dict(art_id=r.art_id, slot_seconds=t_slot, gen_seconds=t_gen,
                         gen_prompt_tokens=out["usage"]["prompt_tokens"],
                         gen_output_tokens=out["usage"]["completion_tokens"], gen_valid=ok,
                         slot_event=EVENT_TYPES[int(sc.p_type.argmax())]))
        scorer._ensure_prefix()  # restore the cached instruction prefix after the completion
    d = pd.DataFrame(rows)
    d.to_csv(RESULTS / "cost_benchmark.csv", index=False)
    s = dict(n=len(d), threads=args.threads,
             slot_seconds_mean=float(d.slot_seconds.mean()), gen_seconds_mean=float(d.gen_seconds.mean()),
             speedup=float(d.gen_seconds.mean() / d.slot_seconds.mean()),
             gen_output_tokens_mean=float(d.gen_output_tokens.mean()),
             gen_valid_json_share=float(d.gen_valid.mean()), slot_parse_failures=0)
    (RESULTS / "cost_benchmark_summary.json").write_text(json.dumps(s, indent=2))
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
