"""Step 4b: distil the LLM teacher's soft labels into an embedding-based student.

Usage: python scripts/train_student.py
Inputs : data/processed/teacher_scores.parquet, doc_emb.npy, articles.parquet
Outputs: data/processed/article_labels.parquet  (student labels for every article,
         teacher labels where available, column ``label_src``)
         results/student_fidelity.json

The student is a multi-output ridge regression from [MiniLM embedding,
entity relevance] to [sentiment, P(event type)].  Fidelity is measured with
5-fold cross-validation on the teacher sample (the student never sees
returns, so there is no label leakage).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from newsselect import data  # noqa: E402
from newsselect.config import DATA_PROC, RESULTS, SPLITS  # noqa: E402
from newsselect.llm import EVENT_TYPES  # noqa: E402

ALPHAS = [0.3, 1.0, 3.0, 10.0, 30.0]


def design(arts: pd.DataFrame, emb: np.ndarray) -> np.ndarray:
    return np.hstack([emb[arts.doc_id.values], arts[["rel"]].values]).astype(np.float64)


def targets(t: pd.DataFrame) -> np.ndarray:
    return np.column_stack([t.p_pos - t.p_neg] + [t[f"p_{e}"] for e in EVENT_TYPES])


def to_labels(y: np.ndarray) -> pd.DataFrame:
    sent = np.clip(y[:, 0], -1, 1)
    pt = np.clip(y[:, 1:], 1e-4, None)
    pt = pt / pt.sum(1, keepdims=True)
    # map sentiment back to (p_pos, p_neg) so downstream code is label-agnostic
    df = pd.DataFrame({"p_pos": np.clip(sent, 0, 1), "p_neg": np.clip(-sent, 0, 1)})
    df["p_neu"] = 1 - df.p_pos - df.p_neg
    for i, e in enumerate(EVENT_TYPES):
        df[f"p_{e}"] = pt[:, i]
    return df


def main() -> None:
    arts = data.load("articles")
    emb = np.load(DATA_PROC / "doc_emb.npy").astype(np.float32)
    teach_all = pd.read_parquet(DATA_PROC / "teacher_scores.parquet").merge(arts, on="art_id")
    # fit the student only on pre-test articles, so no 2023 text informs it
    teach = teach_all[teach_all.session < SPLITS.test[0]]
    X, Y = design(teach, emb), targets(teach)

    # model selection + fidelity by 5-fold CV
    kf = KFold(5, shuffle=True, random_state=0)
    best = None
    for a in ALPHAS:
        pred = np.zeros_like(Y)
        for tr, te in kf.split(X):
            pred[te] = Ridge(alpha=a).fit(X[tr], Y[tr]).predict(X[te])
        r = pearsonr(pred[:, 0], Y[:, 0]).statistic
        if best is None or r > best[1]:
            best = (a, r, pred.copy())
    alpha, r_sent, pred = best
    type_acc = float((pred[:, 1:].argmax(1) == Y[:, 1:].argmax(1)).mean())
    sign_agree = float((np.sign(pred[:, 0]) == np.sign(Y[:, 0]))[np.abs(Y[:, 0]) > 0.2].mean())
    # out-of-sample fidelity on the 2023 articles the student never saw
    te = teach_all[teach_all.session >= SPLITS.test[0]]
    m_ = Ridge(alpha=alpha).fit(X, Y)
    pte, yte = m_.predict(design(te, emb)), targets(te)
    fid_test = dict(n=int(len(te)), sentiment_pearson=float(pearsonr(pte[:, 0], yte[:, 0]).statistic),
                    type_top1=float((pte[:, 1:].argmax(1) == yte[:, 1:].argmax(1)).mean()))
    fid = dict(n_teacher=int(len(Y)), test_2023=fid_test, alpha=alpha, sentiment_pearson_cv=float(r_sent),
               sentiment_spearman_cv=float(spearmanr(pred[:, 0], Y[:, 0]).statistic),
               sentiment_sign_agreement_cv=sign_agree,
               event_type_top1_agreement_cv=type_acc,
               majority_type_share=float(pd.Series(Y[:, 1:].argmax(1)).value_counts(normalize=True).iloc[0]),
               teacher_sentiment_mean=float(Y[:, 0].mean()), teacher_sentiment_std=float(Y[:, 0].std()))
    print(json.dumps(fid, indent=2))

    model = Ridge(alpha=alpha).fit(X, Y)
    lab = to_labels(model.predict(design(arts, emb)))
    lab.insert(0, "art_id", arts.art_id.values)
    lab["label_src"] = "student"
    # where the teacher scored the article, keep a separate teacher copy
    tlab = teach_all[["art_id", "p_pos", "p_neg", "p_neu"] + [f"p_{e}" for e in EVENT_TYPES]].copy()
    tlab["label_src"] = "teacher"
    pd.concat([lab, tlab], ignore_index=True).to_parquet(DATA_PROC / "article_labels.parquet", index=False)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "student_fidelity.json").write_text(json.dumps(fid, indent=2))


if __name__ == "__main__":
    main()
