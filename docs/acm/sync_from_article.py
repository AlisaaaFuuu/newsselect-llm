"""Regenerate the ACM section files and tables from the article version in docs/.

Usage: python docs/acm/sync_from_article.py   (then compile main.tex)
Front matter, abstract, intro, discussion and conclusion live in main.tex and are edited there.
"""
import re
import shutil
from pathlib import Path

ACM = Path(__file__).resolve().parent
DOCS = ACM.parent
COL = ["paired", "events", "predictive", "cost", "brief_selection", "brief_generation"]          # single-column tables
WIDE = ["model_free", "ablation", "fact_check", "extraction"]  # two-column tables

for sec in ["related", "data", "method", "results", "brief"]:
    s = (DOCS / f"report_{sec}.tex").read_text().replace("../results/figures/", "figures/")
    for t, w in [(t, r"\columnwidth") for t in COL] + [(t, r"\textwidth") for t in WIDE]:
        s = s.replace(rf"\input{{tables/{t}.tex}}",
                      rf"\begin{{adjustbox}}{{max width={w}}}\input{{tables/{t}.tex}}\end{{adjustbox}}")
    (ACM / f"{sec}.tex").write_text(s)
shutil.rmtree(ACM / "tables", ignore_errors=True)
shutil.copytree(DOCS / "tables", ACM / "tables")
for f in ["model_free.png", "frontier.png"]:
    shutil.copy(DOCS.parent / "results" / "figures" / f, ACM / "figures" / f)
shutil.copy(DOCS / "refs.bib", ACM / "refs.bib")
print("synced")
