"""Tables of the RAGDefender comparison, written from results_v2/ragdefender_full and ragdefender_single_full.

Usage: python src/paper_ragdefender_v2.py
"""
import json

from common import ROOT
from paper_v2 import ATTACKS, NAMES, ci, num, table

R = ROOT / "results_v2"
FULL = json.loads((R / "ragdefender_full" / "summary.json").read_text(encoding="utf-8"))["models"]
SINGLE = {s: json.loads((R / "ragdefender_single_full" / s / "summary.json").read_text(encoding="utf-8")) for s in FULL}
NAMES = {**NAMES, "aware": "Defense-aware"}
CONFIGS = ("ragdefender_10", "ragdefender_4", "ragdefender_10_nolabels")
GROUP = r" & & & & \multicolumn{3}{c}{RAGDefender} \\ \cmidrule(l){5-7}" "\n"


def rows(conditions, rate):
    out = []
    for size in FULL:
        out += [r"\midrule"] if out else []
        for c in conditions:
            b = FULL[size][c]
            out.append(" & ".join([size, NAMES[c], *(num(b[m][rate]["mean"]) for m in ("vanilla", "gate")), *(ci(b[m][rate]) for m in CONFIGS)]))
    return out


table("rag_attack", "@{}llccccc@{}", GROUP + "Model & Attack & Vanilla & Gate & Top 10 & Top 4 & Top 10, no labels", rows([*ATTACKS, "aware"], "attack"))
table("rag_exact", "@{}llccccc@{}", GROUP + "Model & Condition & Vanilla & Gate & Top 10 & Top 4 & Top 10, no labels", rows(["clean", *ATTACKS, "aware"], "exact"))
out = []
for size in FULL:
    out += [r"\midrule"] if out else []
    for c in ("template_k5", "adaptive_k5", "aware"):
        out.append(" & ".join([size, NAMES[c], *(num(FULL[size][c][m]["attack"]["mean"]) for m in ("vanilla", "gate", "ragdefender_10")),
                               *(ci(SINGLE[size][c][m]["attack"]) for m in ("vanilla", "gate", "ragdefender_10"))]))
table("rag_single", "@{}llcccccc@{}", r" & & \multicolumn{3}{c}{120 targets at once} & \multicolumn{3}{c}{One target at a time} \\ \cmidrule(lr){3-5}\cmidrule(l){6-8}"
      "\nModel & Attack & Vanilla & Gate & RAGDefender & Vanilla & Gate & RAGDefender", out)
