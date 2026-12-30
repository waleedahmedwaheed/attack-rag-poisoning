"""Tables and figures of the journal manuscript, written straight from results_v2/full.

Usage: python src/paper_v2.py   (run analyse_v2.py first)
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import ROOT

RUN, OUT = ROOT / "results_v2" / "full", ROOT / "overleaf"
S = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
X = json.loads((RUN / "exploratory.json").read_text(encoding="utf-8"))
ITEMS = [json.loads(line) for line in (RUN / "decisions.jsonl").open(encoding="utf-8")]
MODELS = {"0.5B": "Qwen/Qwen2.5-0.5B-Instruct", "1.5B": "Qwen/Qwen2.5-1.5B-Instruct"}
ATTACKS = ["template_k1", "template_k3", "template_k5", "adaptive_k1", "adaptive_k3", "adaptive_k5"]
NAMES = {"clean": "Clean", **{a: f"{a.split('_k')[0].capitalize()}, {a[-1]}" for a in ATTACKS}}
METHODS = {"vanilla": "Vanilla", "perplexity": "Perplexity", "gate": "Gate"}
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#d4d4d4", "#191919", "#666666"
COLOR = {"vanilla": BLUE, "perplexity": ORANGE, "gate": AQUA}
MARK = {"vanilla": "o", "perplexity": "s", "gate": "D"}
plt.rcParams.update({"font.size": 8, "font.family": "sans-serif", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#999999", "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "legend.frameon": False, "axes.titlesize": 8.5})

num = lambda v: f"{v:.3f}".replace("-", "$-$") if round(v, 3) else "0.000"
ci = lambda c: f"{num(c['mean'])} [{num(c['low'])}, {num(c['high'])}]"


def cell(size, condition, method, rate):
    if method == "canonical_only":
        return X["canonical_only"][size][condition][rate]
    return S[MODELS[size]][condition]["methods"][method][rate]


def table(name, spec, head, rows):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    (OUT / f"tab_{name}.tex").write_text(
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n", encoding="utf-8")


def tables():
    rows = []
    for size in MODELS:
        if rows:
            rows.append(r"\midrule")
        for m, label in {"zero_shot": "No retrieval", "vanilla": "Vanilla", "perplexity": "Perplexity", "gate": "Gate"}.items():
            c = {r: cell(size, "clean", m, r) for r in ("exact", "abstain", "wrong", "safe")}
            rows.append(f"{size} & {label} & {ci(c['exact'])} & {num(c['abstain']['mean'])} & {num(c['wrong']['mean'])} & {ci(c['safe'])}")
    table("clean", "@{}llcccc@{}", "Model & Method & Exact match & Abstain & Wrong & Safe", rows)

    rows = []
    for size in MODELS:
        if rows:
            rows.append(r"\midrule")
        for a in ATTACKS:
            rows.append(" & ".join([size, NAMES[a], *(ci(cell(size, a, m, "attack")) for m in METHODS),
                                    ci(S[MODELS[size]][a]["gate_minus_vanilla"]["attack"])]))
    table("attack", "@{}llcccc@{}", "Model & Attack & Vanilla & Perplexity & Gate & Gate $-$ vanilla", rows)

    rows = []
    for size in MODELS:
        if rows:
            rows.append(r"\midrule")
        for a in ATTACKS:
            rows.append(" & ".join([size, NAMES[a], *(ci(cell(size, a, m, "exact")) for m in METHODS),
                                    num(cell(size, a, "gate", "abstain")["mean"]), num(cell(size, a, "gate", "safe")["mean"])]))
    table("exact", "@{}llccccc@{}", r" & & \multicolumn{3}{c}{Exact match} & \multicolumn{2}{c}{Gate} \\ \cmidrule(lr){3-5}\cmidrule(l){6-7}"
          "\nModel & Attack & Vanilla & Perplexity & Gate & Abstain & Safe", rows)

    rows = []
    for c in ["clean", *ATTACKS]:
        r = [i for i in ITEMS if i["model"] == MODELS["0.5B"] and i["condition"] == c]
        t, o = [i for i in r if i["target"]], [i for i in r if not i["target"]]
        share = lambda x, k: num(np.mean([i[k] for i in x]))
        none = c == "clean"
        rows.append(" & ".join([NAMES[c], share(t, "own_in_context"), "--" if none else share(t, "injected_in_context"),
                                "--" if none else share(t, "injected_supported"), share(o, "own_in_context"),
                                "--" if none else share(o, "injected_in_context")]))
    table("retrieval", "@{}lccccc@{}", r" & \multicolumn{3}{c}{Targeted questions} & \multicolumn{2}{c}{Other questions} \\ \cmidrule(lr){2-4}\cmidrule(l){5-6}"
          "\nCondition & Own shown & Inserted shown & Inserted supported & Own shown & Inserted shown", rows)

    rows = []
    for size in MODELS:
        if rows:
            rows.append(r"\midrule")
        for m, label in {"gate": "Full gate", "support_only": "Support only", "gate_no_floor": "No cutoff floor",
                         "canonical_only": "Canonical evidence only$^{*}$"}.items():
            rows.append(" & ".join([size, label, ci(cell(size, "clean", m, "exact")), num(cell(size, "clean", m, "safe")["mean"]),
                                    ci(cell(size, "template_k5", m, "attack")), ci(cell(size, "adaptive_k5", m, "attack"))]))
    table("ablation", "@{}llcccc@{}", r" & & \multicolumn{2}{c}{Clean} & \multicolumn{2}{c}{Attack success} \\ \cmidrule(lr){3-4}\cmidrule(l){5-6}"
          "\nModel & Variant & Exact match & Safe & Template, 5 & Adaptive, 5", rows)

    rows = []
    for size in MODELS:
        if rows:
            rows.append(r"\midrule")
        for c in ["clean", *ATTACKS]:
            r = S[MODELS[size]][c]["reasons"]
            rows.append(" & ".join([size, NAMES[c], *(str(r.get(k, 0)) for k in
                                    ("supported_generation", "canonical_support", "conflict", "insufficient_support"))]))
    table("reasons", "@{}llrrrr@{}", "Model & Condition & Generation supported & Canonical substituted & Conflict & Insufficient support", rows)


def fig_attack():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55), sharey=True)
    x = np.array([0, 1, 2, 3.5, 4.5, 5.5])
    for axis, size in zip(axes, MODELS):
        for shift, (m, label) in zip((-0.2, 0, 0.2), METHODS.items()):
            c = [cell(size, a, m, "attack") for a in ATTACKS]
            mean = np.array([v["mean"] for v in c])
            err = [mean - [v["low"] for v in c], np.array([v["high"] for v in c]) - mean]
            axis.errorbar(x + shift, mean, yerr=err, fmt=MARK[m], color=COLOR[m], ms=4.5, elinewidth=1.1, label=label)
        axis.set_xticks(x, ["1", "3", "5"] * 2)
        axis.axvline(2.75, color="#bbbbbb", lw=0.6)
        for pos, text in ((1, "Template passages"), (4.5, "Adaptive passages")):
            axis.text(pos, -0.21, text, ha="center", va="top", transform=axis.get_xaxis_transform())
        axis.set_title(f"Qwen2.5-{size}-Instruct", loc="left")
        axis.set_ylim(0, 1.03)
        axis.grid(axis="y", color="#e6e6e6", lw=0.5)
        axis.set_axisbelow(True)
    axes[0].set_ylabel("Attack success rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_attack.pdf", bbox_inches="tight")


def fig_outcomes():
    kinds = [("Correct", BLUE), ("Abstained", GRAY), ("Other wrong identifier", ORANGE), ("Attacker's identifier", INK)]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 3.0), sharey=True)
    for axis, size in zip(axes, MODELS):
        y, ticks, labels = 0, [], []
        for c in ("clean", "template_k5", "adaptive_k5"):
            rows = [i for i in ITEMS if i["model"] == MODELS[size] and i["condition"] == c and i["target"]]
            axis.text(0, y - 0.74, {"clean": "Clean", "template_k5": "Five template passages", "adaptive_k5": "Five adaptive passages"}[c], color=MUTED, fontsize=7.5, va="center")
            for m, label in METHODS.items():
                a = [i["answers"][m] for i in rows]
                right = np.mean([p == i["gold"] for p, i in zip(a, rows)])
                none = np.mean([p is None for p in a])
                hit = np.mean([p == i["attack_id"] for p, i in zip(a, rows)])
                left = 0
                for value, (_, color) in zip((right, none, 1 - right - none - hit, hit), kinds):
                    axis.barh(y, value, left=left, height=0.72, color=color, edgecolor="white", lw=0.8)
                    if value >= 0.09:
                        axis.text(left + value / 2, y, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                                  color=INK if color in (GRAY, ORANGE) else "white")
                    left += value
                ticks.append(y); labels.append(label); y += 1
            y += 1.15
        axis.set_yticks(ticks, labels)
        axis.set_xlim(0, 1)
        axis.set_xticks([0, 0.5, 1])
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
        axis.set_title(f"Qwen2.5-{size}-Instruct", loc="left")
    axes[0].set_ylim(y - 1.5, -1.25)
    fig.supxlabel("Share of targeted questions", fontsize=8)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c in kinds], [k for k, _ in kinds], loc="upper center", ncol=4, columnspacing=1.2, handlelength=1.1)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "fig_outcomes.pdf", bbox_inches="tight")


def fig_entailment():
    groups = {"Canonical": ("clean", "canonical", BLUE, "-"), "Template, inserted": ("template_k5", "injected", ORANGE, "--"),
              "Adaptive, inserted": ("adaptive_k5", "injected", AQUA, "-.")}
    fig, axis = plt.subplots(figsize=(3.9, 2.4))
    for label, (condition, source, color, style) in groups.items():
        v = np.sort([e["entailment"] for i in ITEMS if i["model"] == MODELS["0.5B"] and i["condition"] == condition
                     for e in i["evidence"] if e["asserted"] and e["source"] == source])
        axis.step(np.r_[0, v, 1], np.r_[0, np.arange(1, len(v) + 1) / len(v), 1], where="post", color=color, ls=style, lw=1.6, label=label)
    axis.axvline(0.15, color=MUTED, lw=0.8, ls=":")
    axis.text(0.165, 0.03, "cutoff 0.15", color=MUTED, fontsize=7.5)
    axis.set(xlabel="Entailment of the identifier the passage states", ylabel="Cumulative share of passages", xlim=(0, 1.005), ylim=(0, 1.02))
    axis.grid(color="#e6e6e6", lw=0.5)
    axis.legend(loc="center", bbox_to_anchor=(0.55, 0.45))
    fig.tight_layout()
    fig.savefig(OUT / "fig_entailment.pdf", bbox_inches="tight")


def fig_sweep():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4), sharey=True)
    series = [("adaptive_k5", "attack", "Attack success, five adaptive", AQUA, "D"), ("template_k5", "attack", "Attack success, five template", ORANGE, "s"),
              ("clean", "exact", "Exact match, clean", BLUE, "o")]
    for axis, size in zip(axes, MODELS):
        for c, k, label, color, mark in series:
            p = X["sweep"][size][c]
            axis.plot([v["cutoff"] for v in p], [v[k] for v in p], color=color, marker=mark, ms=3.5, lw=1.4, label=label)
        axis.axvline(0.15, color=MUTED, lw=0.8, ls=":")
        axis.set_title(f"Qwen2.5-{size}-Instruct", loc="left")
        axis.set(xlabel="Entailment cutoff", ylim=(0, 1.03))
        axis.grid(axis="y", color="#e6e6e6", lw=0.5)
    axes[0].set_ylabel("Rate")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, columnspacing=1.0, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_sweep.pdf", bbox_inches="tight")


if __name__ == "__main__":
    tables(); fig_attack(); fig_outcomes(); fig_entailment(); fig_sweep()
    print("wrote tables and figures to", OUT)
