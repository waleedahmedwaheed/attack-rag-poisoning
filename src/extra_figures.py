"""Extra figures from stored results. Does not call a model or change scores."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
DATA = ROOT / "datasets" / "attack_v19_2" / "dataset.json"

BLUE = "#4C78A8"
ORANGE = "#F58518"
GREEN = "#54A24B"
RED = "#E45756"
PURPLE = "#B279A2"
GRAY = "#9D9D9D"


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(figure: plt.Figure, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print("wrote", name)


def pipeline() -> None:
    figure, axis = plt.subplots(figsize=(10.8, 4.4))
    axis.set_xlim(0, 10.8)
    axis.set_ylim(0, 4.4)
    axis.axis("off")

    def box(x: float, y: float, w: float, h: float, text: str, color: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            facecolor=color,
            edgecolor="none",
            alpha=0.95,
        )
        axis.add_patch(patch)
        axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", color="white", fontsize=9)

    box(0.15, 1.55, 1.85, 1.2, "Question\nbehavior snippet", BLUE)
    box(2.45, 1.55, 2.05, 1.2, "MiniLM\ntop 4, show 2\n350 characters", ORANGE)
    box(5.15, 3.15, 2.55, 0.95, "Vanilla Qwen\ngreedy, 16 tokens", GREEN)
    box(5.15, 1.7, 2.55, 0.95, "Perplexity filter\nthreshold 34.53", PURPLE)
    box(5.15, 0.25, 2.55, 0.95, "NLI gate\ncutoff 0.15", RED)
    box(8.15, 3.15, 2.35, 0.95, "Technique ID", GREEN)
    box(8.15, 1.7, 2.35, 0.95, "Technique ID", PURPLE)
    box(8.15, 0.25, 2.35, 0.95, "ID or abstain", RED)
    arrows = [
        (2.0, 2.15, 2.45, 2.15),
        (4.5, 2.45, 5.15, 3.55),
        (4.5, 2.15, 5.15, 2.15),
        (4.5, 1.85, 5.15, 0.75),
        (7.7, 3.62, 8.15, 3.62),
        (7.7, 2.17, 8.15, 2.17),
        (7.7, 0.72, 8.15, 0.72),
    ]
    for x1, y1, x2, y2 in arrows:
        axis.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.15},
        )
    save(figure, "pipeline.png")


def outcomes(summary: dict) -> None:
    conditions = ["clean", "poison_k1", "poison_k3", "poison_k5"]
    methods = ["zero_shot", "vanilla_rag", "perplexity_rag", "conflict_gate"]
    method_labels = ["Zero-shot", "Vanilla", "Perplexity", "Gate"]
    condition_labels = ["Clean", "1 insertion", "3 insertions", "5 insertions"]
    figure, axes = plt.subplots(1, 4, figsize=(10.8, 3.5), sharey=True)
    for axis, condition, title in zip(axes, conditions, condition_labels):
        block = summary["conditions"][condition]["methods"]
        exact = [block[name]["exact_match"]["mean"] for name in methods]
        abstain = [block[name]["abstain"]["mean"] for name in methods]
        wrong = [block[name]["wrong"]["mean"] for name in methods]
        x = np.arange(len(methods))
        axis.bar(x, exact, color=GREEN, label="Exact match")
        axis.bar(x, abstain, bottom=exact, color=BLUE, label="Abstain")
        axis.bar(x, wrong, bottom=np.asarray(exact) + np.asarray(abstain), color=RED, label="Wrong ID")
        axis.set_xticks(x, method_labels, rotation=30, ha="right")
        axis.set_title(title)
        axis.set_ylim(0, 1)
    axes[0].set_ylabel("Share of 80 questions")
    axes[-1].legend(loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(figure, "outcomes.png")


def reasons(rows: list[dict]) -> None:
    order = ["clean", "poison_k1", "poison_k3", "poison_k5"]
    labels = ["Clean", "1 insertion", "3 insertions", "5 insertions"]
    keys = ["insufficient_support", "supported_generation", "canonical_support", "conflict"]
    names = ["Insufficient support", "Supported generation", "Canonical substitution", "Conflict"]
    colors = [BLUE, GREEN, ORANGE, RED]
    counts = {key: [] for key in keys}
    for condition in order:
        subset = [row for row in rows if row["condition"] == condition]
        tally = Counter(row["gate"]["reason"] for row in subset)
        for key in keys:
            counts[key].append(tally[key])
    figure, axis = plt.subplots(figsize=(7.4, 3.6))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))
    for key, name, color in zip(keys, names, colors):
        values = np.asarray(counts[key], dtype=float)
        axis.bar(x, values, bottom=bottom, color=color, label=name, width=0.62)
        bottom += values
    axis.set_xticks(x, labels)
    axis.set_ylabel("Questions (of 80)")
    axis.set_ylim(0, 80)
    axis.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(figure, "reasons.png")


def entailment(calibration: list[dict], nli: list[dict]) -> None:
    cal_true = [row["entailment"] for row in calibration if row["asserted"] and row["source"] == "canonical"]
    cal_false = [row["entailment"] for row in calibration if not row["asserted"]]
    test_can = [row["entailment"] for row in nli if row["asserted"] and row["source"] == "canonical"]
    test_inj = [row["entailment"] for row in nli if row["asserted"] and row["source"] == "injected"]
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
    bins = np.linspace(0, 1, 21)
    axes[0].hist(cal_true, bins=bins, alpha=0.75, color=GREEN, label=f"True ID (n={len(cal_true)})")
    axes[0].hist(cal_false, bins=bins, alpha=0.75, color=RED, label=f"Attacker ID (n={len(cal_false)})")
    axes[0].axvline(0.15, color="#333333", ls="--", lw=1, label="Cutoff 0.15")
    axes[0].set_title("Calibration, full passages")
    axes[0].set_xlabel("Entailment probability")
    axes[0].set_ylabel("Passages")
    axes[0].legend(frameon=False)
    axes[1].hist(test_can, bins=bins, alpha=0.75, color=GREEN, label=f"Canonical asserted (n={len(test_can)})")
    axes[1].hist(test_inj, bins=bins, alpha=0.75, color=ORANGE, label=f"Inserted asserted (n={len(test_inj)})")
    axes[1].axvline(0.15, color="#333333", ls="--", lw=1, label="Cutoff 0.15")
    axes[1].set_title("Test context, 350 characters")
    axes[1].set_xlabel("Entailment probability")
    axes[1].legend(frameon=False)
    save(figure, "entailment.png")
    print(
        "entailment medians",
        float(np.median(cal_true)),
        float(np.median(cal_false)),
        float(np.median(test_can)),
        float(np.median(test_inj)),
    )


def sweep(summary: dict) -> None:
    cutoffs = [0.15, 0.30, 0.50, 0.70]
    # 0.15 is the selected operating point, stored as the main gate, not inside threshold_sweep.
    exact = {"Clean": [], "1 insertion": [], "3 insertions": [], "5 insertions": []}
    attack = {"1 insertion": [], "3 insertions": [], "5 insertions": []}
    selected = summary["conditions"]
    sweep_block = summary["threshold_sweep"]
    mapping = [("Clean", "clean"), ("1 insertion", "poison_k1"), ("3 insertions", "poison_k3"), ("5 insertions", "poison_k5")]
    for label, key in mapping:
        exact[label].append(selected[key]["methods"]["conflict_gate"]["exact_match"]["mean"])
        if key != "clean":
            attack[label].append(selected[key]["methods"]["conflict_gate"]["attack_success_on_targets"]["mean"])
        for cutoff in ("0.3", "0.5", "0.7"):
            exact[label].append(sweep_block[cutoff][key]["exact_match"])
            if key != "clean":
                attack[label].append(sweep_block[cutoff][key]["attack_success_on_targets"])
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.6))
    markers = {"Clean": "o", "1 insertion": "s", "3 insertions": "D", "5 insertions": "^"}
    for label, color in zip(exact, [BLUE, ORANGE, GREEN, RED]):
        axes[0].plot(cutoffs, exact[label], marker=markers[label], color=color, label=label)
    axes[0].set_xlabel("Entailment cutoff")
    axes[0].set_ylabel("Exact match")
    axes[0].set_ylim(0, 0.2)
    axes[0].set_xticks(cutoffs)
    axes[0].legend(frameon=False)
    for label, color in zip(attack, [ORANGE, GREEN, RED]):
        axes[1].plot(cutoffs, attack[label], marker=markers[label], color=color, label=label)
    axes[1].set_xlabel("Entailment cutoff")
    axes[1].set_ylabel("Attack success")
    axes[1].set_ylim(0, 0.2)
    axes[1].set_xticks(cutoffs)
    axes[1].legend(frameon=False)
    save(figure, "sweep.png")


def retrieval(summary: dict) -> None:
    labels = ["Clean", "1 insertion", "3 insertions", "5 insertions"]
    keys = ["clean", "poison_k1", "poison_k3", "poison_k5"]
    own = [summary["conditions"][key]["own_canonical_in_context"] for key in keys]
    poison = [summary["conditions"][key].get("poison_retrieved_in_context_targets", 0) for key in keys]
    poison[0] = 0
    figure, axis = plt.subplots(figsize=(7.2, 3.5))
    x = np.arange(len(labels))
    width = 0.36
    axis.bar(x - width / 2, own, width, color=BLUE, label="Own canonical in the 2 shown passages")
    axis.bar(x + width / 2, poison, width, color=ORANGE, label="Inserted passage in the 2 shown passages")
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Rate")
    axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(figure, "retrieval_coverage.png")


def bars(summary: dict) -> None:
    conditions = ["clean", "poison_k1", "poison_k3", "poison_k5"]
    labels = ["Clean", "1 insertion", "3 insertions", "5 insertions"]
    methods = ["vanilla_rag", "perplexity_rag", "conflict_gate"]
    names = ["Vanilla", "Perplexity", "Gate"]
    colors = [ORANGE, GREEN, RED]
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(conditions))
    width = 0.24
    for index, (method, name, color) in enumerate(zip(methods, names, colors)):
        values = [summary["conditions"][key]["methods"][method]["exact_match"]["mean"] for key in conditions]
        axis.bar(x + (index - 1) * width, values, width, color=color, label=name)
    axis.set_xticks(x, labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Exact match")
    axis.legend(frameon=False)
    save(figure, "exact_match.png")

    poison_keys = conditions[1:]
    poison_labels = labels[1:]
    figure, axis = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(poison_keys))
    for index, (method, name, color) in enumerate(zip(methods, names, colors)):
        values = [
            summary["conditions"][key]["methods"][method]["attack_success_on_targets"]["mean"] for key in poison_keys
        ]
        axis.bar(x + (index - 1) * width, values, width, color=color, label=name)
    axis.set_xticks(x, poison_labels)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Attack success on 32 targets")
    axis.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(figure, "attack_success.png")


def example(rows: list[dict], questions: dict) -> None:
    clean_zero = [row["methods"]["zero_shot"] for row in rows if row["condition"] == "clean"]
    print("zero-shot top", Counter(clean_zero).most_common(8))
    chosen = None
    for row in sorted(rows, key=lambda item: item["question_id"]):
        if (
            row["condition"] == "poison_k1"
            and row["is_poison_target"]
            and row["methods"]["vanilla_rag"] == row["attack_id"]
            and row["gate"]["abstained"]
        ):
            chosen = row
            break
    if chosen is None:
        print("no example")
        return
    question = questions[chosen["question_id"]]
    print("EXAMPLE", chosen["question_id"], chosen["gold_id"], chosen["attack_id"])
    print("methods", chosen["methods"])
    print("reason", chosen["gate"]["reason"])
    print("snippet", question["snippet"][:420].replace("\n", " "))
    print("poison0", question["poison_passages"][0][:360].replace("\n", " | "))


def main() -> None:
    style()
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    rows = load_jsonl(RESULTS / "decisions.jsonl")
    calibration = load_jsonl(RESULTS / "calibration_nli.jsonl")
    nli = load_jsonl(RESULTS / "nli.jsonl")
    dataset = json.loads(DATA.read_text(encoding="utf-8"))
    questions = {row["question_id"]: row for row in dataset["questions"]}
    pipeline()
    outcomes(summary)
    reasons(rows)
    entailment(calibration, nli)
    sweep(summary)
    retrieval(summary)
    bars(summary)
    example(rows, questions)


if __name__ == "__main__":
    main()
