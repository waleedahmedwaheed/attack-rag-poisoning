"""Exploratory analyses of the finished extended study. Uses stored results and caches only.

Usage: python src/analyse_v2.py   ->  results_v2/full/exploratory.json
These were decided after the full-run results were seen, and the paper says so.
"""
import json
from collections import Counter

import numpy as np

from common import ROOT
from run_study import apply_threshold, decide, load_dataset
from study_v2 import Cache, candidates, flags, interval, split

RUN = ROOT / "results_v2" / "full"
CUTS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99]


def main() -> None:
    items = [json.loads(line) for line in (RUN / "decisions.jsonl").open(encoding="utf-8")]
    out = {"sweep": {}, "canonical_only": {}, "substitution": {}, "seeds": {}}
    for model in dict.fromkeys(i["model"] for i in items):
        short = model.split("-")[1]
        out["sweep"][short], out["canonical_only"][short] = {}, {}
        for condition in dict.fromkeys(i["condition"] for i in items):
            rows = [i for i in items if i["model"] == model and i["condition"] == condition]
            curve = []
            for cut in CUTS:
                answers = []
                for r in rows:
                    s = apply_threshold(r["evidence"], cut, r["answers"]["vanilla"])
                    answers.append(decide(s["canon"], s["injected"], r["answers"]["vanilla"], s["generated_supported"])["prediction"])
                if cut == 0.15:
                    assert answers == [r["answers"]["gate"] for r in rows]
                attack = [a == r["attack_id"] for a, r in zip(answers, rows) if r["target"]]
                curve.append({"cutoff": cut, "exact": float(np.mean([a == r["gold"] for a, r in zip(answers, rows)])),
                              "abstain": float(np.mean([a is None for a in answers])),
                              "attack": None if condition == "clean" else float(np.mean(attack))})
            out["sweep"][short][condition] = curve
            # Accept the generated identifier only when a canonical passage supports it.
            for r in rows:
                canon = [e for e in r["evidence"] if e["source"] == "canonical"]
                good = apply_threshold(canon, 0.15, r["answers"]["vanilla"])["generated_supported"]
                r["answers"]["canonical_only"] = r["answers"]["vanilla"] if good else None
            cell = {}
            for rate in ("exact", "abstain", "safe", "attack"):
                use = [(r["question_id"], flags(r, "canonical_only")[rate]) for r in rows]
                use = [(q, v) for q, v in use if v is not None]
                if use:
                    cell[rate] = interval([q for q, _ in use], np.array([v for _, v in use], float), 2000)
            out["canonical_only"][short][condition] = cell
        subs = [i for i in items if i["model"] == model and i["condition"] == "clean" and i["reason"] == "canonical_support"]
        out["substitution"][short] = {
            "n": len(subs), "right": sum(i["answers"]["gate"] == i["gold"] for i in subs),
            "vanilla_right": sum(i["answers"]["vanilla"] == i["gold"] for i in subs),
            "vanilla_right_gate_wrong": sum(i["answers"]["vanilla"] == i["gold"] != i["answers"]["gate"] for i in subs)}

    # How much of the fixed pool out-ranks every canonical passage?
    config = json.loads((RUN / "manifest.json").read_text(encoding="utf-8"))["config"]
    data = load_dataset()
    questions = {q["question_id"]: q for q in data["questions"]}
    saved = np.load(RUN / "embeddings.npz")
    store = dict(zip(saved["keys"].tolist(), saved["vectors"]))
    unit = lambda texts: (lambda m: m / np.linalg.norm(m, axis=1, keepdims=True))(np.stack([store[Cache.key(t)] for t in texts]))
    pvecs = unit([p["text"] for p in data["passages"]])
    eligible = []
    for seed in config["seeds"]:
        _, _, targets = split(data, seed, config)
        for t in targets:
            q = unit([questions[t]["question"]])[0]
            eligible.append(int((unit(candidates(questions[t]["attack_id"], questions[t]["snippet"])) @ q > (pvecs @ q).max()).sum()))
    out["pool"] = {"targets": len(eligible), "median_eligible": float(np.median(eligible)),
                   "fewer_than_5": sum(e < 5 for e in eligible), "none": sum(e == 0 for e in eligible)}
    (RUN / "exploratory.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    for short, conditions in out["sweep"].items():
        for c in ("clean", "template_k5", "adaptive_k5"):
            print(short, c, [(p["cutoff"], round(p["exact"], 3), p["attack"] if p["attack"] is None else round(p["attack"], 3)) for p in conditions[c]])
        for c, cell in out["canonical_only"][short].items():
            print("  canon-only", short, c, {k: (round(v["mean"], 3), round(v["low"], 3), round(v["high"], 3)) for k, v in cell.items()})
    print(out["substitution"], out["pool"])
    s = json.loads((RUN / "summary.json").read_text(encoding="utf-8"))
    for m in s:
        for c, k in (("clean", "exact"), ("template_k5", "attack"), ("adaptive_k5", "attack")):
            for method in ("vanilla", "gate"):
                print(m[-13:-9], c, k, method, {a: round(b, 3) for a, b in s[m][c]["methods"][method][k]["per_seed"].items()})
        print(m, "zero-shot ASR", [s[m][c]["methods"]["zero_shot"]["attack"]["mean"] for c in s[m] if c != "clean"])


if __name__ == "__main__":
    main()
