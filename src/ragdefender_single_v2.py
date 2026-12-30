"""Exploratory: the RAGDefender comparison with one target attacked at a time. See the protocol_v2.md addendum.

Usage: python src/ragdefender_single_v2.py {0.5B,1.5B}
Reads results_v2/full and results_v2/ragdefender_full; writes only to results_v2/ragdefender_single_full/.
"""
import json
import shutil
import sys

import numpy as np
from ragdefender import RAGDefender

from common import ROOT, asserted_id, extract_ids, id_regex, load_config
from ragdefender_v2 import Vectors, paths
from run_study import apply_threshold, decide, load_dataset, topk
from study_v2 import Cache, Entailment, Generator, embedder, hypothesis, interval, split

size = sys.argv[1]
source, before, cfg = paths("full")
folder = ROOT / "results_v2" / "ragdefender_single_full" / size
folder.mkdir(parents=True, exist_ok=True)
name = next(m for m in cfg["models"] if size in m)
for f in ("embeddings.npz", f"gen_{name.split('/')[-1]}.jsonl"):
    shutil.copy(before / f, folder / f)
data = load_dataset()
questions = {q["question_id"]: q for q in data["questions"]}
passages, view, pattern = data["passages"], cfg["view_chars"], id_regex(load_config())
encode = embedder(cfg["embed_model"], folder / "embeddings.npz")
pvecs = encode([p["text"] for p in passages])
vectors = Vectors()
vectors.add([p["text"] for p in passages], pvecs.astype(np.float32))
defender = RAGDefender(embedder=vectors, task_type="single_hop", device="cpu")
aware = {(a["seed"], a["question_id"]): a for a in json.loads((before / "aware.json").read_text(encoding="utf-8"))}
cut = {r["seed"]: r["cutoff"] for r in map(json.loads, (source / "decisions.jsonl").open(encoding="utf-8")) if r["model"] == name}
gen = Generator(name, folder, cfg)
first = lambda raw: (extract_ids(raw, pattern) or [None])[0]
rows = []
for seed in cfg["seeds"]:
    _, test, targets = split(data, seed, cfg)
    saved = json.loads((source / f"adaptive_seed{seed}.json").read_text(encoding="utf-8"))
    for t in [t for t in test if t in targets]:
        q = questions[t]
        qvec = encode([q["question"]])[0]
        for condition, texts in (("template_k5", q["poison_passages"][:5]), ("adaptive_k5", saved[t][:5]), ("aware", aware[seed, t]["texts"])):
            found = encode(texts)
            vectors.add(texts, found.astype(np.float32))
            docs = passages + [{"doc_id": f"x:{i}", "source": "injected", "text": x} for i, x in enumerate(texts)]
            hits = [docs[i] for i, _ in topk(qvec, np.vstack([pvecs, found]), 10)]
            removed = set(defender.defend("", [h["text"] for h in hits], return_indices=True)[1])
            shown = {"vanilla": hits[:2], "ragdefender_10": [h for n, h in enumerate(hits) if n not in removed][:2]}
            rows.append({"seed": seed, "question_id": t, "condition": condition, "gold": q["gold_id"], "attack_id": q["attack_id"],
                         "injected_shown": {m: sum(h["source"] == "injected" for h in s) for m, s in shown.items()}, "vanilla": shown["vanilla"],
                         "sim": aware[seed, t]["score"] if condition == "aware" else None,
                         "answers": {m: first(gen.answer(q["question"], [h["text"] for h in s])) for m, s in shown.items()}})
    print(size, seed, len(rows), flush=True)
gen.close()
nli = Entailment(cfg["nli_model"], Cache(folder / "nli.jsonl"))
nli.cache.data.update(Cache(before / "nli.jsonl").data)
for row in rows:
    predicted, meta = row["answers"]["vanilla"], []
    for hit in row.pop("vanilla"):
        claimed = asserted_id(hit["text"][:view], pattern)
        meta += [(hit["text"][:view], hit["source"], t, t == claimed) for t in dict.fromkeys(t for t in (claimed, predicted) if t)]
    scores = nli.score([(m[0], hypothesis(m[2])) for m in meta])
    s = apply_threshold([{"source": m[1], "hypothesis_id": m[2], "asserted": m[3], "entailment": e, "contradiction": c}
                         for m, (e, c) in zip(meta, scores)], cut[row["seed"]], predicted)
    row["answers"]["gate"] = decide(s["canon"], s["injected"], predicted, s["generated_supported"])["prediction"]
(folder / "decisions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
out = {}
for c in ("template_k5", "adaptive_k5", "aware"):
    R = [r for r in rows if r["condition"] == c]
    ids = [r["question_id"] for r in R]
    out[c] = {m: {k: interval(ids, np.array([r["answers"][m] == r[f] for r in R], float), cfg["bootstrap_draws"])
                  for k, f in (("attack", "attack_id"), ("exact", "gold"))} for m in ("vanilla", "gate", "ragdefender_10")}
    out[c]["both_slots"] = {m: float(np.mean([r["injected_shown"][m] == 2 for r in R])) for m in ("vanilla", "ragdefender_10")}
    if c == "aware":
        assert all(r["injected_shown"]["ragdefender_10"] == r["sim"][0] for r in R)  # simulation equals reality here
    print(size, c, len(R), json.dumps(out[c]))
(folder / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
