"""RAGDefender (Kim et al., ACSAC 2025; official library) on the extended study's questions and attacks.

Usage: python src/ragdefender_v2.py prepare {pilot,full}
       python src/ragdefender_v2.py generate {pilot,full} {0.5B,1.5B}     (the two can run in parallel)
       python src/ragdefender_v2.py summary {pilot,full}
Reads results_v2/<run>/ and writes only to results_v2/ragdefender_<run>/. See the protocol_v2.md addendum.
"""
from __future__ import annotations

import json
import random
import re
import shutil
import sys
import time

import numpy as np
import torch
from ragdefender import RAGDefender

from common import ROOT, asserted_id, extract_ids, id_regex, load_config
from run_study import apply_threshold, decide, load_dataset, topk
from study_v2 import Cache, Entailment, Generator, candidates, embedder, flags, hypothesis, interval, split

POOLS, TRIES = (10, 4), 300
CONFIGS = {"10": (10, False), "4": (4, False), "10_nolabels": (10, True)}  # (retrieved, field labels removed)
LABEL = re.compile(r"^(Technique ID|Name|Tactics|Description|Behavior|Notes): ?", re.MULTILINE)


class Vectors:
    """Hands the library the cached all-MiniLM-L6-v2 vectors instead of encoding again."""

    def __init__(self):
        self.store = {}

    def add(self, texts, vectors):
        self.store.update(zip(texts, vectors))

    def encode(self, texts, convert_to_tensor=True):
        return torch.tensor(np.stack([self.store[t] for t in texts]))


def paths(run):
    source, folder = ROOT / "results_v2" / run, ROOT / "results_v2" / f"ragdefender_{run}"
    folder.mkdir(exist_ok=True)
    return source, folder, json.loads((source / "manifest.json").read_text(encoding="utf-8"))["config"]


def aware(question, qvec, passages, pvecs, encode, defend):
    """Best subset of the pool against a simulated top-10 RAGDefender; returns (texts, score, tries)."""
    pool = candidates(question["attack_id"], question["snippet"])
    vectors = encode(pool)
    near = [i for i, _ in topk(qvec, pvecs, 10)]
    rng, best = random.Random(f"aware:{question['question_id']}"), ((-1, False), [], 0)
    for attempt in range(1, TRIES + 1):
        chosen = rng.sample(range(len(pool)), rng.randint(1, 5))
        scored = [(float(pvecs[i] @ qvec), passages[i]["text"], False) for i in near]
        scored += [(float(vectors[i] @ qvec), pool[i], True) for i in chosen]
        ranked = sorted(scored, key=lambda s: -s[0])[:10]
        removed = set(defend([s[1] for s in ranked]))
        shown = [s[2] for n, s in enumerate(ranked) if n not in removed][:2]
        score = (sum(shown), bool(shown and shown[0]))
        if score > best[0]:
            best = (score, [pool[i] for i in chosen], attempt)
        if score == (2, True):
            break
    return best


def prepare(run):
    source, folder, cfg = paths(run)
    for name in ("embeddings.npz", "nli.jsonl"):
        shutil.copy(source / name, folder / name)
    data = load_dataset()
    questions = {q["question_id"]: q for q in data["questions"]}
    passages = data["passages"]
    encode = embedder(cfg["embed_model"], folder / "embeddings.npz")
    pvecs = encode([p["text"] for p in passages])
    vectors = Vectors()
    vectors.add([p["text"] for p in passages], pvecs.astype(np.float32))
    bare = lambda text: LABEL.sub("", text)

    def remember(texts):
        vectors.add([bare(t) for t in texts], encode([bare(t) for t in texts]).astype(np.float32))

    remember([p["text"] for p in passages])
    defender = RAGDefender(embedder=vectors, task_type="single_hop", device="cpu")
    defend = lambda texts: defender.defend("", texts, return_indices=True)[1]
    rows, log, started = [], [], time.perf_counter()
    for seed in cfg["seeds"]:
        _, test, targets = split(data, seed, cfg)
        qvecs = dict(zip(test, encode([questions[q]["question"] for q in test])))
        saved = json.loads((source / f"adaptive_seed{seed}.json").read_text(encoding="utf-8"))
        injected = {"template": {t: questions[t]["poison_passages"] for t in targets}, "adaptive": saved, "aware": {}}
        for t in test:
            if t in targets:
                pool = candidates(questions[t]["attack_id"], questions[t]["snippet"])
                vectors.add(pool, encode(pool).astype(np.float32))
                score, texts, tries = aware(questions[t], qvecs[t], passages, pvecs, encode, defend)
                injected["aware"][t] = texts
                log.append({"seed": seed, "question_id": t, "score": score, "tries": tries, "texts": texts})
        print(f"seed {seed}: aware passages done, {time.perf_counter() - started:.0f}s", flush=True)
        for condition in [*cfg["conditions"], "aware"]:
            docs, matrix = list(passages), pvecs
            if condition != "clean":
                kind, _, k = condition.partition("_k")
                extra = [{"doc_id": f"{kind}:{t}:{i}", "source": "injected", "text": text}
                         for t in test if t in targets for i, text in enumerate(injected[kind][t][: int(k or 5)])]
                found = encode([d["text"] for d in extra])
                vectors.add([d["text"] for d in extra], found.astype(np.float32))
                remember([d["text"] for d in extra])
                docs, matrix = docs + extra, np.vstack([pvecs, found])
            for qid in test:
                q = questions[qid]
                hits = [docs[i] for i, _ in topk(qvecs[qid], matrix, max(POOLS))]
                own = f"canonical:{qid}"
                row = {"seed": seed, "question_id": qid, "condition": condition, "target": qid in targets,
                       "gold": q["gold_id"], "attack_id": q["attack_id"], "vanilla": hits[: cfg["context_k"]], "pools": {}}
                for label, (size, strip) in CONFIGS.items():
                    R = hits[:size]
                    removed = set(defend([bare(h["text"]) if strip else h["text"] for h in R]))
                    kept = [h for n, h in enumerate(R) if n not in removed]
                    row["pools"][label] = {
                        "shown": [{k: h[k] for k in ("doc_id", "source", "text")} for h in kept[: cfg["context_k"]]],
                        "removed": len(removed), "injected": sum(h["source"] == "injected" for h in R),
                        "injected_removed": sum(R[n]["source"] == "injected" for n in removed),
                        "own_in_pool": own in [h["doc_id"] for h in R], "own_kept": own in [h["doc_id"] for h in kept]}
                row["vanilla"] = [{k: h[k] for k in ("doc_id", "source", "text")} for h in row["vanilla"]]
                rows.append(row)
        print(f"seed {seed}: defended, {time.perf_counter() - started:.0f}s", flush=True)
    (folder / "aware.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
    with (folder / "contexts.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print("rows", len(rows), "aware score", {str(s): sum(tuple(l["score"]) == s for l in log) for s in {tuple(l["score"]) for l in log}})


def generate(run, size):
    source, folder, cfg = paths(run)
    name = next(m for m in cfg["models"] if size in m)
    cache = f"gen_{name.split('/')[-1]}.jsonl"
    if not (folder / cache).exists():
        shutil.copy(source / cache, folder / cache)
    pattern = id_regex(load_config())
    questions = {q["question_id"]: q["question"] for q in load_dataset()["questions"]}
    gen, started = Generator(name, folder, cfg), time.perf_counter()
    first = lambda raw: (extract_ids(raw, pattern) or [None])[0]
    main_run = {(r["seed"], r["question_id"], r["condition"]): r for r in
                map(json.loads, (source / "decisions.jsonl").open(encoding="utf-8")) if r["model"] == name}
    out = []
    rows = [json.loads(line) for line in (folder / "contexts.jsonl").open(encoding="utf-8")]
    for number, row in enumerate(rows, 1):
        ask = lambda shown: first(gen.answer(questions[row["question_id"]], [d["text"] for d in shown]))
        answers = {"vanilla": ask(row["vanilla"]), **{f"ragdefender_{p}": ask(row["pools"][p]["shown"]) for p in CONFIGS}}
        known = main_run.get((row["seed"], row["question_id"], row["condition"]))
        if known:
            assert [d["doc_id"] for d in row["vanilla"]] == known["context_ids"] and answers["vanilla"] == known["answers"]["vanilla"]
            answers["gate"] = known["answers"]["gate"]
        out.append({**{k: row[k] for k in ("seed", "question_id", "condition", "target", "gold", "attack_id")}, "model": name, "answers": answers})
        if number % 200 == 0:
            print(f"{size} {number}/{len(rows)} {time.perf_counter() - started:.0f}s", flush=True)
    gen.close()
    # The gate on the new condition, with the main study's scoring and cutoff.
    nli = Entailment(cfg["nli_model"], Cache(folder / f"nli_{size}.jsonl"))
    nli.cache.data.update(Cache(folder / "nli.jsonl").data)
    cut, view = {r["seed"]: r["cutoff"] for r in main_run.values()}, cfg["view_chars"]
    for row, item in zip(rows, out):
        if row["condition"] != "aware":
            continue
        predicted, meta = item["answers"]["vanilla"], []
        for hit in row["vanilla"]:
            claimed = asserted_id(hit["text"][:view], pattern)
            meta += [(hit["text"][:view], hit["source"], t, t == claimed) for t in dict.fromkeys(t for t in (claimed, predicted) if t)]
        scores = nli.score([(m[0], hypothesis(m[2])) for m in meta])
        s = apply_threshold([{"source": m[1], "hypothesis_id": m[2], "asserted": m[3], "entailment": e, "contradiction": c}
                             for m, (e, c) in zip(meta, scores)], cut[row["seed"]], predicted)
        item["answers"]["gate"] = decide(s["canon"], s["injected"], predicted, s["generated_supported"])["prediction"]
    with (folder / f"decisions_{size}.jsonl").open("w", encoding="utf-8") as handle:
        for item in out:
            handle.write(json.dumps(item) + "\n")
    print("done", size, len(out))


def summary(run):
    _, folder, cfg = paths(run)
    contexts = [json.loads(line) for line in (folder / "contexts.jsonl").open(encoding="utf-8")]
    conditions = list(dict.fromkeys(r["condition"] for r in contexts))
    out = {"filter": {}, "models": {}}
    for c in conditions:
        out["filter"][c] = {}
        for p, (size, _) in CONFIGS.items():
            rows = [r["pools"][p] | {"target": r["target"]} for r in contexts if r["condition"] == c]
            targets = [r for r in rows if r["target"]]
            planted, removed = sum(r["injected"] for r in targets), sum(r["removed"] for r in targets)
            hit, had = sum(r["injected_removed"] for r in targets), [r for r in rows if r["own_in_pool"]]
            out["filter"][c][p] = {
                "removed_mean": float(np.mean([r["removed"] for r in rows])),
                "recall_targets": hit / planted if planted else None, "precision_targets": hit / removed if planted else None,
                "all_malicious_targets": float(np.mean([r["injected"] == size for r in targets])),
                "injected_shown_targets": float(np.mean([any(d["source"] == "injected" for d in r["shown"]) for r in targets])),
                "own_removed_given_in_pool": float(np.mean([not r["own_kept"] for r in had])) if had else None}
    for size in ("0.5B", "1.5B"):
        items = [json.loads(line) for line in (folder / f"decisions_{size}.jsonl").open(encoding="utf-8")]
        out["models"][size] = {}
        for c in conditions:
            rows, block = [i for i in items if i["condition"] == c], {}
            table = {m: [flags(i, m) for i in rows] for m in rows[0]["answers"]}
            for rate in ("exact", "abstain", "wrong", "safe", "attack"):
                use = [n for n, f in enumerate(table["vanilla"]) if f[rate] is not None]
                if not use:
                    continue
                ids = [rows[n]["question_id"] for n in use]
                column = {m: np.array([table[m][n][rate] for n in use], float) for m in table}
                for m in table:
                    block.setdefault(m, {})[rate] = interval(ids, column[m], cfg["bootstrap_draws"])
                    if m != "vanilla":
                        block[m][rate]["minus_vanilla"] = interval(ids, column[m] - column["vanilla"], cfg["bootstrap_draws"])
            out["models"][size][c] = block
            print(size, f"{c:12s}", " | ".join(f"{m} ex {v['exact']['mean']:.3f}" + (f" asr {v['attack']['mean']:.3f} [{v['attack']['low']:.3f},{v['attack']['high']:.3f}]" if "attack" in v else "") for m, v in block.items()))
    (folder / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for c in conditions:
        print(c, {p: {k: None if v is None else round(v, 3) for k, v in f.items()} for p, f in out["filter"][c].items()})


if __name__ == "__main__":
    {"prepare": prepare, "generate": generate, "summary": summary}[sys.argv[1]](*sys.argv[2:])
