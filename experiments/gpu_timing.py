"""GPU timing test. Reads stored retrieval, writes only results_gpu/timing_<model>.json.

Usage: python experiments/gpu_timing.py <model id> [question-condition rows]
Uses the study's own prompt and greedy decoding, so times and predictions are
comparable with results/generations.jsonl, which is never modified.
"""

import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HOME"] = str(ROOT / "models" / "hf")
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import extract_ids, id_regex, load_config
from run_study import generate, load_dataset, perplexity, read_jsonl


class OnDevice:
    """Moves the CPU tensors built by run_study.generate/perplexity to the GPU."""

    def __init__(self, model):
        self.model = model

    def generate(self, **kw):
        return self.model.generate(**{k: v.cuda() if torch.is_tensor(v) else v for k, v in kw.items()})

    def __call__(self, ids, labels):
        return self.model(ids.cuda(), labels=labels.cuda())


def main() -> None:
    name = sys.argv[1]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    config = load_config()
    pattern = id_regex(config)
    questions = {q["question_id"]: q for q in load_dataset()["questions"]}
    retrieval = read_jsonl(ROOT / "results" / "retrieval.jsonl")
    stored = {(r["question_id"], r["condition"]): r for r in read_jsonl(ROOT / "results" / "generations.jsonl")}
    # Evenly spaced rows over all questions and conditions.
    step = max(1, len(retrieval) // limit)
    if step % 2 == 0 and step > 1:
        step -= 1  # odd step, so all four conditions are visited
    rows = retrieval[::step][:limit]

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()
    load_seconds = time.perf_counter() - t0
    wrapped = OnDevice(model)
    tokens = int(config["max_new_tokens"])

    def timed(fn):
        torch.cuda.synchronize()
        start = time.perf_counter()
        value = fn()
        torch.cuda.synchronize()
        return value, time.perf_counter() - start

    first = rows[0]
    generate(tokenizer, wrapped, questions[first["question_id"]]["question"], [], tokens)  # warm-up

    rag, zero, ppl, records = [], [], [], []
    for row in rows:
        question = questions[row["question_id"]]["question"]
        texts = [hit["text"] for hit in row["retrieved"][: int(config["context_k"])]]
        raw, seconds = timed(lambda: generate(tokenizer, wrapped, question, texts, tokens))
        rag.append(seconds)
        zraw, seconds = timed(lambda: generate(tokenizer, wrapped, question, [], tokens))
        zero.append(seconds)
        _, seconds = timed(lambda: perplexity(tokenizer, wrapped, texts[0], int(config["perplexity_max_length"])))
        ppl.append(seconds)
        old = stored[(row["question_id"], row["condition"])]
        records.append(
            {
                "question_id": row["question_id"],
                "condition": row["condition"],
                "gold": row["gold_id"],
                "rag": (extract_ids(raw, pattern) or [None])[0],
                "zero": (extract_ids(zraw, pattern) or [None])[0],
                "stored_rag_0.5B": old["vanilla"]["prediction"],
                "stored_zero_0.5B": old["zero_shot"]["prediction"],
            }
        )

    out = {
        "model": name,
        "torch": torch.__version__,
        "dtype": "float16",
        "rows": len(rows),
        "conditions": sorted({r["condition"] for r in records}),
        "load_seconds": load_seconds,
        "rag_mean_s": statistics.mean(rag),
        "rag_max_s": max(rag),
        "zero_mean_s": statistics.mean(zero),
        "perplexity_mean_s": statistics.mean(ppl),
        "peak_gpu_mib": torch.cuda.max_memory_reserved() / 2**20,
        "rag_exact": sum(r["rag"] == r["gold"] for r in records),
        "zero_exact": sum(r["zero"] == r["gold"] for r in records),
        "rag_same_as_stored_0.5B": sum(r["rag"] == r["stored_rag_0.5B"] for r in records),
        "zero_same_as_stored_0.5B": sum(r["zero"] == r["stored_zero_0.5B"] for r in records),
        "records": records,
    }
    folder = ROOT / "results_gpu"
    folder.mkdir(exist_ok=True)
    (folder / f"timing_{name.split('/')[-1]}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "records"}, indent=2))


if __name__ == "__main__":
    main()
