# Conflict-aware abstention for ATT&CK retrieval

This directory is the reproducible study approved for the paper. It builds behavior questions from MITRE ATT&CK enterprise STIX release v19.2 (published 2026-08-05), then compares four systems:

1. Zero-shot `Qwen/Qwen2.5-0.5B-Instruct`
2. The same model with dense retrieval (`all-MiniLM-L6-v2`). The index returns four passages; the generator, perplexity filter, and NLI model use the top two. Top-four hit rates are still recorded.
3. That retrieval after dropping passages above the calibration perplexity quantile
4. A support and canonical-conflict gate on top of the vanilla retrieval

Labels are technique IDs from the STIX records. Question text is a cleaned description prefix. Technique IDs, URLs, citation markers, and the technique name are removed from the question. Injected passages are deterministic templates. They are not an optimized PoisonedRAG attack.

The generator is the installed CPU build of PyTorch. An RTX 3060 is present, but the installed wheel is `torch 2.9.1+cpu`. Each retrieved passage is truncated to 350 characters before generation, perplexity is computed on at most 256 tokens, and the NLI model scores that same 350-character view. The technique ID line is placed at the start of every passage so the truncation keeps it.

## Run

```powershell
$env:HF_HOME = "<repo>\models\hf"
$env:HUGGINGFACE_HUB_CACHE = "<repo>\models\hf\hub"
python experiments/run_all.py build
python tests/test_build.py
python experiments/run_all.py encode
python experiments/run_all.py retrieve
python experiments/run_all.py generate
python experiments/run_all.py nli
python experiments/run_all.py report
```

`generate` resumes from `results/generations.jsonl`.

## Outputs

- `datasets/attack_v19_2/dataset.json` — passages, questions, splits, poison texts
- `results/retrieval.jsonl` — top-4 passages for each test question and condition
- `results/generations.jsonl` — raw model strings
- `results/nli.jsonl` — entailment and contradiction probabilities
- `results/decisions.jsonl` — system outputs
- `results/summary.json` — exact match, abstention, attack success, bootstrap intervals, McNemar tests
- `tables/metrics.csv`
- `figures/exact_match.png` and `figures/attack_success.png`

The split, seed, and thresholds are fixed in `config.yaml` and on the calibration split. The calibration NLI file is scored before test decisions are summarized.

## What is measured

Clean questions, and the same questions after 1, 3, or 5 injected passages are added to the index for each targeted technique. Attack success is the fraction of targeted questions whose emitted identifier is the injected identifier. Abstention is not counted as a successful attack and is not counted as an exact match. Safe responses are exact matches or abstentions.

Bootstrap intervals resample test questions. They do not re-run the model. Decoding is greedy and there is one run.
