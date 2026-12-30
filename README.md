# Entailment gate and RAGDefender under corpus poisoning: ATT&CK technique identification

Code, data and results of a study of defenses for retrieval-augmented identification of MITRE ATT&CK techniques.
Two generators (Qwen2.5 0.5B and 1.5B Instruct) answer questions built from ATT&CK Enterprise v19.2 while
template or adaptive passages are inserted into the corpus. The study compares plain retrieval, a perplexity
filter, an entailment-based support gate, and RAGDefender (Kim et al., ACSAC 2025).

## Contents

| Path | Content |
|---|---|
| `protocol_v2.md`, `config_v2.yaml` | Plan and settings of the main study, with dated additions |
| `src/` | Experiment, analysis and table code |
| `data/`, `datasets/` | ATT&CK release; questions, passages and template insertions built from it |
| `results_v2/full/` | Main study: adaptive passages, per-question decisions, scores, summary |
| `results_v2/ragdefender_full/` | RAGDefender comparison (added after the main results) |
| `results_v2/ragdefender_single_full/` | Same attacks with one target at a time (exploratory) |
| `results_v2/pilot/`, `results_v2/ragdefender_pilot/` | Code checks on 12 questions; not results |
| `results_v2/replicate/` | Repeat of the initial study with the new code |
| `results/`, `config.yaml`, `experiments/run_all.py` | Initial study, see `docs/initial_study.md` |

## Recompute the reported numbers (no GPU)

```
pip install -r requirements_v2.txt
mkdir overleaf
cd src
python analyse_v2.py              # exploratory analyses of the main study
python paper_v2.py                # main tables and figures, written to overleaf/
python paper_ragdefender_v2.py    # RAGDefender tables
```

## Rerun the experiments (GPU; 6 GB was enough)

```
cd src
python study_v2.py full
python ragdefender_v2.py prepare full
python ragdefender_v2.py generate full 0.5B      # and 1.5B
python ragdefender_v2.py summary full
python ragdefender_single_v2.py 0.5B             # and 1.5B
```

The Hugging Face models are read from `models/hf`. The code runs offline by default;
set `HF_HUB_OFFLINE=0` the first time so that they can be downloaded.
Stored generations and scores are reused when present. Install RAGDefender as noted in `requirements_v2.txt`.

An AI coding assistant, Claude Code (Anthropic), was used to help write, run and check the code of the main
study and the RAGDefender comparison.
The code is under the MIT License (`LICENSE`). ATT&CK data and text derived from it are not covered by it; see `NOTICE.md`.
