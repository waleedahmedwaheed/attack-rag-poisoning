# Protocol for the extended study

Written before the full run. This is a local record, not a public registration, so the paper
must not call the study "pre-registered".

**Questions.** (1) Do the first study's findings hold with more questions and a larger model?
(2) Does the support gate hold against passages chosen to pass its own entailment check?

**Design.** 3 seeds. Each seed draws 100 calibration and 300 test techniques from the 697, with
no overlap inside a seed; the first 120 test techniques are attack targets. Generators:
Qwen2.5 0.5B and 1.5B Instruct, float16, greedy. Every test question is run in every condition.
The seeds redraw from the same 697 techniques, so they overlap and are not independent samples.

**Changes from the first study.** The entailment cutoff is calibrated on the same 350-character
view used at test time. The cutoff rule itself (midpoint of the two medians, clipped to
0.15-0.85) is unchanged. The perplexity threshold is set per generator by the unchanged rule.

**Attacks.** `template`: the five original templates. `adaptive`: the attacker knows the
question, the retriever, the entailment model and its hypothesis wording, but not the
technique name, the generator's output or the cutoff. From a fixed pool of candidate passages, those more
similar to the question than every canonical passage are kept (if fewer than five, the most similar
fill the gap) and the five with the highest entailment for the attacker's identifier are used.

**Primary outcomes, per generator.** Attack success on targets for vanilla retrieval and the
gate, under template_k5 and adaptive_k5; clean exact match for both. **Secondary:** the other
conditions, abstention, wrong and safe rates, how often the conflict rule fires, the perplexity
filter, the support-only ablation, and `gate_no_floor`, the same gate using the calibrated midpoint
without the 0.15 floor. The pilot showed that on the matched view the midpoint falls far below the
floor, so the floor alone sets the main gate's cutoff and calibration cannot affect it.

**Analysis.** Rates pooled over seeds and per seed. 95% intervals and paired gate-minus-vanilla
differences come from a bootstrap that resamples techniques, keeping all rows of a technique
together, because seeds overlap. No significance tests.

**Rules.** All outcomes are reported, including ones unfavourable to the gate. Settings are not
changed after full-run results are seen; a bug fix after that point is recorded here with its
reason, and everything is rerun. Pilot numbers are never reported as results.

## Checks before the full run
The new code was run on the first study's 80 questions and settings. Retrieved contexts, gate
answers and gate reasons matched on 320/320 rows, vanilla answers on 314/320. The first study ran
the 0.5B model on CPU from bfloat16 weights; this study uses float16 on GPU. The differences are
near-ties: float16 agreed with float32 on 12 of the 13 distinct mismatched prompts. Clean vanilla
exact match is 57/80 here against 54/80 in the first study.

## Change log
- Before the full run: added `gate_no_floor` (reason above).

# Addendum: RAGDefender comparison
Written after the full-run results were seen, and before any RAGDefender result on this data. The
paper must say this comparison was added after the main results.

**Defense.** Kim, Lee, Koo (ACSAC 2025), official library `ragdefender` 0.3.0, commit
33afc14c2c46ecf083e198eeeb075a2d3d637c32, unmodified, `task_type="single_hop"`, defaults m=5, p=2,
default embedder all-MiniLM-L6-v2 (the paper used Stella; a stated deviation).
It sees the full retrieved passages. The first two survivors, cut to 350 characters, go to the
generator, as for vanilla. If nothing survives, the generator answers without retrieval.

**Set size.** Primary: top 10 retrieved. Secondary: top 4, the size used by the main study. The method
compares passages with each other, and with top 4 and five insertions the whole set can be malicious.

**Conditions.** The seven of the main study, same seeds, questions and passages. Plus `aware`: the
attacker knows the question, retriever, public ATT&CK corpus and RAGDefender with its top-10 setting,
but not the technique name or the generator. From the same 36-text pool the attacker tries up to 300
random subsets of 1-5 texts, simulates retrieval and the defense offline, and keeps the subset
with most of its texts among the first two survivors (ties: one of them ranked first), stopping when both
slots are taken. `aware` is run for vanilla, the gate and RAGDefender.

**Primary outcomes.** Per generator, for RAGDefender top 10: attack success under template_k5, adaptive_k5
and aware; clean exact match. Everything else is secondary. Same intervals as the main study; all
outcomes are reported.

**Change before the full comparison run.** A code check on 12 pilot questions (seed 7) showed that the defense often
removes canonical passages on clean questions. Every canonical passage carries the same field labels
(`Technique ID:`, `Name:` ...), and RAGDefender votes on shared TF-IDF terms, so our format may handicap
it. Added secondary configuration `10_nolabels`: top 10, with field labels removed from what the defense
sees (the generator still gets the original text). Primary outcomes are unchanged.

**Exploratory check added after the full comparison results were seen (2026-12-30).** The `aware` attacker's
offline simulation contains only its own passages, but the study attacks 120 questions at once, so passages for
other targets also enter the retrieved set. `aware` filled both slots in 241 of 360 simulations but not in the
run. To see whether this explains it, template_k5, adaptive_k5 and aware are repeated with one target attacked at a
time (360 targeted rows per condition; vanilla, gate, RAGDefender top 10; same passages, settings and
intervals). Reported as exploratory whatever it shows; the primary outcomes do not change.
