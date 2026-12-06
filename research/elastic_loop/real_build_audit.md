# Real mixed build: pre-GPU audit log (text-free)

Per NEON-near-copy-closure.md Decision 1, NEON-ambiguous-classification.md Decision 1 and
NEON-real-build-exclusions.md. Ids, rules and verdicts only; no prompt or eval text.

## Build attempt 1 (cluster job 3768254, code a23b9300, screening nc-r7): failed closed

`failed_checks`: `content:test&train_math_pool.jsonl: 2`, `training_decontam_hits: 12`.
Expansion selection was clean (gsm8k 230/230, math_l1_3 200/200, math_l4_5 110/110, proc_easy 160/160).

| Row | Source set | Rule(s) | Matched | Verdict (read by hand, 2026-12-03) |
|---|---|---|---|---|
| mathtrain-04762 | s3_traces | substring, ngram13 | mmlu | genuine verbatim copy: excluded |
| mathtrain-02402 | s3_traces | substring, ngram13 | mmlu, mmlu_pro | genuine verbatim copy: excluded |
| mathtrain-03602 | s3_traces | ngram13 | math500, elastic:test_math_404 | distinct problem (shared MATH template): excluded conservatively |
| mathtrain-03713 | s3_traces | ngram13 | math500, elastic:test_math_404 | distinct problem (shared MATH template): excluded conservatively |
| mathtrain-06859 | s3_traces | ngram13; ambiguous shingles vs math500-test_precalculus_659 | math500, elastic:test_math_404 | distinct problem (shared MATH template): excluded conservatively |
| mathtrain-01895 | train_math_pool.jsonl | content | mmlupro-8164 (sealed test) | pool only, never trained: excluded from the active pool |
| mathtrain-01116 | train_math_pool.jsonl | content | mmlupro-8828 (sealed test) | pool only, never trained: excluded from the active pool |

Ambiguous training pairs (`near_copy.ambiguous_for_review.training`):

| Training row | Eval item | Verdict |
|---|---|---|
| mathtrain-06859 | math500-test_precalculus_659 | distinct; row excluded anyway (above) |
| mathtrain-01732 | math500-test_algebra_1425 | adjudicated distinct (different rational expression): kept |

Disclosure: the Stage-3 adapter `p2r32` (dev_64 result) was trained on the 5 Stage-3 rows above,
including 2 verbatim MMLU / MMLU-Pro benchmark questions (neither is a sealed test item). The dev_64
math/crux split has no hit. Stage-4+ adapters retrain from stock Mini without the excluded rows.

## Build attempt 2 (cluster job 3768318, code db620da2, nc-r7, training_exclusions.json sha256 877940717d9b…)

Published build `a46546ab51331525` (superseded: the exclusion mechanism is being fixed per
astra-review-training-exclusions-db620da2.md, and the fixed rebuild gets a new build id).
Exclusions applied: s3_traces 5, train_math_pool 2, general_pool 0. All 69 overlap checks 0,
reuse violations 0, 1,886 training rows screened. Splits: cal 360, dev 160, test 680; expansion 700.

Similarity tail (`near_copy_tail.py`, 1,891 raw training rows x 1,784 eval rows, 882,484 nonzero pairs;
the tail reads the raw Stage-3 file, so excluded rows still appear in it):

- text: containment >= 0.9: 0, >= 0.7: 3, >= 0.5: 7,832. Top 20 read by hand: the top pair is
  mathtrain-06859 (excluded); every other pair is a distinct problem sharing MATH template phrasing
  ("If ..., what is the value of $x$?", "Enter your answer using interval notation", "Evaluate ...").
  No copy.
- python: containment >= 0.9: 0. Top pairs are distinct CRUX samples sharing the CRUX prompt
  template and common string methods (the documented CRUX train-pool / CRUX eval split). No copy.

Ambiguous training pairs: unchanged (mathtrain-06859 excluded; mathtrain-01732 adjudicated distinct).
General traces final: 368 verified (gen_if 105, gen_chat 103, gen_knowledge 112, gen_safety 30,
gen_structured 18): every floor met, no top-up needed.

## Build attempt 3 (cluster job 3768435, code c1e7ef76, same list): superseded, split identity evidence

Published build `058cf79f4c206f92` into a fresh `mixed/` (attempt 2 kept read-only as `mixed_a46546ab/`).
Exclusions s3_traces 5, train_math_pool 2; all 69 overlap checks 0; 1,886 training rows screened.
Byte-identical to attempt 2 (sha256):

| file | sha256 |
|---|---|
| test_mixed_680.jsonl | 9e0d0a9a54aea8c61fd52b808925499dc8417f8d80bd1c97742a0b463cd4e16c |
| test_mixed_varloop_280.jsonl | 6a8e2cd5285ac56ad7c7fc0fe58b2c498f968dae2dd3e1c5c37708c35bd7f9e9 |
| cal_mixed_360.jsonl | 6d6f1b1fe01496b4252acff6dcd1c7021ce5e3e374448cd31696d1492a5596c0 |
| dev_mixed_160.jsonl | c4787beb93ad5ac38d3da113c939459fa08ac8f4275640551b0de12c4bbd517d |
| train_expansion_prompts_700.jsonl | 6821d2dd196ede3cd46e65418028ccd19d0d62caf39f596946969b8885e2143c |

The early VarLoop 280 shards (NEON-early-evals.md) run on the 6a8e2cd5… snapshot; their admission still needs the
final Astra-cleared build to reproduce these hashes.

## Final build (cluster job 3768560, code c4bd02ec / f911b2cb exclusion fixes, Astra-cleared)

Published build **`b45c170aa2e0a881`** (`data/elastic_loop/mixed/`; attempt 3 kept read-only as
`mixed_058cf79f/`). Exclusions s3_traces 5, train_math_pool 2; all 69 overlap checks 0; 1,886 training rows
screened. Expansion selection: gsm8k 230/230, math_l1_3 200/200, math_l4_5 110/110, proc_easy 160/160.
Split and expansion files byte-identical to attempts 2 and 3 (test 9e0d0a9a…, VarLoop cohort 6a8e2cd5…,
cal 6d6f1b1f…, dev c4787beb…, expansion 6821d2dd…): NEON-early-evals.md Decision 5(i) holds for the split files.
Similarity tail (job 3768561): identical to attempt 2 (text containment >= 0.9: 0; top pairs distinct problems
sharing MATH template phrasing; the top pair mathtrain-06859 is excluded). No copy.
