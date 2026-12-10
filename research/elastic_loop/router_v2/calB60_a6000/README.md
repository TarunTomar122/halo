# Held-back cal-B questions (60), A6000 pair

60 cal-B questions that played no part in choosing any setting, answered by three methods on one pair of A6000 GPUs, with the order of methods rotated per question. Batch 1, greedy, bf16, 3,072-token cap.

| Method | Correct (out of 60) | Seconds per answer | Speed compared with stock [95% CI] |
| --- | ---: | ---: | --- |
| Stock Inkling-2-Mini (`mini:3`) | 53 | 584.11 | 1.00× |
| Loop-1 drafting, full model checks every token (`specp1:12:3.0:look2x15`) | 53 | 297.61 | 1.96× [1.79, 2.17] |
| Plain skip-verification, no KV Bridge (`skippld:1.96:look2x15`) | 51 | 261.39 | 2.23× [1.99, 2.52] |

Confidence intervals: within-family bootstrap, 10,000 draws, seed 20261208.

| File | Content |
| --- | --- |
| `supplement.json` | per-method accuracy, paired differences and speed-ups against stock, by task family |
| `per_item.jsonl` | per question: family, method order, per-method correct / wall seconds / tokens, and the token-level audit verdict for loop-1 drafting |
