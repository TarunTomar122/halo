# inkling-selfspec: Inkling-2-Mini up to 2.3× faster without an external drafter

- **Track:** `ft-inkling`
- **Base model:** `thinkingmachines/Inkling-2-Mini` (revision `fcd43a42`)
- **Best-use tracks:** `modal`
- **Team lead:** @TarunTomar122 (solo; X: `@tarat_211`)
- **Public fork branch:** `inkling-selfspec`
- **Writeup and interactive demo:** https://huggingface.co/spaces/tarat122/inkling-selfspec
- **X thread:** https://x.com/tarat_211/status/2129479026464932079 (67K+ views, 1.3K+ likes, ~1K bookmarks in 48 hours)

Inkling-2-Mini is a 26.4B looped MoE that runs its 12 middle layers three times for every token. I built two custom distillation trainers in Halo so the model can speed itself up with no separate draft model. The first trainer teaches loop 1 to draft for loops 2 and 3, cutting answer time nearly in half across 435 paired items (1.92× to 1.96×) with the same accuracy. Pushing further led to a surprise: skipping loops 2 and 3 naively fails because their attention cache breaks on loop-1 memory (accuracy drops from 92% to 22%). The second trainer fixes that with a 6.3M-parameter KV Bridge, recovering 89% of the drop and reaching **2.00× at stock accuracy (46/50)** and **2.26× at 45/50**.

| | Speed compared with stock Inkling-2-Mini | Accuracy |
|---|---:|---|
| Stock Inkling-2-Mini (all three loops for every token) | 1.00× | baseline |
| **Part 1:** loop 1 drafts, all three loops check | **1.92×–1.96×** | the same as stock on 435 paired questions |
| **Part 2:** confident tokens skip the check, the KV Bridge fills in their memory | **up to 2.26×** | 45/50 (bridge v1); bridge v2 gives 2.00× at 46/50, the same as stock |

## Part 1: loop 1 drafts and the full model checks every token, for 1.9× at the same accuracy

With a small LoRA adapter on top (`p1`, 30.9M parameters), Inkling-2-Mini running a single loop picks the same token as the full three-loop model about 9 times out of 10. We trained it with our Halo `PassDistillationTrainer` on 1,237 checked three-loop answers.

At inference, loop 1 drafts up to 12 tokens ahead, or we copy up to 15 tokens when the last few words already appeared earlier in the text. The unmodified three-loop model then checks the whole draft in one forward pass, keeps every token it agrees with, and writes its own token at the first disagreement. Checking 16 positions costs about the same as writing one on an H200 (184 ms against 179 ms), so every accepted token saves time. Because the full model approves every token, the answers match stock up to bf16 rounding.

Every evaluation was pre-registered and timed on the same GPU, in one process, under one clock (batch 1, greedy, bf16, effort high, 3,072-token cap):

| Evaluation | Stock Mini | With loop-1 drafting | Speed-up [95% CI] | Accuracy (stock → drafting) |
|---|---:|---:|---:|---:|
| **Sealed `test_300`** (300 questions, H200 3g MIG) | 115.55 s | **60.06 s** | **1.92×** [1.83, 2.03] | **83.0% → 83.0%** (249/300 each, McNemar *p* = 1.00) |
| **Brand-new questions** (75, full H200) | 126.03 s | **65.31 s** | **1.93×** (48.2% less time [43.5, 52.4]) | **84.0% → 85.3%** (63/75 → 64/75) |
| **Held-back `cal-B` questions** (60, A6000 pair) | 1.00× | **0.510×** | **1.96×** [1.79, 2.17] | **88.3% → 88.3%** (53/60 each) |
| **Everyday chat** (30 oasst2 prompts, H200) | 172.03 s | **111.78 s** | **1.54×** (35.0% less time [24.6, 43.7]) | **90.0% → 90.0%** (structural validity) |
| **The reproduce command, run 3 times** (Modal H200) | 207.8 s mean | **113.9 s mean** | **1.81× / 1.83× / 1.84×** | **6/6 → 6/6** every time |

All seven task families sped up on `test_300` (1.74× to 2.13×), and 291 of 300 answers finished sooner. Wherever an answer differed from stock, we replayed the first differing token: all 9 flagged decisions across 405 H200 answers were bf16 numeric near-ties, with zero non-finite logits.

Pre-registration details: on `test_300`, the one-sided 95% lower bound of the accuracy difference is −2.0 pp, beside the registered −1.5 pp threshold for applying the "held" label, so we report equal point accuracy (249/300 each, +0.0 pp [−2.7, +2.7]). Before registration (2026-12-03 05:40 UTC), 10 test items had earlier Mini smoke outputs (which informed the shared 3,072-token cap) and 49 had outputs from `TML-d24-varloop-research`; the drafting settings were chosen on calibration items only. Leaving out the 10 Mini items gives **1.91×** [1.82, 2.02] (84.5% each, 290 items); leaving out all 58 gives **1.90×** [1.80, 2.00] (83.9% vs 83.1%, 242 items).

## Part 2: skipping the check broke the model's memory, and a trained KV Bridge brought it back for up to 2.3×

Part 1 still runs the full model to check every draft. The next step was to trust loop 1 on the tokens it is confident about and skip the check for them. The catch is memory: each loop keeps its own KV cache of the text so far, and later tokens read from it. When we filled loops 2 and 3's cache with loop 1's, accuracy fell from **92% to 22%** (46/50 to 11/50); blocking that memory entirely took it to 0/25. Loops 2 and 3 matter less for picking the current token and more for what they write into memory for later tokens.

Our second Halo trainer, `KVBridgeDistillationTrainer`, keeps the 26.4B model frozen and trains a 6.3M-parameter rank-64 map that turns loop 1's K/V into the K/V loops 2 and 3 would have written. With the bridge supplying that memory for every token, accuracy climbs back to **84%** (42/50), 89% of the gap.

Inside skip-verification, roughly 6 in 10 tokens skip the full check and the bridge writes their loop-2/3 memory. Same 50 questions (25 cal-A + 25 fresh), all methods paired per question on one A6000 pair:

| Method | Correct (out of 50) | Speed compared with stock |
|---|---:|---:|
| Stock Inkling-2-Mini | 46 | 1.00× |
| Skip the check, no bridge | 45 | 1.92×–1.94× |
| **Skip the check + KV Bridge v1** | **45** | **2.26×** |
| **Skip the check + KV Bridge v2** | **46, the same as stock** | **2.00×** |

On the 60 held-back cal-B questions, skipping the check without any bridge ran 2.23× faster at 51/60 correct (stock 53/60); records in `research/elastic_loop/router_v2/calB60_a6000/`.

The effect also runs the other way: letting the loop-1 drafter read loop-3 memory raises its agreement with the full model from 89.3% to 91.5% of tokens (+2.2 pp [1.5, 2.9], 6,759 positions).

## How this compares with DSpark and LoopMax

| | DSpark (ships with Inkling-2-Mini) | LoopMax (arXiv:2612.11533, Dec 7, 2026) | Ours |
|---|---|---|---|
| Extra model at run time | Yes, a ~636 MB drafter | Yes, 403M to 892M parameters | None: 37.2M parameters of adapters on the model itself |
| Training | By the model's makers | 1.4M chats on 8 H200s | 1,237 checked answers for `p1`; one short H200 run per KV Bridge |
| Models | Inkling-2-Mini | 1.4B to 3.5B looped models | Inkling-2-Mini, 26.4B |
| Where the time saving comes from | Fewer full-model runs | Fewer full-model runs | Fewer full-model runs (Part 1) and fewer loops per token (Part 2) |
| What it shows about loops | Not studied | Shallow drafters improve when they read deep-loop memory | The same effect, plus the reverse: deep loops break on shallow memory, and a 6.3M bridge repairs most of it |

DSpark reached about 2.5× in our 4-question H200 probe. It saves time in a different place from our method, so the two can be combined.

## Published models, datasets and code

- **Halo fork with both trainers:** `TarunTomar122/halo`, branch `inkling-selfspec` (`research/elastic_loop/README.md`, `research/elastic_loop/loopthink/README.md`)
- **Loop-1 draft adapter `p1` (30.9M LoRA):** [tarat122/inkling-selfspec-p1-draft](https://huggingface.co/tarat122/inkling-selfspec-p1-draft)
- **`p1` training traces (1,237 checked answers):** [tarat122/inkling-selfspec-p1-traces](https://huggingface.co/datasets/tarat122/inkling-selfspec-p1-traces)
- **KV Bridge v2 and v1 (6.3M parameters):** [tarat122/inkling-selfspec-kv-bridge](https://huggingface.co/tarat122/inkling-selfspec-kv-bridge)
- **KV Bridge training data (1,173 train + 64 held-out, leak-checked):** [tarat122/inkling-selfspec-kv-bridge-data](https://huggingface.co/datasets/tarat122/inkling-selfspec-kv-bridge-data)
- **Evaluation records:** [tarat122/inkling-selfspec-evals](https://huggingface.co/datasets/tarat122/inkling-selfspec-evals)
- **Audited agent trajectories (73.2 MB, 167 sessions):** [tarat122/inkling-selfspec-trajectories](https://huggingface.co/datasets/tarat122/inkling-selfspec-trajectories)

## How to reproduce the results

```bash
bash research/elastic_loop/router_v2/reproduce.sh          # about 8 min on one H200, no tokens
REPEATS=3 bash research/elastic_loop/router_v2/reproduce.sh # 3 repeats (verified: 1.81x/1.83x/1.84x, 6/6 each)
```

Records of the Modal H200 `REPEATS=3` run are in `research/elastic_loop/router_v2/reproduce_r3_modal/`. KV Bridge training and evaluation commands are in `research/elastic_loop/loopthink/README.md`. Every measured point is listed in `submission.yaml`.

## What this builds on and how it was measured

- Builds on **Halo (White Circle)** and unmodified **`thinkingmachines/Inkling-2-Mini` (Apache-2.0)**. All distillation traces are three-loop outputs of Mini itself.
- Speed is measured in an eager Hugging Face harness at batch 1 with greedy decoding. Part 1 keeps stock's greedy choices up to bf16 numerics.
- Part 2 numbers come from 50 paired questions on A6000 pairs; the bridge v1 and v2 runs used different GPU pairs, so speed ratios are compared within each run.

## Acknowledgment of the competition rules

- Rules read and accepted by: @TarunTomar122, 2026-12-02
