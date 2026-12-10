# Submission

## Track

- **Track:** `ft-inkling`
- **Base model:** `thinkingmachines/Inkling-2-Mini` (revision `fcd43a42`)
- **Best-use tracks:** `modal`
- **Team lead:** @TarunTomar122 (solo; X: `@tarat_211`)
- **Branch of the public fork holding the final code:** `inkling-selfspec`
- **Live writeup & interactive demo:** https://huggingface.co/spaces/tarat122/inkling-selfspec
- **Announcement thread:** https://x.com/tarat_211/status/2129479026464932079 (67K+ views, 1.3K+ likes, and ~1K bookmarks within 48 hours)

## What we built — a three-act Halo breakthrough on Inkling-2-Mini

Inkling-2-Mini is a 26.4B looped MoE that runs its 12 middle layers **three times per token** (48 effective layers). Rather than serving a separate 636 MB draft model, we used **Halo** to build **two custom distillation trainers** and unlock the looped architecture from the inside out:

1. **Act 1 — Exact Self-Speculation (`PassDistillationTrainer`, 1.92×–1.96× at dead-even accuracy across 435 paired items):**
   We built `PassDistillationTrainer` (`halo/trainers/distillation/pass_distillation.py`), keeping a single resident copy of Mini where the adapter-off 3-loop pass teaches a 1-loop LoRA (`p1`, r64, 30.9M params on the 120 attention modules; trained on 1,237 grader-verified 3-loop traces and annealed on the 635 shortest). Our router (`scripts/benchmarks/inkling2_specdec.py`, arm `specp1:12:3.0:look2x15`) combines free prompt-lookup copies with `p1` 1-loop drafts, verified in a single forward pass by untouched 3-loop Mini. No extra model is served.
2. **Act 2 — Mechanistic Discovery of Cross-Loop KV Asymmetry:**
   Causal KV-cache interventions reveal *how* Inkling's loops actually communicate: while Loop 1 alone already gets 68% of answers right (17/25) and guesses ~2/3 of tokens, **forcing Loops 2 & 3 to read Loop 1's raw KV cache collapses accuracy from 92% to 22% (46/50 → 11/50)**, and masking generated-history KV from Loops 2 & 3 collapses it to **0% (0/25)**. Conversely, letting the Loop-1 drafter read Loop-3 KV raises top-1 agreement by **+2.2 pp** (89.3% → 91.5% across 6,759 positions)—providing the direct causal mirror image of NUS's concurrent LoopMax (`arXiv:2612.11533`) on a 26.4B MoE.
3. **Act 3 — The $10.56 Halo KV Bridge (`KVBridgeDistillationTrainer`, recovering 89% of the collapse & hitting 2.00×–2.26× in skip-verification):**
   We built a second custom Halo trainer, `KVBridgeDistillationTrainer` (`halo/trainers/distillation/kv_bridge_distillation.py`), to train a tiny **6.3M-parameter rank-64 KV Bridge** (26.4B trunk frozen, trained for **$6.17 v1 + $4.39 v2** on Modal H200) that maps each token's Loop-1 K/V directly to its Loop-2 and Loop-3 K/V. Under the harshest 100%-replacement stress test (`KV_BRIDGE_ALL`), it recovers accuracy from **22% → 84% (42/50, closing 89% of the collapse, +62 pp over raw copy)**. Plugged into skip-verification (`skippld_bridge`, removing 3-loop catch-up on ~62–65% accepted 1-loop tokens), **KV Bridge v2 matches stock accuracy (46/50 vs 46/50) at 2.00× stock speed**, and **v1 hits 2.26× at 45/50** on A6000 pairs.

## Results

### 1. Exact self-speculation (headline method `v3`) — replicated across 435 paired items

Every evaluation was pre-registered, paired on the same GPU in the same process under the same clock, with batch-1 greedy decoding (bf16, effort high, 3,072-token cap):

| Evaluation | Stock Mini | With router (`v3`) | Speedup [95% CI] | Accuracy (Stock → Router) |
|---|---:|---:|---:|---:|
| **Sealed `test_300`** (300 items, H200 3g MIG) | 115.55 s | **60.06 s** | **1.92×** `[1.83, 2.03]` (48.0% less) | **83.0% → 83.0%** (249/300 each, McNemar *p* = 1.00) |
| **Fresh reasoning, math & code** (75 items, full H200) | 126.03 s | **65.31 s** | **1.93×** (48.2% less `[43.5, 52.4]`) | **84.0% → 85.3%** (63/75 → 64/75, +1.3 pp) |
| **Untouched `cal-B` replication** (60 items, A6000 pair) | 1.00× | **0.510×** | **1.96×** `[1.79, 2.17]` | **88.3% → 88.3%** (53/60 each, +0.0 pp) |
| **Everyday chat** (30 oasst2 prompts, H200) | 172.03 s | **111.78 s** | **1.54×** (35.0% less `[24.6, 43.7]`) | **90.0% → 90.0%** (structural validity) |

- **All 7 task families sped up** on `test_300` (1.74×–2.13×), with 291/300 answers finishing sooner.
- **Losslessness verified:** across all 405 H200 items (`test_300` + fresh 75 + chat 30), every non-identical answer was traced to its first differing token; all 9 flagged decisions passed a 39-construction partition check as **bf16 numeric** (zero defects, zero non-finite logits).
- **Pre-registration disclosures:** on `test_300`, the one-sided 95% lower bound of Δacc is −2.0 pp beside the registered −1.5 pp threshold for applying the "held" label, so we report equal point accuracy (249/300 each, +0.0 pp `[-2.7, +2.7]`). Before registration (2026-12-03 05:40 UTC), 10 items had earlier Mini capability-smoke outputs (informing the shared 3,072 cap) and 49 had outputs from a different research model (`TML-d24-varloop-research`); router settings were chosen on calibration items only. Excluding the 10 Mini items gives **1.91×** `[1.82, 2.02]` and **84.5% vs 84.5%** (290 items); excluding all 58 gives **1.90×** `[1.80, 2.00]` and **83.9% vs 83.1%** (242 items).

### 2. Loop memory discovery, Halo KV Bridge, and opt-in skip-verification

| Experiment (A6000 pairs, paired per item, 0 non-finite) | Stock | Comparison arm | Halo KV Bridge / Opt-in | Key result |
|---|---:|---:|---:|---|
| **100% KV replacement** (50 items: 25 cal-A + 25 fresh) | 46/50 (92%) | Raw Loop-1 copy: **11/50 (22%)** | **Bridge v2: 42/50 (84%)**<br>Bridge v1: 41/50 (82%) | **+62 pp over copy; 89% of collapse closed** (63/75 pooled across 75 items vs 68/75 stock) |
| **Skip-verify + Bridge v2** (50 items) | 46/50 (1.00×) | Plain skip-verify: 45/50 (1.94×) | **Skip + Bridge v2: 46/50 (2.00×)** | **Exact tie with stock on both sets (22/25 + 24/25) at 2.00×** |
| **Skip-verify + Bridge v1** (50 items) | 46/50 (1.00×) | Plain skip-verify: 45/50 (1.92×) | **Skip + Bridge v1: 45/50 (2.26×)** | **15% faster than plain skip-verify at equal accuracy** (12% fewer tokens) |
| **Opt-in plain skip-verify** (60 `cal-B` items) | 53/60 (1.00×) | `v3`: 53/60 (1.96×) | Skip T=1.96: 51/60 (**2.23×**) | Faster opt-in dial (−3.3 pp); `v3` stays the exact-accuracy headline |

## Published artifacts & open science

- **Halo fork (code, trainers, recipes, tests, result JSONs):** `TarunTomar122/halo` branch `inkling-selfspec` (`research/elastic_loop/README.md` & `research/elastic_loop/loopthink/README.md`)
- **p1 draft adapter (30.9M LoRA):** [tarat122/inkling-selfspec-p1-draft](https://huggingface.co/tarat122/inkling-selfspec-p1-draft)
- **p1 training traces (1,237 verified traces):** [tarat122/inkling-selfspec-p1-traces](https://huggingface.co/datasets/tarat122/inkling-selfspec-p1-traces)
- **KV Bridge weights (6.3M params, v2 + v1):** [tarat122/inkling-selfspec-kv-bridge](https://huggingface.co/tarat122/inkling-selfspec-kv-bridge)
- **KV Bridge training data (1,173 train + 64 held-out, leak-checked):** [tarat122/inkling-selfspec-kv-bridge-data](https://huggingface.co/datasets/tarat122/inkling-selfspec-kv-bridge-data)
- **Evaluation journals:** [tarat122/inkling-selfspec-evals](https://huggingface.co/datasets/tarat122/inkling-selfspec-evals)
- **Audited agent trajectories (73.2 MB, 167 sessions):** [tarat122/inkling-selfspec-trajectories](https://huggingface.co/datasets/tarat122/inkling-selfspec-trajectories)

## How to reproduce

```bash
bash research/elastic_loop/router_v2/reproduce.sh
```

Runs on one H200 inside the public Halo image with no tokens and no extra installs, writing only outside the repo. It executes stock 3-loop Mini and the `v3` router on 6 fresh public items (~8 minutes including model download) and prints wall-time savings and accuracy for both (`REPEATS=3` runs three repeats; verified on Modal H200 across all 3 repeats: **1.81× / 1.83× / 1.84×**, **45.2%** mean time saved, **6/6** accuracy for both arms on every repeat, records in `research/elastic_loop/router_v2/reproduce_r3_modal/`). Full KV Bridge training and analysis commands are documented in `research/elastic_loop/loopthink/README.md`.

## What it builds on

- **Halo (White Circle):** the training framework extended with `PassDistillationTrainer` and `KVBridgeDistillationTrainer`.
- **`thinkingmachines/Inkling-2-Mini` (Apache-2.0):** unmodified base model; all distillation traces are on-policy 3-loop outputs of Mini itself.

## Scope & boundaries

- Speedups are measured in an eager Hugging Face harness at batch 1 with greedy decoding; under heavy batching or compiled serving stacks, relative speedups differ.
- `v3` matches stock's greedy choices up to bf16 numerics (not bit-identical strings; every flagged divergence re-checked as numeric).
- `KV_BRIDGE_ALL` (100% replacement) closes 89% of the copy collapse (42/50 vs 46/50 stock, −8 pp, not meeting the strict −5 pp all-token gate); inside skip-verification (`skippld_bridge`), where only ~62–65% confident tokens are bridged, v2 matches stock accuracy (46/50) at 2.00× speed.
- Chat is evaluated for structural validity (23/30 answers faster than stock). All additional measured points (draft-only arm, 4,608-token cap, 40-item pilot) are recorded in `submission.yaml`.

## Acknowledgment

- Rules read and accepted by: @TarunTomar122, 2026-12-02
