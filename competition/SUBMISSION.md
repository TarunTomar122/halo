# Submission

## Track

- **Track:** `ft-inkling`
- **Base model:** `thinkingmachines/Inkling-2-Mini` (revision `fcd43a42`)
- **Best-use tracks:** `modal`
- **Team lead:** @TarunTomar122 (solo; X: `@tarat_211`)
- **Branch of the public fork holding the final code:** `inkling-selfspec`
- **Live writeup & interactive demo:** https://huggingface.co/spaces/tarat122/inkling-selfspec
- **Announcement thread:** https://x.com/tarat_211/status/2129479026464932079 (67K+ views, 1.3K+ likes, and ~1K bookmarks within 48 hours)

## The story: from 1.0× to 1.9× exact to 2.3× with Halo KV Bridge

Inkling-2-Mini is a 26.4B looped MoE: 24 physical layers whose middle 12 layers run **three times per token** (48 effective layers). Instead of serving a separate 636 MB external draft model, we used **Halo** to build **two custom distillation trainers** that exploit Inkling's looped hierarchy from the inside out—each step directly solving the bottleneck revealed by the last:

| Stage | Halo trainer / component | Speedup vs stock | Accuracy | Key insight |
|---|---|---:|---:|---|
| **Baseline** | Stock 3-loop Inkling-2-Mini | 1.00× | 83.0% (`test_300`) · 92% (50-item) | Runs all 3 loops (48 layers) for every single token |
| **1. Exact self-spec (`v3`)** | `PassDistillationTrainer` (30.9M 1-loop LoRA `p1` + free copies) | **1.92×–1.96×** | **Dead-even across 435 paired items** (249/300, 64/75, 53/60) | Loop 1 already predicts 89.3% of stock tokens; 3-loop Mini verifies batches losslessly |
| **2. Loop-memory discovery** | Causal KV ablations (`KV_COPY_ALL`, `KV_MASK_ALL`) | — | **92% → 22%** (copy) · **0%** (masked) | Naive early-exit breaks because Loops 2–3 collapse when fed Loop 1's raw KV cache |
| **3. Halo KV Bridge** | `KVBridgeDistillationTrainer` (6.3M rank-64 map, $10.56 Modal) | — | **22% → 84%** (42/50; **89% of collapse closed**) | A tiny frozen-trunk map translates Loop-1 K/V straight into Loop-2/3 K/V |
| **4. Skip-verify + KV Bridge** | `BridgeSkipBackend` (drops 3-loop catch-up on ~62–65% tokens) | **2.00× (v2) · 2.26× (v1)** | **46/50 exact tie (v2)** · **45/50 (v1)** | Eliminates 3-loop KV catch-up on accepted 1-loop tokens with zero extra draft model |

## Why this matters vs bundled DSpark & concurrent LoopMax

- **vs Bundled DSpark (`mtp.safetensors`):** DSpark serves a separate **~636 MB** draft module and still executes **all 3 loops (48 layers)** on every verification step. Our approach serves **zero extra draft model** (~37.2M total lightweight adapters: 30.9M `p1` LoRA + 6.3M KV Bridge), cuts **loop depth itself**, and is **orthogonal** to block drafters (our 4-item H200 probe confirmed stacking cuts skip-verify wall time another 20%).
- **vs Concurrent LoopMax (`arXiv:2612.11533`, Dec 7, 2026):** LoopMax trains **403M–892M** parameter drafters on **1.4M chats** across **8× H200s** for 1.4B–3.5B models (Ouro, Huginn), showing shallow drafters gain +16–30% acceptance from reading deep-loop KV. We work on a **26.4B MoE** for **$10.56** of KV Bridge training and measure **both halves** of the cross-loop KV asymmetry directly on Inkling-2-Mini: shallow drafters reading Loop-3 KV gain **+2.2 pp** (89.3% → 91.5%, 6,759 positions), while deep loops reading Loop-1 KV collapse **92% → 22%**—and our 6.3M Halo KV Bridge closes **89%** of that collapse.

## Verified results

### 1. Exact self-speculation (`v3`, `specp1:12:3.0:look2x15`) — 435 graded items + 30 chats + `REPEATS=3`

Every evaluation was pre-registered, paired on the same GPU in one process under one clock (batch-1 greedy, bf16, effort high, 3,072-token cap):

| Evaluation | Stock Mini | With router (`v3`) | Speedup [95% CI] | Accuracy (Stock → Router) |
|---|---:|---:|---:|---:|
| **Sealed `test_300`** (300 items, H200 3g MIG) | 115.55 s | **60.06 s** | **1.92×** `[1.83, 2.03]` (48.0% less) | **83.0% → 83.0%** (249/300 each, McNemar *p* = 1.00) |
| **Fresh reasoning, math & code** (75 items, full H200) | 126.03 s | **65.31 s** | **1.93×** (48.2% less `[43.5, 52.4]`) | **84.0% → 85.3%** (63/75 → 64/75, +1.3 pp) |
| **Untouched `cal-B` replication** (60 items, A6000×2) | 1.00× | **0.510×** | **1.96×** `[1.79, 2.17]` | **88.3% → 88.3%** (53/60 each, +0.0 pp) |
| **Everyday chat** (30 oasst2 prompts, H200) | 172.03 s | **111.78 s** | **1.54×** (35.0% less `[24.6, 43.7]`) | **90.0% → 90.0%** (structural validity) |
| **Reproduce smoke (`REPEATS=3`, Modal H200)** | 207.8 s mean | **113.9 s mean** | **1.81× / 1.83× / 1.84×** (45.2% mean) | **6/6 → 6/6** on every repeat |

- **All 7 task families sped up** on `test_300` (1.74×–2.13×), 291/300 faster.
- **Losslessness verified:** across all 405 H200 items, every non-identical answer was traced to its first differing token; all 9 flagged decisions passed a 39-construction partition check as **bf16 numeric** (zero defects, zero non-finite logits).
- **Pre-registration disclosures:** on `test_300`, the one-sided 95% lower bound of Δacc is −2.0 pp beside the registered −1.5 pp label threshold, so we report equal point accuracy (249/300 each, +0.0 pp `[-2.7, +2.7]`). Before registration (2026-12-03 05:40 UTC), 10 items had earlier Mini smoke outputs (informing the 3,072 cap) and 49 had outputs from a different model (`TML-d24-varloop-research`); router settings were chosen on calibration items only. Excluding the 10 Mini items gives **1.91×** `[1.82, 2.02]` (84.5% each, 290 items); excluding all 58 gives **1.90×** `[1.80, 2.00]` (83.9% vs 83.1%, 242 items).

### 2. Loop memory ablations, Halo KV Bridge, and Skip-Verify + Bridge (A6000 pairs, 0 non-finite)

| Experiment | Stock | Comparison arm | Halo KV Bridge / Opt-in | Key result |
|---|---:|---:|---:|---|
| **100% KV replacement** (50 items: 25 cal-A + 25 fresh) | 46/50 (92%) | Raw Loop-1 copy: **11/50 (22%)** | **Bridge v2: 42/50 (84%)**<br>Bridge v1: 41/50 (82%) | **+62 pp over copy; 89% closed** (63/75 pooled across 75 items vs 68/75 stock; v1 ties stock 22/25 on 25 new fresh items) |
| **Skip-verify + Bridge v2** (50 items) | 46/50 (1.00×) | Plain skip-verify: 45/50 (1.94×) | **Skip + Bridge v2: 46/50 (2.00×)** | **Exact tie with stock on both sets (22/25 + 24/25) at 2.00×** |
| **Skip-verify + Bridge v1** (50 items) | 46/50 (1.00×) | Plain skip-verify: 45/50 (1.92×) | **Skip + Bridge v1: 45/50 (2.26×)** | **15% faster than plain skip-verify at equal accuracy** (12% fewer tokens) |
| **Opt-in plain skip-verify** (60 `cal-B` items) | 53/60 (1.00×) | `v3`: 53/60 (1.96×) | Skip T=1.96: 51/60 (**2.23×**) | Faster opt-in dial (−3.3 pp); `v3` stays the exact-accuracy headline |

## Published artifacts

- **Halo fork (`PassDistillationTrainer` + `KVBridgeDistillationTrainer`):** `TarunTomar122/halo` branch `inkling-selfspec` (`research/elastic_loop/README.md` & `research/elastic_loop/loopthink/README.md`)
- **p1 draft adapter (30.9M LoRA):** [tarat122/inkling-selfspec-p1-draft](https://huggingface.co/tarat122/inkling-selfspec-p1-draft)
- **p1 training traces (1,237 verified):** [tarat122/inkling-selfspec-p1-traces](https://huggingface.co/datasets/tarat122/inkling-selfspec-p1-traces)
- **KV Bridge weights (6.3M params, v2 + v1):** [tarat122/inkling-selfspec-kv-bridge](https://huggingface.co/tarat122/inkling-selfspec-kv-bridge)
- **KV Bridge training data (1,173 train + 64 held-out, leak-checked):** [tarat122/inkling-selfspec-kv-bridge-data](https://huggingface.co/datasets/tarat122/inkling-selfspec-kv-bridge-data)
- **Evaluation journals:** [tarat122/inkling-selfspec-evals](https://huggingface.co/datasets/tarat122/inkling-selfspec-evals)
- **Audited agent trajectories (73.2 MB, 167 sessions):** [tarat122/inkling-selfspec-trajectories](https://huggingface.co/datasets/tarat122/inkling-selfspec-trajectories)

## How to reproduce

```bash
bash research/elastic_loop/router_v2/reproduce.sh          # ~8 min on 1 H200, no tokens
REPEATS=3 bash research/elastic_loop/router_v2/reproduce.sh # 3 repeats (verified: 1.81x/1.83x/1.84x, 6/6 each)
```

Records of the Modal H200 `REPEATS=3` run are in `research/elastic_loop/router_v2/reproduce_r3_modal/`. Full KV Bridge training and evaluation commands are in `research/elastic_loop/loopthink/README.md`.

## What it builds on & scope

- Builds on **Halo (White Circle)** and unmodified **`thinkingmachines/Inkling-2-Mini` (Apache-2.0)**; all distillation traces are on-policy 3-loop outputs of Mini itself.
- Speedups are measured in an eager Hugging Face harness at batch 1 with greedy decoding; `v3` matches stock's greedy choices up to bf16 numerics (all 9 flagged divergences re-checked as numeric).
- `KV_BRIDGE_ALL` (100% replacement) closes 89% of the copy collapse (42/50 vs 46/50 stock, −8 pp); inside skip-verification (`skippld_bridge`), where only ~62–65% confident tokens are bridged, v2 matches stock accuracy (46/50) at 2.00× and v1 reaches 2.26× at 45/50. Every measured point is recorded in `submission.yaml`.

## Acknowledgment

- Rules read and accepted by: @TarunTomar122, 2026-12-02
