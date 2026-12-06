# Pre-registration: router v4 (retrained draft) offline gate and live race on fresh cal-B items (written 2026-12-05 ~20:15 UTC, before any v4 training, gate or live record)

## What v4 is
Router v3 (`specp1:12:3.0:look2x15`) with the p1 draft adapter replaced by **p1acc**. The decoder, lookup, verification and stop rule are unchanged, so every emitted token is still the 3-loop verifier's.

p1acc is anneal checkpoint-77 (adapter 2539d15f…) retrained with Option A:
- pure forward KL (distill_alpha 1.0, T=1, full vocabulary, apply_hard_labels false);
- 1 epoch, LR 3e-5 cosine, 5% warmup, effective batch 8, max_length 2048, seed 42, test_size 0.03;
- init_adapter_from checkpoint-77 with a fresh optimizer; the final checkpoint.

**Rows.** 944 rows (digest 8391cac8…; partial manifest e2dd1b8f…):
- 472 eligible OP1 p1 rollouts (gsm8k, proc_easy);
- 472 verified-trace rows, stratified: crux 69, gen_* 92, gsm8k 102, math 112, proc 97.

There is no cal or test overlap. Code is branch `v4` (merged from v4-train 4b633ce7 + v4-live bfe83266 after Astra review; the exact commit is recorded with the run). Plan and review: `BRIEF-v4-draft-retrain.md`.

## Stage 1: training
One run, the final checkpoint, with no selection. A failed or crashed run may be rerun with the same config, disclosed.

## Stage 2: offline gate (cal-A only)
Teacher-forced agreement with stock's serial token on the 180 cal-A stock trajectories, for p1 and p1acc in the same job.

**GO iff all three hold:**
1. token-weighted agreement of p1acc is ≥ 91.0% (p1: 89.3%);
2. no cal family's agreement declines by more than 1.0 point vs p1;
3. the simulated v4/v3 time ratio is ≤ 0.95 with a paired, family-stratified bootstrap upper 95% bound below 1.

The simulation uses `pld_sim.py paired_adapters`: both arms with look2x15, K 12, tau 3.0, on identical token ids, each with its own per-position agreement and margin.

**NO-GO:** v4 stops here and is reported as a negative result. No retuning of the gate, the recipe or the data after seeing it.

## Stage 3: live race (only after GO)
**Items.** The 30 frozen fresh cal-B ids `calB_v4_ids.txt` (sha256 30612de4…; crux, gsm8k, ifeval, math, mmlu_pro and proc, 5 each).
- They are drawn from the 138 ids not in the 42-item run, after excluding all 40 ids selected for the extension.
- No bfcl item remains, and that gap is disclosed.

**Arms.** `mini:3` (stock), `specp1:12:3.0:look2x15` (v3) and `specp1acc:12:3.0:look2x15` (v4).
- Everything runs in one process on one Nebius H200 (gpu-h200-sxm 1gpu-16vcpu-200gb, spot).
- Arm order follows a family-stratified rotation over all three arms.
- The same outer timer, effort high, greedy, max_new_tokens 3,072.
- Divergence replays for both arms, and the partition check on every state_mismatch.

**Spot preemption.** If the VM is preempted, the shard resumes from its journal: completed items are kept and the interrupted item reruns.

**Endpoints:**
1. **Speed:** v4 time saved vs stock = 1 − Σv4 / Σstock, with a family-stratified paired bootstrap 95% CI (10,000 resamples).
   - **"Under half of stock's time"** is claimed only if the upper 95% bound of Σv4/Σstock is < 0.50.
   - Otherwise the point estimate and CI are reported as they are.
2. **v4 vs v3:** the paired time ratio Σv4/Σv3 with a 95% CI. "v4 is faster than v3" iff the upper bound is < 1.
3. **Accuracy:** each router vs stock, as the paired difference with McNemar and discordant counts. v4 is lossless by construction, so any `outside_valid` partition verdict is a decoder defect.
4. **Secondary:**
   - per-family time ratios;
   - seconds per token;
   - tokens per round;
   - the lookup share;
   - **v4 vs v3 on draft (non-lookup) rounds**: accepted tokens per draft round and draft steps per token.

## Stage 4: v4 on test_300 (conditional)
v4 joins test_300 only if both endpoint 2 and the gate pass. The route is set by `PREREG_router_test300.md` addendum 2:
- **If the cluster jobs 3775926–31 have not started:** v4 is added as a second arm, v3 stays primary, and addendum 3 is written before any record.
- **Otherwise:** a separate stock + v4 run.

## Everyday-conversation check (separate)
Stock vs v3, plus v4 if Stage 3 passed, on about 30 open-ended multi-turn prompts from a public chat dataset. Speed is the endpoint, and losslessness is checked by identity and the partition check. Its dataset, item selection and endpoints are fixed in its own addendum before any record.

## Rules
- One run per stage, reported as measured.
- No change to recipe, data, gate, items, arms or code after a stage's first record, except a crash fix that leaves decoding unchanged, disclosed.
- **Budget:** about $30 of Nebius credit (H200 spot about $1.40/h), one VM at a time, deleted after use.

**Code at launch** (20:21 UTC, before any v4 record): branch `v4` commit 68ee1576. It merges v4-train 8edbdddd (Astra review fixes: the gate takes the worse of the earliest/latest after-mismatch stop bounds; the simulator mirrors the live draft cache; non-finite values refuse the measurement; the parity config is pinned; a weight-only LoRA check) and v4-live bfe83266. The tree digest is 5ffa3e19… and 425 CPU tests pass.

## Result (2026-12-05 20:43 UTC): **NO-GO at the offline gate**, so v4 stops here as pre-registered
- **Training:** 115 updates in 597 s on a Nebius spot H200; train loss 0.100, eval distillation loss 0.077; p1acc adapter 3b3cca1a…, config 4abfa735…; weight-only LoRA.
- **Agreement:** p1 89.31% → p1acc **89.38%** (bar ≥ 91.0%): **fail**. Family deltas were −0.25 to +0.18 pt, so that check passed.
- **Simulated v4/v3 time:** 0.9965 [0.994, 0.999] (latest-stop bound) and **1.0055 [1.004, 1.007]** (earliest-stop bound), against the bar ≤ 0.95 with hi95 < 1: **fail**.
- **Simulated savings vs stock:** v3 47.7%, v4 47.9%.
- **Reading:** one gentle epoch (LR 3e-5, 115 updates) of pure KL from checkpoint-77 barely moved the draft. No live race was run, and v4 does not join test_300.
- **Cost:** about 30 min of a spot H200, about $0.75. Results are in `v4_gate/`.

## Everyday-conversation check: addendum (2026-12-05 20:52 UTC, before any chat record)
**Items.** 30 prompts from OpenAssistant oasst2 (2023-11-05 ready trees, Apache-2.0; trees sha256 7a886a16…), built by `research/elastic_loop/chat/build_chat.py` (v4 617ead50):
- 15 single-turn root prompts;
- 15 three-turn conversations (user → rank-0 assistant → user follow-up).

**Filters:** English, reviewed, not deleted, no code fences, 40–1,500 characters per turn, ≤ 4,000 total, toxicity < 0.1; the first 15 of each kind in sha256 order of the final message id. Data sha256 63aadd34…, ids sha256 ea6c17bc…. Domain `gen_chat`: the harness's structural grader, with no correctness key.

**Arms.** `mini:3` (stock), `specp1:12:3.0` (v2) and `specp1:12:3.0:look2x15` (v3). v4 is excluded because of its NO-GO.
- One Nebius spot H200, one process.
- The family-stratified rotation over all three arms; the same settings as the cal runs.
- Divergence replays, and the partition check on mismatches.

**Endpoints:**
1. v3 time saved vs stock on chat, with a paired bootstrap 95% CI stratified by chat_kind;
2. v2 time saved vs stock;
3. **the lookup benefit on chat:** Σv3/Σv2 with a 95% CI;
4. per kind (single vs multi);
5. the lookup round share, seconds per token, and losslessness (identity and the partition check).

"Accuracy" here is only structural validity (well-formed, not truncated); it is reported but carries no correctness claim. Reported in the writeup as "everyday conversation: X% faster".

**Expectation, stated in advance:** v3 lands closer to v2 on chat than on the cal mix.

## Everyday-conversation check: result (2026-12-06 01:03 UTC)
30 oasst2 prompts, Nebius spot H200 halo-v4-chat (about 4.3 h, about $6.2; VM deleted 01:07).
- **v3 time saved vs stock: 35.0% [24.6, 43.7].** By kind: multi-turn 36.6%, single-turn 33.3%. Seconds-per-token ratio 0.639.
- **v2 time saved:** 21.9% [14.2, 28.6]; multi 26.7%, single 16.8%.
- **Lookup benefit on chat:** Σv3/Σv2 = **0.831 [0.741, 0.949]**, so v3 is faster than v2 on chat too. That is the **opposite of the stated expectation**, and it is reported as such.
- **Draft acceptance is lower on chat:** 2.0–3.0 tokens per round vs 3.2–3.5 on the cal mix. Lookup is 31% of v3's rounds.
- **Losslessness:** 1 state_mismatch flag per arm; the partition check gives `numeric` for both. The other divergences are near-ties or exact ties.
- **Structural validity** (well-formed, not truncated; no correctness claim): stock 90.0%, v3 90.0% (+1/−1), v2 86.7% (+1/−2). Truncations: stock 1, v2 5, v3 2.
- **Results:** `router_v2/chat_check/`, with pairs stratified by chat_kind.
