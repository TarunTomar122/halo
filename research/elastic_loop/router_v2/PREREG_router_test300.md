# Pre-registration: the auto-depth router on the sealed test_300 (written 2026-12-05 ~13:20 UTC, before any router record on test_300)

## What is tested
**The router.** Greedy self-speculative loop decoding, arm `specp1:12:3.0`:
- Inkling-2-Mini's 1-loop LoRA (p1, adapter 2539d15f…, config d49d1c1c…) drafts up to 12 tokens.
- It stops drafting at the first proposal whose top-1 minus top-2 logit margin is below 3.0.
- Stock 3-loop Mini (revision fcd43a42…) verifies each block in one forward.
- A round emits the matched prefix plus one 3-loop token.

**How the configuration was chosen.** Only on the 180 calibration items: offline gate `router_v2/gate_result/` (commit d2b6cfb2), then a live 40-item cal pilot. Nothing about test_300 was used. test_300 was used once before today, for the pre-registered fast-mode study (`fastmode/PREREG_test300.md`, results 37fe051b). That study is untouched and is reported separately.

**Comparator.** Serial greedy stock Mini (`mini:3`), run in the same process on the same GPU, with the arm order alternating by item.

## Data and settings
- **Data:** `tier1_5/test_300.jsonl`, sha256 c9a859262f91ecad0706cd059d561c82edeef2de824b352871bd070217293700. All 300 items, with families as registered (proc_* → proc).
- **Decoding:** effort high, greedy, batch 1, max_new_tokens 3072, experts grouped_mm.
- **Code:** `specdec-v2` (`specdec_smoke.py`), the same outer timer for both arms, no diagnostics inside the timer.
- **Hardware:** one hardware class for the whole run (Slurm-cluster H200 3g MIG slices, or HF h200), reported as such. Pairs are never split across hardware.

## Endpoints (fixed now)
1. **Primary, speed.** Time saved = 1 − Σ router wall seconds / Σ stock wall seconds over the 300 paired items, with a family-stratified paired bootstrap 95% CI (10,000 resamples).
2. **Primary, accuracy.** Paired accuracy difference, router − stock, with:
   - a family-stratified bootstrap 95% CI;
   - an exact McNemar test;
   - the discordant counts.

   Accuracy is "held" if the one-sided 95% lower bound is above −1.5 pp. If it is not, the result is reported as not shown, never as held.
3. **Secondary:**
   - stock accuracy in this run against the fast-mode run's stock 250/300 (a run-to-run reproducibility check);
   - per-family time saved and accuracy;
   - tokens per round, and the share of tokens kept from 1 loop against those decided by 3 loops;
   - output identity (exact, or the first-divergence verdict: near_tie / nondeterministic / state_mismatch). Any state_mismatch is reported as a decoder defect.

## Rules
- One run, reported as measured. An interrupted shard resumes from its journal, so there are no reruns of completed items.
- No change to the arm, threshold or code after the first test record. A crash fix that does not change decoding is allowed and disclosed.
- **Analysis:** `specdec_smoke.py merge` over the shards, then the endpoints above. Item text is never printed.

## Addendum, 2026-12-05 17:00 UTC: router v3 added as a secondary arm (before any router record on test_300)
**Status at the time of writing.** No router record on test_300 exists. The queued v2-only jobs 3775671–3775673 never started and were cancelled. The participant chose to run v2 and v3 together.

**Added arm.** Router v3, `specp1:12:3.0:look2x15`: v2 plus prompt lookup.
- At each round, the n-gram (n = 4..2) most recent earlier occurrence in prompt + committed output proposes up to 15 following tokens. Stock verifies them exactly as it verifies p1 drafts.
- max_new_tokens 3,072, the same as v2 and stock.
- **How it was chosen.** Chosen on cal A, offline (`gate_result/pld_sim.md`). Confirmed live on 42 fresh cal-B items (`PREREG_v3_calB.md`, results in `calB_v3/`):
  - 49.5% time saved [42.8, 55.3];
  - accuracy 81.0% vs stock 81.0%;
  - 0.807 [0.719, 0.909] of v2's time.

  Nothing about test_300 was used.

**Endpoints.**
- v2 stays the primary arm, and every endpoint above is unchanged for it.
- v3 is secondary. It gets the same two endpoints (time saved, and accuracy "held" if the one-sided 95% lower bound is above −1.5 pp), reported as secondary.
- New endpoint: v3 vs v2, the paired time ratio with a family-stratified bootstrap 95% CI. v3 counts as faster than v2 only if the upper bound is below 1.

**Divergence verdicts.** Every state_mismatch decision also gets the untimed partition check (`specdec_smoke.py --partition_check mismatch`; rule in `PREREG_v3_calB.md`, addendum). Its verdict is reported with the flag:
- `outside_valid` is reported as a decoder defect;
- `numeric` is reported as a bf16 divergence (no defect);
- `rollback_sensitive` is reported as unresolved.

**Settings.**
- 6 shards of 50 items, shard I/6 of the deterministic order. The arm order rotates by item.
- One process per item for serial, v2 and v3. All shards run on Slurm-cluster H200 3g MIG slices.
- Code: branch `specdec-v3`, commit 00bbb26b (`halo-el-specdec-test300.sbatch`, tree `halo-specdec-v3`).

The rules above apply unchanged.

**Code fix, 17:12 UTC, before any record of this run.** The code is now commit 06eb2130, replacing 00bbb26b. These are review fixes to the untimed partition check only; decoding is unchanged:
- the check uses the captured round's own block;
- it runs only when the speculative replay reproduced the timed path;
- a token decided by the prefill is `not_applicable_prefill`;
- the flag is part of the run fingerprint;
- the job reserve is 60 min.

The jobs were resubmitted on the fixed tree.

## Addendum 2, 2026-12-05 19:35 UTC: v2 dropped, v3 is the primary arm (before any router record on test_300)
**Status.** No router record on test_300 exists. Jobs 3775861–3775866 (stock + v2 + v3) never started and are cancelled while pending.

**Decision.** The participant decided to free GPU time. The run is now stock (`mini:3`) + **router v3** (`specp1:12:3.0:look2x15`) only.
- **Why dropping v2 loses little.** v2 vs v3 is already measured on 75 fresh cal-B items: 0.807 [0.746, 0.876] of v2's time, with no v2 advantage in accuracy (`calB_v3/`, `calB_ext/`). The losslessness check (`statecheck_modal/`) found all 4 v3 flags `numeric`.
- **What it saves.** About 30 → about 22 GPU-hours.

**Endpoints.**
- The two primary endpoints above apply to **v3**: time saved with a family-stratified paired bootstrap 95% CI, and accuracy "held" if the one-sided 95% lower bound is above −1.5 pp.
- The v3-vs-v2 endpoint is removed.
- Secondary endpoints and the partition check (PCHECK=mismatch) are unchanged.

**Settings.** Code 06eb2130, tree `halo-specdec-v3`, 6 shards of 50, `ARMS=specp1:12:3.0:look2x15` (passed at submission).

**A possible v4.** A retrained-draft router may be tested on test_300 only under a further addendum written before any record of the run it joins:
- **If this run has not started** when v4 is ready, v4 is added as a second arm in the same process. v3 stays primary.
- **Otherwise,** it runs as a separate later run (stock + v4) with its own endpoints.

Every v4 choice is made on cal / fresh items only, never on test_300 results.
