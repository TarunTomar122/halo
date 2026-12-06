# Pre-registration: router v3 (prompt lookup) and the equal-time accuracy arm on fresh cal-B items (written 2026-12-05 ~14:38 UTC, before any cal-B record; the run launched 14:40)

## Items
- **Pool.** cal-B is the 180 ids of `cal_mixed_360.jsonl` (sha256 6d6f1b1f…) that are not in the cal-A set used for every router choice (`cal_a1_mini3.jsonl`, sha256 e695a892…). The id list is `calB_ids.txt` (sha256 f6fb4ed5…).
- **Same pool as cal A.** Same build and the same family mix: proc 40, crux 32, math 32, gsm8k 30, ifeval 18, mmlu_pro 18, bfcl 10.
- **Never used for selection.** No cal-B item was used to choose any router setting: K, tau, the lookup rule and the 4,608 cap were all chosen on cal A or by arithmetic.
- **This run.** 42 items by the script's deterministic family-stratified selection, in 3 shards.

## Arms (one process, one H200, order alternating by item, same outer timer)
1. `mini:3`: stock serial greedy, max_new_tokens 3,072 (the reference).
2. `specp1:12:3.0`: router v2, the frozen arm of the sealed-test preregistration.
3. `specp1:12:3.0:look2x15`: **router v3**, prompt lookup (n = 4..2, up to 15 tokens) plus adaptive p1. Chosen on cal A: offline 47.6% vs 35.3% for v2 (`gate_result/pld_sim.md`).
4. `specp1:12:3.0:look2x15@4608`: router v3 with a 4,608-token cap (1.5× stock's). This is the "spend the saved time" arm; the cap is fixed now, by arithmetic and not tuned.

Settings: effort high, greedy, batch 1, experts grouped_mm, and divergence replays for all spec arms (`SPEC_DECISIONS=all`).

## Endpoints
1. **v3 speed:** time saved vs stock = 1 − Σ v3 s / Σ stock s, raw and family-weighted, with a paired 95% CI.
2. **v3 vs v2:** the paired time ratio with a 95% CI. v3 counts as better if the upper bound is below 1.
3. **Accuracy:** each arm's paired accuracy difference vs stock, with the discordant counts. Lossless arms are expected to match stock up to near-tie and nondeterministic divergences. Any `state_mismatch` verdict is reported as a decoder defect.
4. **Equal-time accuracy (arm 4).** The joint claim "higher accuracy within stock's wall time" is made only if both hold:
   - the upper 95% bound of the arm-4/stock total-wall ratio is ≤ 1;
   - the lower 95% bound of the arm-4 − stock accuracy difference is > 0.

   Otherwise the estimates are reported as they are, along with truncations and rescues.
5. **Secondary:**
   - per-family time saved;
   - tokens per round, lookup-round share and lookup tokens accepted;
   - p50/p90 per-item time ratio;
   - seconds per generated token.

## Rules
- One run, reported as measured. Shards resume from their journals.
- No change to the arms, rules or code after the first cal-B record, except a crash fix that leaves decoding unchanged, disclosed.
- If the early items show a lookup-arm `state_mismatch`, the run stops, the defect is fixed, and the run restarts on new items (cal-B items not yet run). This is disclosed.

## Addendum, 2026-12-05 17:00 UTC: the two state_mismatch flags and the partition check (written before any check ran)
**What happened.** The lookup arms (`look2x15`, and `@4608`, which makes the same decisions) got 2 state_mismatch verdicts:
- mmlupro-4062, at token 159;
- proc-eval_hard-0003, at token 245.

They came at items 8 and 11 of their shards (15:50 and 16:23 UTC). The shards ran unattended and the flags were read after all shards had finished, so the stop rule above (early items) did not act. Both flags are reported.

**What the flags look like.**
- Stock's margin at both decisions is 0.09, about 0.7 bf16 ulp: a near-tie on the serial side.
- The speculative margin is 0.53 and 0.71, which is 4.3 and 5.7 ulp against the 4-ulp limit.
- On mmlupro-4062, v2 (no lookup) flips the same token at the same position, in the same block shape, with a margin of 0.22.
- Across all 56 lookup-arm divergences in this run, stock's margin was never above 2.85 ulp.

**The check (fixed now, before any result).**
- **Run.** Serial, v2 and v3 on the 2 items, on the Slurm cluster (H200 3g slice, `halo-el-statecheck.sbatch`, commit 00bbb26b).
- **Partitions.** Every divergence decision is followed by `partition_check`. The verifier's decision is recomputed from caches built in other valid ways over the same committed prefix:
  - 3 fixed constructions: prefill all, one chunk, token by token;
  - 24 random rollback-free chunkings, with widths uniform in 1..16;
  - 12 random chunkings with rollbacks, each carrying 0..16−width rejected tokens that are then cropped;
  - seed 20261205.
- **Measure.** m = logit(spec token) − logit(serial token).

**Verdicts.**
- `numeric`: the speculative path's m lies within the range of the rollback-free values.
- `rollback_sensitive`: if not numeric, it lies within the range of the rollback values.
- `outside_valid`: otherwise.

**How the result is used.** v3 is called lossless (stock's greedy decisions up to bf16 numerics) only if every lookup-arm decision checked is `numeric`. Any `outside_valid` is a decoder defect, and v3 is then not claimed lossless. `rollback_sensitive` is reported as unresolved.

**Caveat.** The 3g slice is a different hardware class from the run (HF h200). The items may diverge elsewhere there, or not at all. The check covers whatever decisions occur. The test_300 run applies the same check to every state_mismatch, on its own hardware, in the same process.

**Code fix, 17:12 UTC, before any record of this run.** The code is now commit 06eb2130, replacing 00bbb26b. These are review fixes to the untimed partition check only; decoding is unchanged:
- the check uses the captured round's own block;
- it runs only when the speculative replay reproduced the timed path;
- a token decided by the prefill is `not_applicable_prefill`;
- the flag is part of the run fingerprint;
- the job reserve is 60 min.

The jobs were resubmitted on the fixed tree.

## Extension, 2026-12-05 17:25 UTC: 40 more fresh cal-B items on Modal H200s (written before any extension record)
**Items.** The 138 cal-B ids not in the 42-item run (`calB_rest_ids.txt`, sha256 740e573a…). `--n 40` takes the script's deterministic family-stratified selection.

**Shards and budget.** 4 shards of 10, one Modal H200 (141 GB) each. Each shard has a 45-minute budget: items run in the fixed order, and an item not started within the budget is not run. The cap keeps the spend within the participant's Modal credit. Which items get skipped depends only on run time, never on any outcome.

**Arms.**
- `mini:3`, stock serial;
- `specp1:12:3.0`, v2;
- `specp1:12:3.0:look2x15`, v3.

The order rotates by item. The settings are the original run's: effort high, greedy, max_new_tokens 3,072, divergence replays for both arms, and the partition check on every state_mismatch.

**Code.** Commit 06eb2130 (`modal_calb_ext.py`).

**Endpoints.** The same as above, for v2 and v3, reported for the extension alone and pooled with the 42.
- Both hardware classes are a single H200 141 GB: HF h200 for the 42, Modal H200 for the extension.
- Each pair (stock vs router) stays on one GPU.
- The pooled time ratios mix two hosts, and that is disclosed.

**Launch condition.** The run starts only after the Modal partition check of the two flags has run. If that check returns `outside_valid` for a v3 decision, the extension is not launched.

**Check run, 17:16–17:55 UTC.** The partition check ran on a Modal H200 (`modal_statecheck.py`, code 06eb2130), the hardware class of this run, instead of a Slurm-cluster 3g slice. The queued cluster job 3775860 was cancelled while still pending. Results are in `statecheck_modal/`: both v3 flags are `numeric`, and both v2 decisions too.
