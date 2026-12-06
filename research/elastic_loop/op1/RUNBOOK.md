# OP1 runbook (PLAN-op1-onpolicy-study.md v2.1): exact commands, in order

OP1 is EXPLORATORY and outside the registered protocol (plan section 0).

- **A1 has resource priority.** Submit a GPU step only on a slice A1 does not need, and never after A1's destination
  workers start. A GPU step still unstarted then waits for a later spare slice. This is enforced, not only stated:
  - every OP1 job is submitted with an explicit bounded `--time`, and refuses to run with a time limit above its
    bound in `recipe.yaml` `jobs.max_minutes` (rollouts 210, train 180, eval 270 min) or under a name other than
    `op1-rollouts` / `op1-train` / `op1-eval`;
  - **the A1-priority stop** (section "A1-priority stop" below): `op1_stop.sh` creates `$H/op1/STOP` and cancels
    every pending, running, configuring or completing `op1-*` job of ours; while the flag exists (a dangling symlink
    counts) no OP1 job starts.
- **Isolation.**
  - Every OP1 job runs from its own tree `$H/halo-op1-<C>` and refuses any `halo-eval-*` tree.
  - Every output goes under `$H/op1` (logs in `$H/op1/logs`: the job's OP1 log `<job>-<id>.log`, opened by the job
    only after it re-validated the directory. Slurm's own `-o` / `-e` bootstrap output is DISCARDED: `gpu()` submits
    with `--output=/dev/null --error=/dev/null`, overriding the headers' `%x-%j.boot`, so a job that fails before
    `op1_log` leaves no log of its own: read `sacct -j <id> -o JobID,State,ExitCode` and resubmit). The trained adapter goes to a fresh
    `$H/checkpoints/op1-pass1-r64-onpolicy`. The jobs and the CPU scripts check every ACTUAL write destination
    (`sets`, `rollouts`, `train_rows`, `train`, `eval/<arm>`, `parent`, `logs`, the job's `tmp/job-<id>`, each output
    file, the STOP flag) after resolving symlinks, and refuse anything outside `$H/op1` / `$H/checkpoints/op1-*` or
    inside `results/elastic/mixed`, the selection store or a registered checkpoint. An output directory may hold no
    symlink and an output file may not be one (`op1_checks.py out-dir` / `out-file`), so an existing link never
    carries a write out.
  - Nothing touches the selection store, a bank, the router, dev, test, VarLoop, the panel or repro.
- **Embargo.** Before A1's dev disposition (RELEASE or HOLD) or A1's end:
  - do not run step 9;
  - do not open `$OP1/eval/*/summary.*`, `$OP1/eval/*/eval.*.log` or `$OP1/eval/*/records.jsonl`.

  The eval job prints completion counts only. Rollout grades (step 6's report) are descriptive and not embargoed.
- **One run.** There is no second round, recipe change or re-evaluation chosen after seeing any OP1 result.
- **Values.** Every study value and pin lives in `research/elastic_loop/op1/recipe.yaml`.

Each job's header documents its inputs and refusals.

## A1-priority stop (run it the moment A1 needs the slice)

```bash
bash "$T1/research/elastic_loop/op1/op1_stop.sh"   # flag $H/op1/STOP, scancel every op1-* job of $USER not yet gone
squeue -u "$USER" -o '%i %j %T'                     # no op1-* job is listed
```

It prints `STOPPED` (exit 0) only once squeue lists no `op1-*` job of ours as PENDING, RUNNING, CONFIGURING or
COMPLETING (a completing job still holds the node), and fails (exit 1) if any is still listed. The flag is written
only when `$H/op1` resolves to itself and `STOP` is no symlink; otherwise the jobs are still cancelled, and the stop
fails (exit 1) naming the link: remove it and run the stop again.
A cancelled rollout or eval job resumes later from its journal; a cancelled training job is retried after moving
its checkpoint dir aside (step 7). Remove `$H/op1/STOP` only when A1 frees the slice.

## 0. Source side: the reviewed commit's archive and tree manifest

Run this on a local checkout of branch `el-op1` at the reviewed commit `C`. It is the Stage-4 procedure
(`jobs/STAGE4_RUNBOOK.md`, "The tree").

```bash
C=$(git rev-parse el-op1); S=$(mktemp -d)
git archive --format=tar -o "$S/tree-$C.tar" "$C"
git show "$C:research/elastic_loop/jobs/s4_checks.py" > "$S/s4_checks.py"
python3 -I "$S/s4_checks.py" tree-manifest --tar "$S/tree-$C.tar" --commit "$C" --out "$S/$C.json"
sha256sum "$S/tree-$C.tar" "$S/$C.json"   # T, then M
echo "C=$C"
# copy $S/tree-$C.tar and $S/$C.json to the cluster's $H/
```

## 1. Cluster: install the OP1 tree `$H/halo-op1-$C` (never the eval tree)

```bash
H=$EL_HOME
( set -euo pipefail
  C=${C:?}; T=${T:?the archive sha256}; M=${M:?the manifest sha256}; PY=$H/.venv/bin/python; A=$H/halo-op1-$C
  [ ! -e "$A" ] || { echo "$A exists: an installed OP1 tree is never replaced in place"; exit 1; }
  echo "$T  $H/tree-$C.tar" | sha256sum --quiet --strict -c -
  mkdir -p "$H/tree_manifests"
  echo "$M  $H/$C.json" | sha256sum --quiet --strict -c -
  cp -f "$H/$C.json" "$H/tree_manifests/$C.json.new"
  echo "$M  $H/tree_manifests/$C.json.new" | sha256sum --quiet --strict -c -
  chmod a-w "$H/tree_manifests/$C.json.new" && mv -f "$H/tree_manifests/$C.json.new" "$H/tree_manifests/$C.json"
  rm -f "$H/tree_manifests/s4_checks-$C.py"
  tar -xOf "$H/tree-$C.tar" research/elastic_loop/jobs/s4_checks.py > "$H/tree_manifests/s4_checks-$C.py"
  rm -rf "$A.new" && mkdir "$A.new" && tar -xf "$H/tree-$C.tar" -C "$A.new"
  "$PY" -I "$H/tree_manifests/s4_checks-$C.py" tree-verify --tree "$A.new" --manifest "$H/tree_manifests/$C.json" \
    --manifest_sha "$M" --commit "$C"
  mv "$A.new" "$A"
  echo "installed $A" )
```

## 2. The pins every later step uses

Set these once per login shell.

```bash
H=$EL_HOME; C=<the 40-hex commit>; M=<the manifest sha256>
T1=$H/halo-op1-$C; OP1=$H/op1
export EXPECTED_SITE_ENV_SHA256=<the probe job's EXPECTED_SITE_ENV_SHA256: sha256 of $H/setup/env.sh as reviewed>
export EXPECTED_MODELS_SHA256=<the probe job's EXPECTED_MODELS_SHA256: the STAGED digest of the node-local cache>
export EXPECTED_A1_SHA256=2539d15f77e6a4b2424d2cdb32bfb6d77a3a005e06cb614f7429fb61a68637cd   # checkpoint-77's adapter
A1=$H/checkpoints/elastic-s4-pass1-r64-v2-anneal/checkpoint-77
LOCAL_HF=$EL_HF_HOME     # the node-local cache (stage_local_models.sbatch), staged on the GPU node (recipe jobs.hf_home)
SUB="--export=ALL,EL_HOME=$H,OP1_COMMIT=$C,EXPECTED_OP1_TREE_MANIFEST_SHA256=$M,EXPECTED_SITE_ENV_SHA256=$EXPECTED_SITE_ENV_SHA256,EXPECTED_MODELS_SHA256=$EXPECTED_MODELS_SHA256,EXPECTED_A1_SHA256=$EXPECTED_A1_SHA256"
# the CPU steps (3, 4, 6, 9): the OP1 tree, no bytecode (the jobs refuse a tree that gained a __pycache__), offline
cpu() { ( set -euo pipefail
  [ "$(sha256sum < "$H/setup/env.sh" | cut -d' ' -f1)" = "$EXPECTED_SITE_ENV_SHA256" ] || { echo "env.sh is not the pinned one"; exit 1; }
  source "$H/setup/env.sh"; set +x
  export EL_HOME=$H PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INKLING_EXPERTS_STRICT=1 PYTHONPATH=$T1
  # the registered Mini (recipe.yaml mini; the jobs export the same and refuse another)
  export INKLING_REPO=thinkingmachines/Inkling-2-Mini INKLING_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
  cd "$T1"; "$H/.venv/bin/python" "$@" ); }
# the GPU steps (5, 7, 8), from a subshell: HF_HOME=$LOCAL_HF exported in the SUBMITTING process's own environment
# (sbatch --export=ALL passes it; HF_HOME is not in $SUB, so a login HF_HOME never wins; the jobs refuse any other
# HF_HOME before loading a model), and Slurm's own -o / -e bootstrap file submitted only once its directory, the jobs'
# fixed #SBATCH -o / -e dir, is $OP1/logs and validated (confined, no symlink in it)
gpu() { ( set -euo pipefail
  export HF_HOME=$LOCAL_HF
  job=${*: -1}
  [ "$(sed -n 's|^#SBATCH -o \(.*\)/%x-%j\.boot$|\1|p' "$job")" = "$OP1/logs" ] \
    && [ "$(sed -n 's|^#SBATCH -e \(.*\)/%x-%j\.boot$|\1|p' "$job")" = "$OP1/logs" ] \
    || { echo "$job's #SBATCH -o / -e is not $OP1/logs: not submitted"; exit 1; }
  cpu research/elastic_loop/op1/op1_checks.py out-dir op1 "$OP1/logs" >/dev/null \
    || { echo "$OP1/logs is not a confined OP1 log dir: not submitted"; exit 1; }
  # the real-mount publish pre-flight is a submission prerequisite (2b), run again here: a failure submits nothing
  cpu research/elastic_loop/op1/op1_checks.py publish-preflight op1 "$OP1/preflight" >/dev/null \
    || { echo "PRE-FLIGHT FAILED: the harness cannot publish job configs on this mount: not submitted"; exit 1; }
  # Slurm's own bootstrap output goes nowhere: an inherited SBATCH_OUTPUT / SBATCH_ERROR cannot redirect it, and a
  # file opened after the queue wait can never land outside OP1; the job's validated log (op1_log) is the record
  unset SBATCH_OUTPUT SBATCH_ERROR SBATCH_INPUT
  sbatch --output=/dev/null --error=/dev/null "$@" ); }
cpu research/elastic_loop/op1/op1_checks.py out-dir op1 "$OP1/logs"   # the jobs' logs (#SBATCH -o / -e $H/op1/logs/%x-%j.boot)
SNAP=$(cpu -c "import sys; sys.path.insert(0, 'scripts/benchmarks'); import inkling2_elastic_eval as ev; print(ev.mini_path())")
echo "mini tokenizer $SNAP"   # .../models--thinkingmachines--Inkling-2-Mini/snapshots/fcd43a42...: build_sets / to_train_rows refuse another
```

## 2b. Pre-flight: the harness's config publish on the real `$H/op1` mount (CPU, before ANY GPU job)

The rollout harness publishes each job's `config_op1R.<job>.json` by creating a temp file, fsyncing it, hard-linking
it to its new name (no-clobber), unlinking the temp and fsyncing the directory. `publish-preflight` does exactly that
(the harness's own `persist_job_config`) in `$OP1/preflight` on the cluster's real `$H/op1` mount, checks the
published bytes, the read-only mode, the single link, no temp file left and the no-clobber refusal, then removes the
file. **If it fails, STOP: submit no GPU job** (a rollout job could not publish its config there).

```bash
cpu research/elastic_loop/op1/op1_checks.py publish-preflight op1 "$OP1/preflight"   # nonzero: STOP (gpu() re-runs it and refuses to submit)
```

## 3. The verified read-only copy of checkpoint-77 (CPU, once, before any job)

`copy-parent` does the following, and the copy is then re-verified independently:

- it refuses any digest other than the recipe's checkpoint-77 digest;
- it verifies the source adapter's weights against `EXPECTED_A1_SHA256` AND its `adapter_config.json` against the
  registered config digest `d49d1c1c…` (A1_decision_r2.json `slots.p1r64_v2.adapter_config_sha256`);
- it copies `adapter_model.safetensors` and `adapter_config.json` into a NEW directory;
- it makes the files and the directory read-only and verifies the copy's bytes.

Every job re-verifies the copy's weights and config (`op1_parent`) before using it, and the training job re-verifies
it again after training.

```bash
cpu research/elastic_loop/op1/op1_checks.py out-dir op1 "$OP1/parent"   # confined, no symlink in it
cpu research/elastic_loop/op1/op1_checks.py copy-parent "$A1" "$EXPECTED_A1_SHA256" "$OP1/parent/checkpoint-77"
cpu research/elastic_loop/op1/op1_checks.py adapter-verify "$OP1/parent/checkpoint-77" "$EXPECTED_A1_SHA256" \
  --config_sha d49d1c1c933806a9fed62833d006b195d4c183e54317a105417c53bab090915f
ls -ld "$OP1/parent/checkpoint-77" "$OP1/parent/checkpoint-77"/*                     # dr-xr-x--- / -r--r-----
```

## 4. Freeze R and E (CPU, once, BEFORE any rollout)

Record the plan commit (`$C`) and the UTC time first. Then work through these:

- **Pinned sources.** The builder verifies, before reading anything else:
  - the training corpora by sha256 (Stage-4 all `30949b5e…`, its p1 subset `38b88332…`, the anneal corpus
    `f2a987ba…`, the g20 corpus `32ce50a3…`);
  - the mixed build: `mixed/manifest_mixed.json` must be the complete build `b45c170aa2e0a881`, the id re-derived
    from its files, seed, plan, `input_digests`, VarLoop cohort and exclusions, and its splits and VarLoop subset
    must have the digests of the committed subset inventory `cloud/tier_subsets_v2_b45c170aa2e0a881.json` (itself
    pinned, `c2b19e90…`);
  - by that build's `input_digests`: the Stage-3 rows (`s3_traces`), the GSM8K pool, and every Stage-1 / general
    eval input the build registered (`stage1:{dev,cal,test}_*`, `general:general_eval_*`), each present with its
    recorded bytes; another eval file (`cal_128`) is screened and named as unregistered;
  - EVERY registered subset that inventory lists (14 files), each by its sha256.
- **The hand probe.** It is two files, and must be one complete probe: 20 distinct items, 60 records (each item under
  each of the 3 arms), every record's `prompt_token_ids` its item's prompt rendered by the Mini tokenizer at the
  record's effort.
  - its records, `results/elastic/exploratory/user_probe_20/records.jsonl` (job 3773083);
  - its items file, the `--data` that job evaluated (its `config.json` names it).
- **The prior fresh probes.** `--probe_root` is the standalone probes' namespace: its full resolved path must be the
  producer's `$H/results/elastic/mixed/probes_standalone/b45c170aa2e0a881`, `$H` from `--home` (read only; another
  path, another results tree with the same suffix, a symlink or a mistyped build id refuses). The producer (`fresh/standalone.py`) writes each stage's data to
  `<ns>/fresh/probes/<STAGE>/probe_<STAGE>.jsonl` and binds it by `<ns>/binding_<stage>.json`. Each stage (A, B) is
  checked on its own: data and binding together (the data verified against the binding), or neither and no draw
  evidence of that stage (binding, `inventory_<stage>.json`, any file in its probe directory, `runs/<stage>`, its
  report, any record of its attempt ledger `ledger/<kind>-<stage>-<n>.json`, e.g. `ledger/attempt-b-1.json`). Data without a binding, a binding without data, or evidence without data refuses, whatever the other
  stage holds.
  - If no stage was ever drawn, add `--allow_no_prior_probes`. The builder accepts it only when the namespace exists
    with NO draw evidence, or is absent while `$H/results/elastic/mixed` exists, and records which case applied
    (`prior_probes.absence`: `namespace_present_no_evidence` / `namespace_absent_at_canonical_path`).
- **Output.** The builder prints `EXPECTED_OP1_SETS_SHA256`. It never prints item text.

```bash
date -u +%FT%TZ; echo "plan commit $C"
HAND=$H/results/elastic/exploratory/user_probe_20
HAND_ITEMS=$(cpu -c "import json, sys; print(json.load(open(sys.argv[1]))['args']['data'])" "$HAND/config.json")
ls -l "$HAND_ITEMS" "$HAND/records.jsonl"
PROBES=$H/results/elastic/mixed/probes_standalone/b45c170aa2e0a881
ls -l "$PROBES"/fresh/probes/*/probe_*.jsonl "$PROBES"/binding_*.json 2>/dev/null \
  || echo "NO prior probe data: add --allow_no_prior_probes (refused if $PROBES shows any draw evidence)"
# one command: a refused log (a symlink, or outside $H/op1) runs nothing; the log is opened by op1_checks.py tee only
# after it checked the file again, without following a link
cpu research/elastic_loop/op1/op1_checks.py out-file op1 "$OP1/sets.build.log" && ( set -o pipefail
  cpu research/elastic_loop/op1/build_sets.py --data_root "$H/data/elastic_loop" --home "$H" \
    --subsets_dir "$H/data/elastic_loop/subsets/b45c170aa2e0a881" --probe_root "$PROBES" \
    --hand_probe_items "$HAND_ITEMS" --hand_probe_records "$HAND/records.jsonl" \
    --mini_tokenizer "$SNAP" --out "$OP1/sets" 2>&1 \
  | cpu research/elastic_loop/op1/op1_checks.py tee op1 "$OP1/sets.build.log" )
export EXPECTED_OP1_SETS_SHA256=<printed EXPECTED_OP1_SETS_SHA256>
cpu research/elastic_loop/op1/op1_checks.py verify-sets "$OP1/sets" "$EXPECTED_OP1_SETS_SHA256"
"$H/.venv/bin/python" -I "$H/tree_manifests/s4_checks-$C.py" tree-verify --tree "$T1" \
  --manifest "$H/tree_manifests/$C.json" --manifest_sha "$M" --commit "$C"   # the CPU steps left the tree unchanged
```

## 5. Rollouts (GPU)

One raw attempt per R item: 768 in all, by `p1anneal:1`, greedy, effort high, max_new_tokens 1024.

- Generation is batched only if the startup batch-parity check finds ZERO mismatches. Otherwise the job falls back
  to serial.
- The harness publishes each job's `config_op1R.<job>.json` (the parity record and the effective batch size)
  atomically (temp file, fsync, no-clobber rename) BEFORE its first journal append, and every attempt carries its job
  id: step 6 binds each attempt to its job's record.
- Resubmit the same command until the log says `COMPLETE`. Exit 3 means the time budget ran out; resuming never
  regenerates an attempted item.

```bash
gpu -w $GPU_NODE --time=03:30:00 "$SUB,EXPECTED_OP1_SETS_SHA256=$EXPECTED_OP1_SETS_SHA256" \
  "$T1/research/elastic_loop/op1/op1-rollouts.sbatch"
```

## 6. Trainer rows (CPU)

Eligibility is structural only (plan v2.1):

- **Kept:** exact round trips, whether right, wrong or unparsed.
- **Excluded, never repaired:** capped trajectories (generated length ≥ 1,024, whatever the raw `truncated` flag says,
  which is recorded separately), non-round-trips, and the v2.1 structural exclusions: no thinking → answer
  transition, an empty thinking or answer span, more than 2,048 rendered tokens.

The report gives all 768 attempts (accuracy, length, cap and raw-flag rates, parse rate) and the eligible rows. It
counts exclusions by family × correctness × reason (first reason, and every reason hit) and lists each rollout job's
batch-parity record. Only the configs of jobs that produced attempts are read (a job interrupted before its first
append is ignored). Each attempt's batch size must be 1 up to its job's effective batch size (a resumed batch-8 job may
end with a smaller batch). An attempt without its job's record, or a job configured above batch 1 without a
zero-mismatch parity record, is refused. The tokenizer re-checks every eligible round trip.

```bash
cpu research/elastic_loop/op1/to_train_rows.py --sets "$OP1/sets" --expected_sets_sha "$EXPECTED_OP1_SETS_SHA256" \
  --expected_parent_sha "$EXPECTED_A1_SHA256" --attempts "$OP1/rollouts/attempts_op1R.jsonl" \
  --out "$OP1/train_rows" --mini_tokenizer "$SNAP"
export EXPECTED_OP1_ROWS_SHA256=<printed EXPECTED_OP1_ROWS_SHA256>
```

## 7. Training (GPU)

The job runs these in order:

1. The OP1 config check: the anneal recipe plus the recipe.yaml overrides (`distill_alpha` 1.0, `apply_hard_labels`
   false) and the fixed loss and layout.
2. Job-private, read-only copies of the rows and the config.
3. The MASK AUDIT over every eligible row, with the trainer's own collator. Any eligible row that fails aborts the
   job before training, and the report goes to `$OP1/train/job-<id>/mask_audit.json`.
4. Training, warm-started (`init_adapter_from`) from the verified copy, with a fresh optimizer, into
   `$H/checkpoints/op1-pass1-r64-onpolicy`.
5. The FINAL checkpoint, made read-only, with its weights and config sha256 and the audit's eligible / held-out /
   trained counts in `$OP1/train/final_adapter.json`.

The job is not resumable. To retry a failed attempt, first move its checkpoint dir aside.

```bash
gpu -w $GPU_NODE --time=03:00:00 "$SUB,EXPECTED_OP1_ROWS_SHA256=$EXPECTED_OP1_ROWS_SHA256" \
  "$T1/research/elastic_loop/op1/op1-train.sbatch"
export EXPECTED_OP1_ADAPTER_SHA256=<printed EXPECTED_OP1_ADAPTER_SHA256>
```

## 8. Evaluation (GPU; embargoed)

Three single-arm invocations run sequentially in one allocation, with identical merge settings (`--merge_adapter`,
no bank): `p1anneal:1` (the verified copy), `p1op1:1` (the pinned final adapter) and `mini:3`.

- Settings: greedy, batch 1, effort high, max_new_tokens 3072, grouped_mm.
- An arm's journal is skipped as complete, or resumed, only after its run fingerprint verifies: only that arm's
  pinned weights and config, the frozen E's bytes, those settings, and the registered Mini revision as the recorded
  tokenizer, the adapter arms' base and mini's snapshot. A foreign or changed run fails the job.
- Resubmit until the log says `COMPLETE`. Exit 3 means the allocation's time ran out; each arm resumes.

```bash
gpu -w $GPU_NODE --time=04:30:00 "$SUB,EXPECTED_OP1_SETS_SHA256=$EXPECTED_OP1_SETS_SHA256,EXPECTED_OP1_ADAPTER_SHA256=$EXPECTED_OP1_ADAPTER_SHA256" \
  "$T1/research/elastic_loop/op1/op1-eval.sbatch"
```

## 9. Analysis (CPU; ONLY after A1's dev disposition or A1's end)

The primary endpoint is the paired difference, p1op1:1 minus p1anneal:1, over the 120 matched pairs.

- **Scoring.** The grader's `correct` decides, but a parse failure or a truncation is always wrong.
- **Primary report.** It gives b and c, the exact McNemar p and the Newcombe paired 95% CI.
- **Provenance.** Each arm's run fingerprint is verified again (as in step 8) before any record is read.
- **Incomplete runs.** Completeness is per endpoint: the primary needs the 120 p1op1 / p1anneal pairs (whatever
  mini:3 holds); each gap to mini:3 needs both arms. An endpoint missing any pair (a missing records file included)
  is reported INCOMPLETE and nothing is imputed.
- **Denominators.** The attempts, the eligible rows, and the audit's held-out and trained rows.
- **Secondary.** Per family it reports rescues and regressions separately, plus each p1 arm's gap to mini:3. The
  power caveat is printed.

```bash
cpu research/elastic_loop/op1/analyze.py --sets "$OP1/sets" --expected_sets_sha "$EXPECTED_OP1_SETS_SHA256" \
  --records p1anneal:1=$OP1/eval/p1anneal/records.jsonl --records p1op1:1=$OP1/eval/p1op1/records.jsonl \
  --records mini:3=$OP1/eval/mini/records.jsonl --expected_parent_sha "$EXPECTED_A1_SHA256" \
  --expected_adapter_sha "$EXPECTED_OP1_ADAPTER_SHA256" --final_adapter "$OP1/train/final_adapter.json" \
  --rows_manifest "$OP1/train_rows/train_rows_manifest.json" --out_md "$OP1/OP1_REPORT.md" --json_out "$OP1/op1_report.json"
```

The report goes in a separate "exploratory" section, never pooled with any gate. It includes:

- the plan commit and time;
- the sets manifest digest;
- the rollout statistics and the eligible / held-out / trained counts (`$OP1/train_rows/train_rows_manifest.json`,
  `$OP1/train/final_adapter.json`);
- the training curves and the final adapter digest;
- the endpoints and the firewall statement.
