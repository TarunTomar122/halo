# Elastic-Loop Stage 4+ runbook (plan Steps 3-7)

The submission order and the gate between steps, from [NEON-adaptive-router-plan.md](../NEON-adaptive-router-plan.md)
Section 5, [NEON-eval-budget.md](../NEON-eval-budget.md) and [NEON-early-evals.md](../NEON-early-evals.md). Each job's
header documents its inputs, outputs and refusals. Do not start a step until the previous step's gate holds.

## Setup

```bash
H=$EL_HOME; D=$H/data/elastic_loop; X=$D/mixed; R=$H/results/elastic
J=research/elastic_loop/jobs           # submit from the reviewed tree: cd $H/halo-mixed
export EXPECTED_BUILD_ID=b45c170aa2e0a881   # the reviewed build: a literal, never read from the manifest
export BUILD_ID=$EXPECTED_BUILD_ID           # the eval-side jobs' name for it; s4_common.sh requires both to agree
export EXPECTED_TREE_COMMIT=<C>              # the reviewed work commit the tree was synced from (40 hex)
export EXPECTED_TREE_MANIFEST_SHA256=<M>     # the sha256 tree-manifest printed for C on the source side (below)
export EXPECTED_FREEZE_OK_SHA256=<F>         # after step 1 only: the freeze job's last line (training needs it)
```

- **Reviewed build: `b45c170aa2e0a881`** (the final build of [real_build_audit.md](../real_build_audit.md), cluster job
  3768560, Astra-cleared). `s4_common.sh` holds it as `S4_REVIEWED_BUILD_ID`. Every job refuses an `EXPECTED_BUILD_ID`
  that differs from it, then checks the whole build in `$X` against it in one read, plus each split it reads. The
  superseded attempts share the split hashes, so only this independent pin tells them apart.
- **The tree.** `TREE` (default `$H/halo-mixed`) holds exactly the files of the reviewed `work` commit `C`, which
  contains these jobs and `configs/s4_*.yaml`. Its inventory (every path, file sha256 and symlink target) is made
  **from `git archive C` on the source side**, never from the destination, and kept **outside** the tree at
  `$H/tree_manifests/C.json` (or `TREE_MANIFEST`). Its sha256 `M` is pinned independently as
  `EXPECTED_TREE_MANIFEST_SHA256`. Before it sources or runs anything from `TREE`, every job (its inline `s4_boot`)
  checks the manifest's bytes against `M`, then the bytes of `s4_common.sh`, `s4_checks.py` and of the job file as
  submitted against the manifest. Only then does it source `s4_common.sh`, whose `s4_tree` refuses any missing,
  changed or **extra** file or symlink in `TREE`: an edited config under the old commit, an untracked file, a
  `__pycache__`. Jobs export `PYTHONDONTWRITEBYTECODE=1` so they leave none. A git checkout's top-level `.git` is
  ignored, and its `HEAD` must be `C`. Sync the tree. The archive's sha256 `T` and `M` are printed on the source side;
  the cluster side checks `T` before it extracts anything and verifies the new tree with the archive's own checker
  (kept outside the tree) before it swaps the tree in:

  ```bash
  # sync (local checkout): the archive, its manifest and the manifest's sha256 M, all from commit C
  C=${C:?the reviewed work commit}; S=${S:-$(mktemp -d)}
  git archive --format=tar -o "$S/tree-$C.tar" "$C"
  git show "$C:research/elastic_loop/jobs/s4_checks.py" > "$S/s4_checks.py"
  python3 -I "$S/s4_checks.py" tree-manifest --tar "$S/tree-$C.tar" --commit "$C" --out "$S/$C.json"
  sha256sum "$S/tree-$C.tar" "$S/$C.json"   # = T, then M: export EXPECTED_TREE_MANIFEST_SHA256=M for every job
  ```

  Copy `$S/tree-$C.tar` and `$S/$C.json` to the cluster's `$H/`, then, with `T` and `M` as printed above:

  ```bash
  # sync (cluster): check the archive against T, a new tree from it, the manifest beside it (outside the tree), the
  # new tree verified by the archive's own checker against M, then swap it in
  ( set -euo pipefail  # a subshell: the first failed check stops the sync, also when pasted into a login shell
    C=${C:?the reviewed work commit}; T=${T:?the archive sha256}; M=${M:?the manifest sha256}; PY=${PY:-$H/.venv/bin/python}
    echo "$T  $H/tree-$C.tar" | sha256sum --quiet --strict -c -
    mkdir -p "$H/tree_manifests"
    echo "$M  $H/$C.json" | sha256sum --quiet --strict -c -   # the incoming manifest, checked BEFORE it replaces
    cp -f "$H/$C.json" "$H/tree_manifests/$C.json.new"         # an installed copy (a damaged repeat sync keeps
    echo "$M  $H/tree_manifests/$C.json.new" | sha256sum --quiet --strict -c -   # the installed manifest intact)
    chmod a-w "$H/tree_manifests/$C.json.new" && mv -f "$H/tree_manifests/$C.json.new" "$H/tree_manifests/$C.json"
    rm -f "$H/tree_manifests/s4_checks-$C.py"
    tar -xOf "$H/tree-$C.tar" research/elastic_loop/jobs/s4_checks.py > "$H/tree_manifests/s4_checks-$C.py"
    rm -rf "$H/halo-mixed.new" && mkdir "$H/halo-mixed.new" && tar -xf "$H/tree-$C.tar" -C "$H/halo-mixed.new"
    "$PY" -I "$H/tree_manifests/s4_checks-$C.py" tree-verify --tree "$H/halo-mixed.new" \
      --manifest "$H/tree_manifests/$C.json" --manifest_sha "$M" --commit "$C"
    if [ -e "$H/halo-mixed" ]; then mv "$H/halo-mixed" "$H/halo-mixed.old-$(date -u +%Y%m%dT%H%M%SZ)"; fi
    mv "$H/halo-mixed.new" "$H/halo-mixed" )
  ```

  The checker runs standalone from any directory (`/tmp/<dir>/s4_checks.py` above, `$H/tree_manifests/`): only the
  subcommands that import the tree's code (`build`, `mini`, `derive concise`) need the tree's own copy.

  `freeze_ok.json` records `C`, so the tree stays on one commit from Step 3 through Step 7. Training refuses a freeze
  made by another commit.
- **The freeze record.** The freeze job's last line is `EXPECTED_FREEZE_OK_SHA256=<F>`, printed only after every
  check passed and the record was published read-only. Pin `F` for both training jobs: they hash and parse the same
  record bytes, refuse any other digest, require the complete set of named checks (all true), and cross-check the
  record's corpus / p1 digests with its post-merge digests (hits 0) and with the read-only merge stats sidecar. A
  failed freeze withdraws its record and prints no `F`.
- **One Mini base.** The freeze records the Mini base (`INKLING_REPO` / `INKLING_REV` from `setup/env.sh`: repo, full
  revision, `config.json` and index sha256). The revision must be the project's
  `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` ([PLAN.md](../PLAN.md) section 1,
  `s4_checks.py` `MINI_REVISION`, `cloud/el_plan.py` `INKLING_REV`): the freeze refuses any other before it issues
  its pin, and training and selection refuse a record of another. Both training jobs require exactly that base (`mini_path()`, the
  snapshot the bank and evals load), refuse any other `INKLING_SNAPSHOT`, and record it in `provenance.json` and
  `selection.json` (`mini`) for the bank's acceptance. The Modal harness refuses a selection whose `mini` is not its
  pinned `INKLING_REV`.
- `PYTHONOPTIMIZE` must be unset: the jobs refuse optimized Python, which would strip their checks.
- Every eval runs the locked budget: effort high, max_new_tokens 3072, greedy, batch 1. Training stays at 1536 /
  max_length 2048.
- An eval shard that exits 3 is incomplete. Resubmit the same shard until it exits 0, because records resume. Any other
  non-zero exit is a refusal or a failure: read the log.
- Training of either adapter may run on HF Jobs instead (H200, [hfjobs_train.md](hfjobs_train.md)). It runs the same
  job file on the same frozen bytes and Mini revision. Train each adapter on one site only.

## Order

| # | Plan step | Submit | Gate before the next step |
|---|---|---|---|
| 0 | prerequisite | (none) | Both expansion shards are finished (`halo-el-gen-expansion`, every quota met or the floors reached). The final build is published in `$X`, and its split files match the attempt-3 hashes in [real_build_audit.md](../real_build_audit.md). Make the build read-only: `chmod -R a-w $X`. |
| 1 | 3: freeze | `sbatch --export=ALL $J/halo-el-s4-freeze.sbatch` | Exit 0, and the evidence prints every `checks` value true. Then `$D/traces/freeze_ok.json` exists read-only, and the log ends with the two `FROZEN` lines, one `FREEZE_OK` line and `EXPECTED_FREEZE_OK_SHA256=<F>`: `export EXPECTED_FREEZE_OK_SHA256=<F>` (the pin of step 2). The evidence shows list sha `877940717d9b…`, the 5 excluded Stage-3 ids and 541 → 536 Stage-3 rows. The corpus is about 1,436 rows: 536 Stage-3, about 368 general and ≥ 500 expansion. Merge enforces the floors: ≥ 170 GSM8K, ≥ 180 MATH, ≥ 130 proc_easy, ≥ 250 general, ≥ 15 per domain. The p1 subset is about 1,200 rows. With no `freeze_ok.json`, the freeze failed and training refuses. A refreeze (`REFREEZE=1`) withdraws the old record first, and it refuses to start while any training job holds the freeze lock. |
| 2 | 4: train | with `EXPECTED_FREEZE_OK_SHA256` exported: `sbatch -J halo-el-s4-p2 --export=ALL,ADAPTER=p2r32_v2 $J/halo-el-s4-train.sbatch` and `sbatch -J halo-el-s4-p1 --export=ALL,ADAPTER=p1r64_v2 $J/halo-el-s4-train.sbatch` (in parallel), or the same on HF Jobs ([hfjobs_train.md](hfjobs_train.md)) | Both exit 0, which means the freeze, base and recipe preflights, the label check and teacher parity all passed. The trainer read the job-private snapshot `$R/s4_train/<adapter>/input/corpus.jsonl` of the verified bytes. `$R/s4_train/<adapter>/selection.json`, published last, names the lowest eval-KL epoch (ties to the later epoch) and is bound to the corpus, snapshot, freeze record, Mini base and provenance; every rerun re-validates all of it. An attempt whose log could not be written or whose inputs changed is quarantined (`<ckdir>.quarantined-<time>`) and the next submission starts fresh. Eval KL is not sharply worse than Stage 3 (p2r32: 0.039-0.041; p1r32: about 0.13). After a timeout, resubmit the same `ADAPTER`: it resumes from the newest complete epoch. A second job for the same adapter is refused by the adapter's lock. If the timeout hit the first save, only incomplete checkpoints exist and Halo's resume refuses them. Resubmit with `RESTART_FRESH=1`: it moves the attempt to `<ckdir>.failed-<time>` and starts fresh. Once `selection.json` exists, a rerun only re-validates it in full against the recomputed epochs and refuses any disagreement. |
| 3 | 4: bank | `sbatch $J/halo-el-s4-bank.sbatch` | Prints `bank ACCEPTED`: `weight_bank_acceptance.json` passes for the selected checkpoints and `$R/s4_bank/adapters.sha256` is written. Every later GPU job takes its adapters from this pin only. |
| 4 | 5: labels | `for k in 0 1 2 3 4 5 6 7; do sbatch -J halo-el-cal-s$k --export=ALL,SHARD=$k,BUILD_ID=$BUILD_ID $J/halo-el-cal-mixed.sbatch; done` and `sbatch -J halo-el-cal-feat --export=ALL,SHARD=features,BUILD_ID=$BUILD_ID $J/halo-el-cal-mixed.sbatch` | Every shard exits 0 with 135 records (45 rows × 3 arms). Features: prelude parity 0.0, post-probe drift 0.0, probe p95 ≤ 30 ms. Step 4 regression check (kill b): censor at 1536 the cal rows that came from `cal_math_64` and `cal_crux_64` (rule in NEON-eval-budget.md Section 3.2). If `p2r32_v2:2` loses more than 2 solves against Stage-3 `p2r32:2` on the same rows, downweight general to 20 % and retrain. |
| 5 | 5: fit and freeze | `sbatch --export=ALL,BUILD_ID=$BUILD_ID $J/halo-el-fit-router.sbatch` | The p1 bar is met: GSM8K ≥ 85 % and proc_easy ≥ 88 %. If it is not, the job stops: run the concise anneal (kill a), re-run p1 on cal, then fit again. Exit 0 means a router shipped and the job prints `FROZEN router: ROUTER_KIND=… ROUTER_ARTIFACT=… ROUTER_SHA256=… SELECTION=…`. Exit 2 means no eligible router: stop and diagnose before opening dev (kill c). Record the four values and commit `oof_report.{json,md}` and the artifact (about 200 KB). |
| 6 | 6: dev | `for k in 0 1 2 3 4; do sbatch -J halo-el-dev-s$k --export=ALL,SHARD=$k,BUILD_ID=$BUILD_ID,ROUTER_KIND=<kind>,ROUTER_ARTIFACT=<npz>,ROUTER_SHA256=<sha>,SELECTION=<oof_report.json> $J/halo-el-dev-mixed.sbatch; done` | Every shard exits 0 with 128 records (32 × 4 arms). The dev gates (below) pass G1-G6 directionally, and Astra audits parity and timing. The plan allows at most one disclosed λ recalibration on cal + dev, which makes a new artifact, a new `ROUTER_SHA256` and new dev output directories. |
| 7a | 7: sealed test | `for k in $(seq 0 21); do sbatch -J halo-el-test-s$k --export=ALL,SHARD=$k,BUILD_ID=$BUILD_ID,ROUTER_KIND=<kind>,ROUTER_ARTIFACT=<npz>,ROUTER_SHA256=<sha>,SELECTION=<oof_report.json> $J/halo-el-test-mixed.sbatch; done` | Every shard exits 0 with 128 records (shard 21: 32). Read only exit codes and record counts. Per-item output stays in `eval_stdout.log`. |
| 7b | 7: VarLoop | already running or done: `halo-el-varloop280.sbatch` shards 0-6 (`$R/mixed/test/varloop_s*`) | Admission per NEON-early-evals.md Decision 5 needs four things. First, the snapshot's sha256 equals the final build's `varloop_cohort.sha256`, and the build's `test_mixed_680.jsonl` sha256 equals that of a46546ab. Second, the eval path is unchanged. Third, the settings match the 7a shards. Fourth, `router_gates.py` validates the build. If any of these fails, rerun 7b on the final build. |
| 7c | 7: timing panel | not scripted (see "Not covered") | (none) |
| 8 | 7: gates | the sealed `router_gates.py` command below, on CPU, after 7a and 7b are complete | The result is reported as computed. Never refit, re-select or rerun on test. |

## Gate commands (CPU, from `$TREE`)

Dev (Step 6, directional only: a dev file never seals):

```bash
python research/elastic_loop/router_gates.py $R/mixed/dev/s{0..4}/records.jsonl \
  --data $X/dev_mixed_160.jsonl --manifest $X/manifest_mixed.json --build_id $BUILD_ID \
  --p1 p1r64_v2:1 --p2 p2r32_v2:2 --selection <oof_report.json> \
  --json_out $R/mixed/dev/gates.json --out_md $R/mixed/dev/gates.md
```

Sealed test (Step 7, aggregates only):

```bash
python research/elastic_loop/router_gates.py $R/mixed/test/s{0..21}/records.jsonl $R/mixed/test/varloop_s{0..6}/records.jsonl \
  --data $X/test_mixed_680.jsonl --manifest $X/manifest_mixed.json --build_id $BUILD_ID \
  --p1 p1r64_v2:1 --p2 p2r32_v2:2 --varloop varloop:1,varloop:2,varloop:3 --varloop_cohort manifest \
  --selection <oof_report.json> --aggregate_only --json_out $R/mixed/test/gates.json --out_md $R/mixed/test/gates.md
```

Exit 0: every gate passes and the verdict is sealed. Exit 1: a gate fails. Exit 3: the cohort is incomplete. Report
the result whatever it is.

## Outputs

| Path | Written by |
|---|---|
| `$D/traces/verified_traces_s4p_{all,p1}.jsonl` (+ `.stats.json`), `post_merge` in `$D/general/decontam_report.json` | freeze |
| `$D/traces/freeze_ok.json` (the freeze's one success record, read-only) | freeze |
| `$H/checkpoints/elastic-s4-pass2-r32-v2/`, `elastic-s4-pass1-r64-v2/` (3 epochs each, read-only after selection), `$R/s4_train/<adapter>/{provenance,selection}.json`, `train.log`, `train_done` | train |
| `$R/s4_bank/{weight_bank_acceptance.json,adapters.sha256}` | bank |
| `$R/mixed/cal/s0..7/`, `$R/mixed/cal/features/` | cal |
| `$R/mixed/router_v1/` (`oof_report.*`, `<kind>_router.npz` + `.sha256`) | fit-router |
| `$R/mixed/dev/s0..4/`, `$R/mixed/test/s0..21/` | dev, test |

## The concise p1 anneal (conditional, cluster only)

Run it only after `p1r64_v2` missed its bar on cal: the Slurm eval runtime's prefit wrote the read-only
`$R/mixed/tier1_5/run_<bank pin[:12]>/prefit/p1_bar_failure.json` (schema `elastic-p1-bar-failure/1`), and the job
refuses to start without it. It trains `configs/s4_pass1_r64_v2_anneal.yaml` (1 epoch, LR 3e-5) on
`verified_traces_s4p_p1_concise512.jsonl`, the rows of at most 512 rendered tokens of the frozen p1 subset. The
trainer starts its LoRA from the selected `p1r64_v2` adapter (`init_adapter_from`: the weights, with a fresh
optimizer and schedule) and refuses any rank, alpha, target, key or shape mismatch. The job never re-runs the
freeze and refuses `REFREEZE`. It runs only on the cluster (`S4_SITE=slurm`): the training job,
`hfjobs_train.sh` and its entry script all refuse it on HF Jobs.

```bash
# anneal pins (with Setup's exports, F included)
export EXPECTED_FREEZE_TREE_COMMIT=57981c8d11515819016a62e7879d3db70a52dfa4  # the tree that made the ONE freeze
export C2=<C2> T2=<T2> M2=<M2>              # the reviewed warm-start commit: archive and manifest sha256 (local sync)
export EXPECTED_PARENT_SELECTION_SHA256=<S>  # the p1r64_v2 selection.json sha256 recorded when it was accepted
export EXPECTED_P1_BAR_FAILURE_SHA256=<P>    # the sha256 of the runtime's p1_bar_failure.json (status / prefit log)
```

- `C2`, `T2`, `M2`: the reviewed commit that carries the warm start, and the sha256 of its archive and tree manifest,
  printed by the local sync block under Setup (run with `C=$C2`). Copy both files to `$H/` as for any sync. `C2` gets
  its own tree, `$H/halo-s4-anneal` (block below), so the freeze and training tree at `57981c8d` stays as it is.
- `EXPECTED_FREEZE_TREE_COMMIT`: `C2` verifies the ONE freeze record against this pin instead of its own commit. Only
  this adapter may set it, and only to the registered `57981c8d` (`S4_FREEZE_TREE_COMMIT` in `s4_common.sh`).
  `EXPECTED_FREEZE_OK_SHA256` stays the freeze job's `F`.
- `P`: the digest of the failure record the runtime wrote when the prefit stopped on the p1 bar; take it from that
  record as the runtime reported it, never from a file someone placed later. The job requires exactly one
  `run_*/prefit/p1_bar_failure.json` under `$R/mixed/tier1_5/` with these bytes, read-only and reached without a
  symlink. The record must name this build, `p1r64_v2` with selection `S`, its bank's run directory, the cal cohort
  and record digests, and the stop-mode bar. It must hold `pass: false` with counts below the bar: GSM8K below 26/30
  or proc_easy below 18/20. `FALLBACK_FIRED=p1-bar` alone is refused. `P` goes into the anneal's provenance and
  selection.
- `S`: take it from the record of the `p1r64_v2` acceptance (the pin the bank took); never recompute it from the file
  at submission time. The job refuses any other bytes. It re-validates that selection in full against the `p1r64_v2`
  checkpoints, and requires its `provenance.json` to name `p1r64_v2`, `F`, the build, the freeze tree and this Mini.
  It also requires the selected checkpoint's adapter and config to hash to the selection's digests. Only then does it
  copy them, read-only, into `$R/s4_train/p1r64_v2_anneal/input/init_adapter/`, which is what the trainer loads.
  Every path is opened beneath `$H` without following a symlink at any component.
- A `p1r64_v2` trained on HF Jobs: copy its accepted run directory (`outcome.json` with `accepted: true`) to the
  cluster unchanged and add `PARENT_ROOT=<that directory>` to the training command. The job reads the parent's records
  and checkpoints there and keeps the names the selection recorded inside the container.

```bash
# anneal tree (cluster): the C2 archive checked, a new tree verified by the archive's own checker, then installed
( set -euo pipefail
  C=${C2:?}; T=${T2:?}; M=${M2:?}; PY=${PY:-$H/.venv/bin/python}; A=$H/halo-s4-anneal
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
  if [ -e "$A" ]; then mv "$A" "$A.old-$(date -u +%Y%m%dT%H%M%SZ)"; fi
  mv "$A.new" "$A" )
```

```bash
# anneal corpus (CPU, once): derive concise from the frozen p1 subset in the anneal tree, leaving no __pycache__ there
( set -euo pipefail
  source "$H/setup/env.sh"; export PYTHONDONTWRITEBYTECODE=1; cd "$H/halo-s4-anneal"; PY=$H/.venv/bin/python
  "$PY" research/elastic_loop/jobs/s4_checks.py derive concise --freeze_ok "$D/traces/freeze_ok.json" \
    --corpus "$D/traces/verified_traces_s4p_p1.jsonl" --out "$D/traces/verified_traces_s4p_p1_concise512.jsonl" \
    --list research/elastic_loop/training_exclusions.json \
    --list_sha 877940717d9bab6d07c4a682122bb72ee1bc5e617ffa7ec473ea854bd2682a6b --build_id "$EXPECTED_BUILD_ID" \
    --tree "$EXPECTED_FREEZE_TREE_COMMIT" --raw 541 --kept 536 --expected_sha "$EXPECTED_FREEZE_OK_SHA256" \
    --stats "$D/traces/verified_traces_s4p_all.jsonl.stats.json" --mini "$("$PY" research/elastic_loop/jobs/s4_checks.py mini)" )
```

```bash
# anneal training: a worker runs it inside its h200_3g.71gb allocation (PLAN-cluster-only.md section 4); sbatch with
# the same variables exported works too
ADAPTER=p1r64_v2_anneal FALLBACK_FIRED=p1-bar TREE=$H/halo-s4-anneal EXPECTED_TREE_COMMIT=$C2 \
  EXPECTED_TREE_MANIFEST_SHA256=$M2 bash "$H/halo-s4-anneal/research/elastic_loop/jobs/halo-el-s4-train.sbatch"
```

Gate: exit 0. `$R/s4_train/p1r64_v2_anneal/selection.json` holds the one epoch under its stated rule (the run's single
epoch) and is bound to `F`, the concise corpus and snapshot, the Mini and `provenance.json`. The provenance records
the parent's selection, provenance and adapter digests, `freeze_tree_commit` and the private copy's digests. The job
quarantines an attempt whose private parent copy changed during training. The anneal's selection sha256 is the new
p1 selection pin: a new bank acceptance and a complete paired cal in fresh paths follow (PLAN-cluster-only.md
section 6).

## Not covered

- **Conditional fallbacks.** Prepare these only when their gate fires. Each trains on a corpus derived from the frozen
  one: `s4_checks.py derive` checks `freeze_ok.json` first and writes the file read-only, with a `.select.json`
  record. Each config header has the exact selection command. Replacement weights then need a new bank acceptance,
  and cal labels regenerated into fresh, versioned directories.
  - **General share at 20 %** (Step 4 kill / fallback, p2 regression): `configs/s4_pass2_r32_v2_g20.yaml` on
    `verified_traces_s4p_all_g20.jsonl` (`derive general20`). Train with
    `ADAPTER=p2r32_v2_g20,FALLBACK_FIRED=p2-regression`.
  - **Concise p1 anneal** (p1 bar failed on cal: [PLAN-cluster-only.md](../PLAN-cluster-only.md) section 6): see
    "The concise p1 anneal" below.
- **One λ recalibration on cal + dev (Step 6)**: `fit_router.py` has no option to keep the hyperparameters fixed and
  move only λ. That needs code if it is ever used.
- **Step 7c, the 32-item 3-replicate timing panel**: there is no panel file or selection rule yet.
