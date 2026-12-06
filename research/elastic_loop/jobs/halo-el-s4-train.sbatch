#!/bin/bash
# Elastic-Loop Step 4 retrain (NEON-adaptive-router-plan.md Section 3.1 item 3, Section 5 Step 4): one Stage-4+ adapter
# per job, selected by ADAPTER, with the Stage-3 recipe (research/elastic_loop/configs/s3_pass{2,1}_r32.yaml: pass
# distillation from stock Mini at 3 passes, KL T=1 + CE 50/50, max_length 2048, accum 8, LR 1e-4 cosine, 5 % warmup,
# 3 epochs, seed 42, label check before load, teacher parity after the first step) and ONLY the data path, output dir
# and rank changed (configs/s4_*.yaml):
#   ADAPTER=p2r32_v2  configs/s4_pass2_r32_v2.yaml  2-pass r32/alpha64, 264 modules, on verified_traces_s4p_all.jsonl
#                     -> checkpoints/elastic-s4-pass2-r32-v2/checkpoint-<step> (one per epoch, all 3 kept)
#   ADAPTER=p1r64_v2  configs/s4_pass1_r64_v2.yaml  1-pass r64/alpha128, 120 modules, on verified_traces_s4p_p1.jsonl
#                     -> checkpoints/elastic-s4-pass1-r64-v2/checkpoint-<step>
# CONDITIONAL fallbacks (run only when their gate fired; STAGE4_RUNBOOK.md "Conditional fallbacks"):
#   ADAPTER=p2r32_v2_g20     configs/s4_pass2_r32_v2_g20.yaml, the p2 recipe on the general-at-20 % corpus derived from
#                            the frozen one (s4_checks.py derive general20); needs FALLBACK_FIRED=p2-regression
#   ADAPTER=p1r64_v2_anneal  configs/s4_pass1_r64_v2_anneal.yaml (1 epoch, LR 3e-5) on the concise subset of the frozen
#                            p1 corpus (s4_checks.py derive concise), WARM-STARTED from the selected p1r64_v2 adapter
#                            (init_adapter_from: its weights, a fresh optimizer and schedule); needs FALLBACK_FIRED=p1-bar,
#                            EXPECTED_P1_BAR_FAILURE_SHA256 (the eval runtime's record that p1 missed its bar on cal),
#                            EXPECTED_PARENT_SELECTION_SHA256 and EXPECTED_FREEZE_TREE_COMMIT = the registered
#                            S4_FREEZE_TREE_COMMIT. Cluster-only (S4_SITE=slurm): this job, hfjobs_train.sh and
#                            hfjobs_train_entry.sh refuse it on HF Jobs
# Before the model loads (every refusal is an exit 1 with the reason):
#   - the tree: exactly the inventory of EXPECTED_TREE_COMMIT, pinned by EXPECTED_TREE_MANIFEST_SHA256 (s4_tree); the
#     build pin EXPECTED_BUILD_ID (s4_pins)
#   - the freeze: $D/traces/freeze_ok.json hashes to EXPECTED_FREEZE_OK_SHA256 (the digest the successful freeze job
#     printed, pinned by the operator) and those same bytes carry every named check, true; post-merge digests, hits 0
#     and the read-only merge stats sidecar agree with the record; it names the pinned build and tree, the reviewed
#     list (= this tree's file), its 5 excluded ids and 541 / 536, and THIS job's Mini base (repo, revision, config /
#     index sha256: one Mini for both adapters); the corpus is read-only with exactly the recorded sha256 and rows,
#     read without following a symlink (s4_checks.py verify-freeze; a derived fallback corpus also verify-derived).
#     The record must be made by EXPECTED_FREEZE_TREE_COMMIT (default: EXPECTED_TREE_COMMIT; the anneal must pin the
#     registered S4_FREEZE_TREE_COMMIT, the tree of the ONE freeze, which is never re-run: REFREEZE is refused there)
#   - the anneal's gate (s4_checks.py verify-p1-bar-failure): exactly one <eval root>/run_*/prefit/p1_bar_failure.json
#     (the eval root results/elastic/mixed/tier1_5, or the replacement root EXPECTED_P1_BAR_EVAL_ROOT the runtime
#     printed beside the digest), read without a symlink at any component, hashes to EXPECTED_P1_BAR_FAILURE_SHA256 and is a
#     read-only record of this build's p1r64_v2 (selection = EXPECTED_PARENT_SELECTION_SHA256) below the stop-mode bar
#     on the registered cal counts (< 26/30 GSM8K or < 18/20 proc_easy), pass false; FALLBACK_FIRED alone is refused.
#     Its sha256 goes into provenance.json and selection.json
#   - the anneal's parent (s4_checks.py verify-parent), read beneath PARENT_ROOT (default: this site's output root;
#     a primary trained on HF Jobs: its accepted run directory copied back) without a symlink at any component:
#     results/elastic/s4_train/p1r64_v2/selection.json hashes to EXPECTED_PARENT_SELECTION_SHA256 and re-validates in
#     full against the p1r64_v2 checkpoints (read there under their recorded names); the provenance.json it binds
#     names p1r64_v2, this freeze record, the build, EXPECTED_FREEZE_TREE_COMMIT, this Mini and its site; the selected
#     checkpoint's adapter and config hash to the selection's digests. Those verified bytes are copied read-only into
#     $OUT/input/init_adapter/ (no symlinks), the trainer's init_adapter_from; their digests and the parent's go into
#     provenance.json, and after training both copies must be unchanged, or the attempt is quarantined. The parent's
#     lock is held shared (no p1r64_v2 job runs meanwhile)
#   - the bytes the trainer reads: exactly the verified bytes, copied into the job-private, read-only snapshot
#     $OUT/input/corpus.jsonl (its directory read-only too), with a private config $OUT/input/train_config.yaml that
#     differs from the recipe only in its dataset entry; both sha256 go into provenance.json, and after training both
#     must still be the same files (inode) with those bytes, or the attempt is quarantined
#   - the base: exactly mini_path() (INKLING_REPO / INKLING_REV, a full commit), the snapshot bank and evals load
#   - the config: this recipe, this corpus (s4_checks.py train-config)
#   - locks: one job per adapter ($OUT/.train.lock, exclusive, over training AND selection) and the freeze lock (shared:
#     no refreeze while any training runs); neither waits
# Outputs results/elastic/s4_train/$ADAPTER/: provenance.json (tree commit, build id, freeze_ok sha256, the Mini base,
# corpus path / sha256 / rows, the private snapshot and config sha256, config path / sha256, checkpoint dir), train.log,
# train_done, and selection.json (per epoch: checkpoint, eval loss / KL / CE, adapter and adapter_config sha256;
# "selected": the lowest eval KL epoch, ties to the later one, the plan's rule (the one-epoch anneal: its single
# epoch, the rule its selection states); bound to the corpus, snapshot, freeze,
# Mini base and provenance). selection.json is the acceptance marker, published LAST: after the checkpoint directories
# went read-only and provenance.json was copied into the checkpoint dir. Every later run re-validates the whole
# selection document against the recomputed epochs and refuses any disagreement.
# Resume: a resubmit (same ADAPTER, same inputs: provenance.json must match byte for byte) resumes from the newest
# complete epoch checkpoint after a trainer failure or timeout; after train_done it only re-validates the selection.
# An attempt whose evidence is incomplete (train.log could not be written) or whose inputs changed under it is
# QUARANTINED ($CKDIR.quarantined-<time>, with its log), never resumed: the next submission starts fresh. A timeout
# during the FIRST save leaves only incomplete checkpoints, which Halo's resume refuses: resubmit with RESTART_FRESH=1
# to move that attempt aside ($CKDIR.failed-<time>) and start fresh.
# Stage 3 took 1,411 s for 198 steps (541 rows) at r32; ~520 steps (~1,436 rows) is ~65 min plus load: within 3:30.
# Submit both in parallel (C, M: the reviewed work commit and its tree-manifest sha256; F: the freeze job's
# EXPECTED_FREEZE_OK_SHA256 line):
#   sbatch -J halo-el-s4-p2 --export=ALL,ADAPTER=p2r32_v2,EXPECTED_BUILD_ID=b45c170aa2e0a881,EXPECTED_TREE_COMMIT=$C,EXPECTED_TREE_MANIFEST_SHA256=$M,EXPECTED_FREEZE_OK_SHA256=$F research/elastic_loop/jobs/halo-el-s4-train.sbatch
#   sbatch -J halo-el-s4-p1 --export=ALL,ADAPTER=p1r64_v2,EXPECTED_BUILD_ID=b45c170aa2e0a881,EXPECTED_TREE_COMMIT=$C,EXPECTED_TREE_MANIFEST_SHA256=$M,EXPECTED_FREEZE_OK_SHA256=$F research/elastic_loop/jobs/halo-el-s4-train.sbatch
# HF Jobs runs this same file in the Halo image (S4_SITE=hfjobs): research/elastic_loop/jobs/hfjobs_train.md.
#SBATCH -J halo-el-s4-train
#SBATCH -p Teaching
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH -t 03:30:00
#SBATCH -o logs/%x-%j.out
set -o pipefail
case ${S4_SITE:=slurm} in
  slurm)  H=${EL_HOME:?set EL_HOME} ;;
  hfjobs) H=${S4_HOME:-} ;;
  *)      H= ;;
esac
[ -n "$H" ] || { echo "FAILED: S4_SITE=$S4_SITE (slurm, or hfjobs with S4_HOME)" >&2; exit 1; }
source "$H/setup/env.sh" || { echo "FAILED: source $H/setup/env.sh" >&2; exit 1; }
set -euo pipefail  # after env.sh, which is not written for -u
export TMPDIR=$H/tmp HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TREE=${TREE:-$H/halo-mixed}
cd "$TREE"
# s4_boot: BEFORE any file of the tree is sourced or run, authenticate the ones that run ahead of s4_tree, and this job
# file as submitted ($0), against the pinned tree manifest (outside the tree; STAGE4_RUNBOOK.md "Sync the tree"): the
# manifest's bytes = EXPECTED_TREE_MANIFEST_SHA256, each file's sha256 = the manifest's for its path. s4_tree then
# checks every other entry. Inline in every job that sources s4_common.sh (the tests keep the copies identical).
s4_boot() {  # PATH[=FILE]...: FILE (default: PATH under TREE, the cwd) holds the manifest's bytes for PATH
  local m=${TREE_MANIFEST:-$H/tree_manifests/${EXPECTED_TREE_COMMIT:-}.json} a p f h why=
  if ! [[ ${EXPECTED_TREE_COMMIT:-} =~ ^[0-9a-f]{40}$ ]]; then why="set EXPECTED_TREE_COMMIT to the reviewed 40-hex work commit TREE was synced from"
  elif ! [[ ${EXPECTED_TREE_MANIFEST_SHA256:-} =~ ^[0-9a-f]{64}$ ]]; then why="set EXPECTED_TREE_MANIFEST_SHA256 to the sha256 tree-manifest printed for $EXPECTED_TREE_COMMIT on the source side"
  elif [ ! -f "$m" ]; then why="no tree manifest $m (made from git archive $EXPECTED_TREE_COMMIT: STAGE4_RUNBOOK.md Sync the tree)"
  elif [ "$(sha256sum < "$m" | cut -d' ' -f1)" != "$EXPECTED_TREE_MANIFEST_SHA256" ]; then why="$m is not the pinned EXPECTED_TREE_MANIFEST_SHA256"
  fi
  for a in "$@"; do
    [ -z "$why" ] || break
    p=${a%%=*} f=${a#*=}
    h=$([ -f "$f" ] && [ ! -L "$f" ] && sha256sum < "$f" | cut -d' ' -f1) || h=
    grep -Fxq -e "  \"$p\": \"$h\"," -e "  \"$p\": \"$h\"" "$m" || why="$f is not $p of the pinned tree manifest: not sourced or run"
  done
  [ -z "$why" ] || { echo "FAILED: $why" >&2; exit 1; }
}
s4_boot research/elastic_loop/jobs/s4_common.sh research/elastic_loop/jobs/s4_checks.py \
  "research/elastic_loop/jobs/halo-el-s4-train.sbatch=$0"
source research/elastic_loop/jobs/s4_common.sh
LR=1e-4 EPOCHS=3 DERIVED= SRC_KEY= PARENT=
case ${ADAPTER:-} in
  p2r32_v2)  CFG=research/elastic_loop/configs/s4_pass2_r32_v2.yaml; CORPUS=$CORPUS_ALL; SRC_KEY=all
             CKDIR=$CK/elastic-s4-pass2-r32-v2; PASSES=2; RANK=32 ;;
  p1r64_v2)  CFG=research/elastic_loop/configs/s4_pass1_r64_v2.yaml; CORPUS=$CORPUS_P1; SRC_KEY=p1
             CKDIR=$CK/elastic-s4-pass1-r64-v2; PASSES=1; RANK=64 ;;
  p2r32_v2_g20)  # CONDITIONAL: NEON-adaptive-router-plan.md Step 4 kill / fallback (p2 regression on cal math + CRUX)
             [ "${FALLBACK_FIRED:-}" = p2-regression ] || die "p2r32_v2_g20 is the conditional Step-4 fallback: set FALLBACK_FIRED=p2-regression only after its gate fired"
             CFG=research/elastic_loop/configs/s4_pass2_r32_v2_g20.yaml; CORPUS=$D/traces/verified_traces_s4p_all_g20.jsonl
             SRC_KEY=all DERIVED=general20; CKDIR=$CK/elastic-s4-pass2-r32-v2-g20; PASSES=2; RANK=32 ;;
  p1r64_v2_anneal)  # CONDITIONAL: PLAN-cluster-only.md section 6 (p1 missed its bar on cal): the concise anneal
             [ "${FALLBACK_FIRED:-}" = p1-bar ] || die "p1r64_v2_anneal is the conditional p1 fallback: set FALLBACK_FIRED=p1-bar only after p1r64_v2 missed its bar on cal"
             [ "$S4_SITE" = slurm ] || die "p1r64_v2_anneal is cluster-only (S4_SITE=slurm, PLAN-cluster-only.md section 6): S4_SITE=$S4_SITE refused"
             [ -z "${REFREEZE:-}" ] || die "REFREEZE is set: the anneal trains on the ONE freeze record, which is never re-run"
             CFG=research/elastic_loop/configs/s4_pass1_r64_v2_anneal.yaml; CORPUS=$D/traces/verified_traces_s4p_p1_concise512.jsonl
             SRC_KEY=p1 DERIVED=concise PARENT=p1r64_v2 PARENT_CK=elastic-s4-pass1-r64-v2
             CKDIR=$CK/elastic-s4-pass1-r64-v2-anneal; PASSES=1; RANK=64
             LR=3e-5 EPOCHS=1 ;;
  *)         die "ADAPTER=${ADAPTER:-} (p2r32_v2 | p1r64_v2 | conditional p2r32_v2_g20 | conditional p1r64_v2_anneal)" ;;
esac
SRC=$([ "$SRC_KEY" = all ] && echo "$CORPUS_ALL" || echo "$CORPUS_P1")
OUT=$RES/s4_train/$ADAPTER
PROV=$OUT/provenance.json
SEL=$OUT/selection.json
PRIV=$OUT/input                     # the job-private inputs the trainer reads (recreated by every job)
mkdir -p "$OUT" "$TMPDIR" "$S4_LOCKS" "$D/traces"
s4_tree
[[ ${EXPECTED_FREEZE_OK_SHA256:-} =~ ^[0-9a-f]{64}$ ]] \
  || die "set EXPECTED_FREEZE_OK_SHA256 to the sha256 the successful freeze job printed (its last line)"
if [ -n "$PARENT" ]; then  # the tree that made the ONE freeze record: explicit, and the registered one
  [ "${EXPECTED_FREEZE_TREE_COMMIT:-}" = "$S4_FREEZE_TREE_COMMIT" ] \
    || die "set EXPECTED_FREEZE_TREE_COMMIT=$S4_FREEZE_TREE_COMMIT, the registered tree of the ONE freeze (got ${EXPECTED_FREEZE_TREE_COMMIT:-unset})"
else
  : "${EXPECTED_FREEZE_TREE_COMMIT:=$EXPECTED_TREE_COMMIT}"
  [ "$EXPECTED_FREEZE_TREE_COMMIT" = "$EXPECTED_TREE_COMMIT" ] \
    || die "EXPECTED_FREEZE_TREE_COMMIT differs from EXPECTED_TREE_COMMIT: only the anneal trains from a tree later than the freeze's"
fi
s4_lock "$S4_LOCKS/$ADAPTER.train.lock" -x "another $ADAPTER training job is running (train + selection)"
s4_lock "$FREEZE_LOCK" -s "the freeze is running"
P1F=
if [ -n "$PARENT" ]; then
  [[ ${EXPECTED_PARENT_SELECTION_SHA256:-} =~ ^[0-9a-f]{64}$ ]] \
    || die "set EXPECTED_PARENT_SELECTION_SHA256 to the sha256 of the $PARENT selection.json the anneal starts from"
  [[ ${EXPECTED_P1_BAR_FAILURE_SHA256:-} =~ ^[0-9a-f]{64}$ ]] \
    || die "set EXPECTED_P1_BAR_FAILURE_SHA256 to the sha256 of the p1_bar_failure.json the eval runtime wrote when $PARENT missed its bar on cal (FALLBACK_FIRED alone is no evidence)"
  s4_lock "$S4_LOCKS/$PARENT.train.lock" -s "a $PARENT training job is running"
  P1F=$($PY "$S4_CHECKS" verify-p1-bar-failure --root "$S4_OUT" --expected_sha "$EXPECTED_P1_BAR_FAILURE_SHA256" \
      --build_id "$EXPECTED_BUILD_ID" --selection_sha "$EXPECTED_PARENT_SELECTION_SHA256" \
      --eval_root "${EXPECTED_P1_BAR_EVAL_ROOT:-results/elastic/mixed/tier1_5}") \
    || die "no genuine p1-bar failure of the pinned $PARENT selection on cal (see above): the anneal runs only after it"
  echo "p1-bar failure $P1F"
  P1F_SHA=$(jget "$P1F" sha256) || die "p1-bar failure record"
fi
s4_mini
PINS=(--list "$TREE/research/elastic_loop/training_exclusions.json" --list_sha "$S4_REVIEWED_LIST_SHA"
      --build_id "$EXPECTED_BUILD_ID" --tree "$EXPECTED_FREEZE_TREE_COMMIT" --raw "$S4_RAW_S3" --kept "$S4_RETAINED_S3"
      --expected_sha "$EXPECTED_FREEZE_OK_SHA256" --stats "$CORPUS_ALL.stats.json" --mini "$MINI_JSON")

inputs() {  # [SNAPSHOT]: the freeze record and the corpus bytes, as verified now (JSON on stdout); with SNAPSHOT, the
  # verified bytes of the training corpus are also written to that new private file
  local f d fs=() ds=()
  if [ -n "${1:-}" ] && [ -z "$DERIVED" ]; then fs=(--snapshot "$1"); elif [ -n "${1:-}" ]; then ds=(--snapshot "$1"); fi
  f=$($PY "$S4_CHECKS" verify-freeze --freeze_ok "$FREEZE_OK" --key "$SRC_KEY" --corpus "$SRC" "${PINS[@]}" \
      ${fs[@]+"${fs[@]}"}) || return 1
  if [ -z "$DERIVED" ]; then echo "$f"; return 0; fi
  d=$($PY "$S4_CHECKS" verify-derived "$DERIVED" --corpus "$CORPUS" --freeze_ok_sha "$(jget "$f" freeze_ok_sha256)" \
      --source "$SRC" --source_sha "$(jget "$f" corpus_sha256)" ${ds[@]+"${ds[@]}"}) || return 1
  $PY -c "import json, sys; f, d = map(json.loads, sys.argv[1:]); print(json.dumps({**f, **d}, sort_keys=True))" "$f" "$d"
}
case $PRIV in *" "*) die "$PRIV holds a space" ;; esac
# A hard stop (wall-time kill, node failure) skips the post-train check below. Before the previous attempt's private
# inputs are cleared, a run that would RESUME its checkpoints must prove the trainer read the recorded bytes: the
# surviving private corpus snapshot and config must be regular files whose sha256 equals provenance.json's. Otherwise
# those checkpoints are quarantined (never resumed) and the next submission starts fresh.
shopt -s nullglob; PREV=("$CKDIR"/checkpoint-*); shopt -u nullglob
PRIV_KEYS=(train_corpus train_config)
[ -z "$PARENT" ] || PRIV_KEYS+=(init_adapter_model init_adapter_config)
if [ ${#PREV[@]} -gt 0 ] && [ -f "$PROV" ] && [ ! -e "$SEL" ] && [ ! -e "$OUT/train_done" ]; then
  OLD_PROV=$(cat "$PROV") || die "cannot read $PROV"
  STALE=""
  for k in "${PRIV_KEYS[@]}"; do
    f=$(jget "$OLD_PROV" "$k" 2>/dev/null) || f=""
    want=$(jget "$OLD_PROV" "${k}_sha256" 2>/dev/null) || want=""
    # read beneath the job's root: a link at any component below it (not only the leaf) counts as stale
    if [ -z "$f" ] || [ -z "$want" ] \
        || [ "$($PY "$S4_CHECKS" sha-beneath --root "$S4_OUT" "$f" 2>/dev/null)" != "$want" ]; then
      STALE="$STALE $k"
    fi
  done
  if [ -n "$STALE" ]; then
    Q=$CKDIR.quarantined-$(date -u +%Y%m%dT%H%M%SZ)
    chmod -R u+w "$CKDIR" 2>/dev/null || true
    mv "$CKDIR" "$Q" || die "the interrupted attempt's private inputs ($STALE ) do not match $PROV; and cannot quarantine $CKDIR"
    if [ -f "$OUT/train.log" ]; then mv "$OUT/train.log" "$Q.train.log" || die "cannot quarantine $OUT/train.log"; fi
    die "the interrupted attempt's private inputs ($STALE ) are missing or differ from $PROV: its checkpoints are quarantined in $Q (resubmit to start fresh)"
  fi
fi
if [ -e "$PRIV" ]; then chmod -R u+w "$PRIV" && rm -rf "$PRIV" || die "cannot clear $PRIV"; fi
mkdir -m 700 "$PRIV" || die "cannot create $PRIV"
IN=$(inputs "$PRIV/corpus.jsonl") || die "$CORPUS is not the frozen, checked corpus (run halo-el-s4-freeze.sbatch; see above)"
echo "inputs $IN"
FREEZE_OK_SHA=$(jget "$IN" freeze_ok_sha256)
CORPUS_SHA=$(jget "$IN" corpus_sha256)
CORPUS_ROWS=$(jget "$IN" corpus_rows)
TRAIN_CORPUS=$(jget "$IN" train_corpus)
TRAIN_CORPUS_SHA=$(jget "$IN" train_corpus_sha256)
TRAIN_CORPUS_ID=$(jget "$IN" train_corpus_id)
DERIVED_SHA=$([ -n "$DERIVED" ] && jget "$IN" derived_record_sha256 || echo none)
MINI_ID=$($PY -c "import json, sys; m = json.loads(sys.argv[1]); print(json.dumps({k: m[k] for k in ('repo', 'revision', 'config_sha256', 'index_sha256')}, sort_keys=True))" "$MINI_JSON") || die "mini record"
CFG_JSON=$($PY "$S4_CHECKS" train-config "$CFG" "$CORPUS" "$CKDIR" "$PASSES" "$RANK" "$LR" "$EPOCHS" \
  --train_corpus "$TRAIN_CORPUS" --private_out "$PRIV/train_config.yaml") || die "$CFG is not the $ADAPTER recipe on $CORPUS"
INIT=() PARENT_PROV=() SEL_P1F=()
if [ -n "$PARENT" ]; then  # authenticated BEFORE anything loads it; the trainer reads only the private copy
  PJ=$($PY "$S4_CHECKS" verify-parent --root "${PARENT_ROOT:-$S4_OUT}" --adapter "$PARENT" --checkpoint_name "$PARENT_CK" \
      --expected_sha "$EXPECTED_PARENT_SELECTION_SHA256" --freeze_ok_sha "$FREEZE_OK_SHA" --build_id "$EXPECTED_BUILD_ID" \
      --freeze_tree "$EXPECTED_FREEZE_TREE_COMMIT" --mini "$MINI_JSON" --out_root "$S4_OUT" \
      --copy_to "${PRIV#"$S4_OUT"/}/init_adapter") \
    || die "the $PARENT selection the anneal starts from does not authenticate (see above)"
  echo "parent $PJ"
  [ "$(jget "$PJ" selection_sha256)" = "$(jget "$P1F" selection_sha256)" ] \
    || die "the p1-bar failure names another $PARENT selection than the authenticated parent"
  INIT_MODEL=$(jget "$PJ" init_adapter_model) || die "parent record"
  INIT_MODEL_ID=$(jget "$PJ" init_adapter_model_id) || die "parent record"
  INIT_MODEL_SHA=$(jget "$PJ" adapter_sha256) || die "parent record"
  INIT_CFG=$(jget "$PJ" init_adapter_config) || die "parent record"
  INIT_CFG_ID=$(jget "$PJ" init_adapter_config_id) || die "parent record"
  INIT_CFG_SHA=$(jget "$PJ" adapter_config_sha256) || die "parent record"
  INIT_DIR=$(jget "$PJ" init_adapter_dir) || die "parent record"
  INIT=(--init_adapter_from="$INIT_DIR")
  PARENT_PROV=(parent="@$($PY -c "import json, sys; p = json.loads(sys.argv[1]); print(json.dumps({k: p[k] for k in ('adapter', 'selection', 'selection_sha256', 'provenance_sha256', 'checkpoint', 'epoch', 'adapter_sha256', 'adapter_config_sha256')}, sort_keys=True))" "$PJ")" \
    freeze_tree_commit="$EXPECTED_FREEZE_TREE_COMMIT" init_adapter_model="$INIT_MODEL" \
    init_adapter_model_sha256="$INIT_MODEL_SHA" init_adapter_config="$INIT_CFG" init_adapter_config_sha256="$INIT_CFG_SHA" \
    p1_bar_failure="@$($PY -c "import json, sys; p = json.loads(sys.argv[1]); print(json.dumps({k: p[k] for k in ('record', 'sha256', 'run', 'bank_pin_sha256')}, sort_keys=True))" "$P1F")") \
    || die "parent record"
  SEL_P1F=(--p1_bar_failure_sha "$P1F_SHA")
fi
chmod 500 "$PRIV" || die "chmod a-w $PRIV"   # no rename-replacement inside it during the job
echo "config $CFG_JSON"
TRAIN_CFG=$(jget "$CFG_JSON" train_config)
TRAIN_CFG_SHA=$(jget "$CFG_JSON" train_config_sha256)
TRAIN_CFG_ID=$(jget "$CFG_JSON" train_config_id)

NEW_PROV=$($PY "$S4_CHECKS" provenance adapter="$ADAPTER" config="$CFG" config_sha256="$(jget "$CFG_JSON" config_sha256)" \
  corpus="$CORPUS" corpus_sha256="$CORPUS_SHA" corpus_rows="$CORPUS_ROWS" derived_record_sha256="$DERIVED_SHA" \
  train_corpus="$TRAIN_CORPUS" train_corpus_sha256="$TRAIN_CORPUS_SHA" train_config="$TRAIN_CFG" \
  train_config_sha256="$TRAIN_CFG_SHA" \
  freeze_ok="$FREEZE_OK" freeze_ok_sha256="$FREEZE_OK_SHA" build_id="$EXPECTED_BUILD_ID" checkpoint_dir="$CKDIR" \
  mini="@$MINI_JSON" tree="$TREE" tree_commit="$EXPECTED_TREE_COMMIT" \
  tree_manifest_sha256="$EXPECTED_TREE_MANIFEST_SHA256" site="$S4_SITE" seed=42 max_length=2048 \
  epochs="$EPOCHS" learning_rate="$LR" ${PARENT_PROV[@]+"${PARENT_PROV[@]}"}) || die "provenance"
if [ -f "$PROV" ]; then
  [ "$NEW_PROV" = "$(cat "$PROV")" ] || { diff <(echo "$NEW_PROV") "$PROV" || true
    die "$PROV differs: not a resume of the same run (new CKDIR / OUT needed)"; }
else
  shopt -s nullglob; OLD=("$CKDIR"/checkpoint-*); shopt -u nullglob
  [ ${#OLD[@]} -eq 0 ] || die "$CKDIR holds checkpoints of a run without provenance"
  [ ! -e "$SEL" ] && [ ! -e "$OUT/train_done" ] || die "$OUT holds a selection / train_done without provenance"
  printf '%s\n' "$NEW_PROV" > "$PROV.tmp" && mv -f "$PROV.tmp" "$PROV" || die "cannot write $PROV"
fi
PROV_SHA=$(sha_of "$PROV")
echo "$NEW_PROV"
nvidia-smi -L || die "no GPU"
free -g | sed -n 1,2p

quarantine() {  # REASON: this attempt's checkpoints and log can never be resumed or selected
  local q=$CKDIR.quarantined-$(date -u +%Y%m%dT%H%M%SZ)
  if [ -e "$CKDIR" ]; then chmod -R u+w "$CKDIR" 2>/dev/null; mv "$CKDIR" "$q" || die "$1; and cannot quarantine $CKDIR"; fi
  if [ -f "$OUT/train.log" ]; then mv "$OUT/train.log" "$q.train.log" || die "$1; and cannot quarantine train.log"; fi
  die "$1: the attempt is quarantined in $q (resubmit to start fresh)"
}

if [ -f "$SEL" ]; then
  echo "[$(ts)] $ADAPTER: selection exists, re-validating it against the checkpoints"
elif [ -f "$OUT/train_done" ]; then
  echo "[$(ts)] $ADAPTER already trained ($OUT/train_done): selection only"
else
  shopt -s nullglob; STEPS=("$CKDIR"/checkpoint-*); shopt -u nullglob
  COMPLETE=0
  for s in ${STEPS[@]+"${STEPS[@]}"}; do
    if [ -f "$s/trainer_state.json" ]; then COMPLETE=$((COMPLETE + 1)); fi
  done
  RESUME=()
  if [ ${#STEPS[@]} -gt 0 ] && [ "$COMPLETE" -eq 0 ]; then
    [ "${RESTART_FRESH:-0}" = 1 ] || die "$CKDIR holds only incomplete checkpoints (a timeout during the first save); Halo's resume refuses them. Resubmit with RESTART_FRESH=1 to move this attempt aside and start fresh"
    KEEP=$CKDIR.failed-$(date -u +%Y%m%dT%H%M%SZ)
    mv "$CKDIR" "$KEEP" || die "cannot move $CKDIR aside"
    if [ -f "$OUT/train.log" ]; then mv "$OUT/train.log" "$KEEP.train.log" || die "cannot move $OUT/train.log aside"; fi
    echo "[$(ts)] RESTART_FRESH: the failed first attempt is kept in $KEEP"
  elif [ "$COMPLETE" -gt 0 ]; then
    RESUME=(--resume_from_checkpoint=true)
  fi
  EXTRA=()
  if [ "$S4_SITE" = hfjobs ]; then EXTRA=(--report_to=none); fi
  echo "[$(ts)] train $ADAPTER: $TRAIN_CFG (= $CFG on $TRAIN_CORPUS) -> $CKDIR ${INIT[*]:-} ${RESUME[*]:-(fresh)} ${EXTRA[*]:-}"
  set +e
  $PY -u scripts/training/distillation/inkling2_pass_distill.py "$TRAIN_CFG" \
    --model_name_or_path="$SNAP" --seed=42 --max_length=2048 --verify_labels=true --verify_teacher_parity=true \
    --output_dir="$CKDIR" ${INIT[@]+"${INIT[@]}"} ${RESUME[@]+"${RESUME[@]}"} ${EXTRA[@]+"${EXTRA[@]}"} 2>&1 \
    | tee -a "$OUT/train.log"
  RCS=("${PIPESTATUS[@]}")
  set -e
  echo "[$(ts)] train $ADAPTER exit ${RCS[0]} (log ${RCS[1]})"
  [ "${RCS[1]}" -eq 0 ] || quarantine "tee could not write $OUT/train.log (exit ${RCS[1]}): the training evidence is incomplete"
  $PY "$S4_CHECKS" verify-snapshot --root "$S4_OUT" "$TRAIN_CORPUS" "$TRAIN_CORPUS_SHA" "$TRAIN_CORPUS_ID" >/dev/null \
    || quarantine "the private corpus snapshot changed during training"
  $PY "$S4_CHECKS" verify-snapshot --root "$S4_OUT" "$TRAIN_CFG" "$TRAIN_CFG_SHA" "$TRAIN_CFG_ID" >/dev/null \
    || quarantine "the private training config changed during training"
  if [ -n "$PARENT" ]; then
    $PY "$S4_CHECKS" verify-snapshot --root "$S4_OUT" "$INIT_MODEL" "$INIT_MODEL_SHA" "$INIT_MODEL_ID" >/dev/null \
      && $PY "$S4_CHECKS" verify-snapshot --root "$S4_OUT" "$INIT_CFG" "$INIT_CFG_SHA" "$INIT_CFG_ID" >/dev/null \
      || quarantine "the private copy of the $PARENT adapter changed during training"
  fi
  NOW=$(inputs) && [ "$(jget "$NOW" freeze_ok_sha256) $(jget "$NOW" corpus_sha256)" = "$FREEZE_OK_SHA $CORPUS_SHA" ] \
    || quarantine "the freeze record or corpus changed during training"
  [ "${RCS[0]}" -eq 0 ] || die "training exit ${RCS[0]} (resubmit to resume from the newest complete epoch checkpoint)"
  date -u +%FT%TZ > "$OUT/train_done.tmp" && mv -f "$OUT/train_done.tmp" "$OUT/train_done" || die "cannot write train_done"
fi

# the checkpoints go read-only and carry their provenance; only then the selection (the acceptance marker) is
# published: the lowest eval KL of the saved epochs, written once, fully re-validated on every later run
chmod -R a-w "$CKDIR"/checkpoint-* || die "chmod a-w of the checkpoints"
if [ -e "$CKDIR/s4_provenance.json" ]; then
  cmp -s "$PROV" "$CKDIR/s4_provenance.json" || die "$CKDIR/s4_provenance.json is not $PROV"
else
  cp "$PROV" "$CKDIR/s4_provenance.json" && chmod a-w "$CKDIR/s4_provenance.json" || die "cannot copy $PROV into $CKDIR"
fi
$PY "$S4_CHECKS" select "$CKDIR" "$SEL" "$EPOCHS" --corpus_sha "$CORPUS_SHA" --freeze_ok_sha "$FREEZE_OK_SHA" \
  --provenance_sha "$PROV_SHA" --train_corpus_sha "$TRAIN_CORPUS_SHA" --mini "$MINI_ID" ${SEL_P1F[@]+"${SEL_P1F[@]}"} \
  >/dev/null || die "epoch selection"
echo "[$(ts)] $ADAPTER done: selected $(jget "$(cat "$SEL")" selected) sha256 $(jget "$(cat "$SEL")" selected_sha256)"
echo "[$(ts)] $ADAPTER selection.json sha256 $(sha_of "$SEL")"  # the eval handoff's --selection_sha256
