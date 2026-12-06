#!/bin/bash
# Elastic-Loop Step 3 freeze (CPU, NEON-adaptive-router-plan.md Section 5 Step 3): the Stage-4+ training corpus and its
# p1 subset, exactly the merge + independent check documented in halo-el-gen-expansion.sbatch, then the freeze evidence.
#   1. inkling2_elastic_eval.py --mode merge_traces --shuffle_seed 42 --allow_shortfall: the frozen Stage-3 file
#      (541 raw rows; the build's own authenticated training-exclusion snapshot drops its 5 listed rows -> 536), both
#      general shards, both expansion shards (every row replayed from its journal through the current grader, at the
#      build's quotas), every dev_/cal_/test_ split and general_eval_*.jsonl refused by id and prompt
#      -> $D/traces/verified_traces_s4p_all.jsonl (+ .stats.json) and the <= 1,024-token p1 subset
#      $D/traces/verified_traces_s4p_p1.jsonl (the trainer's max_length stays 2048).
#   2. prepare_general_traces_data.py --check_merged (+ --check_p1): exit 1 on any hit, any missing / extra / substituted
#      row, a p1 file that is not the subset; writes post_merge into $D/general/decontam_report.json.
#   3. The evidence (s4_checks.py freeze-evidence): the corpus and p1 sha256 of the bytes on disk = the merge stats' =
#      the post-merge record's, rows, post_merge.pass, the list sha256 = the reviewed 877940717d9b... = this tree's
#      research/elastic_loop/training_exclusions.json, raw / retained Stage-3 rows 541 -> 536, excluded Stage-3 ids =
#      the list's, the build id = EXPECTED_BUILD_ID, and the Mini base (INKLING_REPO / INKLING_REV, mini_path(): the p1
#      subset's tokenizer) the project's revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9 (s4_checks.py MINI_REVISION,
#      PLAN.md section 1; s4_mini refuses another before anything is merged, and no record or pin is issued for it).
#   4. Only then: the corpus, p1 and stats files go read-only, and ONE record, $D/traces/freeze_ok.json (build id, tree
#      commit, the Mini base: repo, revision, config.json / index sha256, list sha256, excluded ids, 541 / 536, corpus
#      and p1 sha256 and rows, the stats sha256, post_merge pass, every check), is published read-only by an atomic
#      rename. The job's last line prints EXPECTED_FREEZE_OK_SHA256=<its sha256>: the operator pins that value for both
#      training jobs, which refuse any other record. A failed or interrupted freeze leaves no freeze_ok.json (an exit
#      trap withdraws a record this job published before it failed): a refreeze deletes the old record first.
#   Refuses to replace an existing frozen corpus (training may already have read it) unless REFREEZE=1, and refuses to
#   run at all while a training job holds the freeze lock ($D/traces/.s4_freeze.lock, shared by every train job).
#   env  EXPECTED_BUILD_ID (required: b45c170aa2e0a881)  EXPECTED_TREE_COMMIT, EXPECTED_TREE_MANIFEST_SHA256 (required:
#        the reviewed work commit and its tree manifest)  TREE (default ~/halo-inkling/halo-mixed)
#        ALLOW_MISSING (default gpqa; empty: require it)  REFREEZE=1
# Submit: sbatch --export=ALL,EXPECTED_BUILD_ID=b45c170aa2e0a881,EXPECTED_TREE_COMMIT=<sha>,EXPECTED_TREE_MANIFEST_SHA256=<sha> research/elastic_loop/jobs/halo-el-s4-freeze.sbatch
#SBATCH -J halo-el-s4-freeze
#SBATCH -p Teaching
#SBATCH --mem=64G
#SBATCH -c 8
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
set -o pipefail
H=${EL_HOME:?set EL_HOME}
source "$H/setup/env.sh" || { echo "FAILED: source $H/setup/env.sh" >&2; exit 1; }
set -euo pipefail  # after env.sh, which is not written for -u
export TMPDIR=$H/tmp HF_HUB_OFFLINE=1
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
  "research/elastic_loop/jobs/halo-el-s4-freeze.sbatch=$0"
source research/elastic_loop/jobs/s4_common.sh
[ "$S4_SITE" = slurm ] || die "the freeze runs on the cluster only (S4_SITE=$S4_SITE)"
S3=$D/traces/verified_traces_s3.jsonl
GS=("$D/traces_general/verified_traces_general0.jsonl" "$D/traces_general/verified_traces_general1.jsonl")
XSS=("$D/traces_expansion/verified_traces_expansion0.jsonl" "$D/traces_expansion/verified_traces_expansion1.jsonl")
G=$(IFS=,; echo "${GS[*]}")
XS=$(IFS=,; echo "${XSS[*]}")
LIST=$TREE/research/elastic_loop/training_exclusions.json
ALLOW_MISSING=${ALLOW_MISSING-gpqa}

s4_tree
s4_graders
s4_build cal_mixed_360.jsonl 360
s4_mini   # the ONE Mini base of Stage 4: recorded in freeze_ok.json, required of both training jobs
[ "$(sha_of "$LIST")" = "$S4_REVIEWED_LIST_SHA" ] || die "$LIST is not the reviewed list $S4_REVIEWED_LIST_SHA"
for f in "$S3" "$S3.stats.json" "${GS[@]}" "${XSS[@]}" "$D/general/manifest_general.json" "$X/manifest_expansion.json"; do
  [ -s "$f" ] || die "missing input $f"
done
case $G$XS in *" "*) die "an input path holds a space: $G $XS" ;; esac  # the comma lists below cannot carry one

s4_lock "$FREEZE_LOCK" -x "a training job reads the frozen corpus; the freeze waits for it"
if [ -e "$FREEZE_OK" ] || [ -e "$CORPUS_ALL" ] || [ -e "$CORPUS_P1" ]; then
  [ "${REFREEZE:-0}" = 1 ] || die "$FREEZE_OK / $CORPUS_ALL / $CORPUS_P1 exist: already frozen (REFREEZE=1 to replace; retrain after)"
  echo "[$(ts)] REFREEZE: withdrawing $FREEZE_OK, then replacing corpus $( [ -f "$CORPUS_ALL" ] && sha_of "$CORPUS_ALL" || echo none)"
  rm -f "$FREEZE_OK"  # first: from here until the new record, training refuses
  rm -f "$CORPUS_ALL" "$CORPUS_P1" "$CORPUS_ALL.stats.json"
fi
# from here on no record exists; any record present at a failed exit is this job's, and is withdrawn
FREEZE_DONE=0
trap '[ "$FREEZE_DONE" = 1 ] || rm -f "$FREEZE_OK"' EXIT
# every dev_ / cal_ / test_ split (Stage 1-3 splits in $D, the mixed build's in $X, incl. the VarLoop 280 subset) and
# every general_eval_*.jsonl: their ids and normalized prompts are refused in the corpus
shopt -s nullglob
EVALS=("$D"/{dev,cal,test}_*.jsonl "$X"/{dev,cal,test}_*.jsonl "$D"/general/general_eval_*.jsonl)
shopt -u nullglob
listed() { local e; for e in "${EVALS[@]}"; do [ "$e" = "$1" ] && return 0; done; return 1; }
for need in "$X/cal_mixed_360.jsonl" "$X/dev_mixed_160.jsonl" "$X/test_mixed_680.jsonl" \
            "$D/general/general_eval_ifeval_100.jsonl" "$D/general/general_eval_mmlu_pro_100.jsonl" \
            "$D/general/general_eval_bfcl_v3_64.jsonl"; do
  listed "$need" || die "eval file $need missing"
done
EVAL_FILES=$(IFS=,; echo "${EVALS[*]}")
case $EVAL_FILES in *" "*) die "an eval file path holds a space" ;; esac
echo "[$(ts)] eval files refused (${#EVALS[@]}):"
printf '  %s\n' "${EVALS[@]}"
sha256sum "$S3" "${GS[@]}" "${XSS[@]}" "$X/manifest_expansion.json" "$X/manifest_mixed.json"

echo "[$(ts)] merge_traces -> $CORPUS_ALL (+ p1 $CORPUS_P1)"
$PY -u scripts/benchmarks/inkling2_elastic_eval.py --mode merge_traces --shuffle_seed 42 --allow_shortfall \
  --traces_files "$S3,$G" --s3_traces "$S3" \
  --quota_manifest "$D/general/manifest_general.json" \
  --expansion_manifest "$X/manifest_expansion.json" --expansion_shards "$XS" \
  --eval_files "$EVAL_FILES" \
  --out "$CORPUS_ALL" --p1_out "$CORPUS_P1" || die "merge_traces refused (see above)"

echo "[$(ts)] check_merged $CORPUS_ALL (+ check_p1)"
$PY -u scripts/benchmarks/prepare_general_traces_data.py --out_dir "$D/general" --elastic_dir "$D" --s3_traces "$S3" \
  ${ALLOW_MISSING:+--allow_missing "$ALLOW_MISSING"} --allow_shortfall \
  --check_merged "$CORPUS_ALL" --general_shards "$G" \
  --expansion_manifest "$X/manifest_expansion.json" --expansion_shards "$XS" \
  --check_p1 "$CORPUS_P1" || die "check_merged did not pass (post_merge in $D/general/decontam_report.json)"

echo "[$(ts)] freeze evidence"
chmod a-w "$CORPUS_ALL" "$CORPUS_P1" "$CORPUS_ALL.stats.json" || die "chmod a-w of the corpus files"
# the evidence reads the read-only bytes; it writes freeze_ok.json (read-only, atomic rename) only if every check holds
$PY "$S4_CHECKS" freeze-evidence --corpus "$CORPUS_ALL" --p1 "$CORPUS_P1" --report "$D/general/decontam_report.json" \
  --out "$FREEZE_OK" --list "$LIST" --list_sha "$S4_REVIEWED_LIST_SHA" --build_id "$EXPECTED_BUILD_ID" \
  --tree "$EXPECTED_TREE_COMMIT" --raw "$S4_RAW_S3" --kept "$S4_RETAINED_S3" --mini "$MINI_JSON" \
  || die "the freeze evidence does not hold"
[ -f "$FREEZE_OK" ] && [ ! -w "$FREEZE_OK" ] || die "$FREEZE_OK was not published read-only"
FREEZE_SHA=$(sha_of "$FREEZE_OK") || die "cannot hash $FREEZE_OK"
echo "[$(ts)] FROZEN: $(sha_of "$CORPUS_ALL")  $CORPUS_ALL"
echo "[$(ts)] FROZEN: $(sha_of "$CORPUS_P1")  $CORPUS_P1"
echo "[$(ts)] FREEZE_OK: $FREEZE_SHA  $FREEZE_OK"
FREEZE_DONE=1
echo "EXPECTED_FREEZE_OK_SHA256=$FREEZE_SHA   # pin this for both training jobs (STAGE4_RUNBOOK.md step 2)"
