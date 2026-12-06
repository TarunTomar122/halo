#!/bin/bash
# Upload the evaluation's inputs to a PRIVATE Hugging Face dataset repo and pin them (RUNBOOK.md step 1):
#   adapter/p2r32_v2/adapter_model.safetensors, adapter/p2r32_v2/adapter_config.json   the 2-pass LoRA (pinned sha256)
#   data/test_300.jsonl                                                                 the sealed test (pinned sha256)
#   code/tree-<TREE_COMMIT>.tar                                                         git archive of the code the job runs
# Order: check the local bytes against the pins -> create the repo with --private (or find it) -> REFUSE unless the Hub
# says it is private -> upload -> verify every file at the new revision against the Hub's digests and check the repo
# is still private -> print INPUTS_REV and write state/inputs.json (gitignored), which launch.sh reads.
# Nothing is printed of the test file but its digest and row count. The token is never read here (common.sh).
#
# KIND=specgate (router_v2/spec_gate.py, launch.sh specgate ...) stages instead, with no test file:
#   adapter/p2r32_v2/*, adapter/p1r64_v2/* (the 1-pass LoRA, pinned sha256), data/cal_a1_mini3.jsonl (the deduped cal
#   records, pinned sha256; build it with router_v2/cal_records.py), code/tree-<TREE_COMMIT>.tar
# and writes state/inputs_specgate.json. Files already in the repo (the test, an older tree) are left as they are.
#
# env  INPUTS_REPO=<owner>/<private dataset>  (required)
#      TEST_FILE=<local copy of $H/data/elastic_loop/subsets/b45c170aa2e0a881/tier1_5/test_300.jsonl>  (required)
#      KIND (default eval | specgate | specdec)   CAL_FILE (specgate / specdec: the deduped cal records)
#      CAL_DATA, IDS_FILE (specdec: cal_mixed_360.jsonl and the fresh set calB_ids.txt, both pinned sha256)
#      P1_DIR (specgate; default $HOME/elastic-loop-weights/loop1_p1r64_v2_anneal)
#      ADAPTER_DIR (default $HOME/elastic-loop-weights/loop2_p2r32_v2_g20)
#      TREE_COMMIT (default HEAD: a COMMITTED tree holding research/elastic_loop/hfeval/job_entry.sh)
#      STATE (default research/elastic_loop/hfeval/state/inputs.json; KIND=specgate: state/inputs_specgate.json)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
REPO_ROOT=$(git -C "$HERE" rev-parse --show-toplevel) || die "run from the halo-private checkout"
INPUTS_REPO=${INPUTS_REPO:-}
check_repo_id "$INPUTS_REPO" INPUTS_REPO
KIND=${KIND:-eval}
case $KIND in
  eval) [ -n "${TEST_FILE:-}" ] || die "TEST_FILE: the local copy of tier1_5/test_300.jsonl"
        STATE=${STATE:-$HERE/state/inputs.json} ;;
  specgate) [ -z "${TEST_FILE:-}" ] || die "KIND=specgate uploads no test file: unset TEST_FILE"
        [ -n "${CAL_FILE:-}" ] || die "CAL_FILE: the deduped cal records (router_v2/cal_records.py)"
        P1_DIR=${P1_DIR:-$HOME/elastic-loop-weights/loop1_p1r64_v2_anneal}
        STATE=${STATE:-$HERE/state/inputs_specgate.json} ;;
  specdec) [ -z "${TEST_FILE:-}" ] || die "KIND=specdec uploads no test file: unset TEST_FILE"
        [ -n "${CAL_FILE:-}" ] || die "CAL_FILE: the deduped cal records (router_v2/cal_records.py)"
        [ -n "${CAL_DATA:-}" ] || die "CAL_DATA: the cal item rows (cal_mixed_360.jsonl)"
        [ -n "${IDS_FILE:-}" ] || die "IDS_FILE: the fresh set's ids (calB_ids.txt)"
        P1_DIR=${P1_DIR:-$HOME/elastic-loop-weights/loop1_p1r64_v2_anneal}
        STATE=${STATE:-$HERE/state/inputs_specdec.json} ;;
  *) die "KIND=$KIND (eval | specgate | specdec)" ;;
esac
ADAPTER_DIR=${ADAPTER_DIR:-$HOME/elastic-loop-weights/loop2_p2r32_v2_g20}
TREE_COMMIT=$(git -C "$REPO_ROOT" rev-parse --verify "${TREE_COMMIT:-HEAD}^{commit}") || die "TREE_COMMIT is not a commit"
git -C "$REPO_ROOT" cat-file -e "$TREE_COMMIT:research/elastic_loop/hfeval/job_entry.sh" 2>/dev/null \
  || die "$TREE_COMMIT has no research/elastic_loop/hfeval/job_entry.sh: commit the launcher first"
if [ "$TREE_COMMIT" = "$(git -C "$REPO_ROOT" rev-parse HEAD)" ] && [ -n "$(git -C "$REPO_ROOT" status --porcelain --untracked-files=no)" ]; then
  echo "note: the checkout has uncommitted changes; the job runs the COMMITTED tree $TREE_COMMIT, not them" >&2
fi

echo "== 1. local inputs against the pins ($KIND)"
if [ "$KIND" = specdec ]; then
  pyl check-local-specdec --adapter_dir "$ADAPTER_DIR" --p1_dir "$P1_DIR" --cal_file "$CAL_FILE" --cal_data "$CAL_DATA" \
    --ids_file "$IDS_FILE"
elif [ "$KIND" = specgate ]; then
  pyl check-local-specgate --adapter_dir "$ADAPTER_DIR" --p1_dir "$P1_DIR" --cal_file "$CAL_FILE"
else
  pyl check-local --adapter_dir "$ADAPTER_DIR" --test_file "$TEST_FILE"
fi

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/hfeval-inputs.XXXXXX")  # holds a copy of the sealed test: removed on exit
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/adapter/p2r32_v2" "$STAGE/data" "$STAGE/code"
cp "$ADAPTER_DIR/adapter_model.safetensors" "$ADAPTER_DIR/adapter_config.json" "$STAGE/adapter/p2r32_v2/"
git -C "$REPO_ROOT" archive --format=tar -o "$STAGE/code/tree-$TREE_COMMIT.tar" "$TREE_COMMIT"
if [ "$KIND" = specgate ] || [ "$KIND" = specdec ]; then
  mkdir -p "$STAGE/adapter/p1r64_v2"
  cp "$P1_DIR/adapter_model.safetensors" "$P1_DIR/adapter_config.json" "$STAGE/adapter/p1r64_v2/"
  cp "$CAL_FILE" "$STAGE/data/cal_a1_mini3.jsonl"
  pyl check-local-specgate --adapter_dir "$STAGE/adapter/p2r32_v2" --p1_dir "$STAGE/adapter/p1r64_v2" \
    --cal_file "$STAGE/data/cal_a1_mini3.jsonl" > /dev/null
  MSG="hfeval $KIND inputs: adapters p2r32_v2 + p1r64_v2, cal_a1_mini3, tree ${TREE_COMMIT:0:12}"
  if [ "$KIND" = specdec ]; then
    cp "$CAL_DATA" "$STAGE/data/cal_mixed_360.jsonl"
    cp "$IDS_FILE" "$STAGE/data/calB_ids.txt"
    pyl check-local-specdec --adapter_dir "$STAGE/adapter/p2r32_v2" --p1_dir "$STAGE/adapter/p1r64_v2" \
      --cal_file "$STAGE/data/cal_a1_mini3.jsonl" --cal_data "$STAGE/data/cal_mixed_360.jsonl" \
      --ids_file "$STAGE/data/calB_ids.txt" > /dev/null
    MSG="$MSG, cal_mixed_360, calB_ids"
  fi
else
  cp "$TEST_FILE" "$STAGE/data/test_300.jsonl"
  pyl check-local --adapter_dir "$STAGE/adapter/p2r32_v2" --test_file "$STAGE/data/test_300.jsonl" > /dev/null
  MSG="hfeval inputs: adapter p2r32_v2, test_300, tree ${TREE_COMMIT:0:12}"
fi

echo "== 2. the private dataset repo $INPUTS_REPO"
hf repos create "$INPUTS_REPO" --repo-type dataset --private --exist-ok > /dev/null
pyh check-private "dataset:$INPUTS_REPO"   # refuses (exit 1) before any upload unless the Hub says private

echo "== 3. upload (tree $TREE_COMMIT)"
hf upload "$INPUTS_REPO" "$STAGE" . --repo-type dataset \
  --commit-message "$MSG" > /dev/null

echo "== 4. verify at the new revision"
pyh verify-upload --repo "$INPUTS_REPO" --stage "$STAGE" --tree_commit "$TREE_COMMIT" --state "$STATE"
echo "state: $STATE (launch.sh reads it)"
