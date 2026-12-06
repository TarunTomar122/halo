#!/bin/bash
# Download a run's outputs from the PRIVATE output bucket, verify them and merge the windows (RUNBOOK.md step 4):
#   fetch.sh RUN_ID
# A RUN_ID starting with specgate- (launch.sh specgate ...) goes to research/elastic_loop/router_v2/runs/<RUN_ID>/
# (gitignored) instead, and is verified against each window's outputs.json (hfeval.py verify-specgate): no merge.
# A RUN_ID starting with specdec- goes there too (hfeval.py verify-specdec: every shard against its outputs.json, one
# fingerprint); merge the shards with router_v2/specdec_smoke.py merge (the command is printed).
# -> research/elastic_loop/hfeval/runs/<RUN_ID>/ (gitignored): <arm>/wSSS-EEE/ as the jobs wrote them, then
#    merged/<arm>.records.jsonl (windows in row order, journal order within) and merged/merge.json (per window: records,
#    completeness, exit codes, timing, router-features file and sha256; per arm: gaps, merged sha256).
# Every window's files must match the outputs.json the job wrote last (a window still running, or killed before its final
# sync, fails here: relaunch it with the same RUN_ID). Overlapping windows and repeated ids are refused. With TEST_FILE
# (the local copy of test_300.jsonl, sha256-checked) each window's record ids must be its rows' ids, in order; only
# counts are printed. Exit 3 while any arm is incomplete.
# env  OUT_BUCKET=<owner>/<private bucket> (required)   TEST_FILE (optional)   N (rows to cover; default 300, 4 for a pilot)
#      PRICE (USD per H200 hour for the usage report, default 5)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
[ $# -eq 1 ] || die "usage: fetch.sh RUN_ID"
RUN_ID=$1
[[ $RUN_ID =~ ^[A-Za-z0-9_-]{1,64}$ ]] || die "RUN_ID=$RUN_ID"
OUT_BUCKET=${OUT_BUCKET:-}
check_repo_id "$OUT_BUCKET" OUT_BUCKET
DEST=$HERE/runs/$RUN_ID
[[ $RUN_ID != specgate-* && $RUN_ID != specdec-* ]] || DEST=$(cd "$HERE/.." && pwd)/router_v2/runs/$RUN_ID
pyh check-private "bucket:$OUT_BUCKET"
mkdir -p "$DEST"
echo "== hf://buckets/$OUT_BUCKET/hfeval/$RUN_ID -> $DEST"
hf buckets sync "hf://buckets/$OUT_BUCKET/hfeval/$RUN_ID" "$DEST" > /dev/null
if [[ $RUN_ID == specgate-* ]]; then
  echo "== verify (specgate)"
  pyl verify-specgate "$DEST"
  exit $?
fi
if [[ $RUN_ID == specdec-* ]]; then
  echo "== verify (specdec)"
  rc=0
  pyl verify-specdec "$DEST" || rc=$?
  echo "merge (fresh set): python3 research/elastic_loop/router_v2/specdec_smoke.py merge --ids ~/hfeval-private/calB_ids.txt \\"
  echo "  --data ~/hfeval-private/cal_mixed_360.jsonl --out $DEST/merged $DEST/specdec/s*/specdec"
  echo "merge (stored-record cal): ... merge --records ~/hfeval-private/cal_a1_mini3.jsonl --out $DEST/merged $DEST/specdec/s*/specdec"
  exit $rc
fi
ARGS=()
[ -z "${TEST_FILE:-}" ] || ARGS+=(--test_file "$TEST_FILE")
[ -z "${N:-}" ] || ARGS+=(--n "$N")
echo "== verify and merge"
rc=0
pyl merge "$DEST" ${ARGS[@]+"${ARGS[@]}"} || rc=$?
echo "== usage (job wall time; price ${PRICE:-5}/h: check \`hf jobs hardware\`)"
pyl usage "$DEST" --price "${PRICE:-5}"
exit $rc
