#!/bin/bash
# Submit ONE Hugging Face Job that evaluates one arm on one window of the sealed test_300 (RUNBOOK.md steps 2-3):
#   launch.sh ARM {pilot|full} [START END]
#   launch.sh specgate {smoke|full}   router_v2/spec_gate.py on the cal records (4 or 180 items, plus timings), inputs
#                                     from state/inputs_specgate.json (upload_inputs.sh KIND=specgate), 90 min timeout,
#                                     outputs under hfeval/<RUN_ID>/specgate/w000-NNN/specgate/ (RUN_ID starts specgate-)
#   launch.sh specdec {nN|calB-nN} I K   router_v2/specdec_smoke.py, shard I of K over the first N selected items: nN =
#                                     the stored-record cal items (cal_a1_mini3), calB-nN = the FRESH set (calB_ids.txt:
#                                     180 cal_mixed_360 ids without a stored record). Inputs from state/inputs_specdec.json
#                                     (upload_inputs.sh KIND=specdec). env SPEC_ARMS (default specp1:12:3.0): a comma list
#                                     of specp1:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP], passed to the job as ARMS_ARG
#                                     with -e (no '#', no spaces: hf parses -e values as dotenv lines); SPEC_DECISIONS
#                                     all | first | none (untimed divergence replays). RUN_ID starts specdec-.
#     ARM    p2r32_v2 (--arms p2r32_v2:2, the 2-pass LoRA merged over Mini) | mini (--arms mini:3, plus router features)
#     pilot  rows [0,4): the end-to-end path and its timing
#     full   rows [START,END) (default [0,300)); split the 300 across parallel jobs with disjoint windows
# The job (job_entry.sh from the uploaded tree) downloads the inputs and Mini at their pinned revisions, verifies every
# digest, runs the harness and writes records, fingerprints, config, status and logs to the PRIVATE output bucket under
#   hf://buckets/$OUT_BUCKET/hfeval/<RUN_ID>/<ARM>/wSSS-EEE/
# RUN_ID defaults to <mode>-<tree commit, 12 hex>: rerunning the same command after a timeout or a failure resumes the
# window from its journal. Set RUN_ID for a fresh run.
#
# Before submitting it refuses unless: the arguments and window are valid; state/inputs.json (upload_inputs.sh) pins
# the adapter and test digests; the inputs repo AND the output bucket exist and are private; no job of the same
# run/arm/window is RUNNING or SCHEDULING. The token is never read or printed here: `--secrets HF_TOKEN` makes the hf
# client send the saved login as a Job secret (shown as *** in its own summary).
#
# env  OUT_BUCKET=<owner>/<private bucket> (required)   STATE (default state/inputs.json)   RUN_ID
#      TIMEOUT_MIN (default: hfeval.py plan, a worst case at the MIG calibration rate)   DRY_RUN=1 (`hf jobs run --dry-run`)
set -euo pipefail
source "$(cd "$(dirname "$0")" && pwd)/common.sh"
REPO_ROOT=$(git -C "$HERE" rev-parse --show-toplevel) || die "run from the halo-private checkout"
[ $# -eq 2 ] || [ $# -eq 4 ] || die "usage: launch.sh ARM {pilot|full} [START END]"
eval "$(pyl launch-args "$@")"   # ARM MODE START END WINDOW ARMS_ARG RF [DECISIONS] PLAN_TIMEOUT(_MIN) FLAVOR IMAGE MINI_REVISION
if [ "$ARM" = specgate ]; then KIND=specgate; STATE=${STATE:-$HERE/state/inputs_specgate.json}
elif [ "$ARM" = specdec ]; then KIND=specdec; STATE=${STATE:-$HERE/state/inputs_specdec.json}
else KIND=eval; STATE=${STATE:-$HERE/state/inputs.json}; fi
[ -f "$STATE" ] || die "no $STATE: run upload_inputs.sh first$([ "$KIND" = eval ] || echo ' (KIND=specgate)')"
eval "$(pyl state "$STATE" --kind "$KIND")"  # INPUTS_REPO INPUTS_REVISION TREE_COMMIT TREE_SHA256 (checked against the pins)
OUT_BUCKET=${OUT_BUCKET:-}
check_repo_id "$OUT_BUCKET" OUT_BUCKET
[ "${OUT_BUCKET#*/}" != jobs-artifacts ] || die "OUT_BUCKET=$OUT_BUCKET is the implicit jobs-artifacts bucket: name a dedicated private bucket"
git -C "$REPO_ROOT" cat-file -e "$TREE_COMMIT:research/elastic_loop/hfeval/job_entry.sh" 2>/dev/null \
  || die "the uploaded tree $TREE_COMMIT is not a commit of this checkout with job_entry.sh"
[ "$TREE_COMMIT" = "$(git -C "$REPO_ROOT" rev-parse HEAD)" ] \
  || echo "note: the job runs the uploaded tree $TREE_COMMIT, not HEAD $(git -C "$REPO_ROOT" rev-parse --short=12 HEAD) (rerun upload_inputs.sh to ship HEAD)" >&2
RUN_ID=${RUN_ID:-$MODE-${TREE_COMMIT:0:12}}
[[ $RUN_ID =~ ^[A-Za-z0-9_-]{1,64}$ ]] || die "RUN_ID=$RUN_ID: letters, digits, _ and - only"
[ "$KIND" != specgate ] || [[ $RUN_ID == specgate-* ]] || die "RUN_ID=$RUN_ID: a specgate run id starts with specgate- (fetch.sh routes on it)"
[ "$KIND" = specgate ] || [[ $RUN_ID != specgate-* ]] || die "RUN_ID=$RUN_ID: specgate- is reserved for specgate runs"
[ "$KIND" != specdec ] || [[ $RUN_ID == specdec-* ]] || die "RUN_ID=$RUN_ID: a specdec run id starts with specdec-"
[ "$KIND" = specdec ] || [[ $RUN_ID != specdec-* ]] || die "RUN_ID=$RUN_ID: specdec- is reserved for specdec runs"
TIMEOUT_MIN=${TIMEOUT_MIN:-$PLAN_TIMEOUT_MIN}
[[ $TIMEOUT_MIN =~ ^[0-9]+$ ]] && [ "$TIMEOUT_MIN" -ge 45 ] || die "TIMEOUT_MIN=$TIMEOUT_MIN (minutes, >= 45)"
KEY=${RUN_ID}_${ARM}_${WINDOW}

echo "== $ARM $MODE rows [$START,$END) -> hf://buckets/$OUT_BUCKET/hfeval/$RUN_ID/$ARM/$WINDOW"
echo "   flavor $FLAVOR, timeout ${TIMEOUT_MIN}m, image $IMAGE"
echo "   inputs $INPUTS_REPO@$INPUTS_REVISION, tree $TREE_COMMIT, Mini @ $MINI_REVISION"
pyh check-private "dataset:$INPUTS_REPO" "bucket:$OUT_BUCKET"
for st in RUNNING SCHEDULING; do
  ids=$(hf jobs ls --status "$st" --label "hfeval_key=$KEY" -q) || die "could not list jobs (hf jobs ls)"
  [ -z "$ids" ] || die "a job of $KEY is $st ($ids): wait for it or cancel it (hf jobs cancel <id>)"
done

BOOT='set -euo pipefail
B=/job/hfeval/boot
mkdir -p "$B/dl"
hf download "$INPUTS_REPO" "code/tree-$TREE_COMMIT.tar" --repo-type dataset --revision "$INPUTS_REV" --local-dir "$B/dl" > /dev/null
mv "$B/dl/code/tree-$TREE_COMMIT.tar" "$B/tree.tar"
echo "$TREE_SHA256  $B/tree.tar" | sha256sum --quiet --strict -c - || { echo "FAILED: tree.tar is not the pinned archive" >&2; exit 1; }
tar -xOf "$B/tree.tar" research/elastic_loop/hfeval/job_entry.sh > "$B/job_entry.sh"
exec bash "$B/job_entry.sh"'
[ "${DRY_RUN:-0}" = 1 ] && MODE_FLAG=--dry-run || MODE_FLAG=--detach
CMD=(hf jobs run "$MODE_FLAG" --name "hfeval-$ARM-$RUN_ID-$WINDOW" --flavor "$FLAVOR" --timeout "${TIMEOUT_MIN}m"
  --secrets HF_TOKEN --label "hfeval_key=$KEY" --label "hfeval_run=$RUN_ID"
  -e "ARM=$ARM" -e "MODE=$MODE" -e "START=$START" -e "END=$END" -e "RUN_ID=$RUN_ID" -e "ARMS_ARG=$ARMS_ARG" -e "RF=$RF"
  -e "DECISIONS=${DECISIONS:-all}"
  -e "INPUTS_REPO=$INPUTS_REPO" -e "INPUTS_REV=$INPUTS_REVISION" -e "TREE_COMMIT=$TREE_COMMIT" -e "TREE_SHA256=$TREE_SHA256"
  -e "INKLING_REV=$MINI_REVISION" -e "INPUTS_KIND=$KIND" -e "JOB_TIMEOUT_MIN=$TIMEOUT_MIN" -e "HFEVAL_IMAGE=$IMAGE" -e "HFEVAL_FLAVOR=$FLAVOR"
  -e "OUT_ROOT=/outputs/hfeval" -e "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  -v "hf://buckets/$OUT_BUCKET:/outputs"
  "$IMAGE" -- bash -c "$BOOT")
echo "$ $(q "${CMD[@]}")"   # no secret value in it: the token travels only as a Job secret
"${CMD[@]}"
[ "$MODE_FLAG" = --dry-run ] || echo "submitted. Watch: hf jobs ls --label hfeval_run=$RUN_ID ; fetch: bash research/elastic_loop/hfeval/fetch.sh $RUN_ID"
