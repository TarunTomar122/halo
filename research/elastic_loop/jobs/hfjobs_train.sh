#!/bin/bash
# Elastic-Loop Step 4 retrain on HF Jobs: PREPARE and PRINT the submission, never submit (research/elastic_loop/jobs/
# hfjobs_train.md). Runs on the participant's machine, from this checkout, with no network access and no token use:
#   1. checks the pins: EXPECTED_BUILD_ID = the reviewed b45c170aa2e0a881, EXPECTED_TREE_COMMIT a commit of this repo,
#      INKLING_REV the project's Mini commit (s4_checks.py MINI_REVISION), EXPECTED_FREEZE_OK_SHA256 the digest the cluster freeze printed; the
#      conditional p2r32_v2_g20 needs FALLBACK_FIRED=p2-regression and forwards it;
#   2. checks the HF destinations: HF_STAGE_BUCKET (the staged tree archive and frozen corpus: PRIVATE data) and
#      HF_BUCKET (the outputs) are explicit buckets, never the Hub client's implicit <namespace>/jobs-artifacts
#      bucket, and each one, and a CORPUS_SOURCE dataset, is named in HF_PRIVATE_APPROVED (the participant's approval
#      of that exact private destination). Nothing local is mounted (`-v <dir>:` would sync it to jobs-artifacts);
#   3. stages STAGE_DIR (default: a new directory under $TMPDIR): tree.tar = `git archive EXPECTED_TREE_COMMIT` and,
#      for CORPUS_SOURCE=upload, corpus/ = freeze_ok.json, the merge stats and the adapter's corpus file(s) copied
#      from FREEZE_DIR (the files the cluster freeze wrote, fetched by the participant);
#   4. verifies those frozen files here with that commit's own s4_checks.py verify-freeze (the training preflight's
#      check against the pinned freeze digest), makes the tree manifest of tree.tar (tree-manifest) and pins both;
#   5. prints, in order: the visibility check (fails unless every destination is private), the stage upload to
#      HF_STAGE_BUCKET, the `hf jobs run --dry-run` preview and the `hf jobs run --detach` submission. Running any of
#      them is the participant's call: the job reads HF_TOKEN from their environment (--secrets HF_TOKEN; never
#      printed here). The job picks a fresh output directory per execution (hfjobs_train_entry.sh), so a resubmission
#      of the same printed command never writes into an earlier run's results.
# env  ADAPTER (p2r32_v2 | p1r64_v2 | conditional p2r32_v2_g20)  EXPECTED_BUILD_ID  EXPECTED_TREE_COMMIT  INKLING_REV
#      EXPECTED_FREEZE_OK_SHA256  FREEZE_DIR  HF_STAGE_BUCKET=<owner>/<private bucket>  HF_BUCKET=<owner>/<private
#      bucket>  HF_PRIVATE_APPROVED="<owner>/<bucket> ..."  CORPUS_SOURCE=upload (default) | dataset:<owner>/<private
#      repo>  FALLBACK_FIRED (g20 only)  FLAVOR=h200 (default) | rtx-pro-6000  TIMEOUT (default 4h)  STAGE_DIR
set -euo pipefail
REVIEWED_BUILD_ID=b45c170aa2e0a881
REVIEWED_LIST_SHA=877940717d9bab6d07c4a682122bb72ee1bc5e617ffa7ec473ea854bd2682a6b
HALO_TAG=1.3.0  # the image's Halo; this repo's pyproject.toml / uv.lock are unchanged from base_commit
STATS=verified_traces_s4p_all.jsonl.stats.json
die() { echo "FAILED: $*" >&2; exit 1; }
REPO=$(git rev-parse --show-toplevel) || die "run from the halo-private checkout"

case ${ADAPTER:-} in
  p2r32_v2)     FILES=(verified_traces_s4p_all.jsonl); KEY=all ;;
  p1r64_v2)     FILES=(verified_traces_s4p_p1.jsonl); KEY=p1 ;;
  p2r32_v2_g20) FILES=(verified_traces_s4p_all.jsonl verified_traces_s4p_all_g20.jsonl verified_traces_s4p_all_g20.jsonl.select.json); KEY=all
                [ "${FALLBACK_FIRED:-}" = p2-regression ] || die "p2r32_v2_g20 is the conditional Step-4 fallback: set FALLBACK_FIRED=p2-regression only after its gate fired" ;;
  p1r64_v2_anneal) die "p1r64_v2_anneal is cluster-only (PLAN-cluster-only.md section 6): it warm-starts from the cluster's selected p1r64_v2 checkpoint, which HF Jobs never receives; submit halo-el-s4-train.sbatch with ADAPTER=p1r64_v2_anneal on the cluster (STAGE4_RUNBOOK.md)" ;;
  *)            die "ADAPTER=${ADAPTER:-} (p2r32_v2 | p1r64_v2 | conditional p2r32_v2_g20)" ;;
esac
TRAIN_FILE=${FILES[0]}
[ "$ADAPTER" != p2r32_v2_g20 ] || TRAIN_FILE=${FILES[1]}
[ "${EXPECTED_BUILD_ID:-}" = "$REVIEWED_BUILD_ID" ] || die "EXPECTED_BUILD_ID=${EXPECTED_BUILD_ID:-} is not the reviewed $REVIEWED_BUILD_ID"
[[ ${EXPECTED_TREE_COMMIT:-} =~ ^[0-9a-f]{40}$ ]] || die "EXPECTED_TREE_COMMIT must be a 40-hex commit"
[ "$(git -C "$REPO" cat-file -t "$EXPECTED_TREE_COMMIT" 2>/dev/null)" = commit ] || die "$EXPECTED_TREE_COMMIT is not a commit of $REPO"
git -C "$REPO" cat-file -e "$EXPECTED_TREE_COMMIT:research/elastic_loop/jobs/hfjobs_train_entry.sh" 2>/dev/null \
  || die "$EXPECTED_TREE_COMMIT predates the HF Jobs entry script"
[[ ${INKLING_REV:-} =~ ^[0-9a-f]{40}$ ]] || die "INKLING_REV must be the 40-hex Inkling-2-Mini commit the bank and evals use"
[[ ${EXPECTED_FREEZE_OK_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die "EXPECTED_FREEZE_OK_SHA256 must be the sha256 the cluster freeze job printed"

# the HF destinations: explicit, never the implicit jobs-artifacts bucket, each approved as private by the participant
approved() { local x; for x in ${HF_PRIVATE_APPROVED:-}; do [ "$x" = "$1" ] && return 0; done; return 1; }
for v in HF_STAGE_BUCKET HF_BUCKET; do
  b=${!v:-}
  [[ $b =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "$v=<owner>/<bucket>: an explicit PRIVATE bucket the participant approved"
  [ "${b#*/}" != jobs-artifacts ] || die "$v=$b is the Hub client's implicit jobs-artifacts bucket: name a dedicated private bucket"
  approved "$b" || die "$v=$b is not in HF_PRIVATE_APPROVED (the participant's approval of that exact private destination)"
done
case ${CORPUS_SOURCE:=upload} in
  upload)     DS= ;;
  dataset:*)  DS=${CORPUS_SOURCE#dataset:}
              [[ $DS =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || die "CORPUS_SOURCE=dataset:<owner>/<private repo>"
              approved "$DS" || die "dataset $DS is not in HF_PRIVATE_APPROVED" ;;
  *)          die "CORPUS_SOURCE=$CORPUS_SOURCE (upload | dataset:<owner>/<repo>)" ;;
esac
case ${FLAVOR:=h200} in
  h200)         IMAGE=public.ecr.aws/whitecircle/halo:hopper-$HALO_TAG ;;
  rtx-pro-6000) IMAGE=public.ecr.aws/whitecircle/halo:blackwell-$HALO_TAG
                echo "WARNING: RTX PRO 6000 is the fallback; Halo has validated nothing on it (human-docs/huggingface-jobs.md)" >&2 ;;
  *)            die "FLAVOR=$FLAVOR (h200 | rtx-pro-6000)" ;;
esac
TIMEOUT=${TIMEOUT:-4h}
[ -n "${FREEZE_DIR:-}" ] && [ -d "$FREEZE_DIR" ] || die "FREEZE_DIR: the directory holding freeze_ok.json, $STATS and ${FILES[*]} from the cluster freeze"
for f in freeze_ok.json "$STATS" "${FILES[@]}"; do [ -f "$FREEZE_DIR/$f" ] || die "$FREEZE_DIR/$f missing"; done

STAGE_DIR=${STAGE_DIR:-$(mktemp -d "${TMPDIR:-/tmp}/halo-el-s4-hfjobs.XXXXXX")}
[ -z "$(ls -A "$STAGE_DIR")" ] || die "STAGE_DIR=$STAGE_DIR is not empty"
CHECK=$(mktemp -d "${TMPDIR:-/tmp}/halo-el-s4-check.XXXXXX")   # local only: never uploaded
mkdir -p "$STAGE_DIR/corpus"
git -C "$REPO" archive --format=tar -o "$STAGE_DIR/tree.tar" "$EXPECTED_TREE_COMMIT"
git -C "$REPO" show "$EXPECTED_TREE_COMMIT:research/elastic_loop/jobs/s4_checks.py" > "$CHECK/s4_checks.py"
git -C "$REPO" show "$EXPECTED_TREE_COMMIT:research/elastic_loop/training_exclusions.json" > "$CHECK/training_exclusions.json"
for f in freeze_ok.json "$STATS" "${FILES[@]}"; do cp "$FREEZE_DIR/$f" "$STAGE_DIR/corpus/$f"; chmod a-w "$STAGE_DIR/corpus/$f"; done
python3 -I "$CHECK/s4_checks.py" verify-freeze --freeze_ok "$STAGE_DIR/corpus/freeze_ok.json" --key "$KEY" \
  --corpus "$STAGE_DIR/corpus/${FILES[0]}" --stats "$STAGE_DIR/corpus/$STATS" --expected_sha "$EXPECTED_FREEZE_OK_SHA256" \
  --mini_revision "$INKLING_REV" --list "$CHECK/training_exclusions.json" --list_sha "$REVIEWED_LIST_SHA" \
  --build_id "$EXPECTED_BUILD_ID" --tree "$EXPECTED_TREE_COMMIT" --raw 541 --kept 536 >/dev/null \
  || die "the frozen files in FREEZE_DIR do not pass the training preflight"
sha() { sha256sum "$1" | cut -d' ' -f1; }
if [ "$ADAPTER" = p2r32_v2_g20 ]; then  # a sidecar pre-check: the job's preflight reproduces the derivation in the tree
  python3 -I "$CHECK/s4_checks.py" verify-derived general20 --corpus "$STAGE_DIR/corpus/$TRAIN_FILE" \
    --freeze_ok_sha "$EXPECTED_FREEZE_OK_SHA256" --source_sha "$(sha "$STAGE_DIR/corpus/${FILES[0]}")" --sidecar_only >/dev/null \
    || die "the derived g20 corpus does not verify"
fi
python3 -I "$CHECK/s4_checks.py" tree-manifest --tar "$STAGE_DIR/tree.tar" --commit "$EXPECTED_TREE_COMMIT" \
  --out "$CHECK/$EXPECTED_TREE_COMMIT.json" >/dev/null || die "tree.tar is not git archive $EXPECTED_TREE_COMMIT"
TREE_SHA=$(sha "$STAGE_DIR/tree.tar")
MANIFEST_SHA=$(sha "$CHECK/$EXPECTED_TREE_COMMIT.json")
CORPUS_SHA=$(sha "$STAGE_DIR/corpus/$TRAIN_FILE")
if [ -n "$DS" ]; then rm -rf "$STAGE_DIR/corpus"; CORPUS_DIR=/corpus; CORPUS_VOL=(-v "hf://datasets/$DS:/corpus:ro")
else CORPUS_DIR=/stage/corpus; CORPUS_VOL=(); fi
# the stage's bucket folder is named by its content: a re-upload of the same stage lands on the same bytes
STAGE_KEY=$( (cd "$STAGE_DIR" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) | sha256sum | cut -c1-16)
STAGE_URI=hf://buckets/$HF_STAGE_BUCKET/halo-el-s4-stage/$ADAPTER-${EXPECTED_TREE_COMMIT:0:12}-$STAGE_KEY
RUN_PREFIX=s4-$ADAPTER-${EXPECTED_TREE_COMMIT:0:12}   # the job appends its own start time and a random id
FALLBACK=()
[ "$ADAPTER" != p2r32_v2_g20 ] || FALLBACK=(-e "FALLBACK_FIRED=$FALLBACK_FIRED")

q() { local a out=(); for a in "$@"; do out+=("$(printf '%q' "$a")"); done; echo "${out[*]}"; }
cmd() {  # MODE: --dry-run | --detach
  q hf jobs run "$1" --name "halo-el-s4-$ADAPTER" --flavor "$FLAVOR" --timeout "$TIMEOUT" --secrets HF_TOKEN \
    -e "ADAPTER=$ADAPTER" -e "EXPECTED_BUILD_ID=$EXPECTED_BUILD_ID" -e "EXPECTED_TREE_COMMIT=$EXPECTED_TREE_COMMIT" \
    -e "EXPECTED_TREE_TAR_SHA256=$TREE_SHA" -e "EXPECTED_TREE_MANIFEST_SHA256=$MANIFEST_SHA" \
    -e "EXPECTED_FREEZE_OK_SHA256=$EXPECTED_FREEZE_OK_SHA256" -e "EXPECTED_CORPUS_SHA256=$CORPUS_SHA" \
    -e "INKLING_REV=$INKLING_REV" -e "CORPUS_DIR=$CORPUS_DIR" ${FALLBACK[@]+"${FALLBACK[@]}"} \
    -e "RESULTS=/outputs/halo-el-s4/runs" -e "RUN_PREFIX=$RUN_PREFIX" -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -v "$STAGE_URI:/stage:ro" ${CORPUS_VOL[@]+"${CORPUS_VOL[@]}"} -v "hf://buckets/$HF_BUCKET:/outputs" \
    "$IMAGE" -- bash -c \
    'echo "$EXPECTED_TREE_TAR_SHA256  /stage/tree.tar" | sha256sum --quiet --strict -c - && tar -xOf /stage/tree.tar research/elastic_loop/jobs/hfjobs_train_entry.sh > /tmp/hfjobs_train_entry.sh && exec bash /tmp/hfjobs_train_entry.sh'
}
CHECK_ARGS=("bucket:$HF_STAGE_BUCKET" "bucket:$HF_BUCKET")
[ -z "$DS" ] || CHECK_ARGS+=("dataset:$DS")

echo "staged $STAGE_DIR: tree.tar $TREE_SHA (commit $EXPECTED_TREE_COMMIT, manifest $MANIFEST_SHA), freeze_ok.json $EXPECTED_FREEZE_OK_SHA256, $TRAIN_FILE $CORPUS_SHA"
echo "PRIVATE DATA: $STAGE_DIR holds the private copy's code and the frozen training corpus. Upload it only with the participant's go-ahead, and only to the approved private bucket $HF_STAGE_BUCKET."
echo "PRIVATE DATA: the job writes to the approved private bucket $HF_BUCKET the adapter checkpoints trained on that corpus, provenance.json, selection.json, train.log, the job-private training config and outcome.json. It never copies the corpus snapshot there (outcome.json: not_exported)."
[ -n "${HF_TOKEN:-}" ] || echo "note: HF_TOKEN is not set in this shell; the job reads it at submission (--secrets HF_TOKEN)"
echo
echo "# Preview (submits and uploads nothing):"
cmd --dry-run
echo
echo "# Submit, ONLY with the participant's go-ahead, as one chain: each step runs only if the previous one succeeded."
echo "# 1. every destination must exist and be private (fails closed on public, missing or unknown);"
echo "# 2. upload the stage to the approved private bucket; 3. run the job (bills HF credits on $FLAVOR)."
echo "$(q python3 -c 'import sys
from huggingface_hub import HfApi
api = HfApi()
info = {"bucket": api.bucket_info, "dataset": api.dataset_info}
bad = [x for x in sys.argv[1:] if getattr(info[x.split(":", 1)[0]](x.split(":", 1)[1]), "private", None) is not True]
sys.exit(f"not private: {bad}" if bad else 0)' "${CHECK_ARGS[@]}") && \\"
echo "$(q hf buckets sync "$STAGE_DIR" "$STAGE_URI") && \\"
cmd --detach
