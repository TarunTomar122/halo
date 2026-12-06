#!/bin/bash
# Elastic-Loop Step 4 retrain on HF Jobs: the command INSIDE the job (public.ecr.aws/whitecircle/halo:hopper-1.3.0),
# started by the command hfjobs_train.sh prints. It rebuilds the cluster layout on the container's disk and runs the
# SAME job file, halo-el-s4-train.sbatch (S4_SITE=hfjobs), so every preflight of the cluster run applies unchanged:
#   0. RUN = RUN_PREFIX-<start time>-<random id>, generated HERE at execution time: every execution, also a rerun of
#      the same printed command, claims a fresh RESULTS/RUN directory (mkdir, refused if it exists) before training.
#   1. /stage/tree.tar (git archive of EXPECTED_TREE_COMMIT) must hash to EXPECTED_TREE_TAR_SHA256; it is extracted to
#      $J/halo-mixed, and its tree manifest (s4_checks.py tree-manifest of the archive, outside the tree) must hash to
#      EXPECTED_TREE_MANIFEST_SHA256 (computed by the launcher from the same archive). s4_tree then checks the tree.
#   2. freeze_ok.json, the merge stats and the adapter's corpus file(s) come from CORPUS_DIR (the approved private
#      stage bucket, or the approved private dataset mount); freeze_ok.json must hash to EXPECTED_FREEZE_OK_SHA256 and
#      the corpus to EXPECTED_CORPUS_SHA256, then they go read-only into $J/data/elastic_loop/traces/ (the cluster's
#      relative layout). The training preflight re-verifies all of them against the pinned freeze digest.
#   3. Inkling-2-Mini at INKLING_REV (a full commit) is downloaded into $J/hf; training then runs offline, and the job
#      file binds the base to mini_path() at that revision and to the freeze record's Mini, exactly as on the cluster.
#   4. The outputs ($J/out: checkpoints, provenance, selection, train.log, the job-private training config) are copied
#      into the fresh RESULTS/RUN, also after a failure (never over an earlier run's results), EXCEPT the job-private
#      corpus snapshot (results/elastic/s4_train/$ADAPTER/input/corpus.jsonl: private training data, already in the stage
#      bucket or dataset; provenance.json records its sha256), which never reaches the output bucket. Every copied
#      file is compared with its local bytes, and the snapshot's absence is checked; on
#      a successful run the copy's selection.json, provenance.json, selected adapter and adapter_config are checked
#      again. outcome.json, written LAST, records the train exit, the verification and "accepted": only an accepted
#      RUN may be exported to the bank. A job that dies loses its unfinished epochs: resubmit, it starts fresh.
# Secrets: HF_TOKEN arrives through --secrets (needed for the Mini download if gated and for a private dataset mount);
# nothing here prints it or writes it to disk.
set -euo pipefail
for v in ADAPTER EXPECTED_TREE_COMMIT EXPECTED_BUILD_ID INKLING_REV EXPECTED_TREE_TAR_SHA256 EXPECTED_TREE_MANIFEST_SHA256 \
         EXPECTED_FREEZE_OK_SHA256 EXPECTED_CORPUS_SHA256 CORPUS_DIR RESULTS RUN_PREFIX; do
  [ -n "${!v:-}" ] || { echo "FAILED: $v is not set" >&2; exit 1; }
done
STAGE=${STAGE:-/stage}
J=${S4_JOB_ROOT:-/job/halo-inkling}
T=$J/data/elastic_loop/traces
STATS=verified_traces_s4p_all.jsonl.stats.json
die() { echo "FAILED: $*" >&2; exit 1; }
case $ADAPTER in
  p2r32_v2)     FILES=(verified_traces_s4p_all.jsonl) ;;
  p1r64_v2)     FILES=(verified_traces_s4p_p1.jsonl) ;;
  p2r32_v2_g20) FILES=(verified_traces_s4p_all.jsonl verified_traces_s4p_all_g20.jsonl verified_traces_s4p_all_g20.jsonl.select.json) ;;
  p1r64_v2_anneal) die "p1r64_v2_anneal is cluster-only (PLAN-cluster-only.md section 6): it warm-starts from the cluster's selected p1r64_v2 checkpoint, which HF Jobs never receives; submit halo-el-s4-train.sbatch with ADAPTER=p1r64_v2_anneal on the cluster (STAGE4_RUNBOOK.md)" ;;
  *)            die "ADAPTER=$ADAPTER (p2r32_v2 | p1r64_v2 | conditional p2r32_v2_g20)" ;;
esac
TRAIN_FILE=${FILES[0]}
[ "$ADAPTER" != p2r32_v2_g20 ] || TRAIN_FILE=${FILES[1]}
[[ $RUN_PREFIX =~ ^[A-Za-z0-9_.-]+$ ]] || die "RUN_PREFIX=$RUN_PREFIX"
PYBIN=$(command -v python3 || command -v python) || die "no python in the image"

RUN=$RUN_PREFIX-$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')
DEST=$RESULTS/$RUN
echo "== run $RUN -> $DEST"
mkdir -p "$RESULTS"
mkdir "$DEST" || die "$DEST exists: refusing to write into an occupied destination"

echo "== tree $EXPECTED_TREE_COMMIT"
echo "$EXPECTED_TREE_TAR_SHA256  $STAGE/tree.tar" | sha256sum --quiet --strict -c - || die "tree.tar is not the pinned archive"
mkdir -p "$J/halo-mixed" "$J/tree_manifests" "$T" "$J/setup" "$J/hf" "$J/out" "$J/tmp"
tar -xf "$STAGE/tree.tar" -C "$J/halo-mixed"
tar -xOf "$STAGE/tree.tar" research/elastic_loop/jobs/s4_checks.py > "$J/s4_checks_boot.py"
"$PYBIN" -I "$J/s4_checks_boot.py" tree-manifest --tar "$STAGE/tree.tar" --commit "$EXPECTED_TREE_COMMIT" \
  --out "$J/tree_manifests/$EXPECTED_TREE_COMMIT.json" || die "tree.tar is not git archive $EXPECTED_TREE_COMMIT"
echo "$EXPECTED_TREE_MANIFEST_SHA256  $J/tree_manifests/$EXPECTED_TREE_COMMIT.json" | sha256sum --quiet --strict -c - \
  || die "the tree manifest is not the pinned EXPECTED_TREE_MANIFEST_SHA256"

echo "== frozen inputs from $CORPUS_DIR"
for f in freeze_ok.json "$STATS" "${FILES[@]}"; do
  [ -f "$CORPUS_DIR/$f" ] && [ ! -L "$CORPUS_DIR/$f" ] || die "$CORPUS_DIR/$f missing (or a symlink)"
  cp "$CORPUS_DIR/$f" "$T/$f"
  chmod a-w "$T/$f"
done
echo "$EXPECTED_FREEZE_OK_SHA256  $T/freeze_ok.json" | sha256sum --quiet --strict -c - || die "freeze_ok.json is not the pinned record"
echo "$EXPECTED_CORPUS_SHA256  $T/$TRAIN_FILE" | sha256sum --quiet --strict -c - || die "$TRAIN_FILE is not the pinned corpus"
sha256sum "$T"/*

echo "== Inkling-2-Mini @ $INKLING_REV"
export HF_HOME=$J/hf
hf download thinkingmachines/Inkling-2-Mini --revision "$INKLING_REV" > "$J/mini_path.txt" || die "Mini download"
printf 'export HF_HOME=%q INKLING_REPO=thinkingmachines/Inkling-2-Mini INKLING_REV=%q\n' "$HF_HOME" "$INKLING_REV" \
  > "$J/setup/env.sh"

echo "== train (halo-el-s4-train.sbatch, S4_SITE=hfjobs)"
set +e
env S4_SITE=hfjobs S4_HOME="$J" S4_PY="$PYBIN" S4_OUT_ROOT="$J/out" TREE="$J/halo-mixed" \
  bash "$J/halo-mixed/research/elastic_loop/jobs/halo-el-s4-train.sbatch"
rc=$?
set -e

PRIVATE_SNAPSHOT=results/elastic/s4_train/$ADAPTER/input/corpus.jsonl  # never exported (see 4. above)
echo "== copy $J/out -> $DEST (train exit $rc), without $PRIVATE_SNAPSHOT"
tar -C "$J/out" -cf - --anchored --exclude="./$PRIVATE_SNAPSHOT" . | tar -C "$DEST" -xf - \
  || die "copy to $DEST failed (train exit $rc)"
"$PYBIN" - "$J/out" "$DEST" "$ADAPTER" "$rc" "$RUN" "$PRIVATE_SNAPSHOT" <<'EOF' || die "the copy in $DEST is not the job's output"
import hashlib, json, os, sys
local, remote, adapter, rc, run, private = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], sys.argv[6]
def sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()
def files(root):
    out = {}
    for d, _, names in os.walk(root):
        for n in names:
            p = os.path.join(d, n)
            out[os.path.relpath(p, root)] = sha(p)
    return out
want, got = files(local), files(remote)
if private in got:
    sys.exit(f"the private corpus snapshot {private} reached the output bucket")
want.pop(private, None)
bad = sorted(k for k in want.keys() | got.keys() if want.get(k) != got.get(k))
if bad:
    sys.exit(f"copy differs from the job's output: {bad[:10]}")
checked = []
if rc == 0:
    rel = f"results/elastic/s4_train/{adapter}"
    sel = json.load(open(os.path.join(remote, rel, "selection.json")))
    prov = json.load(open(os.path.join(remote, rel, "provenance.json")))
    if sel.get("provenance_sha256") != sha(os.path.join(remote, rel, "provenance.json")):
        sys.exit("the copied provenance.json is not the one the selection binds")
    fz = os.environ["EXPECTED_FREEZE_OK_SHA256"]
    if sel.get("freeze_ok_sha256") != fz or prov.get("freeze_ok_sha256") != fz:
        sys.exit("the copied selection / provenance name another freeze record")
    rel_ck = os.path.relpath(sel["selected"], local)
    if rel_ck.startswith(".."):
        sys.exit(f"the selected checkpoint {sel['selected']} is not in the job's output")
    ck = os.path.join(remote, rel_ck)
    for f, key in (("adapter_model.safetensors", "selected_sha256"), ("adapter_config.json", "selected_config_sha256")):
        if sha(os.path.join(ck, f)) != sel[key]:
            sys.exit(f"{ck}/{f} is not the selection's {key}")
    checked = ["selection.json", "provenance.json", "selected adapter_model.safetensors", "selected adapter_config.json"]
outcome = {"run": run, "adapter": adapter, "train_exit": rc, "files": len(got), "copy_verified": True,
           "not_exported": [private], "checked": checked, "accepted": rc == 0}
with open(os.path.join(remote, "outcome.json"), "x") as f:
    f.write(json.dumps(outcome, indent=1, sort_keys=True) + "\n")
print("copy verified:", json.dumps(outcome, sort_keys=True))
EOF
exit "$rc"
