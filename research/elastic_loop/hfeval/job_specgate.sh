#!/bin/bash
# Router-v2 speculative gate (research/elastic_loop/router_v2/spec_gate.py): the command INSIDE the HF job, exec'd by
# job_entry.sh when ARM=specgate (launch.sh specgate {smoke|full}), from the tree.tar the bootstrap already checked
# against TREE_SHA256. One model load, no resume (a rerun recomputes; the outputs are small):
#   1. tree      tree.tar -> $J/tree; halo and competition must import from it.
#   2. inputs    both adapters (p2r32_v2, p1r64_v2) and data/cal_a1_mini3.jsonl from the PRIVATE inputs dataset at
#                INPUTS_REV, checked against the Hub's digests and the pins in hfeval.py. The sealed test is not fetched.
#   3. model     Inkling-2-Mini at INKLING_REV, every snapshot file checked; then offline, HF_TOKEN unset.
#   4. gate      spec_gate.py: teacher forcing on END cal items (4 smoke, 180 full) under a time budget, then timings.
#                Its log (counts, ids and rates only: it never prints item text) goes to the job log and to DEST.
#   5. outputs   DEST = /outputs/hfeval/RUN_ID/specgate/w000-END/: specgate/{teacher_forced.npz, timings.json,
#                summary.json, spec_gate.log}, inputs.json, model.json, the job log; synced every SYNC_SEC; final copy
#                verified, then status.json (eval_exit = spec_gate's exit), attempts.jsonl and outputs.json last.
set -euo pipefail
for v in RUN_ID MODE START END INPUTS_REPO INPUTS_REV TREE_COMMIT INKLING_REV JOB_TIMEOUT_MIN; do
  [ -n "${!v:-}" ] || { echo "FAILED: $v is not set" >&2; exit 1; }
done
die() { echo "FAILED: $*" >&2; exit 1; }
ts() { date -u +%H:%M:%S; }
T0=${HFEVAL_T0:-$(date +%s)}
J=${HFEVAL_JOB_ROOT:-/job/hfeval}
OUT_ROOT=${OUT_ROOT:-/outputs/hfeval}
SYNC_SEC=${SYNC_SEC:-300}
RESERVE_MIN=${RESERVE_MIN:-20}  # timings (~10 min) + the final copy, after teacher forcing's budget
LEASE_STALE_SEC=${LEASE_STALE_SEC:-900}
[[ $RUN_ID =~ ^specgate-[A-Za-z0-9_-]{1,55}$ ]] || die "RUN_ID=$RUN_ID (specgate-...)"
[[ $START = 0 && $END =~ ^[0-9]+$ ]] || die "START / END"
WIN=$(printf 'w%03d-%03d' "$START" "$END")
DEST=$OUT_ROOT/$RUN_ID/specgate/$WIN
PY=$(command -v python3 || command -v python) || die "no python in the image"
ATTEMPT=$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')
mkdir -p "$J"/{tree,inputs,hf,out/specgate,tmp} "$DEST"
export TMPDIR=$J/tmp
LOG=$J/job-$ATTEMPT.log
exec > >(tee -a "$LOG") 2>&1
HOLD_LEASE=0
cleanup() { cp -f "$LOG" "$DEST/" 2>/dev/null || true; [ "$HOLD_LEASE" = 0 ] || rm -f "$DEST/lease.json"; }
trap cleanup EXIT
echo "[$(ts)] specgate $RUN_ID $WIN ($MODE) attempt $ATTEMPT -> $DEST"

if [ -f "$DEST/lease.json" ]; then
  age=$("$PY" -c 'import os, sys, time; print(int(time.time() - os.path.getmtime(sys.argv[1])))' "$DEST/lease.json")
  [ "$age" -ge "$LEASE_STALE_SEC" ] || die "$DEST/lease.json was renewed ${age}s ago: another job holds this run"
  echo "[$(ts)] taking over a stale lease (${age}s old)"
fi
lease() { printf '{"attempt": "%s", "renewed": %s}\n' "$ATTEMPT" "$(date +%s)" > "$DEST/lease.json"; }
lease
HOLD_LEASE=1

echo "[$(ts)] == 1. tree $TREE_COMMIT"
tar -xf "$J/boot/tree.tar" -C "$J/tree"
echo "$TREE_COMMIT" > "$J/tree/CODE_COMMIT"
H=$J/tree/research/elastic_loop/hfeval/hfeval.py
cd "$J/tree"
export PYTHONPATH=$J/tree
[ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE would strip the checks"
"$PY" -c "import os, sys
import halo, competition.elastic_loop as E
t = os.path.realpath(sys.argv[1])
bad = [(m.__name__, m.__file__) for m in (halo, E) if not os.path.realpath(m.__file__).startswith(t + os.sep)]
sys.exit(f'imports outside {t}: {bad}' if bad else 0)" "$J/tree" || die "halo / competition do not import from the tree"

echo "[$(ts)] == 2. inputs $INPUTS_REPO@$INPUTS_REV (specgate)"
"$PY" "$H" fetch-inputs --kind specgate --repo "$INPUTS_REPO" --revision "$INPUTS_REV" --out "$J/inputs" \
  --record "$J/out/inputs.json"
chmod -R a-w "$J/inputs"

echo "[$(ts)] == 3. Inkling-2-Mini @ $INKLING_REV"
export HF_HOME=$J/hf HF_HUB_DISABLE_TELEMETRY=1
"$PY" "$H" fetch-model --revision "$INKLING_REV" --record "$J/out/model.json"
unset HF_TOKEN  # offline from here on
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INKLING_REPO=thinkingmachines/Inkling-2-Mini INKLING_REV \
  INKLING_EXPERTS_STRICT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
  HF_MODULES_CACHE=$J/tmp/hf_modules
nvidia-smi -L || true
T_SETUP=$(( $(date +%s) - T0 ))

copy_out() {
  mkdir -p "$DEST/specgate"
  find "$J/out/specgate" -maxdepth 1 -type f ! -name '*.tmp.npz' -exec cp -f {} "$DEST/specgate/" \;
  cp -f "$J/out/inputs.json" "$J/out/model.json" "$DEST/" 2>/dev/null || true
  cp -f "$LOG" "$DEST/" 2>/dev/null || true
}

BUDGET=$(( JOB_TIMEOUT_MIN - ( $(date +%s) - T0 ) / 60 - RESERVE_MIN ))
echo "[$(ts)] == 4. spec_gate.py on $END cal items; teacher-forcing budget $BUDGET min (timeout $JOB_TIMEOUT_MIN, reserve $RESERVE_MIN)"
GATE_EXIT=3
if [ "$BUDGET" -lt 3 ]; then
  echo "[$(ts)] only $BUDGET min left after setup: not started"
else
  ( while sleep "$SYNC_SEC"; do copy_out; lease; done ) &
  SYNC_PID=$!
  set +e
  "$PY" -u research/elastic_loop/router_v2/spec_gate.py --records "$J/inputs/data/cal_a1_mini3.jsonl" --arm mini:3 \
    --expect 180 --max_items "$END" --p1 "$J/inputs/adapter/p1r64_v2" --p2 "$J/inputs/adapter/p2r32_v2" \
    --experts grouped_mm --time_budget_min "$BUDGET" --out "$J/out/specgate" 2>&1 | tee "$J/out/specgate/spec_gate.log"
  GATE_EXIT=${PIPESTATUS[0]}
  set -e
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  echo "[$(ts)] spec_gate exit $GATE_EXIT"
fi

echo "[$(ts)] == 5. outputs -> $DEST"
copy_out
"$PY" "$H" compare-dirs "$J/out/specgate" "$DEST/specgate" || die "the copy in $DEST is not the job's output"
export ST_RUN_ID=$RUN_ID ST_MODE=$MODE ST_END=$END ST_ATTEMPT=$ATTEMPT ST_EXIT=$GATE_EXIT ST_TREE=$TREE_COMMIT \
  ST_INPUTS_REPO=$INPUTS_REPO ST_INPUTS_REV=$INPUTS_REV ST_MINI=$INKLING_REV ST_TIMEOUT=$JOB_TIMEOUT_MIN \
  ST_BUDGET=$BUDGET ST_SETUP=$T_SETUP ST_WALL=$(( $(date +%s) - T0 ))
"$PY" - "$DEST" <<'EOF'
import json, os, sys
from pathlib import Path
e = os.environ
num = lambda k: int(e[k]) if e.get(k, "").lstrip("-").isdigit() else None
status = {
    "run_id": e["ST_RUN_ID"], "arm": "specgate", "mode": e["ST_MODE"], "window": [0, int(e["ST_END"])],
    "attempt": e["ST_ATTEMPT"], "eval_exit": num("ST_EXIT"), "tree_commit": e["ST_TREE"],
    "inputs_repo": e["ST_INPUTS_REPO"], "inputs_revision": e["ST_INPUTS_REV"], "mini_revision": e["ST_MINI"],
    "image": e.get("HFEVAL_IMAGE"), "flavor": e.get("HFEVAL_FLAVOR"), "job_timeout_min": num("ST_TIMEOUT"),
    "tf_budget_min": num("ST_BUDGET"), "timing": {"setup_s": num("ST_SETUP"), "wall_s": num("ST_WALL")},
}
d = Path(sys.argv[1])
(d / "status.json").write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
with open(d / "attempts.jsonl", "a") as f:
    f.write(json.dumps(status, sort_keys=True) + "\n")
EOF
rm -f "$DEST/lease.json"
HOLD_LEASE=0
echo "[$(ts)] done: spec_gate exit $GATE_EXIT"
cp -f "$LOG" "$DEST/"
trap - EXIT
"$PY" "$H" write-manifest "$DEST" > /dev/null
exit "$GATE_EXIT"
