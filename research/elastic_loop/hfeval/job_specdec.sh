#!/bin/bash
# Router LIVE runs (research/elastic_loop/router_v2/specdec_smoke.py): the command INSIDE the HF job, exec'd by
# job_entry.sh when ARM=specdec (launch.sh specdec {nN|calB-nN} I K: shard I of K over the first N selected items).
# Serial mini:3 and the speculative arm(s) ARMS_ARG (comma list, lookup arms and @CAP included) rotate per item in one
# process on one H200. Resumable: an existing DEST/specdec journal is copied back in and the script skips done ids.
# MODE specdec-nN: the stored-record cal items (cal_a1_mini3.jsonl: prompt ids checked, serial compared with the stored
# record); MODE specdec-calB-nN: the FRESH set (--ids calB_ids.txt: no stored record; cal_a1_mini3 passed as a guard,
# so no id with a stored record can run). Inputs: p1 adapter, cal_a1_mini3.jsonl, cal_mixed_360.jsonl (the item rows,
# for prompts and grading), calB_ids.txt from the PRIVATE inputs dataset; the sealed test is never fetched.
# DECISIONS (all | first | none): the untimed divergence replays. Outputs (no item text): DEST = /outputs/hfeval/RUN_ID/specdec/sIIofKK/specdec/{pairs.jsonl,
# records.jsonl, summary.json, meta.json, specdec.log}.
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
RESERVE_MIN=${RESERVE_MIN:-12}  # one worst-case pair is inside the script's own reserve; this covers the final copy
LEASE_STALE_SEC=${LEASE_STALE_SEC:-900}
[[ $RUN_ID =~ ^specdec-[A-Za-z0-9_-]{1,56}$ ]] || die "RUN_ID=$RUN_ID (specdec-...)"
[[ $START =~ ^[0-9]+$ && $END =~ ^[0-9]+$ && $START -lt $END ]] || die "START / END (shard I of K)"
[[ $MODE =~ ^specdec-(calB-)?n([0-9]+)$ ]] || die "MODE=$MODE (specdec-nN | specdec-calB-nN)"
NITEMS=${BASH_REMATCH[2]}
DECISIONS=${DECISIONS:-all}
[[ $DECISIONS =~ ^(all|first|none)$ ]] || die "DECISIONS=$DECISIONS (all | first | none)"
[ -n "${ARMS_ARG:-}" ] || die "ARMS_ARG"
WIN=$(printf 's%02dof%02d' "$START" "$END")
DEST=$OUT_ROOT/$RUN_ID/specdec/$WIN
PY=$(command -v python3 || command -v python) || die "no python in the image"
ATTEMPT=$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')
mkdir -p "$J"/{tree,inputs,hf,out/specdec,tmp} "$DEST"
export TMPDIR=$J/tmp
LOG=$J/job-$ATTEMPT.log
exec > >(tee -a "$LOG") 2>&1
HOLD_LEASE=0
cleanup() { cp -f "$LOG" "$DEST/" 2>/dev/null || true; [ "$HOLD_LEASE" = 0 ] || rm -f "$DEST/lease.json"; }
trap cleanup EXIT
echo "[$(ts)] specdec $RUN_ID $WIN ($MODE, arms $ARMS_ARG) attempt $ATTEMPT -> $DEST"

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

echo "[$(ts)] == 2. inputs $INPUTS_REPO@$INPUTS_REV (specdec)"
"$PY" "$H" fetch-inputs --kind specdec --repo "$INPUTS_REPO" --revision "$INPUTS_REV" --out "$J/inputs" \
  --record "$J/out/inputs.json"
chmod -R a-w "$J/inputs"

echo "[$(ts)] == 2b. graders (as job_entry.sh: lm-eval[ifeval] + sympy under the image's versions, NLTK punkt_tab)"
"$PY" -m pip list --format=freeze --exclude-editable > "$J/tmp/constraints.txt"
GRADERS=$("$PY" -c "import json, sys; sys.path.insert(0, sys.argv[1]); import hfeval; print(' '.join(hfeval.GRADER_PACKAGES))" "$(dirname "$H")")
# shellcheck disable=SC2086 # the package list is two fixed specifiers
"$PY" -m pip install --quiet -c "$J/tmp/constraints.txt" $GRADERS || die "grader install"
"$PY" -m nltk.downloader -q -d "$J/nltk_data" punkt_tab || die "NLTK punkt_tab"
export NLTK_DATA=$J/nltk_data

echo "[$(ts)] == 3. Inkling-2-Mini @ $INKLING_REV"
export HF_HOME=$J/hf HF_HUB_DISABLE_TELEMETRY=1
"$PY" "$H" fetch-model --revision "$INKLING_REV" --record "$J/out/model.json"
unset HF_TOKEN  # offline from here on
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INKLING_REPO=thinkingmachines/Inkling-2-Mini INKLING_REV \
  INKLING_EXPERTS_STRICT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
  HF_MODULES_CACHE=$J/tmp/hf_modules
nvidia-smi -L || true
T_SETUP=$(( $(date +%s) - T0 ))

if [ -d "$DEST/specdec" ] && [ -n "$(ls -A "$DEST/specdec" 2>/dev/null)" ]; then  # resume: the journal comes back in
  cp -f "$DEST/specdec/"* "$J/out/specdec/" 2>/dev/null || true
  echo "[$(ts)] resuming: $(wc -l < "$J/out/specdec/pairs.jsonl" 2>/dev/null || echo 0) pairs already done"
fi
copy_out() {
  mkdir -p "$DEST/specdec"
  find "$J/out/specdec" -maxdepth 1 -type f -exec cp -f {} "$DEST/specdec/" \;
  cp -f "$J/out/inputs.json" "$J/out/model.json" "$DEST/" 2>/dev/null || true
  cp -f "$LOG" "$DEST/" 2>/dev/null || true
}

BUDGET=$(( JOB_TIMEOUT_MIN - ( $(date +%s) - T0 ) / 60 - RESERVE_MIN ))
echo "[$(ts)] == 4. specdec_smoke.py: $MODE shard $START/$END arms $ARMS_ARG decisions $DECISIONS; budget $BUDGET min (timeout $JOB_TIMEOUT_MIN, reserve $RESERVE_MIN)"
GATE_EXIT=3
if [ "$BUDGET" -lt 20 ]; then
  echo "[$(ts)] only $BUDGET min left after setup: not started"
else
  ( while sleep "$SYNC_SEC"; do copy_out; lease; done ) &
  SYNC_PID=$!
  set +e
  SET=(--records "$J/inputs/data/cal_a1_mini3.jsonl")
  [[ $MODE != specdec-calB-* ]] || SET+=(--ids "$J/inputs/data/calB_ids.txt")
  "$PY" -u research/elastic_loop/router_v2/specdec_smoke.py "${SET[@]}" \
    --data "$J/inputs/data/cal_mixed_360.jsonl" --p1 "$J/inputs/adapter/p1r64_v2" --arms "$ARMS_ARG" --n "$NITEMS" \
    --shard "$START/$END" --max_new_tokens 3072 --effort high --experts grouped_mm --time_budget_min "$BUDGET" \
    --decisions "$DECISIONS" --out "$J/out/specdec" 2>&1 | tee -a "$J/out/specdec/specdec.log"
  GATE_EXIT=${PIPESTATUS[0]}
  set -e
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  echo "[$(ts)] specdec_smoke exit $GATE_EXIT"
fi

echo "[$(ts)] == 5. outputs -> $DEST"
copy_out
"$PY" "$H" compare-dirs "$J/out/specdec" "$DEST/specdec" || die "the copy in $DEST is not the job's output"
export ST_RUN_ID=$RUN_ID ST_MODE=$MODE ST_START=$START ST_END=$END ST_ATTEMPT=$ATTEMPT ST_EXIT=$GATE_EXIT ST_TREE=$TREE_COMMIT \
  ST_INPUTS_REPO=$INPUTS_REPO ST_INPUTS_REV=$INPUTS_REV ST_MINI=$INKLING_REV ST_TIMEOUT=$JOB_TIMEOUT_MIN \
  ST_BUDGET=$BUDGET ST_SETUP=$T_SETUP ST_WALL=$(( $(date +%s) - T0 ))
"$PY" - "$DEST" <<'EOF'
import json, os, sys
from pathlib import Path
e = os.environ
num = lambda k: int(e[k]) if e.get(k, "").lstrip("-").isdigit() else None
status = {
    "run_id": e["ST_RUN_ID"], "arm": "specdec", "mode": e["ST_MODE"], "window": [int(e["ST_START"]), int(e["ST_END"])],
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
echo "[$(ts)] done: specdec_smoke exit $GATE_EXIT"
cp -f "$LOG" "$DEST/"
trap - EXIT
"$PY" "$H" write-manifest "$DEST" > /dev/null
exit "$GATE_EXIT"
