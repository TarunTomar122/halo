#!/bin/bash
# Inkling-2-Mini sealed-test evaluation: the command INSIDE the HF job (the pinned Halo hopper-1.3.0 image), started by
# the bootstrap launch.sh submits after it has checked tree.tar against TREE_SHA256. One arm, one window of rows:
#   1. tree      tree.tar (git archive TREE_COMMIT, already digest-checked) -> $J/tree, CODE_COMMIT marker; halo and
#                competition must import from it.
#   2. inputs    the adapter and the sealed test file from the PRIVATE inputs dataset at INPUTS_REV, checked against
#                the Hub's digests and the pins in hfeval.py (adapter sha256s, test_300 sha256 and 300 distinct ids).
#   3. graders   lm-eval[ifeval] + sympy under the image's own package versions, NLTK punkt_tab (as the Modal image).
#   4. model     Inkling-2-Mini at INKLING_REV (= the project's pin) into $J/hf; EVERY snapshot file checked against
#                the Hub's digest at that revision. The harness then runs offline (HF_HUB_OFFLINE=1), the token unset.
#   5. resume    DEST = /outputs/hfeval/RUN_ID/ARM/wSSS-EEE in the PRIVATE output bucket. A rerun of the same window
#                copies DEST/eval back and the harness resumes from its journal (records.jsonl + fingerprint.json:
#                it refuses a journal made under other inputs, weights or settings).
#   6. features  mini only: --mode router_features on the same rows (skipped when DEST already holds them).
#   7. eval      the harness on the window, --time_budget_min = what the job timeout leaves minus RESERVE_MIN; its
#                stdout (per-item lines) goes to eval/eval_stdout.log in DEST, never to the job log (sealed handling:
#                the job log shows counts and timing only). records.jsonl is copied to DEST every SYNC_SEC.
#   8. outputs   final copy, verified byte for byte; status.json (exit codes, counts, timing) and outputs.json (the
#                sha256 of every file in DEST), written last. Exit = the harness's (0 complete, 3 resume needed).
# Secrets: HF_TOKEN arrives through `--secrets HF_TOKEN`; nothing here prints it, writes it, or passes it on after the
# downloads (it is unset before the harness runs).
set -euo pipefail
if [ "${ARM:-}" = specdec ]; then  # router_v2/specdec_smoke.py: its own entry, from the same digest-checked tree.tar
  B=${HFEVAL_JOB_ROOT:-/job/hfeval}/boot
  tar -xOf "$B/tree.tar" research/elastic_loop/hfeval/job_specdec.sh > "$B/job_specdec.sh"
  exec bash "$B/job_specdec.sh"
fi
if [ "${ARM:-}" = specgate ]; then  # router_v2/spec_gate.py: its own entry, from the same digest-checked tree.tar
  B=${HFEVAL_JOB_ROOT:-/job/hfeval}/boot
  tar -xOf "$B/tree.tar" research/elastic_loop/hfeval/job_specgate.sh > "$B/job_specgate.sh"
  exec bash "$B/job_specgate.sh"
fi
for v in ARM MODE START END RUN_ID ARMS_ARG RF INPUTS_REPO INPUTS_REV TREE_COMMIT INKLING_REV JOB_TIMEOUT_MIN; do
  [ -n "${!v:-}" ] || { echo "FAILED: $v is not set" >&2; exit 1; }
done
die() { echo "FAILED: $*" >&2; exit 1; }
ts() { date -u +%H:%M:%S; }
T0=${HFEVAL_T0:-$(date +%s)}
J=${HFEVAL_JOB_ROOT:-/job/hfeval}
OUT_ROOT=${OUT_ROOT:-/outputs/hfeval}
SYNC_SEC=${SYNC_SEC:-300}
RESERVE_MIN=${RESERVE_MIN:-15}
LEASE_STALE_SEC=${LEASE_STALE_SEC:-900}
[[ $RUN_ID =~ ^[A-Za-z0-9_-]{1,64}$ ]] || die "RUN_ID=$RUN_ID"
[[ $START =~ ^[0-9]+$ && $END =~ ^[0-9]+$ ]] || die "START / END"
WIN=$(printf 'w%03d-%03d' "$START" "$END")
DEST=$OUT_ROOT/$RUN_ID/$ARM/$WIN
PY=$(command -v python3 || command -v python) || die "no python in the image"
ATTEMPT=$(date -u +%Y%m%dT%H%M%SZ)-$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')
mkdir -p "$J"/{tree,inputs,hf,out/eval,out/router_features,nltk_data,tmp} "$DEST"
export TMPDIR=$J/tmp
LOG=$J/job-$ATTEMPT.log  # this attempt's own log (steps, counts and timing only), copied to DEST
exec > >(tee -a "$LOG") 2>&1
HOLD_LEASE=0
cleanup() { cp -f "$LOG" "$DEST/" 2>/dev/null || true; [ "$HOLD_LEASE" = 0 ] || rm -f "$DEST/lease.json"; }
trap cleanup EXIT
echo "[$(ts)] hfeval $RUN_ID $ARM $WIN ($MODE, rows [$START,$END)) attempt $ATTEMPT -> $DEST"

# a second job on the same window would interleave two journals: refuse while another attempt's lease is fresh
if [ -f "$DEST/lease.json" ]; then
  age=$("$PY" -c 'import os, sys, time; print(int(time.time() - os.path.getmtime(sys.argv[1])))' "$DEST/lease.json")
  [ "$age" -ge "$LEASE_STALE_SEC" ] || die "$DEST/lease.json was renewed ${age}s ago: another job holds this window (wait ${LEASE_STALE_SEC}s after it stops, or cancel it)"
  echo "[$(ts)] taking over a stale lease (${age}s old)"
fi
lease() { printf '{"attempt": "%s", "renewed": %s}\n' "$ATTEMPT" "$(date +%s)" > "$DEST/lease.json"; }
lease
HOLD_LEASE=1

echo "[$(ts)] == 1. tree $TREE_COMMIT"
tar -xf "$J/boot/tree.tar" -C "$J/tree"
echo "$TREE_COMMIT" > "$J/tree/CODE_COMMIT"  # git_commit() of the harness reads it (no .git in an archive)
H=$J/tree/research/elastic_loop/hfeval/hfeval.py
cd "$J/tree"
export PYTHONPATH=$J/tree
[ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE would strip the harness's checks"
"$PY" -c "import os, sys
import halo, competition.elastic_loop as E
t = os.path.realpath(sys.argv[1])
bad = [(m.__name__, m.__file__) for m in (halo, E) if not os.path.realpath(m.__file__).startswith(t + os.sep)]
sys.exit(f'imports outside {t}: {bad}' if bad else 0)" "$J/tree" || die "halo / competition do not import from the tree"

echo "[$(ts)] == 2. inputs $INPUTS_REPO@$INPUTS_REV"
"$PY" "$H" fetch-inputs --repo "$INPUTS_REPO" --revision "$INPUTS_REV" --out "$J/inputs" --record "$J/out/inputs.json"
DATA=$J/inputs/data/test_300.jsonl
ADIR=$J/inputs/adapter/p2r32_v2
chmod -R a-w "$J/inputs"

echo "[$(ts)] == 3. graders"
"$PY" -m pip list --format=freeze --exclude-editable > "$J/tmp/constraints.txt"
GRADERS=$("$PY" -c "import json, sys; sys.path.insert(0, sys.argv[1]); import hfeval; print(' '.join(hfeval.GRADER_PACKAGES))" "$(dirname "$H")")
# shellcheck disable=SC2086 # the package list is two fixed specifiers
"$PY" -m pip install --quiet -c "$J/tmp/constraints.txt" $GRADERS || die "grader install"
"$PY" -m nltk.downloader -q -d "$J/nltk_data" punkt_tab || die "NLTK punkt_tab"
export NLTK_DATA=$J/nltk_data
"$PY" -c "import competition.elastic_loop as E
ok = E.sympy_equal('2\\\\sqrt{3}', '\\\\sqrt{12}') and not E.sympy_equal('2\\\\sqrt{3}', '\\\\sqrt{13}')
print('grader', E.GRADER_VERSION, 'capability', E.CE.CAPABILITY_GRADER_VERSION, 'sympy worker', 'ok' if ok else 'FAILED')
raise SystemExit(0 if ok else 1)" || die "the sympy worker failed its smoke check"

echo "[$(ts)] == 4. Inkling-2-Mini @ $INKLING_REV"
export HF_HOME=$J/hf HF_HUB_DISABLE_TELEMETRY=1
"$PY" "$H" fetch-model --revision "$INKLING_REV" --record "$J/out/model.json"
unset HF_TOKEN  # the harness runs offline; nothing after this point can reach the Hub with the token
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INKLING_REPO=thinkingmachines/Inkling-2-Mini INKLING_REV \
  INKLING_EXPERTS_STRICT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
  HF_MODULES_CACHE=$J/tmp/hf_modules
nvidia-smi -L || true
T_SETUP=$(( $(date +%s) - T0 ))

copy_out() {  # the job's local outputs -> DEST (plain copies: the bucket mount's rename semantics are not relied on)
  local d
  for d in eval router_features; do
    [ -d "$J/out/$d" ] || continue
    mkdir -p "$DEST/$d"
    find "$J/out/$d" -maxdepth 1 -type f ! -name records.lock -exec cp -f {} "$DEST/$d/" \;
  done
  cp -f "$J/out/inputs.json" "$J/out/model.json" "$DEST/" 2>/dev/null || true
  cp -f "$LOG" "$DEST/" 2>/dev/null || true
}

echo "[$(ts)] == 5. resume from $DEST/eval"
if [ -f "$DEST/eval/records.jsonl" ]; then
  for f in records.jsonl fingerprint.json config_history.jsonl eval_stdout.log; do
    [ ! -f "$DEST/eval/$f" ] || cp -f "$DEST/eval/$f" "$J/out/eval/$f"
  done
  echo "[$(ts)] restored $("$PY" "$H" records-progress "$J/out/eval/records.jsonl" --expected $((END - START)))"
else
  echo "[$(ts)] no journal yet: a fresh window"
fi

RF_EXIT=
if [ "$RF" = 1 ]; then
  echo "[$(ts)] == 6. router features, rows [$START,$END)"
  if [ -f "$DEST/router_features/router_features.json" ] && [ -f "$DEST/router_features/router_features.npz" ]; then
    cp -f "$DEST/router_features/"* "$J/out/router_features/"
    "$PY" - "$J/out/router_features" "$START" "$END" <<'EOF' && RF_EXIT=0 || RF_EXIT=
import hashlib, json, sys
from pathlib import Path
d, s, e = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
m = json.loads((d / "router_features.json").read_text())
ok = (m.get("start_idx") == s and m.get("end_idx") == e and m.get("n") == e - s
      and hashlib.sha256((d / "router_features.npz").read_bytes()).hexdigest() == m.get("npz_sha256"))
print("router features already in DEST:", "verified, kept" if ok else "do not match this window: recomputing")
sys.exit(0 if ok else 1)
EOF
  fi
  if [ "$RF_EXIT" != 0 ]; then
    rm -f "$J/out/router_features/"*
    set +e
    "$PY" -u scripts/benchmarks/inkling2_elastic_eval.py --mode router_features --data "$DATA" \
      --start_idx "$START" --end_idx "$END" --effort high --experts grouped_mm --out "$J/out/router_features" \
      > "$J/out/router_features/router_features_stdout.log" 2>&1
    RF_EXIT=$?
    set -e
    echo "[$(ts)] router features exit $RF_EXIT"
  fi
  copy_out
fi

echo "[$(ts)] == 7. eval $ARMS_ARG, rows [$START,$END)"
BUDGET=$(( JOB_TIMEOUT_MIN - ( $(date +%s) - T0 ) / 60 - RESERVE_MIN ))
MODELS=()
[ "$ARM" != p2r32_v2 ] || MODELS=(--models "p2r32_v2=adapter:$ADIR")
EVAL_EXIT=3
if [ "$BUDGET" -lt 5 ]; then
  echo "[$(ts)] only $BUDGET min of eval budget left: no item started (rerun to resume)"
else
  echo "[$(ts)] eval budget $BUDGET min (timeout ${JOB_TIMEOUT_MIN} min, reserve $RESERVE_MIN min); per-item lines -> $DEST/eval/eval_stdout.log"
  (
    while sleep "$SYNC_SEC"; do
      copy_out
      lease
      echo "[$(ts)] synced: $("$PY" "$H" records-progress "$J/out/eval/records.jsonl" --expected $((END - START)))"
    done
  ) &
  SYNC_PID=$!
  set +e
  "$PY" -u scripts/benchmarks/inkling2_elastic_eval.py --mode eval --data "$DATA" --start_idx "$START" --end_idx "$END" \
    ${MODELS[@]+"${MODELS[@]}"} --arms "$ARMS_ARG" --effort high --max_new_tokens 3072 --experts grouped_mm \
    --batch_size 1 --merge_adapter --time_budget_min "$BUDGET" --out "$J/out/eval" \
    >> "$J/out/eval/eval_stdout.log" 2>&1
  EVAL_EXIT=$?
  set -e
  rm -f "$J/out/eval/records.lock"  # the harness has exited: its lock file is not an output
  kill "$SYNC_PID" 2>/dev/null || true
  wait "$SYNC_PID" 2>/dev/null || true
  echo "[$(ts)] eval exit $EVAL_EXIT ($([ "$EVAL_EXIT" = 3 ] && echo 'incomplete: rerun the same command to resume' || echo done))"
fi

echo "[$(ts)] == 8. outputs -> $DEST"
PROGRESS=$("$PY" "$H" records-progress "$J/out/eval/records.jsonl" --expected $((END - START)))
echo "[$(ts)] $PROGRESS"
copy_out
"$PY" "$H" compare-dirs "$J/out/eval" "$DEST/eval" || die "the eval copy in $DEST is not the job's output"
[ "$RF" != 1 ] || "$PY" "$H" compare-dirs "$J/out/router_features" "$DEST/router_features" \
  || die "the router-features copy in $DEST is not the job's output"
export ST_RUN_ID=$RUN_ID ST_ARM=$ARM ST_ARMS=$ARMS_ARG ST_MODE=$MODE ST_START=$START ST_END=$END ST_ATTEMPT=$ATTEMPT \
  ST_EVAL_EXIT=$EVAL_EXIT ST_RF_EXIT=$RF_EXIT ST_TREE=$TREE_COMMIT ST_INPUTS_REPO=$INPUTS_REPO ST_INPUTS_REV=$INPUTS_REV \
  ST_MINI=$INKLING_REV ST_TIMEOUT=$JOB_TIMEOUT_MIN ST_BUDGET=$BUDGET ST_SETUP=$T_SETUP ST_WALL=$(( $(date +%s) - T0 )) \
  ST_PROGRESS=$PROGRESS
"$PY" - "$DEST" <<'EOF'
import json, os, sys
from pathlib import Path
e = os.environ
num = lambda k: int(e[k]) if e.get(k, "").lstrip("-").isdigit() else None
status = {
    "run_id": e["ST_RUN_ID"], "arm": e["ST_ARM"], "harness_arms": e["ST_ARMS"], "mode": e["ST_MODE"],
    "window": [int(e["ST_START"]), int(e["ST_END"])], "attempt": e["ST_ATTEMPT"],
    "eval_exit": num("ST_EVAL_EXIT"), "router_features_exit": num("ST_RF_EXIT"),
    "tree_commit": e["ST_TREE"], "inputs_repo": e["ST_INPUTS_REPO"], "inputs_revision": e["ST_INPUTS_REV"],
    "mini_revision": e["ST_MINI"], "image": e.get("HFEVAL_IMAGE"), "flavor": e.get("HFEVAL_FLAVOR"),
    "job_timeout_min": num("ST_TIMEOUT"), "eval_budget_min": num("ST_BUDGET"),
    "timing": {"setup_s": num("ST_SETUP"), "wall_s": num("ST_WALL"), **json.loads(e["ST_PROGRESS"])},
}
d = Path(sys.argv[1])
(d / "status.json").write_text(json.dumps(status, indent=1, sort_keys=True) + "\n")
with open(d / "attempts.jsonl", "a") as f:
    f.write(json.dumps(status, sort_keys=True) + "\n")
EOF
rm -f "$DEST/lease.json"
HOLD_LEASE=0
echo "[$(ts)] done: eval exit $EVAL_EXIT, router features exit ${RF_EXIT:-n/a}"
cp -f "$LOG" "$DEST/"
trap - EXIT  # from here on nothing is copied into DEST: the manifest below is final
"$PY" "$H" write-manifest "$DEST" > /dev/null  # last: it covers everything above, this attempt's log included
[ "$RF" != 1 ] || [ "$RF_EXIT" = 0 ] || exit 1
exit "$EVAL_EXIT"
