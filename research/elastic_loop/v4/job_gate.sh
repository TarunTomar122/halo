#!/bin/bash
# Router v4 offline gate (BRIEF-v4-draft-retrain.md; pre-registered in recipe_v4.yaml `gate`), run INSIDE the halo
# container on ONE H200 after job_train.sh:
#   docker run --gpus '"device=0"' --ipc=host -e HF_HOME=/hf -v $HF_CACHE:/hf -v $TREE:/code:ro -v $IN:/inputs:ro \
#     -v $OUT:/outputs -e EXPECTED_V4_TREE_SHA256=... -e EXPECTED_V4_ADAPTER_SHA256=... \
#     -e EXPECTED_V4_ADAPTER_CONFIG_SHA256=... $IMAGE bash /code/research/elastic_loop/v4/job_gate.sh
# 1. /code is the reviewed tree, one H200, Mini at the pinned revision (offline), the cal records pinned
# 2. gate_tf.py: teacher-forced agreement of stock3 / p1 (checkpoint-77, /inputs/parent/checkpoint-77) / p1acc
#    (/outputs/train/p1acc, pinned by the training job's digests, which final_adapter.json must hold) with stock's serial
#    token on the 180 cal-A stock trajectories: per-position agreement and top1 - top2 margins -> teacher_forced.npz
# 3. gate_verdict.py (CPU): token-weighted agreement >= 91.0 %, no family down > 1.0 point, simulated v4 / v3 <= 0.95
#    with paired upper 95 % < 1, BOTH with lookup (look2x15, K 12, tau 3.0) -> gate.json, V4_GATE=GO | NO-GO
# Outputs: /outputs/gate/{teacher_forced.npz, tf_summary.json, gate.json, gate.log}. V4_GATE_SMOKE=N runs N items only
# (never a gate: the verdict step refuses an incomplete npz).
set -euo pipefail
set +x
ts() { date -u +%H:%M:%S; }
die() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }
[ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE would strip the checks"
PY=${V4_PY:-python}
CODE=/code IN=/inputs TRAIN=/outputs/train OUT=/outputs/gate
cd "$CODE" || die "cd $CODE"
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True INKLING_EXPERTS_STRICT=1
CHK=research/elastic_loop/v4/v4_checks.py
recipe() { "$PY" "$CHK" recipe "$1"; }
jget() { "$PY" -c "import json, sys; print(json.loads(sys.argv[1])[sys.argv[2]])" "$1" "$2"; }
for v in EXPECTED_V4_TREE_SHA256 EXPECTED_V4_ADAPTER_SHA256 EXPECTED_V4_ADAPTER_CONFIG_SHA256; do
  [[ ${!v:-} =~ ^[0-9a-f]{64}$ ]] || die "set $v"
done
TREE=$("$PY" "$CHK" tree-digest "$CODE") || die "tree digest"
[ "$(jget "$TREE" tree_sha256)" = "$EXPECTED_V4_TREE_SHA256" ] || die "/code is not the reviewed tree ($TREE)"
NGPU=$(nvidia-smi -L | grep -c '^GPU ') || die "nvidia-smi"
[ "$NGPU" -eq 1 ] && nvidia-smi -L | grep -q "H200" || die "need exactly one visible H200"
REPO=$(recipe mini.repo) REV=$(recipe mini.revision)
SNAP=${HF_HOME:?set HF_HOME}/hub/models--${REPO//\//--}/snapshots/$REV
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 INKLING_REPO=$REPO INKLING_REV=$REV
"$PY" "$CHK" snapshot "$SNAP" >/dev/null && [ -f "$SNAP/config.json" ] || die "$SNAP is not a local $REPO@$REV (run job_train.sh first)"
CAL=$IN/cal_a1_mini3.jsonl
"$PY" "$CHK" verify-file "$CAL" "$(recipe data.cal_records_sha256)" >/dev/null || die "$CAL is not the pinned cal records"
P1=$IN/parent/$(recipe training.parent_checkpoint_name)
P1ACC=$TRAIN/p1acc
"$PY" -c "import json, sys; d = json.load(open(sys.argv[1]))
assert d['adapter_model.safetensors'] == sys.argv[2] and d['adapter_config.json'] == sys.argv[3]" \
  "$TRAIN/final_adapter.json" "$EXPECTED_V4_ADAPTER_SHA256" "$EXPECTED_V4_ADAPTER_CONFIG_SHA256" \
  || die "the pinned p1acc digests are not the training job's final_adapter.json"
[ ! -e "$OUT/gate.json" ] || die "$OUT/gate.json exists: move the previous gate aside"
mkdir -p "$OUT"
SMOKE=()
[ -z "${V4_GATE_SMOKE:-}" ] || SMOKE=(--max_items "$V4_GATE_SMOKE")
echo "[$(ts)] teacher forcing: stock3 / p1 / p1acc on the cal-A records"
set +e
"$PY" -u research/elastic_loop/v4/gate_tf.py --records "$CAL" --p1 "$P1" --p1acc "$P1ACC" \
  --p1acc_sha "$EXPECTED_V4_ADAPTER_SHA256" --p1acc_config_sha "$EXPECTED_V4_ADAPTER_CONFIG_SHA256" --out "$OUT" \
  "${SMOKE[@]}" 2>&1 | tee "$OUT/gate.log"
RCS=("${PIPESTATUS[@]}")
set -e
[ "${RCS[0]}" -eq 0 ] && [ "${RCS[1]}" -eq 0 ] || die "gate_tf exit ${RCS[0]} (incomplete: 3)"
[ -z "${V4_GATE_SMOKE:-}" ] || { echo "[$(ts)] smoke run of $V4_GATE_SMOKE items: no verdict"; exit 0; }
echo "[$(ts)] verdict"
"$PY" -u research/elastic_loop/v4/gate_verdict.py --npz "$OUT/teacher_forced.npz" --records "$CAL" \
  --out "$OUT/gate.json" 2>&1 | tee -a "$OUT/gate.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || die "gate_verdict"
