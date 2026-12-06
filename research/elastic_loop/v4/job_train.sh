#!/bin/bash
# Router v4 draft retrain (research/elastic_loop/router_v2/BRIEF-v4-draft-retrain.md, Astra GO option A), run INSIDE the
# halo container on ONE H200:
#   image public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
#   docker run --gpus '"device=0"' --ipc=host -e HF_HOME=/hf -v $HF_CACHE:/hf -v $TREE:/code:ro -v $IN:/inputs:ro \
#     -v $OUT:/outputs -e EXPECTED_V4_TREE_SHA256=... -e EXPECTED_V4_PARTIAL_SHA256=... -e EXPECTED_V4_ROWS_SHA256=... \
#     $IMAGE bash /code/research/elastic_loop/v4/job_train.sh
# p1acc = checkpoint-77 retrained with OP1's recipe (distill_alpha 1.0: forward KL at T = 1 over the full vocabulary,
# apply_hard_labels false, LR 3e-5 cosine 5 % warmup, 1 epoch, effective batch 8, max_length 2048, seed 42,
# test_size 0.03, r64 / alpha 128 on the 120 modules), WARM-STARTED (init_adapter_from, fresh optimizer) from a verified
# read-only copy of checkpoint-77, on the pinned v4 rows, into a FRESH output dir; the FINAL checkpoint is the adapter.
# NOT OP1: own rows, config, output dir and adapter.
# Steps (any failure stops the job before training):
#   1. /code is the reviewed tree (EXPECTED_V4_TREE_SHA256: v4_checks.py tree-digest of the commit's `git archive`);
#      exactly one H200 visible
#   2. Mini at the pinned revision under $HF_HOME (downloaded only with V4_ALLOW_DOWNLOAD=1), then offline
#   3. every input pinned: sets manifest, attempt journal, verified traces, cal records (recipe_v4.yaml), the partial
#      manifest and the rows (EXPECTED_V4_PARTIAL_SHA256 / EXPECTED_V4_ROWS_SHA256, printed by build_rows.py)
#   4. the rows REBUILT from the raw inputs with every rollout round trip recomputed by the Mini tokenizer, byte-equal
#   5. the parent checkpoint-77 verified (weights + config) and copied read-only; the config check (OP1's own + v4's)
#   6. the MASK AUDIT over EVERY row of both sources with the trainer's own collator (mask_audit_v4.py)
#   7. training with --verify_labels=true --verify_teacher_parity=true (the first update's adapter-off teacher logits
#      must be bit-identical; the log must show the parity report)
#   8. the final adapter (and its sha256) to /outputs/train/p1acc, final_adapter.json with the audit's counts
# Inputs (read-only /inputs):
#   op1/sets/{manifest.json,op1_R_768.jsonl}  op1/rollouts/{attempts_op1R.jsonl,config_op1R.3774531.json}
#   traces/verified_traces_s4p_p1.jsonl  cal_a1_mini3.jsonl  parent/checkpoint-77/{adapter_model.safetensors,
#   adapter_config.json}  v4_rows/{op1R_partial_manifest.json,v4_train_rows.jsonl,v4_rows_manifest.json}
# Outputs (/outputs/train, must not hold a previous attempt): p1acc/ (adapter + SHA256SUMS), final_adapter.json,
#   mask_audit.json, rows_verify.json, train.log, train_config.yaml, v4-pass1-r64-acc/ (the trainer's dir), parent/
set -euo pipefail
set +x
umask 022
ts() { date -u +%H:%M:%S; }
die() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }
sha_of() { sha256sum < "$1" | cut -d' ' -f1; }
[ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE would strip the checks"
PY=${V4_PY:-python}
CODE=/code IN=/inputs OUT=/outputs/train
cd "$CODE" || die "cd $CODE"
export PYTHONPATH=$CODE PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True INKLING_EXPERTS_STRICT=1
CHK=research/elastic_loop/v4/v4_checks.py
recipe() { "$PY" "$CHK" recipe "$1"; }
jget() { "$PY" -c "import json, sys; print(json.loads(sys.argv[1])[sys.argv[2]])" "$1" "$2"; }
pin() { [[ $2 =~ ^[0-9a-f]{64}$ ]] || die "pin for $1 is not a sha256"; "$PY" "$CHK" verify-file "$1" "$2" >/dev/null || die "$1 is not its pin ${2:0:12}"; }

# 1. the tree and the GPU
for v in EXPECTED_V4_TREE_SHA256 EXPECTED_V4_PARTIAL_SHA256 EXPECTED_V4_ROWS_SHA256; do
  [[ ${!v:-} =~ ^[0-9a-f]{64}$ ]] || die "set $v"
done
TREE=$("$PY" "$CHK" tree-digest "$CODE") || die "tree digest"
[ "$(jget "$TREE" tree_sha256)" = "$EXPECTED_V4_TREE_SHA256" ] || die "/code is not the reviewed tree ($TREE)"
echo "[$(ts)] tree $TREE"
NGPU=$(nvidia-smi -L | grep -c '^GPU ') || die "nvidia-smi"
[ "$NGPU" -eq 1 ] && nvidia-smi -L | grep -q "H200" || die "need exactly one visible H200 (got: $(nvidia-smi -L | tr '\n' ';'))"
nvidia-smi -L

# 2. Mini at the pinned revision
[ -n "${HF_HOME:-}" ] && [ -d "$HF_HOME" ] || die "set HF_HOME to the model cache directory"
REPO=$(recipe mini.repo) REV=$(recipe mini.revision)
SNAP=$HF_HOME/hub/models--${REPO//\//--}/snapshots/$REV
if [ "${V4_ALLOW_DOWNLOAD:-0}" = 1 ]; then  # always (re)run: snapshot_download resumes an interrupted download
  echo "[$(ts)] fetching / resuming $REPO@$REV"
  HF_HUB_OFFLINE=0 "$PY" -c "import sys; from huggingface_hub import snapshot_download as d; d(sys.argv[1], revision=sys.argv[2])" \
    "$REPO" "$REV" || die "download $REPO@$REV"
fi
[ -f "$SNAP/config.json" ] || die "$SNAP is missing (set V4_ALLOW_DOWNLOAD=1 to fetch $REPO@$REV, public)"
# the snapshot must be COMPLETE before going offline: every weight shard the index names, plus the MTP file
"$PY" - "$SNAP" <<'PYEOF' || die "$SNAP is incomplete (rerun with V4_ALLOW_DOWNLOAD=1)"
import json, os, sys
s = sys.argv[1]
idx = json.load(open(os.path.join(s, "model.safetensors.index.json")))
need = sorted(set(idx["weight_map"].values())) + ["config.json", "tokenizer.json", "tokenizer_config.json"]
missing = [f for f in need if not os.path.isfile(os.path.join(s, f)) or os.path.getsize(os.path.join(s, f)) == 0]
sys.exit(f"missing {missing}" if missing else 0)
PYEOF
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 INKLING_REPO=$REPO INKLING_REV=$REV
"$PY" "$CHK" snapshot "$SNAP" >/dev/null || die "$SNAP is not $REPO@$REV"
[ "$("$PY" -c "import sys; sys.path.insert(0, 'scripts/benchmarks'); import inkling2_elastic_eval as ev; print(ev.mini_path())")" = "$SNAP" ] \
  || die "the harness's mini_path() is not $SNAP"
echo "[$(ts)] mini $SNAP"

# 3. every input pinned
pin "$IN/op1/sets/manifest.json" "$(recipe data.sets_manifest_sha256)"
pin "$IN/op1/rollouts/attempts_op1R.jsonl" "$(recipe data.attempts_sha256)"
pin "$IN/traces/verified_traces_s4p_p1.jsonl" "$(recipe data.verified_traces_sha256)"
pin "$IN/cal_a1_mini3.jsonl" "$(recipe data.cal_records_sha256)"
ROWS_IN=$IN/v4_rows/$(recipe data.rows_file) PARTIAL=$IN/v4_rows/$(recipe data.partial_file)
pin "$PARTIAL" "$EXPECTED_V4_PARTIAL_SHA256"
pin "$ROWS_IN" "$EXPECTED_V4_ROWS_SHA256"
NROWS=$("$PY" -c "import json, sys; d = json.load(open(sys.argv[1])); assert d['rows_sha256'] == sys.argv[2]; print(d['rows'])" \
  "$IN/v4_rows/$(recipe data.manifest_file)" "$EXPECTED_V4_ROWS_SHA256") || die "the rows manifest is not the pinned rows'"
[ ! -e "$OUT/final_adapter.json" ] && [ ! -e "$OUT/p1acc" ] || die "$OUT holds a previous attempt: move it aside"
mkdir -p "$OUT"
echo "[$(ts)] inputs pinned; $NROWS rows"

# 4. the rows rebuilt with the Mini tokenizer's round trip, byte-equal
"$PY" -u research/elastic_loop/v4/build_rows.py verify --sets "$IN/op1/sets" --attempts "$IN/op1/rollouts/attempts_op1R.jsonl" \
  --partial "$PARTIAL" --expected_partial_sha "$EXPECTED_V4_PARTIAL_SHA256" --verified "$IN/traces/verified_traces_s4p_p1.jsonl" \
  --cal "$IN/cal_a1_mini3.jsonl" --mini_tokenizer "$SNAP" --expected_rows_sha "$EXPECTED_V4_ROWS_SHA256" \
  --record "$OUT/rows_verify.json" || die "the rows do not rebuild from the raw inputs with the Mini tokenizer"

# 5. parent copy and config
PARENT=$OUT/parent/$(recipe training.parent_checkpoint_name)
PARENT_SHA=$(recipe training.parent_adapter_sha256) PARENT_CONFIG_SHA=$(recipe training.parent_adapter_config_sha256)
"$PY" "$CHK" copy-parent "$IN/parent/$(recipe training.parent_checkpoint_name)" "$PARENT" || die "parent copy"
CKDIR=$OUT/$(recipe training.output_dir_name)
[ ! -e "$CKDIR" ] && [ ! -L "$CKDIR" ] || die "$CKDIR exists: v4 trains into a FRESH output dir"
mkdir -p "$OUT/job"
ROWS=$OUT/job/$(recipe data.rows_file)
cp "$ROWS_IN" "$ROWS" && chmod 444 "$ROWS" || die "private rows"
[ "$(sha_of "$ROWS")" = "$EXPECTED_V4_ROWS_SHA256" ] || die "the private rows copy differs"
CFG_JSON=$("$PY" "$CHK" train-config "$(recipe training.config)" --rows "$ROWS" --ckdir "$CKDIR" \
  --private_out "$OUT/train_config.yaml") || die "the v4 config check"
CFG=$(jget "$CFG_JSON" train_config)
echo "[$(ts)] config $CFG_JSON"
COMMON=(--model_name_or_path="$SNAP" --seed=42 --max_length=2048 --init_adapter_from="$PARENT")

# 6. mask audit over every row
echo "[$(ts)] mask audit over all $NROWS rows"
"$PY" -u research/elastic_loop/v4/mask_audit_v4.py --expected_rows "$NROWS" --audit_out "$OUT/mask_audit.json" -- \
  "$CFG" "${COMMON[@]}" --output_dir="$OUT/job/audit_run" || die "the mask audit (see $OUT/mask_audit.json): training not started"

# 7. train
echo "[$(ts)] train -> $CKDIR"
set +e
"$PY" -u scripts/training/distillation/inkling2_pass_distill.py "$CFG" "${COMMON[@]}" \
  --verify_labels=true --verify_teacher_parity=true --output_dir="$CKDIR" 2>&1 | tee "$OUT/train.log"
RCS=("${PIPESTATUS[@]}")
set -e
[ "${RCS[0]}" -eq 0 ] && [ "${RCS[1]}" -eq 0 ] || die "training exit ${RCS[0]} (tee ${RCS[1]})"
grep -q "Teacher parity after step 1" "$OUT/train.log" || die "no first-update teacher parity report in the training log"
! grep -q "teacher parity FAILED" "$OUT/train.log" || die "teacher parity FAILED"

# 8. the final adapter
[ "$(sha_of "$ROWS")" = "$EXPECTED_V4_ROWS_SHA256" ] || die "the private rows changed during training"
"$PY" "$CHK" adapter-verify "$PARENT" "$PARENT_SHA" --config_sha "$PARENT_CONFIG_SHA" >/dev/null || die "the parent copy changed"
shopt -s nullglob; FINAL=("$CKDIR"/checkpoint-*); shopt -u nullglob
[ ${#FINAL[@]} -eq 1 ] || die "expected exactly one (the final) checkpoint in $CKDIR, found ${#FINAL[@]}"
chmod -R a-w "$FINAL" || die "chmod a-w $FINAL"
SHAS=$("$PY" "$CHK" adapter-sha "$FINAL") || die "adapter sha"
"$PY" "$CHK" lora-only "$FINAL" >/dev/null || die "the final adapter is not a weight-only LoRA (the live harness would refuse it)"
mkdir "$OUT/p1acc"
for f in adapter_model.safetensors adapter_config.json; do cp "$FINAL/$f" "$OUT/p1acc/$f"; done
(cd "$OUT/p1acc" && sha256sum adapter_model.safetensors adapter_config.json > SHA256SUMS && chmod 444 ./*)
"$PY" "$CHK" adapter-verify "$OUT/p1acc" "$(jget "$SHAS" adapter_model.safetensors)" \
  --config_sha "$(jget "$SHAS" adapter_config.json)" >/dev/null || die "the p1acc copy differs from the final checkpoint"
"$PY" "$CHK" final-record "$SHAS" "$FINAL" "$EXPECTED_V4_ROWS_SHA256" "${V4_RUN_ID:-$(hostname)-$$}" "$NROWS" \
  "$OUT/mask_audit.json" > "$OUT/final_adapter.json" && chmod 444 "$OUT/final_adapter.json" || die "final_adapter.json"
echo "[$(ts)] final adapter $FINAL -> $OUT/p1acc"
echo "EXPECTED_V4_ADAPTER_SHA256=$(jget "$SHAS" adapter_model.safetensors)"
echo "EXPECTED_V4_ADAPTER_CONFIG_SHA256=$(jget "$SHAS" adapter_config.json)"
