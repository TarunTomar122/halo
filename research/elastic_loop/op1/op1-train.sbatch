#!/bin/bash
# OP1 training (research/elastic_loop/PLAN-op1-onpolicy-study.md v2.1 section 2.4), EXPLORATORY: the anneal recipe with
# distill_alpha 1.0 (forward KL at T = 1 over the full vocabulary, CE logged only), apply_hard_labels false, LR 3e-5
# cosine 5 % warmup, 1 epoch, r64 / alpha 128 on the 120 modules, WARM-STARTED (init_adapter_from, fresh optimizer)
# from the verified read-only copy of checkpoint-77, on the eligible rollout rows (to_train_rows.py, pinned by
# EXPECTED_OP1_ROWS_SHA256), into a FRESH checkpoint dir. Before the model loads: the OP1 config check
# (op1_checks.py train-config: the anneal recipe + recipe.yaml overrides, NOT s4_checks), a job-private read-only copy
# of the rows and config, and the MASK AUDIT over EVERY eligible row with the trainer's own collator (mask_audit.py;
# any failing row aborts). The trainer runs with --verify_labels=true --verify_teacher_parity=true. The FINAL
# checkpoint is the adapter (no selection): its sha256 is written to $OP1/train/final_adapter.json and printed as
# EXPECTED_OP1_ADAPTER_SHA256, with the mask audit's eligible / trained / held-out counts. Not resumable: a failed
# attempt's checkpoint dir must be moved aside before resubmitting. The checkpoint dir is $H/checkpoints/op1-* (resolved;
# OP1_CKDIR anywhere else, e.g. a registered or selection-store path, is refused). Bounded and stoppable as every OP1 job.
# env: as op1-rollouts.sbatch plus EXPECTED_OP1_ROWS_SHA256 [OP1_CKDIR]
#SBATCH -J op1-train
#SBATCH -p Teaching
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH --no-requeue
#SBATCH -o op1/logs/%x-%j.boot
#SBATCH -e op1/logs/%x-%j.boot
OP1_JOB=research/elastic_loop/op1/op1-train.sbatch
set -uo pipefail
set +x
umask 027
export PYTHONDONTWRITEBYTECODE=1
# op1-boot:begin (identical in every op1-*.sbatch; tests/cpu/test_el_op1.py checks it)
die0() { echo "FAILED: $*" >&2; exit 1; }
H=${EL_HOME:-$HOME/halo-inkling}
OP1_HF_HOME=${HF_HOME:-}  # the operator's node-local cache: env.sh never decides it
[[ ${EXPECTED_SITE_ENV_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die0 "set EXPECTED_SITE_ENV_SHA256 (the probe job's)"
if [ ! -f "$H/setup/env.sh" ] || [ -L "$H/setup/env.sh" ] \
   || [ "$(sha256sum < "$H/setup/env.sh" | cut -d' ' -f1)" != "$EXPECTED_SITE_ENV_SHA256" ]; then
  die0 "$H/setup/env.sh is not EXPECTED_SITE_ENV_SHA256: not sourced"
fi
source "$H/setup/env.sh" || die0 "source $H/setup/env.sh"
set +x
export HF_HOME=$OP1_HF_HOME
# OP1's own tree, never the old eval tree (A1's cutover check reads that one)
[[ ${OP1_COMMIT:-} =~ ^[0-9a-f]{40}$ ]] || die0 "set OP1_COMMIT to the reviewed 40-hex commit of the OP1 tree"
OP1_TREE=$H/halo-op1-$OP1_COMMIT
[ -d "$OP1_TREE" ] && [ ! -L "$OP1_TREE" ] || die0 "$OP1_TREE is not the installed OP1 tree (RUNBOOK.md step 1)"
case "$(cd "$OP1_TREE" && pwd -P)" in *halo-eval-*) die0 "$OP1_TREE resolves into an eval tree: refused";; esac
[ "$(cd "$OP1_TREE" && pwd -P)" = "$(cd "$H" && pwd -P)/halo-op1-$OP1_COMMIT" ] || die0 "$OP1_TREE is not $H/halo-op1-<commit>"
PY=$H/.venv/bin/python
cd "$OP1_TREE" || die0 "cd $OP1_TREE"
M=$H/tree_manifests/$OP1_COMMIT.json
[[ ${EXPECTED_OP1_TREE_MANIFEST_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die0 "set EXPECTED_OP1_TREE_MANIFEST_SHA256"
[ -f "$M" ] && [ "$(sha256sum < "$M" | cut -d' ' -f1)" = "$EXPECTED_OP1_TREE_MANIFEST_SHA256" ] || die0 "$M is not the pinned manifest"
for a in research/elastic_loop/jobs/s4_checks.py research/elastic_loop/op1/op1_common.sh "$OP1_JOB=$0"; do
  p=${a%%=*} f=${a#*=}
  h=$([ -f "$f" ] && [ ! -L "$f" ] && sha256sum < "$f" | cut -d' ' -f1) || h=
  grep -Fxq -e "  \"$p\": \"$h\"," -e "  \"$p\": \"$h\"" "$M" || die0 "$f is not $p of the pinned tree manifest"
done
"$PY" -I research/elastic_loop/jobs/s4_checks.py tree-verify --tree "$OP1_TREE" --manifest "$M" \
  --manifest_sha "$EXPECTED_OP1_TREE_MANIFEST_SHA256" --commit "$OP1_COMMIT" >/dev/null || die0 "$OP1_TREE is not the tree of $OP1_COMMIT"
source research/elastic_loop/op1/op1_common.sh
# op1-boot:end
op1_bounded op1-train
op1_log op1-train  # the OP1 log, opened only now that $H/op1/logs is validated
op1_hf_home  # before any model load
op1_mini
op1_parent
[[ ${EXPECTED_OP1_ROWS_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die "set EXPECTED_OP1_ROWS_SHA256 (to_train_rows.py printed it)"
ROWS=$OP1/train_rows/op1_train_rows.jsonl
[ -f "$ROWS" ] && [ ! -L "$ROWS" ] && [ "$(sha_of "$ROWS")" = "$EXPECTED_OP1_ROWS_SHA256" ] || die "$ROWS is not the pinned rows"
NROWS=$("$PY" -c "import json, sys; print(json.load(open(sys.argv[1]))['rows'])" "$OP1/train_rows/train_rows_manifest.json") || die "rows manifest"
CKDIR=$("$PY" research/elastic_loop/op1/op1_checks.py out-path checkpoint "${OP1_CKDIR:-$H/checkpoints/op1-pass1-r64-onpolicy}") \
  || die "OP1_CKDIR=${OP1_CKDIR:-} is not a fresh $H/checkpoints/op1-* dir"
[ ! -e "$CKDIR" ] && [ ! -L "$CKDIR" ] || die "$CKDIR exists: OP1 trains into a FRESH output dir (move the old attempt aside)"
TR=$OP1/train/job-${SLURM_JOB_ID:-local}
op1_dir "$OP1/train" "$TR"  # every file below is written by name inside these: confined, no symlink in them
op1_file "$OP1/train/final_adapter.json"
cp "$ROWS" "$TR/rows.jsonl" && chmod 444 "$TR/rows.jsonl" || die "private rows"
[ "$(sha_of "$TR/rows.jsonl")" = "$EXPECTED_OP1_ROWS_SHA256" ] || die "the private rows copy differs"
CFG_JSON=$("$PY" research/elastic_loop/op1/op1_checks.py train-config "$(recipe training.config)" \
  --rows "$TR/rows.jsonl" --ckdir "$CKDIR" --private_out "$TR/train_config.yaml") || die "the OP1 config check"
CFG=$(jget "$CFG_JSON" train_config)
echo "config $CFG_JSON"
COMMON=(--model_name_or_path="$SNAP" --seed=42 --max_length=2048 --init_adapter_from="$PARENT")
echo "[$(ts)] mask audit over all $NROWS eligible rows"
"$PY" -u research/elastic_loop/op1/mask_audit.py --expected_rows "$NROWS" --audit_out "$TR/mask_audit.json" -- \
  "$CFG" "${COMMON[@]}" --output_dir="$TR/audit_run" || die "the mask audit (see $TR/mask_audit.json): training not started"
nvidia-smi -L
echo "[$(ts)] train -> $CKDIR"
set +e
"$PY" -u scripts/training/distillation/inkling2_pass_distill.py "$CFG" "${COMMON[@]}" \
  --verify_labels=true --verify_teacher_parity=true --output_dir="$CKDIR" 2>&1 \
  | "$PY" research/elastic_loop/op1/op1_checks.py tee op1 "$TR/train.log"  # checked, then opened (no link followed)
RCS=("${PIPESTATUS[@]}")
set -u
[ "${RCS[0]}" -eq 0 ] && [ "${RCS[1]}" -eq 0 ] || die "training exit ${RCS[0]} (log ${RCS[1]})"
[ "$(sha_of "$TR/rows.jsonl")" = "$EXPECTED_OP1_ROWS_SHA256" ] || die "the private rows changed during training"
op1_adapter "$PARENT" "$EXPECTED_A1_SHA256" "$PARENT_CONFIG_SHA"
shopt -s nullglob; FINAL=("$CKDIR"/checkpoint-*); shopt -u nullglob
[ ${#FINAL[@]} -eq 1 ] || die "expected exactly one (the final) checkpoint in $CKDIR, found ${#FINAL[@]}"
chmod -R a-w "$FINAL" || die "chmod a-w $FINAL"
SHAS=$("$PY" research/elastic_loop/op1/op1_checks.py adapter-sha "$FINAL") || die "adapter sha"
# the final pin, with the mask audit's counts (eligible = audited = trained + held out): analyze.py reports them
op1_file "$OP1/train/final_adapter.json"
"$PY" research/elastic_loop/op1/op1_checks.py final-record "$SHAS" "$FINAL" "$EXPECTED_OP1_ROWS_SHA256" \
  "$EXPECTED_A1_SHA256" "$SLURM_JOB_ID" "$NROWS" "$TR/mask_audit.json" > "$OP1/train/final_adapter.json" \
  && chmod 444 "$OP1/train/final_adapter.json" || die "final_adapter.json"
echo "[$(ts)] final adapter $FINAL"
echo "EXPECTED_OP1_ADAPTER_SHA256=$(jget "$SHAS" adapter_model.safetensors)"
