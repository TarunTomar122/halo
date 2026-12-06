#!/bin/bash
# OP1 evaluation (research/elastic_loop/PLAN-op1-onpolicy-study.md v2.1 section 2.5), EXPLORATORY and EMBARGOED (section
# 0: no outcome is analysed or shown before A1's dev disposition or A1's end; this job prints completion counts only):
# E (120 items) under THREE single-arm invocations, sequential in one allocation, identical merge settings
# (--merge_adapter, no --gpu_bank: each invocation loads only its own weights, so the OP1 adapter is never banked):
# p1anneal:1 (the verified parent copy), p1op1:1 (the final OP1 checkpoint, pinned by EXPECTED_OP1_ADAPTER_SHA256),
# mini:3. Greedy, batch 1, effort high, max_new_tokens 3072, experts grouped_mm, the cal grader. Resumable per arm:
# resubmit until it prints COMPLETE (exit 3: the allocation's time ran out). An arm's journal is skipped as complete, or
# resumed, only after its run fingerprint verifies (op1_checks.py eval-status: the arm's own weights and config, the
# frozen E's digest, the decoding); a foreign or changed run fails the job. Bounded and stoppable as every OP1 job.
# env: as op1-rollouts.sbatch plus EXPECTED_OP1_ADAPTER_SHA256
#SBATCH -J op1-eval
#SBATCH -p Teaching
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH -t 04:30:00
#SBATCH --no-requeue
#SBATCH -o op1/logs/%x-%j.boot
#SBATCH -e op1/logs/%x-%j.boot
OP1_JOB=research/elastic_loop/op1/op1-eval.sbatch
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
op1_bounded op1-eval
op1_log op1-eval  # the OP1 log, opened only now that $H/op1/logs is validated
op1_hf_home  # before any model load
T_START=$(date +%s)
END=${SLURM_JOB_END_TIME:-}
if ! [[ $END =~ ^[0-9]+$ ]]; then
  LEFT=$(el_time_left "$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %L 2>/dev/null | head -n 1 | tr -d '[:space:]')") || LEFT=$((270 * 60))
  END=$(( T_START + LEFT ))
fi
op1_mini
op1_sets
op1_parent
[[ ${EXPECTED_OP1_ADAPTER_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die "set EXPECTED_OP1_ADAPTER_SHA256 (op1-train.sbatch printed it)"
FA=$(cat "$OP1/train/final_adapter.json") || die "$OP1/train/final_adapter.json"
[ "$(jget "$FA" adapter_model.safetensors)" = "$EXPECTED_OP1_ADAPTER_SHA256" ] || die "final_adapter.json is not EXPECTED_OP1_ADAPTER_SHA256"
OP1_ADAPTER=$(jget "$FA" checkpoint) && OP1_CONFIG_SHA=$(jget "$FA" adapter_config.json) || die "final_adapter.json"
op1_adapter "$OP1_ADAPTER" "$EXPECTED_OP1_ADAPTER_SHA256" "$OP1_CONFIG_SHA"
arm_pins() {  # ARM -> MODELS (its weights, and only its) and PIN (eval-status: the weights / config its run must name)
  case ${1%%:*} in
    p1anneal) MODELS=(--models "p1anneal=adapter:$PARENT"); PIN=(--weights_sha "$EXPECTED_A1_SHA256" --config_sha "$PARENT_CONFIG_SHA") ;;
    p1op1)    MODELS=(--models "p1op1=adapter:$OP1_ADAPTER"); PIN=(--weights_sha "$EXPECTED_OP1_ADAPTER_SHA256" --config_sha "$OP1_CONFIG_SHA") ;;
    mini)     MODELS=(); PIN=() ;;
    *)        die "no weights for eval arm $1" ;;
  esac
}
arm_status() {  # ARM [QUIET]: 0 complete, 3 incomplete; a foreign or changed run (exit 1) fails the job
  local st
  arm_pins "$1"
  "$PY" research/elastic_loop/op1/op1_checks.py eval-status "$OP1/eval/${1%%:*}/records.jsonl" "$E_FILE" "$1" ${PIN[@]+"${PIN[@]}"} > "${2:-/dev/stdout}"
  st=$?
  [ "$st" -eq 0 ] || [ "$st" -eq 3 ] || die "$1: $OP1/eval/${1%%:*} is not this arm's run on the frozen E (its fingerprint): refused"
  return "$st"
}
nvidia-smi -L
ARMS=$("$PY" -c "import sys; sys.path.insert(0, 'research/elastic_loop/op1'); import recipe as rc; print(' '.join(rc.RECIPE['eval']['arms']))")
for ARM in $ARMS; do
  NAME=${ARM%%:*} OUT=$OP1/eval/$NAME
  op1_dir "$OP1/eval" "$OUT"  # the harness and the log write only by name inside it: confined, no symlink in it
  [ ! -e "$STOP_FLAG" ] || die "$STOP_FLAG appeared (the A1-priority stop): no further arm starts"
  if arm_status "$ARM"; then continue; fi
  arm_pins "$ARM"
  BUDGET=$(( (END - $(date +%s)) / 60 - 15 ))
  [ "$BUDGET" -gt 10 ] || { echo "[$(ts)] INCOMPLETE: no time left for $ARM; resubmit"; exit 3; }
  echo "[$(ts)] $ARM on $E_FILE -> $OUT (budget $BUDGET min)"
  "$PY" -u scripts/benchmarks/inkling2_elastic_eval.py --mode eval --data "$E_FILE" --arms "$ARM" \
    ${MODELS[@]+"${MODELS[@]}"} --merge_adapter --experts "$(recipe eval.experts)" --batch_size "$(recipe eval.batch_size)" \
    --effort "$(recipe eval.effort)" --max_new_tokens "$(recipe eval.max_new_tokens)" \
    --time_budget_min "$BUDGET" --out "$OUT" > "$OUT/eval.${SLURM_JOB_ID:-local}.log" 2>&1
  rc=$?
  arm_status "$ARM"
  [ "$rc" -eq 3 ] && { echo "[$(ts)] INCOMPLETE: $ARM hit the time budget; resubmit to resume"; exit 3; }
  [ "$rc" -eq 0 ] || die "$ARM exit $rc (log $OUT/eval.${SLURM_JOB_ID:-local}.log)"
done
for ARM in $ARMS; do
  arm_status "$ARM" /dev/null || { echo "[$(ts)] INCOMPLETE: $ARM; resubmit"; exit 3; }
done
echo "[$(ts)] COMPLETE: all three arms on E (embargoed: analyze.py only after A1's dev disposition)"
