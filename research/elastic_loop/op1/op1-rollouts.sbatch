#!/bin/bash
# OP1 rollouts (research/elastic_loop/PLAN-op1-onpolicy-study.md v2.1 section 2.3), EXPLORATORY: ONE raw attempt per R
# item (768) by the anneal p1 (checkpoint-77, a verified read-only copy) at 1 pass, greedy, effort high,
# max_new_tokens 1024 (recipe.yaml `rollout`), on the harness's generate_traces journal: attempts_op1R.jsonl keeps EVERY
# attempt (generated token ids, grade, parse flag, the raw truncated flag, round trip); its verified-trace file and
# rejection rules are NOT used (to_train_rows.py decides eligibility, structurally). Batched only at a ZERO-mismatch
# batch-parity tolerance (--batch_mismatch_tol 0, no --no_parity_fallback: one mismatched probe item drops the run to
# serial). --job_id: the harness persists config_op1R.<job>.json (the parity record, the effective batch size) BEFORE
# its first journal append and stamps every attempt with the job id. Resumable: resubmit until it prints COMPLETE
# (exit 0; 3 = incomplete: the time budget ran out).
# A1 has resource priority: submit only on a slice A1 does not need; never after A1's destination workers start. The
# job refuses to start under the stop flag ($H/op1/STOP) or with a time limit above recipe.yaml jobs.max_minutes;
# op1_stop.sh cancels it (RUNBOOK.md "A1-priority stop").
# env (the probe job's, plus): OP1_COMMIT EXPECTED_OP1_TREE_MANIFEST_SHA256 EXPECTED_SITE_ENV_SHA256 HF_HOME
#      EXPECTED_MODELS_SHA256 (HF_HOME's STAGED) EXPECTED_OP1_SETS_SHA256 EXPECTED_A1_SHA256 [A1: the parent to copy
#      when $OP1/parent/checkpoint-77 is absent; RUNBOOK.md makes the copy before any job] [OP1_ROOT] [BUDGET_MIN]
#   export HF_HOME=/disk/scratch/$USER/hf_el   # in the submitting process (RUNBOOK.md gpu(), step 2)
#   sbatch -w saxa --export=ALL,OP1_COMMIT=$C,EXPECTED_OP1_TREE_MANIFEST_SHA256=$M,EXPECTED_SITE_ENV_SHA256=$ENVSHA,\
#     EXPECTED_MODELS_SHA256=$MODELS,EXPECTED_OP1_SETS_SHA256=$SETS,\
#     EXPECTED_A1_SHA256=$A1SHA $H/halo-op1-$C/research/elastic_loop/op1/op1-rollouts.sbatch   (RUNBOOK.md step 5)
# Slurm's own -o / -e file (%x-%j.boot) is the bootstrap output only, in $H/op1/logs as RUNBOOK.md gpu() validated it
# before submission; the job re-validates that dir (op1_common.sh) and only then opens its OP1 log (op1_log).
#SBATCH -J op1-rollouts
#SBATCH -p Teaching
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH -t 03:30:00
#SBATCH --no-requeue
#SBATCH -o op1/logs/%x-%j.boot
#SBATCH -e op1/logs/%x-%j.boot
OP1_JOB=research/elastic_loop/op1/op1-rollouts.sbatch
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
op1_bounded op1-rollouts
op1_log op1-rollouts  # the OP1 log, opened only now that $H/op1/logs is validated
op1_hf_home  # before any model load
op1_mini
op1_sets
op1_parent
OUT=$OP1/rollouts
op1_dir "$OUT"  # the harness writes only by name inside it: confined, no symlink in it
TAG=op1R
"$PY" research/elastic_loop/op1/op1_checks.py rollout-status "$OUT/attempts_$TAG.jsonl" "$R_FILE" && { echo "COMPLETE already"; exit 0; }
NAME=$(recipe rollout.model_name) ARM=$(recipe rollout.arm)
echo "[$(ts)] rollouts $ARM on $R_FILE -> $OUT (job ${SLURM_JOB_ID:-?})"
nvidia-smi -L
"$PY" -u scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces --data "$R_FILE" \
  --models "$NAME=adapter:$PARENT" --arms "$ARM" --merge_adapter --experts grouped_mm \
  --effort "$(recipe rollout.effort)" --max_new_tokens "$(recipe rollout.max_new_tokens)" \
  --max_length "$(recipe rollout.max_length)" --batch_size "$(recipe rollout.batch_size)" \
  --batch_check "$(recipe rollout.batch_check)" --batch_check_tokens "$(recipe rollout.batch_check_tokens)" \
  --batch_mismatch_tol "$(recipe rollout.batch_mismatch_tol)" \
  --shard_name "$TAG" --job_id "$SLURM_JOB_ID" --time_budget_min "${BUDGET_MIN:-190}" --out "$OUT"
rc=$?
[ "$rc" -eq 0 ] || die "generate_traces exit $rc"
if "$PY" research/elastic_loop/op1/op1_checks.py rollout-status "$OUT/attempts_$TAG.jsonl" "$R_FILE"; then
  echo "[$(ts)] COMPLETE: every R item has its one attempt"
  exit 0
fi
echo "[$(ts)] INCOMPLETE: resubmit the same job to resume"
exit 3
