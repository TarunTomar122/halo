#!/bin/bash
# test_300 router run (PREREG_router_test300.md with its 2026-12-05 addendum): serial stock Mini, router v2
# (specp1:12:3.0, the pre-registered primary arm) and router v3 (specp1:12:3.0:look2x15, the secondary arm added before
# any router test record) in one process per item, 6 shards of 50; a state_mismatch decision gets the untimed partition
# check (PCHECK=mismatch). Defaults below; the header after this block is the pilot job's it was copied from.
# Router v2, option A live pilot on mlp: serial stock Mini (mini:3) vs greedy self-speculative decoding (specp1:K: the
# 1-loop LoRA p1 drafts at 1 pass, pristine Mini verifies at 3 passes) on N family-stratified cal items, alternating
# order, in ONE process on ONE h200_3g.71gb slice (research/elastic_loop/router_v2/specdec_smoke.py). Standalone: not
# the registered A1 runtime (no tree manifest, no store); RUNBOOK-specdec.md has the staging and fetch commands.
#   env  N (40; 0 = all 180)  ARMS (specp1:5; comma list of specp1:K[:tau])  SHARD (0/1; I/N of the selected items)
#        TREE ($H/halo-specdec: the rsynced tree)  EL_HF_HOME (node-local model cache, required)
#        A_P1 ($TREE/_inputs/loop1_p1r64_v2_anneal; sha256-pinned)  CAL_RECORDS ($TREE/_inputs/cal_a1_mini3.jsonl;
#        sha256-pinned; both staged with the tree)  CAL_DATA ($H/data/elastic_loop/mixed/cal_mixed_360.jsonl: the item rows, for grading)
#        OUT ($H/results/router_v2/specdec/n<N>_<ARMS>_<SHARD>_<commit8>)  RESERVE_MIN (15: one worst-case pair after
#        the budget)  DIAG (0; 1 = an extra UNTIMED diagnostics-mode spec pass per item: phase split, non-finite counts)
# Exit: 0 complete (one complete pair per selected id), 3 incomplete (resubmit the same env to resume: the run
# fingerprint must match, done ids are skipped, an interrupted item reruns), 2 non-finite logits (diagnostics / replays).
# Submit: sbatch --export=ALL,N=40,ARMS=specp1:5 research/elastic_loop/router_v2/halo-el-specdec.sbatch
#SBATCH -J halo-el-specdec-t300
#SBATCH -p Teaching
#SBATCH -w saxa
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
T_START=$(date +%s)
H=${EL_HOME:?set EL_HOME}
ts() { date -u +%H:%M:%S; }
die() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }
source "$H/setup/env.sh" || die "source $H/setup/env.sh"
EL_HF_HOME=${EL_HF_HOME:?set EL_HF_HOME (node-local model cache)}
[ -d "$EL_HF_HOME/hub" ] && [ ! -L "$EL_HF_HOME" ] || die "EL_HF_HOME=$EL_HF_HOME is not a model cache on $(hostname)"
[ -f "$EL_HF_HOME/STAGED" ] || echo "WARNING: no $EL_HF_HOME/STAGED marker (stage_local_models.sbatch)"
export HF_HOME=$EL_HF_HOME TMPDIR=$H/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export INKLING_EXPERTS_STRICT=1  # grouped_mm or fail: an eager fallback would make the timing meaningless
TREE=${TREE:-$H/halo-specdec-v3}  # the v2 + v3 tree (the old v2-only tree stays at $H/halo-specdec)
cd "$TREE" || die "TREE=$TREE"
export PYTHONPATH=$TREE
PY=$H/.venv/bin/python
N=${N:-0} ARMS=${ARMS:-specp1:12:3.0,specp1:12:3.0:look2x15} SHARD=${SHARD:-0/6}  # PREREG_router_test300.md + addendum
PCHECK=${PCHECK:-mismatch}
A_P1=${A_P1:-$TREE/_inputs/loop1_p1r64_v2_anneal}
CAL_RECORDS=${CAL_RECORDS:-$TREE/_inputs/test300_mini3.jsonl}  # the fast-mode run's stock records, text stripped
CAL_DATA=${CAL_DATA:-$TREE/_inputs/test_300.jsonl}
CAL_SHA256=4ca73044b5389c1ca1ab359c81e23d89f767b615ebfb6d9165a478e4d4c85d63  # test300_mini3.jsonl (300 ids)
DATA_SHA256=c9a859262f91ecad0706cd059d561c82edeef2de824b352871bd070217293700  # the sealed test_300.jsonl
COMMIT8=$(head -c 8 "$TREE/CODE_COMMIT" 2>/dev/null || echo nocommit)
OUT=${OUT:-$H/results/router_v2/specdec_test300/n${N}_${ARMS//[:,]/_}_${SHARD/\//of}_${COMMIT8}}
DIAG_FLAG=(); [ "${DIAG:-0}" = 1 ] && DIAG_FLAG=(--diagnostics)
[ -f "$CAL_RECORDS" ] && [ "$(sha256sum < "$CAL_RECORDS" | cut -d' ' -f1)" = "$CAL_SHA256" ] \
  || die "$CAL_RECORDS is not the pinned cal_a1_mini3.jsonl"
[ -f "$CAL_DATA" ] && [ "$(sha256sum < "$CAL_DATA" | cut -d' ' -f1)" = "$DATA_SHA256" ] || die "$CAL_DATA is not the pinned test_300.jsonl"
[ -f "$A_P1/adapter_model.safetensors" ] || die "no p1 adapter in $A_P1"  # the script checks its sha256 pin
# the job's time limit (minutes) from Slurm, so a -t override on the command line is honoured
lim=$(squeue -h -j "${SLURM_JOB_ID:-0}" -o %l 2>/dev/null)
if [[ $lim =~ ^(([0-9]+)-)?([0-9]+):([0-9]+):([0-9]+)$ ]]; then
  LIMIT_MIN=$(( ${BASH_REMATCH[2]:-0} * 1440 + 10#${BASH_REMATCH[3]} * 60 + 10#${BASH_REMATCH[4]} ))
else
  LIMIT_MIN=${LIMIT_MIN:-180}
fi
# 60 min reserve: one worst-case item (3 decodes, replays and a partition check on a long prefix) after the budget
BUDGET=$(( LIMIT_MIN - ${RESERVE_MIN:-60} - ($(date +%s) - T_START) / 60 ))
[ "$BUDGET" -gt 20 ] || die "no budget ($BUDGET min of $LIMIT_MIN)"
nvidia-smi -L
echo "[$(ts)] tree $TREE ($(cat "$TREE/CODE_COMMIT" 2>/dev/null || echo 'no CODE_COMMIT')), N=$N ARMS=$ARMS SHARD=$SHARD, budget $BUDGET min -> $OUT"
$PY -u research/elastic_loop/router_v2/specdec_smoke.py --records "$CAL_RECORDS" --data "$CAL_DATA" --p1 "$A_P1" \
  --arms "$ARMS" --n "$N" --shard "$SHARD" --max_new_tokens 3072 --effort high --experts grouped_mm \
  --time_budget_min "$BUDGET" --partition_check "$PCHECK" --out "$OUT" ${DIAG_FLAG[@]+"${DIAG_FLAG[@]}"}
rc=$?
echo "[$(ts)] exit $rc, $(wc -l < "$OUT/pairs.jsonl" 2>/dev/null || echo 0) pairs in $OUT"
[ "$rc" -eq 3 ] && echo "INCOMPLETE: resubmit with the same N / ARMS / SHARD (same tree) to resume"
exit $rc
