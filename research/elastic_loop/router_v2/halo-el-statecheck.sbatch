#!/bin/bash
# Partition check of the cal-B v3 run's two state_mismatch flags (PREREG_v3_calB.md, addendum): serial stock Mini
# (mini:3), router v2 and router v3 on the flagged ids (fresh-set mode, no stored records), every divergence decision
# followed by the UNTIMED partition check (specdec_smoke.py --partition_check all: the verifier's decision recomputed
# from caches built in other valid ways over the same committed prefix). ONE h200_3g.71gb slice; standalone, like
# halo-el-specdec.sbatch (RUNBOOK-specdec.md stages the tree; this one goes to $H/halo-specdec-v3 so the queued
# test_300 jobs keep their own tree).
#   env  TREE ($H/halo-specdec-v3)  IDS ($TREE/_inputs/statecheck_ids.txt)  ARMS (specp1:12:3.0,specp1:12:3.0:look2x15)
#        CAL_DATA ($H/data/elastic_loop/mixed/cal_mixed_360.jsonl; sha256-pinned)  A_P1 ($TREE/_inputs/loop1_p1r64_v2_anneal)
#        EL_HF_HOME (node-local model cache, required)  OUT ($H/results/router_v2/statecheck/<commit8>)
# Exit: the script's (0 complete, 3 incomplete: resubmit to resume, 2 non-finite logits).
#SBATCH -J halo-el-statecheck
#SBATCH -p Teaching
#SBATCH -w saxa
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=120G
#SBATCH -c 8
#SBATCH -t 02:30:00
#SBATCH -o logs/%x-%j.out
set -uo pipefail
H=${EL_HOME:?set EL_HOME}
ts() { date -u +%H:%M:%S; }
die() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }
source "$H/setup/env.sh" || die "source $H/setup/env.sh"
EL_HF_HOME=${EL_HF_HOME:?set EL_HF_HOME (node-local model cache)}
[ -d "$EL_HF_HOME/hub" ] && [ ! -L "$EL_HF_HOME" ] || die "EL_HF_HOME=$EL_HF_HOME is not a model cache on $(hostname)"
export HF_HOME=$EL_HF_HOME TMPDIR=$H/tmp HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export INKLING_EXPERTS_STRICT=1
TREE=${TREE:-$H/halo-specdec-v3}
cd "$TREE" || die "TREE=$TREE"
export PYTHONPATH=$TREE
PY=$H/.venv/bin/python
IDS=${IDS:-$TREE/_inputs/statecheck_ids.txt}
ARMS=${ARMS:-specp1:12:3.0,specp1:12:3.0:look2x15}
CAL_DATA=${CAL_DATA:-$H/data/elastic_loop/mixed/cal_mixed_360.jsonl}
DATA_SHA256=6d6f1b1fe01496b4252acff6dcd1c7021ce5e3e374448cd31696d1492a5596c0  # cal_mixed_360.jsonl
A_P1=${A_P1:-$TREE/_inputs/loop1_p1r64_v2_anneal}
COMMIT8=$(head -c 8 "$TREE/CODE_COMMIT" 2>/dev/null || echo nocommit)
OUT=${OUT:-$H/results/router_v2/statecheck/${COMMIT8}}
IDS_SHA256=9854f22e9a942ec067103bc823708b694c4ed62f06979606ab5a1900798bdc01  # proc-eval_hard-0003-878b65a4, mmlupro-4062
[ -f "$IDS" ] && [ "$(sha256sum < "$IDS" | cut -d' ' -f1)" = "$IDS_SHA256" ] || die "$IDS is not the pinned 2-id list"
[ -f "$CAL_DATA" ] && [ "$(sha256sum < "$CAL_DATA" | cut -d' ' -f1)" = "$DATA_SHA256" ] || die "$CAL_DATA is not the pinned cal_mixed_360.jsonl"
[ -f "$A_P1/adapter_model.safetensors" ] || die "no p1 adapter in $A_P1"  # the script checks its sha256 pin
nvidia-smi -L
echo "[$(ts)] tree $TREE ($(cat "$TREE/CODE_COMMIT" 2>/dev/null || echo 'no CODE_COMMIT')), ids $(wc -l < "$IDS"), ARMS=$ARMS -> $OUT"
$PY -u research/elastic_loop/router_v2/specdec_smoke.py --ids "$IDS" --data "$CAL_DATA" --p1 "$A_P1" --arms "$ARMS" \
  --n 0 --max_new_tokens 3072 --effort high --experts grouped_mm --decisions all --partition_check all --out "$OUT"
rc=$?
echo "[$(ts)] exit $rc, $(wc -l < "$OUT/pairs.jsonl" 2>/dev/null || echo 0) pairs in $OUT"
exit $rc
