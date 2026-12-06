#!/bin/bash
# Elastic-Loop teacher traces: stock Mini at 3 passes, native CoT (effort high, greedy, <= 1536 new tokens), batch 4,
# one shard of train_teacher_prompts_1200.jsonl (SHARD of NSHARDS). Streams attempts + verified traces to disk and
# resumes from them; stops at TARGET verified traces or the time budget. Submit with --export=ALL,SHARD=k.
#SBATCH -p Teaching
#SBATCH -w saxa
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=80G
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source ${EL_HOME:?set EL_HOME}/setup/env.sh
export TMPDIR=${EL_HOME:?set EL_HOME}/tmp HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SHARD=${SHARD:?set SHARD} NSHARDS=${NSHARDS:-2} TARGET=${TARGET:-200}
cd ${EL_HOME:?set EL_HOME}/halo
nvidia-smi -L
${EL_HOME:?set EL_HOME}/.venv/bin/python -u scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces \
  --data ${EL_HOME:?set EL_HOME}/data/elastic_loop/train_teacher_prompts_1200.jsonl \
  --arms mini:3 --effort high --max_new_tokens 1536 --batch_size 4 \
  --num_shards "$NSHARDS" --shard_idx "$SHARD" --target_verified "$TARGET" --time_budget_min 160 \
  --out ${EL_HOME:?set EL_HOME}/data/elastic_loop/traces
