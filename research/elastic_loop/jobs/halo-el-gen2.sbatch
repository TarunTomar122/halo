#!/bin/bash
# Elastic-Loop teacher traces, round 2: stock Mini at 3 passes, native CoT (effort high, greedy, <= 1536 new tokens) on
# the prompts gen0/gen1 never attempted (train_teacher_prompts_remaining.jsonl). Batch 4 with --no_parity_fallback:
# the startup parity check is logged but bf16 left-pad tie-breaks do not drop to batch 1; every trace is still
# execution-verified, natural-transition-verified and chat-template round-trip-verified. Streams + resumes from
# attempts_shard2.jsonl / verified_traces_shard2.jsonl; stops at TARGET verified traces or the time budget.
#SBATCH -J halo-el-gen2
#SBATCH -p Teaching
#SBATCH -w saxa
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=100G
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
source ${EL_HOME:?set EL_HOME}/setup/env.sh
export TMPDIR=${EL_HOME:?set EL_HOME}/tmp HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
TARGET=${TARGET:-350}
D=${EL_HOME:?set EL_HOME}/data/elastic_loop
cd ${EL_HOME:?set EL_HOME}/halo
echo "prompts: $(wc -l < $D/train_teacher_prompts_remaining.jsonl) remaining, target $TARGET"
nvidia-smi -L
${EL_HOME:?set EL_HOME}/.venv/bin/python -u scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces \
  --data $D/train_teacher_prompts_remaining.jsonl \
  --arms mini:3 --effort high --max_new_tokens 1536 --batch_size 4 --no_parity_fallback \
  --num_shards 1 --shard_idx 0 --shard_name shard2 --target_verified "$TARGET" --time_budget_min 140 \
  --out $D/traces
