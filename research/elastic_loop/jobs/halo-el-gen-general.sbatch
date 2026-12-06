#!/bin/bash
# Elastic-Loop general-domain (anti-forgetting) teacher traces, per research/elastic_loop/NEON-general-traces-r1.md:
# stock Mini at 3 passes, native CoT (effort high, greedy, <= 1536 new tokens, rendered row <= 2048 tokens) on one
# shard (SHARD of 2, rows i % 2 == SHARD) of the 650 Tülu 3 prompts built by
# scripts/benchmarks/prepare_general_traces_data.py. Batch 4 with --no_parity_fallback: the startup parity check is
# logged but bf16 left-pad tie-breaks do not drop to batch 1. No gold answers: every trace passes the 8 deterministic
# checks (not truncated, natural transition, exact template round trip, <= --max_length, non-empty thinking and answer,
# no leaked special tokens, no repetition loop, English answer); reject reasons land in attempts_general$SHARD.jsonl.
# Streams + resumes from attempts_general$SHARD.jsonl / verified_traces_general$SHARD.jsonl in traces_general/ (apart
# from the Stage-3 shard files); resume re-judges every saved attempt under the current pool, teacher and checks.
# Verified rows are capped per Tülu source at the shard's quota from manifest_general.json (TARGET must be at least
# their sum, 250: a lower one is refused); stops when every quota is met or at the time budget (resubmit to continue);
# exits 4 when a source runs out of prompts.
# Refuses to start unless the prep run is complete and the prompt file is the one its manifest records.
# Submit:  sbatch -J halo-el-gen-g0 --export=ALL,SHARD=0 research/elastic_loop/jobs/halo-el-gen-general.sbatch
#          sbatch -J halo-el-gen-g1 --export=ALL,SHARD=1 research/elastic_loop/jobs/halo-el-gen-general.sbatch
# Then (CPU), on the shard files themselves (not a concatenation: every general row is checked against its shard's
# attempt journal and config, and the Stage-3 rows against the frozen file's .stats.json sha256):
#   G=$D/traces_general/verified_traces_general0.jsonl,$D/traces_general/verified_traces_general1.jsonl
#   python scripts/benchmarks/inkling2_elastic_eval.py --mode merge_traces --shuffle_seed 42 \
#     --traces_files $D/traces/verified_traces_s3.jsonl,$G --s3_traces $D/traces/verified_traces_s3.jsonl \
#     --quota_manifest $D/general/manifest_general.json \
#     --eval_files <every dev_/cal_/test_ split and general_eval_*.jsonl> --out $D/traces/verified_traces_s4_mixed.jsonl
#   python scripts/benchmarks/prepare_general_traces_data.py --out_dir $D/general [--allow_missing gpqa] \
#     --check_merged $D/traces/verified_traces_s4_mixed.jsonl --general_shards $G
#SBATCH -J halo-el-gen-general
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
SHARD=${SHARD:?set SHARD=0|1} NSHARDS=2 TARGET=${TARGET:-250}
D=${EL_HOME:?set EL_HOME}/data/elastic_loop
PROMPTS=$D/general/train_general_prompts_650.jsonl
PY=${EL_HOME:?set EL_HOME}/.venv/bin/python
TREE=${TREE:-${EL_HOME:?set EL_HOME}/halo-gen}  # the reviewed code tree (not the production halo/ copy)
cd "$TREE" && export PYTHONPATH=$TREE
case $SHARD in 0|1) ;; *) echo "bad SHARD=$SHARD"; exit 2 ;; esac
MANIFEST=$D/general/manifest_general.json
$PY -c "from competition.elastic_loop import GENERAL_DOMAINS, GRADER_VERSION as V; print('grader', V, GENERAL_DOMAINS)"
# fail closed before the model loads: a complete prep run (every required benchmark indexed), this exact prompt file
# (sha256 in the manifest), the same shard count; generate_traces checks the same again
$PY -c "import json, sys; r = json.load(open('$D/general/decontam_report.json'))
sys.exit(0 if r.get('complete') is True else f'decontam_report.json: prep incomplete, missing {r.get(\"missing\")}')"
$PY -c "import sys; sys.path.insert(0, 'scripts/benchmarks'); import inkling2_elastic_eval as ev
print('quotas', ev.load_quota_manifest('$MANIFEST', '$PROMPTS', $NSHARDS)['per_shard'][$SHARD])"
echo "shard $SHARD/$NSHARDS of $PROMPTS, target $TARGET"
nvidia-smi -L
$PY -u scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces \
  --data "$PROMPTS" \
  --arms mini:3 --effort high --max_new_tokens 1536 --max_length 2048 --batch_size 4 --no_parity_fallback \
  --num_shards "$NSHARDS" --shard_idx "$SHARD" --shard_name "general$SHARD" --target_verified "$TARGET" \
  --quota_manifest "$MANIFEST" \
  --time_budget_min 160 --out $D/traces_general
