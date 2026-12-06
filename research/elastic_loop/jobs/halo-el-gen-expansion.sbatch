#!/bin/bash
# Elastic-Loop expansion teacher traces, per research/elastic_loop/NEON-adaptive-router-plan.md Section 3.1 (+570
# verified: 200 GSM8K train, 160 MATH train L1-3, 60 MATH train L4-5, 150 procedural 2-3 op set A): the production
# teacher policy (stock Mini at 3 passes, native CoT, effort high, greedy, <= 1536 new tokens, rendered row <= 2048
# tokens) on one shard (SHARD of 2, rows i % 2 == SHARD) of the 700 prompts built by
# scripts/benchmarks/prepare_mixed_workload_data.py. Batch 4 with --no_parity_fallback (the startup parity check is
# logged; every trace is verified on its own: correct under grader v6, parsed, not truncated, natural transition, exact
# template round trip, <= --max_length). Verified rows are capped per source at the shard's quota from
# manifest_expansion.json (TARGET must be at least their sum, 285); stops when every quota is met or at the time budget
# (resubmit to continue: resume re-judges every saved attempt); exits 4 when a source runs out of prompts.
# Refuses to start unless the expansion manifest, the prompt file, the three sealed splits, manifest_mixed.json and
# decontam_report_v2.json are ONE complete build (same build_id, every recorded sha256, the planned per-shard source
# counts and quotas: inkling2_elastic_eval.mixed_build_problems), its two shard plans (verified quotas and prompts per
# shard) are the expansion plan's per-source counts (EXPANSION_PLAN: 200/160/60/150 of 230/200/110/160), and its
# build_id derives from the files, the quota plan and the input digests (Stage-1, general run, Stage-3);
# generate_traces checks the same again.
# Submit both shards (array) or one:
#   sbatch --array=0-1 research/elastic_loop/jobs/halo-el-gen-expansion.sbatch
#   sbatch -J halo-el-gen-x1 --export=ALL,SHARD=1 research/elastic_loop/jobs/halo-el-gen-expansion.sbatch
# Outputs: $D/traces_expansion/{attempts,verified_traces,config,stats}_expansion$SHARD.*
# Then (CPU), on the shard files themselves: the Stage-4+ corpus (frozen Stage-3 + general + expansion rows, every
# expansion row replayed from its journal through the current grader; every shard file must hold every row its journal
# replay holds; --s3_traces and the general run must be the build's inputs; >= 250 general rows, >= 15 per domain,
# >= 10 per source even with --allow_shortfall) and its <= 1024-token p1 subset, then the check:
#   G=$D/traces_general/verified_traces_general0.jsonl,$D/traces_general/verified_traces_general1.jsonl
#   XS=$D/traces_expansion/verified_traces_expansion0.jsonl,$D/traces_expansion/verified_traces_expansion1.jsonl
#   python scripts/benchmarks/inkling2_elastic_eval.py --mode merge_traces --shuffle_seed 42 --allow_shortfall \
#     --traces_files $D/traces/verified_traces_s3.jsonl,$G --s3_traces $D/traces/verified_traces_s3.jsonl \
#     --quota_manifest $D/general/manifest_general.json \
#     --expansion_manifest $D/mixed/manifest_expansion.json --expansion_shards $XS \
#     --eval_files <every dev_/cal_/test_ split and general_eval_*.jsonl> \
#     --out $D/traces/verified_traces_s4p_all.jsonl --p1_out $D/traces/verified_traces_s4p_p1.jsonl
#   python scripts/benchmarks/prepare_general_traces_data.py --out_dir $D/general [--allow_missing gpqa] \
#     --allow_shortfall --check_merged $D/traces/verified_traces_s4p_all.jsonl --general_shards $G \
#     --expansion_manifest $D/mixed/manifest_expansion.json --expansion_shards $XS \
#     --check_p1 $D/traces/verified_traces_s4p_p1.jsonl
#SBATCH -J halo-el-gen-expansion
#SBATCH -p Teaching
#SBATCH -w saxa
#SBATCH --gres=gpu:h200_3g.71gb:1
#SBATCH --mem=100G
#SBATCH -c 8
#SBATCH -t 03:00:00
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
source ${EL_HOME:?set EL_HOME}/setup/env.sh
export TMPDIR=${EL_HOME:?set EL_HOME}/tmp HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SHARD=${SHARD:-${SLURM_ARRAY_TASK_ID:?set SHARD=0|1 or submit with --array=0-1}} NSHARDS=2 TARGET=${TARGET:-285}
D=${EL_HOME:?set EL_HOME}/data/elastic_loop
X=$D/mixed
PROMPTS=$X/train_expansion_prompts_700.jsonl
MANIFEST=$X/manifest_expansion.json
PY=${EL_HOME:?set EL_HOME}/.venv/bin/python
TREE=${TREE:-${EL_HOME:?set EL_HOME}/halo-gen}  # the reviewed code tree (not the production halo/ copy)
cd "$TREE" && export PYTHONPATH=$TREE
case $SHARD in 0|1) ;; *) echo "bad SHARD=$SHARD"; exit 2 ;; esac
$PY -c "from competition.elastic_loop import GRADER_VERSION as V, PROC_BANDS; assert V == 'v6', V; print('grader', V, sorted(PROC_BANDS))"
# fail closed before the model loads: one complete build (every overlap check 0, splits / prompts / report /
# manifests bound by build_id and sha256; an expansion manifest missing its build_id or eval_splits is refused with
# the reason, never read as a prep run's), this exact prompt file, the same shard count
$PY -c "import sys; sys.path.insert(0, 'scripts/benchmarks'); import inkling2_elastic_eval as ev
b = ev.load_expansion_build('$MANIFEST')
q = ev.load_quota_manifest('$MANIFEST', '$PROMPTS', $NSHARDS)
assert q['by_source'] == {s: v['target_verified'] for s, v in ev.EXPANSION_PLAN.items()}, q
print('build', b['build_id'], 'quotas', q['per_shard'][$SHARD])"
echo "shard $SHARD/$NSHARDS of $PROMPTS, target $TARGET"
nvidia-smi -L
$PY -u scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces \
  --data "$PROMPTS" \
  --arms mini:3 --effort high --max_new_tokens 1536 --max_length 2048 --batch_size 4 --no_parity_fallback \
  --num_shards "$NSHARDS" --shard_idx "$SHARD" --shard_name "expansion$SHARD" --target_verified "$TARGET" \
  --quota_manifest "$MANIFEST" \
  --time_budget_min 160 --out $D/traces_expansion
