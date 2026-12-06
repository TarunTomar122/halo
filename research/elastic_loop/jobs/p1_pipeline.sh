#!/bin/bash
# The p1 draft's data and training, one stage per call, each blocking until its Slurm jobs end (sbatch --wait):
#
#   bash research/elastic_loop/jobs/p1_pipeline.sh traces   # prompt pools, 3-loop teacher traces, the mixed eval build
#   bash research/elastic_loop/jobs/p1_pipeline.sh freeze   # merge + decontamination + the p1 subset (freeze_ok.json)
#   bash research/elastic_loop/jobs/p1_pipeline.sh train    # p1r64_v2: 3 epochs on the p1 subset, lowest eval-KL epoch
#   bash research/elastic_loop/jobs/p1_pipeline.sh anneal   # the released p1: 1 epoch on the concise subset, warm start
#
# Run from the repository root on the cluster's login node. Every value comes from the environment (README.md in
# research/elastic_loop, "Running the pipeline"):
#   all stages  EL_HOME (site root: $EL_HOME/.venv, $EL_HOME/setup/env.sh, $EL_HOME/data), SBATCH_PARTITION (read by
#               sbatch itself), optionally SBATCH_NODELIST
#   freeze+     EXPECTED_TREE_COMMIT, EXPECTED_TREE_MANIFEST_SHA256 (the reviewed tree, STAGE4_RUNBOOK.md "Setup")
#   train+      EXPECTED_FREEZE_OK_SHA256 (the freeze job's last line)
#   anneal      EXPECTED_FREEZE_TREE_COMMIT, EXPECTED_PARENT_SELECTION_SHA256, EXPECTED_P1_BAR_FAILURE_SHA256 and the
#               C2 tree (STAGE4_RUNBOOK.md "The concise p1 anneal"); the job refuses without the p1-bar record
set -euo pipefail
die() { echo "FAILED: $*" >&2; exit 1; }
STAGE=${1:?usage: p1_pipeline.sh traces|freeze|train|anneal}
H=${EL_HOME:?set EL_HOME}
PY=$H/.venv/bin/python
D=$H/data/elastic_loop
J=research/elastic_loop/jobs
BUILD=b45c170aa2e0a881  # the reviewed mixed build (s4_common.sh S4_REVIEWED_BUILD_ID)
[ -f "$J/s4_common.sh" ] || die "run from the repository root"
sub() { sbatch --wait --export="ALL${1:+,$1}" "$2"; }  # VARS JOB: submit and block until it ends (non-zero on failure)
pair() {  # JOB: shards 0 and 1 in parallel, both must succeed
  sub SHARD=0 "$1" & local a=$!
  sub SHARD=1 "$1" & local b=$!
  wait "$a" && wait "$b"
}

case $STAGE in
traces)
  "$PY" scripts/before_training/prepare_cruxeval.py --out_dir "$H/data/cruxeval"
  "$PY" scripts/benchmarks/prepare_elastic_loop_data.py --out_dir "$D" --crux "$H/data/cruxeval/cruxeval_o.jsonl"
  pair "$J/halo-el-gen.sbatch"
  "$PY" research/elastic_loop/tools/remaining_prompts.py "$D/train_teacher_prompts_1200.jsonl" \
    "$D/train_teacher_prompts_remaining.jsonl" "$D/traces/attempts_shard0.jsonl" "$D/traces/attempts_shard1.jsonl"
  sub "" "$J/halo-el-gen2.sbatch"
  evals=$(ls "$D"/dev_*.jsonl "$D"/cal_*.jsonl "$D"/test_*.jsonl | paste -sd, -)
  "$PY" research/elastic_loop/regrade_records.py traces --traces_dir "$D/traces" \
    --prompts "$D/train_teacher_prompts_1200.jsonl,$D/train_teacher_prompts_remaining.jsonl" \
    --eval_files "$evals" --out "$D/traces/verified_traces_s3.jsonl"
  "$PY" scripts/benchmarks/prepare_general_traces_data.py --out_dir "$D/general" --elastic_dir "$D" \
    --s3_traces "$D/traces/verified_traces_s3.jsonl" --allow_missing gpqa
  pair "$J/halo-el-gen-general.sbatch"
  "$PY" scripts/benchmarks/prepare_mixed_workload_data.py --out_dir "$D/mixed" --elastic_dir "$D" \
    --general_dir "$D/general" --crux "$H/data/cruxeval/cruxeval_o.jsonl" \
    --s3_traces "$D/traces/verified_traces_s3.jsonl" --allow_missing gpqa \
    --training_exclusions research/elastic_loop/training_exclusions.json
  pair "$J/halo-el-gen-expansion.sbatch" ;;
freeze)
  sub "EXPECTED_BUILD_ID=$BUILD" "$J/halo-el-s4-freeze.sbatch" ;;
train)
  sub "ADAPTER=p1r64_v2,EXPECTED_BUILD_ID=$BUILD" "$J/halo-el-s4-train.sbatch" ;;
anneal)
  sub "ADAPTER=p1r64_v2_anneal,FALLBACK_FIRED=p1-bar,EXPECTED_BUILD_ID=$BUILD" "$J/halo-el-s4-train.sbatch" ;;
*) die "stage $STAGE (traces | freeze | train | anneal)" ;;
esac
echo "p1_pipeline: $STAGE done"
