# OP1 jobs' shared settings and helpers (PLAN-op1-onpolicy-study.md v2.1), sourced by op1-*.sbatch ONLY after op1_boot
# (inline in each job) authenticated this file and the whole tree against the pinned tree manifest.
# The environment is the probe job's (research/elastic_loop/jobs/halo-el-probe.sbatch): offline HF, the node-local
# model cache, strict experts, no bytecode, no PYTHONOPTIMIZE.
ts() { date -u +%H:%M:%S; }
die() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }
sha_of() { sha256sum < "$1" | cut -d' ' -f1; }
jget() { "$PY" -c "import json, sys; print(json.loads(sys.argv[1])[sys.argv[2]])" "$1" "$2"; }
recipe() { "$PY" -c "import sys; sys.path.insert(0, 'research/elastic_loop/op1'); import recipe as rc
v = rc.RECIPE
for k in sys.argv[1].split('.'): v = v[k]
print(v)" "$1"; }

export EL_HOME=$H HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONDONTWRITEBYTECODE=1
export INKLING_EXPERTS_STRICT=1 PYTHONPATH=$OP1_TREE
[ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE would strip the checks"
# the node-local model cache, checked as the probe job checks EL_HF_HOME (halo-el-probe.sbatch el-hf-home): a verified
# copy staged by research/elastic_loop/slurm/stage_local_models.sbatch for EXPECTED_MODELS_SHA256; here HF_HOME as the
# operator passes it (env.sh never decides it)
[ -n "${HF_HOME:-}" ] || die "set HF_HOME (the node-local model cache, EL_HF_HOME)"
[[ ${EXPECTED_MODELS_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die "set EXPECTED_MODELS_SHA256 (the probe job's / the cache's STAGED)"
if [ -L "$HF_HOME" ] || [ ! -d "$HF_HOME/hub" ] || [ ! -f "$HF_HOME/STAGED" ] \
   || ! grep -q "\"models_sha256\": \"$EXPECTED_MODELS_SHA256\"" "$HF_HOME/STAGED"; then
  die "HF_HOME=$HF_HOME is not a local model cache staged for EXPECTED_MODELS_SHA256 on $(hostname)"
fi

# A1 has resource priority (plan section 0, RUNBOOK.md "A1-priority stop"): op1_stop.sh creates the stop flag and
# cancels every pending / running op1-* job; while the flag exists no OP1 job starts
STOP_FLAG=$H/$(recipe jobs.stop_flag)
# a dangling symlink is a stop flag too ([ -e ] alone would miss it)
[ ! -e "$STOP_FLAG" ] && [ ! -L "$STOP_FLAG" ] || die "$STOP_FLAG exists (the A1-priority stop): no OP1 job starts; remove it only when A1 frees the slice"

# every OP1 write lands in $H/op1 (or OP1_ROOT inside it) or a $H/checkpoints/op1-* dir, never a registered tree.
# Each destination is checked where it is written, after symlinks are resolved (op1_checks.py out-dir / out-file):
# op1_dir DIR: created, confined before and after, itself no symlink and holding none (--shallow: itself only);
# op1_file FILE: no symlink, confined after resolution.
op1_dir() {
  local d shallow=
  [ "${1:-}" = --shallow ] && { shallow=--shallow; shift; }
  for d in "$@"; do
    "$PY" research/elastic_loop/op1/op1_checks.py out-dir op1 "$d" $shallow >/dev/null \
      || die "$d is not a confined OP1 output directory (outside $H/$(recipe jobs.root) once resolved, or a symlink in it)"
  done
}
op1_file() {
  local f
  for f in "$@"; do
    "$PY" research/elastic_loop/op1/op1_checks.py out-file op1 "$f" >/dev/null \
      || die "$f is not a confined OP1 output file (a symlink, or outside $H/$(recipe jobs.root) once resolved)"
  done
}
OP1_HOME=$H/$(recipe jobs.root)
op1_dir --shallow "$OP1_HOME"
op1_dir "$OP1_HOME/logs"  # the jobs' Slurm bootstrap logs (#SBATCH -o / -e) and OP1 logs: never through a symlink
OP1=$("$PY" research/elastic_loop/op1/op1_checks.py out-path op1 "${OP1_ROOT:-$OP1_HOME}") \
  || die "OP1_ROOT=${OP1_ROOT:-} is not inside $OP1_HOME"
SETS=$OP1/sets
op1_dir --shallow "$OP1" "$OP1/tmp"
export TMPDIR=$OP1/tmp/job-${SLURM_JOB_ID:-$$}  # this job's own scratch, created empty
op1_dir "$TMPDIR"

# the job's OP1 log, opened only after $OP1_HOME/logs was validated above: op1_checks.py tee checks the file, then opens
# it without following a link, and copies everything the job prints to it (and on to Slurm's bootstrap file)
op1_log() {  # JOB
  OP1_LOG=$OP1_HOME/logs/$1-${SLURM_JOB_ID:-$$}.log
  op1_file "$OP1_LOG"
  exec > >(exec "$PY" research/elastic_loop/op1/op1_checks.py tee op1 "$OP1_LOG") 2>&1
  OP1_TEE_PID=${!:-}
  trap '[ -z "$OP1_TEE_PID" ] || { exec >&- 2>&-; wait "$OP1_TEE_PID"; }' EXIT  # the log is whole before the job ends
  echo "[$(ts)] op1 log $OP1_LOG"
}

# HF_HOME must be the staged node-local cache itself (recipe.yaml jobs.hf_home), checked before any model load: a login
# HF_HOME that reached the job instead of the submitter's export is refused, whatever it holds
op1_hf_home() {
  local want
  want=$(recipe jobs.hf_home) || die "recipe jobs.hf_home"
  [ "$want" != '$EL_HF_HOME' ] || want=${EL_HF_HOME:?set EL_HF_HOME (the staged node-local model cache)}
  [ "$HF_HOME" = "$want" ] || die "HF_HOME=$HF_HOME is not the staged cache $want (export HF_HOME=$want in the submitting shell: RUNBOOK.md gpu())"
  echo "hf_home $HF_HOME (staged for ${EXPECTED_MODELS_SHA256:0:12})"
}

el_time_left() {  # squeue %L / %l: [days-]hours:minutes:seconds or minutes:seconds -> seconds
  local s=$1
  [[ $s =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]] || return 1
  echo $(( ((10#${BASH_REMATCH[2]:-0} * 24 + 10#${BASH_REMATCH[4]:-0}) * 60 + 10#${BASH_REMATCH[5]}) * 60 + 10#${BASH_REMATCH[6]} ))
}

op1_bounded() {  # JOB: this allocation is an op1-* job of ours with a time limit within recipe jobs.max_minutes
  local job=$1 lim max name
  [ -n "${SLURM_JOB_ID:-}" ] || die "not a Slurm job: OP1 runs only under sbatch with a bounded --time"
  name=$(squeue -h -j "$SLURM_JOB_ID" -o %j 2>/dev/null | head -n 1 | tr -d '[:space:]')
  [ "$name" = "$job" ] || die "job name '$name' is not $job (op1_stop.sh finds OP1 jobs by the $(recipe jobs.name_prefix) prefix)"
  max=$(recipe "jobs.max_minutes.$job") || die "no time bound for $job"
  lim=$(el_time_left "$(squeue -h -j "$SLURM_JOB_ID" -o %l 2>/dev/null | head -n 1 | tr -d '[:space:]')") \
    || die "job $SLURM_JOB_ID has no bounded time limit (UNLIMITED or unreadable): submit with --time"
  [ "$lim" -le $(( max * 60 )) ] || die "job $SLURM_JOB_ID's time limit $(( lim / 60 )) min exceeds $job's bound $max min"
  echo "bounded: $job, time limit $(( lim / 60 )) min (<= $max)"
}

op1_mini() {  # SNAP: the registered Mini snapshot every arm loads (mini_path(): INKLING_REPO / INKLING_REV, local only)
  local repo rev
  repo=$(recipe mini.repo) && rev=$(recipe mini.revision) || die "recipe mini"
  [ -z "${INKLING_REPO:-}" ] || [ "$INKLING_REPO" = "$repo" ] || die "INKLING_REPO=$INKLING_REPO is not the registered $repo"
  [ -z "${INKLING_REV:-}" ] || [ "$INKLING_REV" = "$rev" ] || die "INKLING_REV=$INKLING_REV is not the registered Mini revision $rev"
  export INKLING_REPO=$repo INKLING_REV=$rev
  SNAP=$("$PY" -c "import sys; sys.path.insert(0, 'scripts/benchmarks'); import inkling2_elastic_eval as ev; print(ev.mini_path())") \
    || die "no local Mini snapshot (mini_path) under HF_HOME=$HF_HOME"
  "$PY" -c "import sys; sys.path.insert(0, 'research/elastic_loop/op1'); import recipe as rc
bad = rc.mini_snapshot_problems(sys.argv[1]); print(*bad, file=sys.stderr); sys.exit(1 if bad else 0)" "$SNAP" \
    || die "SNAP=$SNAP is not the registered Mini snapshot ($repo@$rev)"
  echo "mini $SNAP"
}

op1_sets() {  # R_FILE E_FILE: the frozen sets, authenticated against EXPECTED_OP1_SETS_SHA256
  [[ ${EXPECTED_OP1_SETS_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die "set EXPECTED_OP1_SETS_SHA256 (build_sets.py printed it)"
  local j
  j=$("$PY" research/elastic_loop/op1/op1_checks.py verify-sets "$SETS" "$EXPECTED_OP1_SETS_SHA256") || die "the frozen sets"
  R_FILE=$(jget "$j" R) E_FILE=$(jget "$j" E)
}

op1_adapter() {  # DIR SHA CONFIG_SHA: an adapter dir whose weights and adapter_config.json are the pinned bytes
  [[ $2 =~ ^[0-9a-f]{64}$ ]] && [[ $3 =~ ^[0-9a-f]{64}$ ]] || die "adapter pins for $1 are not two sha256s"
  "$PY" research/elastic_loop/op1/op1_checks.py adapter-verify "$1" "$2" --config_sha "$3" >/dev/null \
    || die "$1 is not the pinned adapter ${2:0:12} / config ${3:0:12}"
}

op1_parent() {  # PARENT: the verified read-only copy of the anneal's checkpoint-77 (made once, then re-verified)
  [[ ${EXPECTED_A1_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || die "set EXPECTED_A1_SHA256 (the anneal adapter's full sha256, 2539d15f...)"
  [ "$EXPECTED_A1_SHA256" = "$(recipe training.parent_adapter_sha256)" ] || die "EXPECTED_A1_SHA256 is not the recipe's checkpoint-77 adapter"
  PARENT=$OP1/parent/$(recipe training.parent_checkpoint_name)
  if [ ! -d "$PARENT" ]; then
    [ -n "${A1:-}" ] || die "set A1=\$H/checkpoints/elastic-s4-pass1-r64-v2-anneal/checkpoint-77"
    [ "$(basename "$A1")" = "$(recipe training.parent_checkpoint_name)" ] || die "A1=$A1 is not $(recipe training.parent_checkpoint_name)"
    op1_dir "$OP1/parent"
    "$PY" research/elastic_loop/op1/op1_checks.py copy-parent "$A1" "$EXPECTED_A1_SHA256" "$PARENT" || die "parent copy"
  fi
  PARENT_CONFIG_SHA=$(recipe training.parent_adapter_config_sha256)
  op1_adapter "$PARENT" "$EXPECTED_A1_SHA256" "$PARENT_CONFIG_SHA"
  echo "parent $PARENT (${EXPECTED_A1_SHA256:0:12}, config ${PARENT_CONFIG_SHA:0:12})"
}
