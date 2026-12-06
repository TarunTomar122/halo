# Elastic-Loop Stage 4+ shared preflight, sourced (never run) by halo-el-s4-*.sbatch, halo-el-{cal,dev,test}-mixed.sbatch
# and halo-el-fit-router.sbatch AFTER they cd into the reviewed code tree TREE (default ~/halo-inkling/halo-mixed) and
# their inline s4_boot authenticated this file and s4_checks.py against the pinned tree manifest (sourcing an
# unauthenticated copy would let it skip every check below). Every check fails closed (exit 1
# with the reason); nothing here writes outside the job's own output directory. Paths are the cluster layout of
# research/elastic_loop/jobs/STAGE4_RUNBOOK.md (S4_SITE=slurm, the default, ignores every path override) or the HF Jobs
# container layout of research/elastic_loop/jobs/hfjobs_train.md (S4_SITE=hfjobs: S4_HOME, S4_PY, S4_OUT_ROOT).
#
# The pins, supplied independently of what they check (Astra review 469bb7d2 finding 1):
#   EXPECTED_BUILD_ID      required; must be the reviewed build below; compared with the build's manifests, never read
#                          from them (BUILD_ID is accepted as an alias and must agree)
#   EXPECTED_TREE_COMMIT   required; the reviewed work commit TREE was synced from (git archive of it)
#   EXPECTED_TREE_MANIFEST_SHA256  required; the sha256 of that commit's tree manifest, made on the source side from
#                          `git archive` (s4_checks.py tree-manifest, STAGE4_RUNBOOK.md "Sync the tree") and kept
#                          OUTSIDE the tree at TREE_MANIFEST (default $H/tree_manifests/<commit>.json). TREE must hold
#                          exactly that inventory: a missing, changed or extra file or symlink is refused.
S4_REVIEWED_BUILD_ID=b45c170aa2e0a881   # real_build_audit.md "Final build" (cluster job 3768560), Astra-cleared
S4_REVIEWED_LIST_SHA=877940717d9bab6d07c4a682122bb72ee1bc5e617ffa7ec473ea854bd2682a6b  # training_exclusions.json
S4_RAW_S3=541 S4_RETAINED_S3=536        # Stage-3 rows before / after the reviewed exclusions
# the tree that made the ONE freeze record (PLAN-cluster-only.md section 6); the conditional anneal, which trains from
# a later tree, must pin exactly this commit as EXPECTED_FREEZE_TREE_COMMIT
S4_FREEZE_TREE_COMMIT=57981c8d11515819016a62e7879d3db70a52dfa4

export PYTHONDONTWRITEBYTECODE=1   # no __pycache__ in TREE: an extra file there fails the next job's tree check
ts() { date -u +%H:%M:%S; }
die() { echo "[$(ts)] FAILED: $*" >&2; exit 1; }
sha_of() { sha256sum "$1" | cut -d' ' -f1; }
remaining_min() { echo $(( LIMIT_MIN - ($(date +%s) - T_START) / 60 )); }

case ${S4_SITE:=slurm} in
  slurm)  H=${EL_HOME:?set EL_HOME}; PY=$H/.venv/bin/python; S4_OUT=$H; S4_LOCKS=$H/results/elastic/s4_train ;;
  hfjobs) H=${S4_HOME:-}; PY=${S4_PY:-}; S4_OUT=${S4_OUT_ROOT:-}; S4_LOCKS=${S4_HOME:-}/locks  # container disk: one job
          [ -n "$H" ] && [ -n "$PY" ] && [ -n "$S4_OUT" ] || die "S4_SITE=hfjobs needs S4_HOME, S4_PY and S4_OUT_ROOT" ;;
  *)      die "S4_SITE=$S4_SITE (slurm|hfjobs)" ;;
esac
D=$H/data/elastic_loop
X=$D/mixed                                    # the final mixed build (manifest_mixed.json, manifest_expansion.json)
CK=$S4_OUT/checkpoints
RES=$S4_OUT/results/elastic
CORPUS_ALL=$D/traces/verified_traces_s4p_all.jsonl  # NEON-adaptive-router-plan.md Step 3: the frozen Stage-4+ corpus
CORPUS_P1=$D/traces/verified_traces_s4p_p1.jsonl    # its <= 1,024-token p1 subset
FREEZE_OK=$D/traces/freeze_ok.json                  # the freeze's one success record, published after every check
FREEZE_LOCK=$D/traces/.s4_freeze.lock               # freeze holds it exclusive, every training job shared
S4_CHECKS=research/elastic_loop/jobs/s4_checks.py   # relative to TREE (every job cd's there first)
BANK_OUT=${BANK_OUT:-$RES/s4_bank}                  # the accepted GPU weight bank: the ONE pin of the two adapters
EVAL_EFFORT=high EVAL_MAX_NEW=3072                  # NEON-eval-budget.md: the locked eval budget (every split)

s4_pins() {  # the reviewed build and tree commit, from the submitter, checked against the reviewed constants
  : "${EXPECTED_BUILD_ID:=${BUILD_ID:-}}"
  [ -n "$EXPECTED_BUILD_ID" ] || die "set EXPECTED_BUILD_ID=$S4_REVIEWED_BUILD_ID (the reviewed build; never read it from the manifest)"
  [ "$EXPECTED_BUILD_ID" = "$S4_REVIEWED_BUILD_ID" ] || die "EXPECTED_BUILD_ID=$EXPECTED_BUILD_ID is not the reviewed build $S4_REVIEWED_BUILD_ID"
  [ -z "${BUILD_ID:-}" ] || [ "$BUILD_ID" = "$EXPECTED_BUILD_ID" ] || die "BUILD_ID=$BUILD_ID disagrees with EXPECTED_BUILD_ID"
  export EXPECTED_BUILD_ID BUILD_ID=$EXPECTED_BUILD_ID
  [[ ${EXPECTED_TREE_COMMIT:-} =~ ^[0-9a-f]{40}$ ]] || die "set EXPECTED_TREE_COMMIT to the reviewed 40-hex work commit TREE was synced from"
  [[ ${EXPECTED_TREE_MANIFEST_SHA256:-} =~ ^[0-9a-f]{64}$ ]] \
    || die "set EXPECTED_TREE_MANIFEST_SHA256 to the sha256 tree-manifest printed for $EXPECTED_TREE_COMMIT on the source side"
  export EXPECTED_TREE_COMMIT EXPECTED_TREE_MANIFEST_SHA256
}

s4_tree() {  # the job runs the reviewed tree's code, unmodified, not an installed copy, with checks that cannot be optimized away
  [ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE=$PYTHONOPTIMIZE would strip preflight checks: unset it"
  s4_pins
  [ "$(pwd -P)" = "$(cd "$TREE" && pwd -P)" ] || die "not in TREE=$TREE"
  local m=${TREE_MANIFEST:-$H/tree_manifests/$EXPECTED_TREE_COMMIT.json} state
  [ -f "$m" ] || die "no tree manifest $m (made from git archive $EXPECTED_TREE_COMMIT: STAGE4_RUNBOOK.md Sync the tree)"
  [ "$(sha_of "$m")" = "$EXPECTED_TREE_MANIFEST_SHA256" ] || die "$m is not the pinned EXPECTED_TREE_MANIFEST_SHA256"
  # the checker (and this file) are the manifest's: the job's s4_boot authenticated both before sourcing this file
  if [ -e "$TREE/.git" ]; then
    [ "$(git -C "$TREE" rev-parse HEAD)" = "$EXPECTED_TREE_COMMIT" ] || die "$TREE HEAD is not $EXPECTED_TREE_COMMIT"
  fi
  state=$($PY -I "$S4_CHECKS" tree-verify --tree "$TREE" --manifest "$m" --manifest_sha "$EXPECTED_TREE_MANIFEST_SHA256" \
    --commit "$EXPECTED_TREE_COMMIT") || die "$TREE is not the tree of $EXPECTED_TREE_COMMIT (see above)"
  export PYTHONPATH=$TREE
  $PY -c "import os, sys
if sys.flags.optimize:
    sys.exit('python runs optimized (-O): refused')
import halo, competition.elastic_loop as E
t = os.path.realpath(sys.argv[1])
bad = [(m.__name__, m.__file__) for m in (halo, E) if not os.path.realpath(m.__file__).startswith(t + os.sep)]
if bad:
    sys.exit(f'imports outside {t}: {bad}')
print('tree', t)" "$TREE" || die "halo / competition do not import from TREE=$TREE"
  echo "tree commit $EXPECTED_TREE_COMMIT: $state"
}

s4_graders() {  # grader v6 + capability cap6, and the sympy worker answers
  $PY -c "import sys, competition.elastic_loop as E
bad = [k for k, ok in (('grader v6', E.GRADER_VERSION == 'v6'), ('cap6', E.CE.CAPABILITY_GRADER_VERSION == 'cap6'),
    ('sympy equal', E.sympy_equal('2\\\\sqrt{3}', '\\\\sqrt{12}')),
    ('sympy unequal', not E.sympy_equal('2\\\\sqrt{3}', '\\\\sqrt{13}'))) if not ok]
if bad:
    sys.exit(f'grader checks failed: {bad}')
print('grader', E.GRADER_VERSION, 'cap', E.CE.CAPABILITY_GRADER_VERSION, 'worker ok')" \
    || die "grader is not v6 / cap6 or the sympy worker failed its smoke check"
}

s4_build() {  # SPLIT_FILE N: authenticate the whole mixed build (one read, every recorded sha256) under EXPECTED_BUILD_ID,
  # and that the split file on disk is the build's (sha256, and N distinct-id rows split on LF bytes only)
  local split=$1 n=$2
  s4_pins
  $PY "$S4_CHECKS" build "$X" "$split" "$n" "$EXPECTED_BUILD_ID" || die "$X/$split is not the reviewed build's"
}

s4_mini() {  # SNAP, MINI_JSON: the one Mini snapshot bank and evals load (mini_path(): INKLING_REPO / INKLING_REV,
  # local files only), the revision a full commit; INKLING_SNAPSHOT, if set, must be that same directory
  MINI_JSON=$($PY "$S4_CHECKS" mini) || die "the Mini base is not mini_path() at a pinned INKLING_REV"
  SNAP=$($PY -c "import json, sys; print(json.loads(sys.argv[1])['path'])" "$MINI_JSON") || die "mini record"
  echo "mini $MINI_JSON"
}

jget() { $PY -c "import json, sys; print(json.loads(sys.argv[1])[sys.argv[2]])" "$1" "$2"; }  # JSON KEY

s4_lock() {  # FILE -x|-s WHAT: take a flock on FILE for the rest of the job (the fd is inherited by children), never wait
  local f=$1 mode=$2 what=$3 fd
  command -v flock >/dev/null || die "flock is not installed"
  exec {fd}>>"$f" || die "cannot open lock file $f"
  flock -n "$mode" "$fd" || die "$what: $f is held by another job"
}

s4_bank_adapters() {  # sets A_P2 / A_P1 to the adapters the GPU weight bank accepted (BANK_OUT), sha256-checked
  local acc=$BANK_OUT/weight_bank_acceptance.json
  [ -f "$acc" ] && [ -f "$BANK_OUT/adapters.sha256" ] || die "no accepted weight bank in $BANK_OUT (run halo-el-s4-bank.sbatch)"
  read -r A_P2 A_P1 < <($PY -c "import json, sys; r = json.load(open(sys.argv[1]))
assert r['pass'] is True and all(r['checks'].values()), 'weight bank acceptance did not pass'
print(r['p2_adapter'], r['p1_adapter'])" "$acc") || die "$acc: weight bank acceptance did not pass"
  (cd / && sha256sum --quiet -c "$BANK_OUT/adapters.sha256") || die "adapter files differ from the accepted bank's"
  grep -q " $A_P2/adapter_model.safetensors\$" "$BANK_OUT/adapters.sha256" \
    && grep -q " $A_P1/adapter_model.safetensors\$" "$BANK_OUT/adapters.sha256" || die "adapters.sha256 does not pin $A_P2 / $A_P1"
  echo "bank-accepted adapters: p2r32_v2=$A_P2 p1r64_v2=$A_P1"
  cat "$BANK_OUT/adapters.sha256"
}

s4_router() {  # ROUTER_KIND ROUTER_ARTIFACT ROUTER_SHA256: the frozen router, its bytes pinned by an explicit sha256
  [ -n "${ROUTER_ARTIFACT:-}" ] && [ -n "${ROUTER_SHA256:-}" ] \
    || die "set ROUTER_ARTIFACT (the frozen <kind>_router.npz) and ROUTER_SHA256 (its sha256, from fit_router.py)"
  case ${ROUTER_KIND:=prelude} in prelude|prompt) ;; *) die "ROUTER_KIND=$ROUTER_KIND (prelude|prompt)" ;; esac
  [ "$(basename "$ROUTER_ARTIFACT")" = "${ROUTER_KIND}_router.npz" ] || die "$ROUTER_ARTIFACT is not a ${ROUTER_KIND}_router.npz"
  [ -f "$ROUTER_ARTIFACT" ] && [ ! -w "$ROUTER_ARTIFACT" ] || die "$ROUTER_ARTIFACT missing or writable (chmod a-w the frozen artifact)"
  [ "$(sha_of "$ROUTER_ARTIFACT")" = "$ROUTER_SHA256" ] || die "$ROUTER_ARTIFACT sha256 is not ROUTER_SHA256"
  [ "$(cut -d' ' -f1 "$ROUTER_ARTIFACT.sha256")" = "$ROUTER_SHA256" ] || die "$ROUTER_ARTIFACT.sha256 disagrees"
  echo "router $ROUTER_KIND $ROUTER_ARTIFACT sha256 $ROUTER_SHA256"
}

s4_selection() {  # SELECTION: fit_router.py's oof_report.json must ship exactly this artifact (the sealed verdict's rule)
  [ -n "${SELECTION:-}" ] && [ -f "$SELECTION" ] || die "set SELECTION to fit_router.py's oof_report.json"
  $PY -c "import json, sys; s = json.load(open(sys.argv[1]))['selection']
assert s['ship'] == sys.argv[2], ('selection ships', s['ship'], 'not', sys.argv[2])
assert s['artifact']['sha256'] == sys.argv[3], ('selected artifact', s['artifact']['sha256'])
print('selection ships', s['ship'], s['artifact']['sha256'], '(' + s['reason'] + ')')" "$SELECTION" "$ROUTER_KIND" "$ROUTER_SHA256" \
    || die "$SELECTION does not ship the $ROUTER_KIND router $ROUTER_SHA256"
}

s4_routed_eval() {  # DATA START END OUT [STDOUT_FILE]: the live 4-arm run of Steps 6-7 in ONE --gpu_bank job: the static
  # arms p1r64_v2:1, p2r32_v2:2, mini:3 plus elastic_routed (--router $ROUTER_KIND over the frozen artifact: each routed
  # request is one span from the decision through the bank switch to generation's end, and shares its generation with
  # the static arm of its depth). Needs A_P1 / A_P2 (s4_bank_adapters) and the router (s4_router); the eval refuses an
  # artifact fitted under other weights, budget, tokenizer or experts backend. Returns the eval's exit code (3: resume).
  local data=$1 start=$2 end=$3 out=$4 log=${5:-}
  local budget=$(( $(remaining_min) - ${RESERVE_MIN:-35} ))
  [ "$budget" -gt 10 ] || die "no eval budget left ($budget min)"
  echo "[$(ts)] rows [$start,$end) of $data -> $out, budget $budget min${log:+ (eval stdout -> $log)}"
  mkdir -p "$out"
  local cmd=("$PY" -u scripts/benchmarks/inkling2_elastic_eval.py --mode eval --data "$data" --start_idx "$start"
    --end_idx "$end" --gpu_bank --merge_adapter --models "p1r64_v2=adapter:$A_P1,p2r32_v2=adapter:$A_P2"
    --arms "p1r64_v2:1,p2r32_v2:2,mini:3" --router "$ROUTER_KIND" --routed_p1 p1r64_v2 --routed_p2 p2r32_v2
    --router_artifact "$ROUTER_ARTIFACT" --router_artifact_sha256 "$ROUTER_SHA256"
    --effort "$EVAL_EFFORT" --max_new_tokens "$EVAL_MAX_NEW" --time_budget_min "$budget" --out "$out")
  if [ -n "$log" ]; then "${cmd[@]}" >> "$log" 2>&1; else "${cmd[@]}"; fi
}
