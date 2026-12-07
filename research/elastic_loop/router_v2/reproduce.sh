#!/bin/bash
# inkling-selfspec reproduce: stock Inkling-2-Mini (serial greedy, 3 loops) vs the router (the p1 1-loop LoRA draft
# plus prompt-lookup copies, verified by stock 3-loop Mini: arm specp1:12:3.0:look2x15) on 6 fresh public items, in ONE
# process on ONE H200 (one model load per repeat, the two arms alternating per item), REPEATS times (default 1). Both arms are greedy at effort high with
# max_new_tokens 3072, graded by the harness (research/elastic_loop/router_v2/specdec_smoke.py, fresh-set mode).
#
#   bash research/elastic_loop/router_v2/reproduce.sh            # from the repository root, inside the Halo image
#
# Items: research/elastic_loop/router_v2/reproduce/fresh6.jsonl (2 GSM8K, 2 MATH-500, 1 CRUXEval, 1 procedural), the
# shortest stock answers per family among the 75 published fresh cal-B items (calB_v3 + calB_ext). They are short, so
# the timing here is a smoke check of the method, not the headline (which is the 75-item paired run in calB_v3/ and
# calB_ext/). No IFEval item, so no grader package beyond the image (sympy, numpy) is needed.
#
# Downloads (public, no token): thinkingmachines/Inkling-2-Mini at MINI_REV (~20 GB) and the p1 adapter at P1_REV.
# Installs nothing, uploads nothing; every output (HF cache, adapter, records, summary) goes under OUT, outside the
# repository. Exit: 0 every repeat paired every item, else the first non-zero specdec_smoke exit (3 incomplete,
# 2 non-finite logits, 1 a refusal: read the log).
# Env: OUT (default ${TMPDIR:-/tmp}/inkling-selfspec-repro), HF_HOME (default $OUT/hf), REPEATS (default 1, about 8 min
# on one H200 including the download; each extra repeat reruns the paired run in a fresh output directory, about
# 6 min more), TIME_BUDGET_MIN (per repeat, default 10).
set -euo pipefail
die() { echo "FAILED: $*" >&2; exit 1; }
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
HERE=$REPO/research/elastic_loop/router_v2
MINI_REPO=thinkingmachines/Inkling-2-Mini
MINI_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9
P1_REPO=tarat122/inkling-selfspec-p1-draft
P1_REV=a514a81660ea3f9ef060a5d3cfc97d1851e4d634
ARM=specp1:12:3.0:look2x15
OUT=${OUT:-${TMPDIR:-/tmp}/inkling-selfspec-repro}
export HF_HOME=${HF_HOME:-$OUT/hf}
case "$(cd "$(dirname "$OUT")" 2>/dev/null && pwd)/" in "$REPO"/*) die "OUT=$OUT is inside the repository" ;; esac
case "$HF_HOME/" in "$REPO"/*) die "HF_HOME=$HF_HOME is inside the repository" ;; esac
[ -z "${PYTHONOPTIMIZE:-}" ] || die "PYTHONOPTIMIZE would strip the harness's checks"
PY=$(command -v python3 || command -v python) || die "no python"
mkdir -p "$OUT"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
REPEATS=${REPEATS:-1}
[[ $REPEATS =~ ^[1-9][0-9]*$ ]] || die "REPEATS=$REPEATS"
T0=$(date +%s)
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH=$REPO PYTHONDONTWRITEBYTECODE=1 PYTHONPYCACHEPREFIX=$OUT/pycache

echo "== 1. download $MINI_REPO@$MINI_REV and $P1_REPO@$P1_REV (public)"
"$PY" - "$OUT/p1" <<EOF
import sys
from huggingface_hub import snapshot_download
snapshot_download("$MINI_REPO", revision="$MINI_REV", token=False)
snapshot_download("$P1_REPO", revision="$P1_REV", token=False, local_dir=sys.argv[1],
                  allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
EOF
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 INKLING_REPO=$MINI_REPO INKLING_REV=$MINI_REV \
  INKLING_EXPERTS_STRICT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
  HF_MODULES_CACHE=$OUT/hf_modules
echo "   setup $(( $(date +%s) - T0 )) s"

echo "== 2. stock vs router on 6 fresh items, $REPEATS repeat(s) -> $OUT/run-$STAMP-r*"
cd "$REPO"
RC=0
SUMMARIES=()
for r in $(seq 1 "$REPEATS"); do
  RUN=$OUT/run-$STAMP-r$r
  set +e
  "$PY" -u "$HERE/specdec_smoke.py" --ids "$HERE/reproduce/fresh6_ids.txt" --data "$HERE/reproduce/fresh6.jsonl" \
    --p1 "$OUT/p1" --arms "$ARM" --n 0 --decisions none --max_new_tokens 3072 --effort high --experts grouped_mm \
    --time_budget_min "${TIME_BUDGET_MIN:-10}" --out "$RUN"
  rc=$?
  set -e
  echo "   repeat $r: specdec_smoke exit $rc"
  [ "$RC" != 0 ] || RC=$rc
  [ -f "$RUN/summary.json" ] || die "no $RUN/summary.json"
  SUMMARIES+=("$RUN/summary.json")
done

echo "== 3. result (wall $(( $(date +%s) - T0 )) s)"
"$PY" - "${SUMMARIES[@]}" <<'EOF'
import json, sys
saved = []
for r, path in enumerate(sys.argv[1:], 1):
    s = json.load(open(path))
    (name, a), = s["arms"].items()
    lo, hi = a["wall_ratio_ci95"]
    saved.append(1 - a["wall_ratio"])
    print(f"repeat {r}: items {a['items']} ({a['identical']} token-identical to stock)")
    print(f"  stock  (serial 3-loop Mini): {a['serial_total_sec_same_items']:8.1f} s   accuracy {a['serial_accuracy_same_items']:.1%}")
    print(f"  router ({name}): {a['total_sec']:8.1f} s   accuracy {a['accuracy']:.1%}")
    print(f"  time saved {1 - a['wall_ratio']:.1%} (item-bootstrap 95% CI {1 - hi:.1%} .. {1 - lo:.1%}); "
          f"speed-up {1 / a['wall_ratio']:.2f}x; non-finite logits {a['nonfinite_logits']}")
print(f"mean time saved over {len(saved)} repeat(s): {sum(saved) / len(saved):.1%} "
      f"(per repeat: {', '.join(f'{x:.1%}' for x in saved)})")
EOF
exit "$RC"
