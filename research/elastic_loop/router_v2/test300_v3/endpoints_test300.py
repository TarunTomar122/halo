#!/usr/bin/env python
"""test_300 endpoints for router v3 (PREREG_router_test300.md, addendum 2) on the merged pairs: all 300 items, and two
sensitivity sets that leave out items a model had answered before test_300 was registered (2026-12-03 05:40 UTC):
the 290 outside the 10 items of the stock Mini capability smoke runs (MINI_PRIOR_IDS), and the 242 outside every item
with any earlier model output (those 10 plus the 49 of the TML-d24-varloop-research loop-count study, VARLOOP_PRIOR_IDS).

Uses analyze_v3.py's bootstrap (family-stratified, 10,000 resamples, seed 20261205) and adds:
- speedup = Σ stock s / Σ router s with its 95% CI (the inverse of the time-ratio interval);
- the one-sided 95% lower bound of the paired accuracy difference (5th percentile of the same bootstrap);
- the pre-registered accuracy rule (one-sided 95% LB > −1.5 pp) and a post-hoc check that is NOT pre-registered
  (LB > −3.5 pp, Δ ≥ −1.0 pp, McNemar p ≥ 0.05);
- the losslessness audit: divergence verdicts and the partition-check verdict of every state_mismatch decision.
Reads ids, timings, correctness and verdicts only; never prints item text.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

for _p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parent):  # router_v2/ or a flat copy
    sys.path.insert(0, str(_p))
import analyze_v3 as A  # noqa: E402

ARM = "specp1:12:3:look2x15"
# test_300 ids with model outputs written before test_300 was registered (commit f861ae61, 2026-12-03 05:40:06 UTC),
# from the record files of every earlier run (ids only):
# - stock Mini + the p2r32 2-loop adapter, capability smoke runs, 2026-12-02 20:34-22:48 UTC
#   (capability_{ifeval,mmlu_pro,bfcl}_smoke and the *_smoke3072 reruns);
MINI_PRIOR_IDS = ("bfcl-multiple_117", "bfcl-multiple_40", "bfcl-simple_32", "ifeval-1691", "ifeval-1733", "ifeval-19",
                  "ifeval-2275", "ifeval-3048", "mmlupro-2259", "mmlupro-7979")  # fmt: skip
# - thinkingmachines/TML-d24-varloop-research at 1, 2 and 3 loops (a different model), loop-count study varloop_s0..s2,
#   2026-12-03 01:00-04:12 UTC.
VARLOOP_PRIOR_IDS = tuple(json.loads((Path(__file__).resolve().parent / "prior_run_ids.json").read_text())["varloop_study"])


def endpoints(rows):
    fam = [r["family"] for r in rows]
    idx = A.boot_idx(fam)
    c = A.compare(rows, lambda r: r["spec"][ARM], lambda r: r["serial"], idx)
    ya = np.array([int(bool(r["spec"][ARM]["correct"])) for r in rows])
    yb = np.array([int(bool(r["serial"]["correct"])) for r in rows])
    db = (ya[idx].mean(1) - yb[idx].mean(1)) * 100
    lcb = float(np.quantile(db, 0.05))
    lo, hi = c["time_ratio_ci95"]
    verdicts = Counter(A.verdict(r, ARM, 3072) for r in rows)
    pchecks = Counter()
    for r in rows:
        d = (r["identity"].get(ARM) or {}).get("decision") or {}
        if d.get("verdict") == "state_mismatch":
            pchecks[(d.get("partition_check") or {}).get("verdict", "none")] += 1
    nonfinite = sum(int((r["spec"][ARM].get("spec") or {}).get("nonfinite_logits") or 0) for r in rows) + sum(
        int(((r["identity"].get(ARM) or {}).get("decision") or {}).get("nonfinite_logits") or 0) for r in rows)
    out = {
        "n": len(rows), "families": dict(sorted(Counter(fam).items())),
        "stock_sec": float(sum(r["serial"]["total_sec"] for r in rows)),
        "router_sec": float(sum(r["spec"][ARM]["total_sec"] for r in rows)),
        "time_ratio": c["time_ratio"], "time_ratio_ci95": [lo, hi],
        "time_saved": c["time_saved"], "time_saved_ci95": [1 - hi, 1 - lo],
        "speedup": 1 / c["time_ratio"], "speedup_ci95": [1 / hi, 1 / lo],
        "stock_accuracy": c["other_accuracy"], "router_accuracy": c["accuracy"],
        "acc_diff_pp": c["acc_diff_pp"], "acc_diff_ci95_pp": c["acc_diff_ci95_pp"], "acc_diff_lcb95_one_sided_pp": lcb,
        "only_router_correct": c["only_this_correct"], "only_stock_correct": c["only_other_correct"],
        "mcnemar_p": c["mcnemar_p"],
        "prereg_accuracy_held": lcb > -1.5,
        "posthoc_check_not_preregistered": {"lcb_gt_-3.5": lcb > -3.5, "diff_ge_-1.0": c["acc_diff_pp"] >= -1.0,
                               "mcnemar_p_ge_0.05": c["mcnemar_p"] >= 0.05,
                               "holds": lcb > -3.5 and c["acc_diff_pp"] >= -1.0 and c["mcnemar_p"] >= 0.05},
        "identical_outputs": verdicts.get("identical", 0), "divergence_verdicts": dict(verdicts),
        "partition_check": {"state_mismatch": sum(pchecks.values()), "verdicts": dict(pchecks),
                            "outside_valid": pchecks.get("outside_valid", 0)},
        "nonfinite_logits": nonfinite, "divergence_replays": sum(
            1 for r in rows if (r["identity"].get(ARM) or {}).get("decision")),
        "stock_truncated": sum(bool(r["serial"].get("truncated")) for r in rows),
        "router_truncated": sum(bool(r["spec"][ARM].get("truncated")) for r in rows),
        "by_family": {f: {"n": fam.count(f),
                          "speedup": sum(r["serial"]["total_sec"] for r in rows if r["family"] == f)
                          / sum(r["spec"][ARM]["total_sec"] for r in rows if r["family"] == f),
                          "stock_acc": float(np.mean([bool(r["serial"]["correct"]) for r in rows if r["family"] == f])),
                          "router_acc": float(np.mean([bool(r["spec"][ARM]["correct"]) for r in rows if r["family"] == f]))}
                      for f in sorted(set(fam))},
        "bootstrap": {"resamples": A.N_BOOT, "seed": A.SEED, "stratified_by": "family"},
    }  # fmt: skip
    return out


def md(name, e):
    s, t = e["speedup_ci95"], e["time_saved_ci95"]
    nf = e["posthoc_check_not_preregistered"]
    return "\n".join([
        f"### {name} (n = {e['n']})", "",
        f"- Wall time: stock {e['stock_sec'] / 3600:.2f} h, router {e['router_sec'] / 3600:.2f} h; "
        f"speedup **{e['speedup']:.2f}×** [{s[0]:.2f}, {s[1]:.2f}]; time saved {e['time_saved']:.1%} [{t[0]:.1%}, {t[1]:.1%}]",
        f"- Accuracy: stock {e['stock_accuracy']:.1%}, router {e['router_accuracy']:.1%}; Δ {e['acc_diff_pp']:+.2f} pp "
        f"(95% CI {e['acc_diff_ci95_pp'][0]:+.2f}, {e['acc_diff_ci95_pp'][1]:+.2f}; one-sided 95% LB "
        f"{e['acc_diff_lcb95_one_sided_pp']:+.2f}); McNemar +{e['only_router_correct']}/−{e['only_stock_correct']}, "
        f"p = {e['mcnemar_p']:.3f}",
        f"- Pre-registered accuracy rule (one-sided 95% LB > −1.5 pp): **{'held' if e['prereg_accuracy_held'] else 'not met'}**",
        f"- Post-hoc check, not pre-registered (LB > −3.5 pp, Δ ≥ −1.0 pp, McNemar p ≥ 0.05): "
        f"{'holds' if nf['holds'] else 'does not hold'}",
        f"- Outputs token-identical {e['identical_outputs']}/{e['n']}; verdicts {e['divergence_verdicts']}; "
        f"partition check of {e['partition_check']['state_mismatch']} state_mismatch decisions: "
        f"{e['partition_check']['verdicts']} (outside_valid {e['partition_check']['outside_valid']}); "
        f"non-finite logits recorded in the {e['divergence_replays']} divergence replays: {e['nonfinite_logits']}; truncated stock {e['stock_truncated']}, router {e['router_truncated']}",
        "", "| Family | n | Speedup | Stock acc | Router acc |", "|---|---|---|---|---|",
        *[f"| {f} | {v['n']} | {v['speedup']:.2f}× | {v['stock_acc']:.1%} | {v['router_acc']:.1%} |"
          for f, v in e["by_family"].items()], ""])  # fmt: skip


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    rows = A.read_pairs([a.pairs])
    ids = {r["id"] for r in rows}
    absent = [i for i in MINI_PRIOR_IDS + VARLOOP_PRIOR_IDS if i not in ids]
    if absent:
        raise SystemExit(f"FAILED: prior-run ids not in the pairs: {absent}")
    any_prior = set(MINI_PRIOR_IDS) | set(VARLOOP_PRIOR_IDS)
    sub290 = [r for r in rows if r["id"] not in MINI_PRIOR_IDS]
    sub242 = [r for r in rows if r["id"] not in any_prior]
    res = {"arm": ARM, "comparator": "mini:3", "all_300": endpoints(rows), "excl_mini_prior_290": endpoints(sub290),
           "excl_any_prior_242": endpoints(sub242), "mini_prior_ids": list(MINI_PRIOR_IDS),
           "varloop_prior_ids": list(VARLOOP_PRIOR_IDS)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "endpoints.json").write_text(json.dumps(res, indent=1) + "\n")
    text = "# test_300, router v3 vs stock Inkling-2-Mini (3 loops)\n\n" + md("All 300 items", res["all_300"]) + "\n" + \
        md("290 items (10 items of the earlier Mini capability runs left out)", res["excl_mini_prior_290"]) + "\n" + \
        md("242 items (all 58 items with any earlier model output left out)", res["excl_any_prior_242"])  # fmt: skip
    (out / "endpoints.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
