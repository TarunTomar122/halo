#!/usr/bin/env python3
"""Analysis of the skip-verification + KV-bridge eval (``skip_bridge_eval.py`` journals): arms ``mini:3``,
``skippld:1.96:look2x15`` and ``skippld_bridge:1.96:look2x15`` on the same items, same process and GPU per item.

Per set (and pooled over every set of every journal given): per arm accuracy, wall seconds, tokens, unverified
share, non-finite counts and stop reasons; paired deltas of the bridge arm and the skip arm vs ``mini:3`` and of the
bridge arm vs the skip arm (McNemar discordant counts with an exact two-sided binomial p); wall ratios (sum of wall
seconds over the paired items, and the median per-item ratio); the bridge arm's catch-up telemetry (tokens bridged,
3-loop slots skipped).

Declared before any result (2026-12-09): the bridge arm is USEFUL iff, pooled over all items, its accuracy is within
2 pp of the skip arm's (``acc_bridge >= acc_skip - 2 pp``) AND its wall time is lower than the skip arm's (sum of wall
seconds over the same items).

    analyze_skip_bridge.py OUT_DIR [OUT_DIR ...] [--json summary.json] [--expect_items 50]

The verdict is computed on raw sums and is null unless all ``--expect_items`` items have all three arms.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

STOCK = "mini:3"
SKIP = "skippld:1.96:look2x15"
BRIDGE = "skippld_bridge:1.96:look2x15"
CRITERION = {"acc_within_pp_of_skip": 2.0, "wall_below_skip": True, "pooled": "all items of all sets"}
EXPECT_ITEMS = 50  # the declared cohort: 25 cal-A + 25 fresh


def load(dirs: list[str]) -> list[dict]:
    """Rows of complete items (listed in each journal's items.jsonl); an item seen in two journals is an error."""
    rows, seen = [], {}
    for d in dirs:
        d = Path(d)
        done = {(r["set"], r["id"]) for r in map(json.loads, (d / "items.jsonl").read_text().splitlines()) if r}
        for line in (d / "records.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["set"], r["id"])
            if key not in done:
                continue
            if seen.setdefault(key, str(d)) != str(d):
                raise SystemExit(f"FAILED: {key} in two journals ({seen[key]}, {d})")
            rows.append(r)
    return rows


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired(by: dict, a: str, ref: str, ids: list) -> dict | None:
    common = [i for i in ids if a in by[i] and ref in by[i]]
    if not common:
        return None
    ca = sum(bool(by[i][a]["correct"]) for i in common)
    cr = sum(bool(by[i][ref]["correct"]) for i in common)
    b = sum(bool(by[i][a]["correct"]) and not by[i][ref]["correct"] for i in common)
    c = sum(not by[i][a]["correct"] and bool(by[i][ref]["correct"]) for i in common)
    wa = sum(float(by[i][a]["total_sec"]) for i in common)
    wr = sum(float(by[i][ref]["total_sec"]) for i in common)
    ratios = [float(by[i][a]["total_sec"]) / float(by[i][ref]["total_sec"]) for i in common
              if float(by[i][ref]["total_sec"]) > 0]  # fmt: skip
    ta = sum(int(by[i][a]["total_tokens"]) for i in common)
    tr = sum(int(by[i][ref]["total_tokens"]) for i in common)
    return {"n_paired": len(common), "correct": ca, "ref_correct": cr,
            "delta_pp": round(100.0 * (ca - cr) / len(common), 2),
            "mcnemar": {"arm_only_right": b, "ref_only_right": c, "p_exact": round(mcnemar_p(b, c), 4)},
            "wall_s": round(wa, 1), "ref_wall_s": round(wr, 1), "_wall_raw": (wa, wr), "wall_ratio_sum": round(wa / wr, 4) if wr else None,
            "wall_ratio_median": round(statistics.median(ratios), 4) if ratios else None,
            "s_per_token": round(wa / ta, 4) if ta else None, "ref_s_per_token": round(wr / tr, 4) if tr else None}  # fmt: skip


def arm_block(recs: list[dict]) -> dict:
    n = len(recs)
    toks = sum(int(r["total_tokens"]) for r in recs)
    unver = sum(int(r.get("unverified_tokens") or 0) for r in recs)
    out = {"n": n, "correct": sum(bool(r["correct"]) for r in recs),
           "accuracy_pct": round(100.0 * sum(bool(r["correct"]) for r in recs) / max(1, n), 2),
           "wall_s": round(sum(float(r["total_sec"]) for r in recs), 1), "tokens": toks,
           "mean_tokens": round(toks / max(1, n), 1),
           "unverified_share_pooled": round(unver / toks, 4) if toks and any("unverified_tokens" in r for r in recs) else None,
           "nonfinite": sum(int(r.get("nonfinite") or 0) for r in recs),
           "nonfinite_unchecked": sum(r.get("nonfinite") is None for r in recs),
           "stop_reasons": {k: sum(str(r.get("stop_reason")) == k for r in recs)
                            for k in sorted({str(r.get("stop_reason")) for r in recs})}}  # fmt: skip
    br = [r["bridge"] for r in recs if r.get("bridge")]
    if br:
        bt = sum(int(b["bridge_tokens"]) for b in br)
        v3 = sum(int(b["verify_tokens_3loop"]) for b in br)
        out["bridge"] = {"bridge_forwards": sum(int(b["bridge_forwards"]) for b in br), "bridge_tokens": bt,
                         "verify_tokens_3loop": v3, "bridged_share_of_catchup_tokens": round(bt / (bt + v3), 4)
                         if bt + v3 else 0.0, "loop_slots_saved": sum(int(b["loop_slots_saved"]) for b in br),
                         "bridged_tokens_per_generated_token": round(bt / toks, 4) if toks else None}  # fmt: skip
    return out


def section(rows: list[dict]) -> dict:
    by: dict = {}
    for r in rows:
        by.setdefault((r["set"], r["id"]), {})[r["arm"]] = r
    ids = sorted(by)
    arms = sorted({r["arm"] for r in rows})
    out = {"items": len(ids), "arms": {a: arm_block([by[i][a] for i in ids if a in by[i]]) for a in arms},
           "_arms_by_item": {i: set(by[i]) for i in ids}}  # fmt: skip
    out["paired"] = {f"{a}_vs_{ref}": paired(by, a, ref, ids)
                     for a, ref in ((SKIP, STOCK), (BRIDGE, STOCK), (BRIDGE, SKIP))}  # fmt: skip
    return out


def verdict(pooled: dict, expect_items: int | None) -> dict:
    """The declared rule on raw sums (integer correct counts, unrounded wall seconds). ``useful`` is None unless every
    one of ``expect_items`` items has all three arms (a partial cohort gives no verdict)."""
    p = pooled["paired"].get(f"{BRIDGE}_vs_{SKIP}")
    full = sum(all(a in arms for a in (STOCK, SKIP, BRIDGE)) for arms in pooled["_arms_by_item"].values())
    out = {"declared": CRITERION, "expect_items": expect_items, "items_with_all_arms": full}
    if not p:
        return {**out, "useful": None, "why": "no paired bridge / skip items"}
    n = p["n_paired"]
    acc_ok = 100.0 * (p["correct"] - p["ref_correct"]) >= -CRITERION["acc_within_pp_of_skip"] * n
    wa, wr = p["_wall_raw"]
    wall_ok = wa < wr
    out.update(n_paired=n, acc_delta_pp_vs_skip=p["delta_pp"], acc_ok=acc_ok,
               wall_ratio_vs_skip=round(wa / wr, 6) if wr else None, wall_ok=wall_ok)  # fmt: skip
    if expect_items is None or full != expect_items or n != expect_items:
        return {**out, "useful": None, "why": f"partial cohort: {full} of {expect_items} items with all arms"}
    return {**out, "useful": acc_ok and wall_ok}


def _public(x):
    if isinstance(x, dict):
        return {k: _public(v) for k, v in x.items() if not k.startswith("_")}
    return x


def analyze(rows: list[dict], expect_items: int | None = EXPECT_ITEMS) -> dict:
    sets = sorted({r["set"] for r in rows})
    pooled = section(rows)
    res = {"per_set": {s: section([r for r in rows if r["set"] == s]) for s in sets}, "pooled": pooled,
           "verdict": verdict(pooled, expect_items)}  # fmt: skip
    return _public(res)


def out(*a) -> None:
    sys.stdout.write(" ".join(str(x) for x in a) + "\n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("dirs", nargs="+")
    p.add_argument("--json", default=None)
    p.add_argument("--expect_items", type=int, default=EXPECT_ITEMS, help="the declared cohort size (verdict gate)")
    a = p.parse_args(argv)
    res = analyze(load(a.dirs), a.expect_items)
    res["journals"] = a.dirs
    text = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n")
    out(text)
    for name, sec in [*res["per_set"].items(), ("POOLED", res["pooled"])]:
        out(f"\n== {name}: {sec['items']} items")
        for arm, s in sec["arms"].items():
            out(f"  {arm:32s} acc {s['correct']}/{s['n']} ({s['accuracy_pct']}%) wall {s['wall_s']}s "
                  f"tok {s['tokens']} unver {s['unverified_share_pooled']} nonfinite {s['nonfinite']}")  # fmt: skip
        for k, v in sec["paired"].items():
            if v:
                out(f"  {k}: d {v['delta_pp']:+} pp (McNemar {v['mcnemar']['arm_only_right']}/"
                      f"{v['mcnemar']['ref_only_right']}, p={v['mcnemar']['p_exact']}), wall x{v['wall_ratio_sum']}")
    out("\nverdict:", json.dumps(res["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
