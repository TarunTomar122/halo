#!/usr/bin/env python
"""Post-hoc analysis of a specdec_smoke run (PREREG_v3_calB.md endpoints, Astra's review corrections).

For every spec arm against serial stock (and every arm against the first spec arm):
- time: Σ arm s / Σ serial s with a family-stratified paired bootstrap 95% CI; per-item ratio p50/p90; seconds per
  generated token;
- accuracy: paired difference (arm - serial) with a family-stratified paired bootstrap 95% CI and an exact McNemar
  p; rescues (only the arm right) and regressions (only serial right); truncations;
- divergence verdicts, with two corrections: `cap_extension` (serial truncated at its cap and the arm, run with a
  larger cap, matched every serial token) is not a decoder divergence; a decision whose two leading logits tie
  exactly is flagged `ambiguous_tie` (the replay used topk, decoding used argmax);
- equal-time joint claim (arms with a cap above serial's): upper CI bound of the wall ratio <= 1 AND lower CI bound of
  the accuracy difference > 0.
Never prints item text (the journals hold none).
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

N_BOOT, SEED = 10_000, 20261205


def read_pairs(paths):
    rows, seen = [], set()
    for p in paths:
        for line in Path(p).read_bytes().split(b"\n"):
            if line.strip():
                r = json.loads(line)
                if r["id"] in seen:
                    raise SystemExit(f"item {r['id']} appears twice")
                seen.add(r["id"])
                rows.append(r)
    return rows


def boot_idx(strata, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for k, s in enumerate(strata):
        by[s].append(k)
    return np.concatenate([np.asarray(ks)[rng.integers(0, len(ks), size=(n_boot, len(ks)))] for ks in by.values()], 1)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, j) for j in range(min(b, c) + 1)) / 2**n)


def verdict(row, arm, serial_cap):
    idt = row["identity"].get(arm) or {}
    if idt.get("identical"):
        return "identical"
    s, a = row["serial"], row["spec"][arm]
    fd = idt.get("first_divergence")
    if s.get("truncated") and fd is not None and fd >= int(s.get("total_tokens") or 0) and \
            int(a.get("max_new_tokens") or serial_cap) > serial_cap:  # fmt: skip
        return "cap_extension"
    d = idt.get("decision") or {}
    for side in ("serial", "spec"):
        tl = (d.get(side) or {}).get("top2_logits")
        if tl and len(tl) == 2 and tl[0] == tl[1]:
            return "ambiguous_tie"
    return d.get("verdict") or ("no_replay" if fd is not None else "unknown")


def compare(rows, get_a, get_b, idx):
    ta = np.array([float(get_a(r)["total_sec"]) for r in rows])
    tb = np.array([float(get_b(r)["total_sec"]) for r in rows])
    ya = np.array([int(bool(get_a(r)["correct"])) for r in rows])
    yb = np.array([int(bool(get_b(r)["correct"])) for r in rows])
    ratio = ta.sum() / tb.sum()
    rb = ta[idx].sum(1) / tb[idx].sum(1)
    diff = (ya.mean() - yb.mean()) * 100
    db = (ya[idx].mean(1) - yb[idx].mean(1)) * 100
    b, c = int(((ya == 1) & (yb == 0)).sum()), int(((ya == 0) & (yb == 1)).sum())
    item = ta / tb
    return {"time_ratio": float(ratio), "time_ratio_ci95": [float(np.quantile(rb, .025)), float(np.quantile(rb, .975))],
            "time_saved": float(1 - ratio), "item_ratio_p50": float(np.quantile(item, .5)),
            "item_ratio_p90": float(np.quantile(item, .9)),
            "acc_diff_pp": float(diff), "acc_diff_ci95_pp": [float(np.quantile(db, .025)), float(np.quantile(db, .975))],
            "only_this_correct": b, "only_other_correct": c, "mcnemar_p": mcnemar(b, c),
            "accuracy": float(ya.mean()), "other_accuracy": float(yb.mean())}  # fmt: skip


def analyze(rows, serial_cap=3072):
    arms = list(rows[0]["spec"])
    fam = [r["family"] for r in rows]
    idx = boot_idx(fam)
    out = {"n": len(rows), "families": dict(Counter(fam)), "serial_accuracy": float(np.mean([bool(r["serial"]["correct"]) for r in rows])),
           "serial_total_sec": float(sum(r["serial"]["total_sec"] for r in rows)),
           "serial_truncated": sum(bool(r["serial"].get("truncated")) for r in rows), "arms": {},
           "bootstrap": {"resamples": N_BOOT, "seed": SEED, "stratified_by": "family", "interval": "percentile 95%"}}  # fmt: skip
    for a in arms:
        c = compare(rows, lambda r, a=a: r["spec"][a], lambda r: r["serial"], idx)
        toks_a = sum(int(r["spec"][a].get("total_tokens") or 0) for r in rows)
        toks_s = sum(int(r["serial"].get("total_tokens") or 0) for r in rows)
        c["sec_per_token_ratio"] = (sum(r["spec"][a]["total_sec"] for r in rows) / max(1, toks_a)) / \
            (out["serial_total_sec"] / max(1, toks_s))  # fmt: skip
        c["tokens"] = toks_a
        c["serial_tokens"] = toks_s
        c["truncated"] = sum(bool(r["spec"][a].get("truncated")) for r in rows)
        c["verdicts"] = dict(Counter(verdict(r, a, serial_cap) for r in rows))
        caps = {int(r["spec"][a].get("max_new_tokens") or serial_cap) for r in rows}
        c["max_new_tokens"] = sorted(caps)
        counters = defaultdict(float)
        for r in rows:
            for k, v in (r["spec"][a].get("spec") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    counters[k] += v
        c["spec_counters_sum"] = dict(counters)
        c["by_family_time_ratio"] = {f: float(sum(r["spec"][a]["total_sec"] for r in rows if r["family"] == f)
                                          / sum(r["serial"]["total_sec"] for r in rows if r["family"] == f))
                                     for f in sorted(set(fam))}  # fmt: skip
        if max(caps) > serial_cap:
            c["equal_time_claim"] = {
                "wall_upper_le_1": c["time_ratio_ci95"][1] <= 1.0, "acc_lower_gt_0": c["acc_diff_ci95_pp"][0] > 0,
                "holds": c["time_ratio_ci95"][1] <= 1.0 and c["acc_diff_ci95_pp"][0] > 0}  # fmt: skip
        out["arms"][a] = c
    if len(arms) > 1:
        a0 = arms[0]
        out["vs_first_spec_arm"] = {a: compare(rows, lambda r, a=a: r["spec"][a], lambda r: r["spec"][a0], idx)
                                    for a in arms[1:]}  # fmt: skip
    return out


def markdown(r):
    L = [f"# specdec analysis: {r['n']} items, serial accuracy {r['serial_accuracy']:.1%}, serial truncated {r['serial_truncated']}",
         "", "| Arm | Time saved (95% CI) | Item ratio p50 / p90 | s/token ratio | Accuracy | Δ vs stock pp (95% CI) | +/− | Trunc | Verdicts |",
         "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for a, c in r["arms"].items():
        lo, hi = c["time_ratio_ci95"]
        L.append(f"| {a} | {c['time_saved']:.1%} ({1 - hi:.1%}, {1 - lo:.1%}) | {c['item_ratio_p50']:.2f} / "
                 f"{c['item_ratio_p90']:.2f} | {c['sec_per_token_ratio']:.3f} | {c['accuracy']:.1%} | "
                 f"{c['acc_diff_pp']:+.1f} ({c['acc_diff_ci95_pp'][0]:+.1f}, {c['acc_diff_ci95_pp'][1]:+.1f}) | "
                 f"+{c['only_this_correct']}/−{c['only_other_correct']} | {c['truncated']} | {c['verdicts']} |")  # fmt: skip
        if "equal_time_claim" in c:
            L.append(f"|  ↳ equal-time claim | {c['equal_time_claim']} | | | | | | | |")
    for a, c in (r.get("vs_first_spec_arm") or {}).items():
        lo, hi = c["time_ratio_ci95"]
        L.append(f"\n{a} vs the first spec arm: time ratio {c['time_ratio']:.3f} [{lo:.3f}, {hi:.3f}], "
                 f"accuracy Δ {c['acc_diff_pp']:+.1f} pp")  # fmt: skip
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pairs", nargs="+")
    ap.add_argument("--serial_cap", type=int, default=3072)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    r = analyze(read_pairs(a.pairs), a.serial_cap)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(r, indent=1) + "\n")
    (out / "analysis.md").write_text(markdown(r))
    print(markdown(r))


if __name__ == "__main__":
    main()
