#!/usr/bin/env python3
"""Analysis of the KV bridge v2 eval (``kv_bridge_eval.py`` journals with arms STOCK, KV_BRIDGE_ALL = v2 and
KV_BRIDGE_ALL_B = v1, in-job and paired per item; KV_COPY_ALL from the reference rows of each journal).

Reported per set and pooled over the main cohort (``--main`` sets, default calA + fresh = 50 items) and, separately,
for the fresh probe (``fresh2``): per arm accuracy, mean tokens, stop reasons, non-finite counts; paired v2 vs v1,
v2 vs STOCK and v1 vs STOCK (discordant counts, exact two-sided binomial p); the declared gate (bridge >= STOCK - 5 pp,
>= KV_COPY_ALL + 30 pp, zero non-finite) for each bridge over the main cohort; the share of the v1 gap to STOCK that
v2 closes. Also, where the v1 eval journal is given (``--v1_journal``), v1's in-job rows of this run vs that run's rows
of the same items (a determinism check of the A6000 decode).

    analyze_kv_bridge_v2.py OUT_DIR [OUT_DIR ...] [--v1_journal DIR] [--json summary.json]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

V2, V1, STOCK, COPY = "KV_BRIDGE_ALL", "KV_BRIDGE_ALL_B", "STOCK", "KV_COPY_ALL"


def load(dirs: list[str]) -> tuple[list[dict], list[dict]]:
    """In-job rows of complete items and the journals' reference rows; an item in two journals is an error."""
    rows, refs, seen = [], [], {}
    for d in map(Path, dirs):
        done = {(r["set"], r["id"]) for r in map(json.loads, (d / "items.jsonl").read_text().splitlines()) if r}
        for line in (d / "records.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["set"], str(r["id"]))
            if key not in done:
                continue
            if seen.setdefault(key, str(d)) != str(d):
                raise SystemExit(f"FAILED: {key} in two journals ({seen[key]}, {d})")
            rows.append(r)
        ref = d / "reference_rows.jsonl"
        if ref.exists():
            refs += [json.loads(x) for x in ref.read_text().splitlines() if x.strip()]
    return rows, refs


def binom_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)


def table(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """arm -> (set, id) -> row (reference rows under their arm without ``ref:``, in-job rows win)."""
    by: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["arm"].startswith("ref:"), reverse=True):  # refs first, in-job overwrite
        by.setdefault(r["arm"].removeprefix("ref:"), {})[(r["set"], str(r["id"]))] = r
    return by


def arm_stats(by: dict, arm: str, keys: list) -> dict | None:
    recs = [by[arm][k] for k in keys if k in by.get(arm, {})]
    if not recs:
        return None
    stops: dict[str, int] = {}
    for r in recs:
        stops[str(r.get("stop_reason"))] = stops.get(str(r.get("stop_reason")), 0) + 1
    return {"n": len(recs), "correct": sum(bool(r["correct"]) for r in recs),
            "accuracy_pct": round(100 * sum(bool(r["correct"]) for r in recs) / len(recs), 2),
            "mean_tokens": round(sum(int(r.get("total_tokens") or 0) for r in recs) / len(recs), 1),
            "nonfinite_logits": sum(int(r.get("nonfinite_logits") or 0) for r in recs), "stop_reasons": stops}  # fmt: skip


def paired(by: dict, a: str, b: str, keys: list) -> dict | None:
    common = [k for k in keys if k in by.get(a, {}) and k in by.get(b, {})]
    if not common:
        return None
    only_a = sum(bool(by[a][k]["correct"]) and not by[b][k]["correct"] for k in common)
    only_b = sum(bool(by[b][k]["correct"]) and not by[a][k]["correct"] for k in common)
    ca, cb = (sum(bool(by[x][k]["correct"]) for k in common) for x in (a, b))
    return {"n_paired": len(common), f"{a}_correct": ca, f"{b}_correct": cb,
            "delta_pp": round(100 * (ca - cb) / len(common), 2), "only_a": only_a, "only_b": only_b,
            "p_exact": round(binom_p(only_a, only_b), 4)}  # fmt: skip


def gate(by: dict, bridge: str, keys: list) -> dict:
    need = (bridge, STOCK, COPY)
    missing = [f"{s}:{i}:{a}" for (s, i) in keys for a in need if (s, i) not in by.get(a, {})]
    out: dict = {"bridge_arm": bridge, "n_items": len(keys), "n_missing": len(missing), "missing": missing[:10]}
    if missing or not keys:
        out["pass"] = None
        return out
    c = {a: sum(bool(by[a][k]["correct"]) for k in keys) for a in need}
    vs_stock = 100 * (c[bridge] - c[STOCK]) / len(keys)
    vs_copy = 100 * (c[bridge] - c[COPY]) / len(keys)
    nf = sum(int(by[a][k].get("nonfinite_logits") or 0) for k in keys for a in need)
    out.update(correct=c, vs_stock_pp=round(vs_stock, 2), vs_copy_pp=round(vs_copy, 2), nonfinite=nf)
    out["pass"] = vs_stock >= -5.0 and vs_copy >= 30.0 and nf == 0
    return out


def analyze(rows: list[dict], refs: list[dict], main_sets: list[str], v1_rows: list[dict] | None = None,
            expect_main: int | None = None) -> dict:
    by = table(rows + refs)
    sets = sorted({r["set"] for r in rows})
    keys_of = {s: sorted({(r["set"], str(r["id"])) for r in rows if r["set"] == s}) for s in sets}
    out: dict = {"sets": {}, "arms": {"v2": V2, "v1": V1}}

    def block(keys):
        b = {"arms": {a: arm_stats(by, a, keys) for a in (STOCK, V2, V1, COPY)},
             "v2_vs_v1": paired(by, V2, V1, keys), "v2_vs_stock": paired(by, V2, STOCK, keys),
             "v1_vs_stock": paired(by, V1, STOCK, keys)}  # fmt: skip
        s, n2, n1 = (b["arms"][a] for a in (STOCK, V2, V1))
        if s and n2 and n1 and s["n"] == n2["n"] == n1["n"] and s["correct"] != n1["correct"]:
            b["gap_closed_v2_vs_v1"] = round((n2["correct"] - n1["correct"]) / (s["correct"] - n1["correct"]), 3)
        return b

    for s in sets:
        out["sets"][s] = block(keys_of[s])
    main = [k for s in main_sets if s in keys_of for k in keys_of[s]]
    out["main"] = {"sets": [s for s in main_sets if s in keys_of], **block(main),
                   "gate_v2": gate(by, V2, main), "gate_v1": gate(by, V1, main)}  # fmt: skip
    absent = [s for s in main_sets if s not in keys_of]
    if absent or (expect_main is not None and len(main) != expect_main):  # an incomplete cohort gets no verdict
        for g in ("gate_v2", "gate_v1"):
            out["main"][g]["pass"] = None
            out["main"][g]["cohort_incomplete"] = {"absent_sets": absent, "items": len(main), "expected": expect_main}
    if v1_rows is not None:
        old = {(r["set"], str(r["id"])): r for r in v1_rows if r["arm"] == "KV_BRIDGE_ALL"}
        both = [k for k in by.get(V1, {}) if k in old]
        out["v1_rerun_vs_v1_eval"] = {
            "n": len(both),
            "same_correct": sum(bool(by[V1][k]["correct"]) == bool(old[k]["correct"]) for k in both),
            "same_tokens": sum(int(by[V1][k]["total_tokens"]) == int(old[k]["total_tokens"]) for k in both),
            "rerun_correct": sum(bool(by[V1][k]["correct"]) for k in both),
            "v1_eval_correct": sum(bool(old[k]["correct"]) for k in both),
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dirs", nargs="+")
    p.add_argument("--main", default="calA,fresh", help="sets pooled for the main cohort and the gate")
    p.add_argument("--v1_journal", default=None, help="the v1 eval journal (calA_fresh_68d7e589_b6b335e30)")
    p.add_argument("--json", default=None)
    p.add_argument("--expect_main", type=int, default=50, help="items the main cohort must hold for a gate verdict")
    a = p.parse_args(argv)
    rows, refs = load(a.out_dirs)
    v1_rows = None
    if a.v1_journal:
        v1_rows, _ = load([a.v1_journal])
    res = analyze(rows, refs, [s for s in a.main.split(",") if s], v1_rows, a.expect_main)
    text = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(text + "\n")
    m = res["main"]
    print(text)
    print("\nMAIN", m["sets"], {a: (s or {}).get("correct") for a, s in m["arms"].items()},
          "n", (m["arms"][STOCK] or {}).get("n"), "| gate v2", m["gate_v2"].get("pass"), "| gate v1",
          m["gate_v1"].get("pass"), "| gap closed", m.get("gap_closed_v2_vs_v1"))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
