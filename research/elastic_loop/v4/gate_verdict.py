#!/usr/bin/env python3
"""Router v4 offline gate, CPU half: the pre-registered verdict (recipe_v4.yaml ``gate``, Astra 20:05 UTC), computed
from gate_tf.py's teacher_forced.npz, the cal-A records (prompt ids) and the pinned H200 gate timings.

GO iff ALL of:
  A. p1acc's token-weighted teacher-forced agreement with stock's serial token >= 0.910 (all 180 items' positions);
  B. no cal family's p1acc agreement is more than 1.0 point below p1's;
  C. simulated v4 / v3 total time <= 0.95 with the paired family-stratified bootstrap upper 95 % bound < 1, where v3 =
     specp1:12:3.0:look2x15 with p1 and v4 = the same with p1acc: BOTH with lookup, on identical cal-A token ids,
     each with its own per-position agreement and margin (router_v2/pld_sim.py ``paired_adapters``).
Otherwise NO-GO. Also reported (not gating): per-family agreement and margins of both drafts, draft-round stats on
their own (non-lookup rounds), and p1's agreement against the v3 gate's (a reproduction check). Never prints item
text.

    python research/elastic_loop/v4/gate_verdict.py --npz /outputs/gate/teacher_forced.npz \\
        --records /inputs/cal_a1_mini3.jsonl --out /outputs/gate/gate.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import v4_common as V  # noqa: E402 - sets sys.path

import pld_sim as PS  # noqa: E402
import spec_sim as S  # noqa: E402

G = V.RECIPE["gate"]
SIM = V.RECIPE["sim"]
DRAFTS = ("p1", "p1acc")


def agreement(it: PS.TF, cfg: str, tau: float) -> dict:
    """Token-weighted agreement and margin stats of ``cfg``, overall and per family (positions pooled)."""
    fam_pos = np.repeat(np.array(it.family), it.y_len)
    a, m = it.agree[cfg], it.margin[cfg].astype(np.float64)

    def stats(mask) -> dict:
        aa, mm = a[mask], m[mask]
        conf = mm >= tau
        return {"positions": int(mask.sum()), "agree": float(aa.mean()), "margin_mean": float(mm.mean()),
                "margin_median": float(np.median(mm)), "confident_share": float(conf.mean()),
                "agree_when_confident": float(aa[conf].mean()) if conf.any() else None}  # fmt: skip

    return {**stats(np.ones(len(a), bool)),
            "by_family": {f: stats(fam_pos == f) for f in sorted(set(it.family))}}  # fmt: skip


def decide(agree_new: float, family_deltas: dict[str, float], ratio: float, hi95: float, g: dict = G) -> dict:
    """The pre-registered verdict from its four numbers (``family_deltas``: p1acc - p1 agreement per family)."""
    worst = min(family_deltas, key=family_deltas.get)
    checks = {
        "agreement": {"value": agree_new, "bar": f">= {g['min_agreement']}", "pass": agree_new >= g["min_agreement"]},
        "family_decline": {"worst_family": worst, "delta": family_deltas[worst], "bar": f">= -{g['max_family_decline']}",
                           "pass": all(d >= -g["max_family_decline"] for d in family_deltas.values())},
        "time_ratio": {"value": ratio, "hi95": hi95, "bar": f"<= {g['max_time_ratio']} and hi95 < {g['ratio_upper_below']}",
                       "pass": ratio <= g["max_time_ratio"] and hi95 < g["ratio_upper_below"]},
    }  # fmt: skip
    return {"verdict": "GO" if all(c["pass"] for c in checks.values()) else "NO-GO", "checks": checks}


def check_inputs(it: PS.TF, rows: list[dict]) -> None:
    """The npz is the complete cal-A gate on exactly these records' token ids."""
    by = {str(r["id"]): r for r in rows}
    V.need(sorted(it.ids) == sorted(by) and len(it) == V.RECIPE["data"]["cal_records_n"],
           f"the npz holds {len(it)} items, not the {len(by)} cal records")  # fmt: skip
    for i, k in enumerate(it.ids):
        r = by[k]
        V.need(int(it.prompt_len[i]) == len(r["prompt_token_ids"]), f"{k}: prompt length differs from the records")
        V.need(it.y[it.sl(i)].tolist() == list(r["generated_token_ids"]), f"{k}: y is not the record's token ids")
    V.need(all(c in it.agree for c in ("stock3", *DRAFTS)), f"the npz lacks a config: {sorted(it.agree)}")
    import numpy as _np  # noqa: PLC0415

    for c in ("stock3", *DRAFTS):  # any non-finite logit or margin invalidates the measurement (never a GO)
        V.need(bool(_np.isfinite(it.margin[c]).all()), f"{c}: non-finite margins in the npz")
        nf = getattr(it, "nonfinite", {}).get(c)
        V.need(nf is None or int(nf) == 0, f"{c}: {nf} positions with non-finite logits")


def run(npz: str, records: str, timings: str) -> dict:
    rec_blob = V.pinned_bytes(records, V.RECIPE["data"]["cal_records_sha256"], "the cal-A stock records")
    rows = [json.loads(x) for x in rec_blob.split(b"\n") if x.strip()]
    V.pinned_bytes(timings, SIM["timings_sha256"], "the H200 gate timings")
    it = PS.TF(npz)
    check_inputs(it, rows)
    prompts = {str(r["id"]): list(r["prompt_token_ids"]) for r in rows}
    agree = {c: agreement(it, c, SIM["tau"]) for c in ("stock3", *DRAFTS)}
    deltas = {f: agree["p1acc"]["by_family"][f]["agree"] - agree["p1"]["by_family"][f]["agree"]
              for f in agree["p1"]["by_family"]}  # fmt: skip
    cfg = {**SIM["lookup"], "kmax": SIM["kmax"], "tau": SIM["tau"]}
    sim = PS.paired_adapters(it, prompts, S.load_timings(timings), "p1", "p1acc", cfg, n_boot=G["n_boot"],
                             seed=G["boot_seed"], host=SIM["host_s"])  # fmt: skip
    r = sim["time_ratio"]
    verdict = decide(agree["p1acc"]["agree"], deltas, r["ratio"], r["hi95"])
    return {
        **verdict,
        "preregistered": dict(G),
        "agreement": agree,
        "family_deltas_p1acc_minus_p1": deltas,
        "simulation": sim,
        "reproduction": {"p1_agree": agree["p1"]["agree"], "v3_gate_p1_agree": G["baseline_p1_agreement"],
                         "abs_diff": abs(agree["p1"]["agree"] - G["baseline_p1_agreement"])},  # fmt: skip
        "inputs": {"npz_sha256": V.sha256_file(npz), "records_sha256": V.RECIPE["data"]["cal_records_sha256"],
                   "timings_sha256": SIM["timings_sha256"]},  # fmt: skip
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--npz", required=True)
    p.add_argument("--records", required=True)
    p.add_argument("--timings", default=str(V.ROOT / SIM["timings"]))
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    doc = run(a.npz, a.records, a.timings)
    Path(a.out).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    c = doc["checks"]
    print(f"agreement p1 {doc['agreement']['p1']['agree']:.4f} -> p1acc {c['agreement']['value']:.4f} "
          f"(bar {G['min_agreement']}); worst family {c['family_decline']['worst_family']} "
          f"{c['family_decline']['delta']:+.4f}; v4/v3 time {c['time_ratio']['value']:.4f} "
          f"(hi95 {c['time_ratio']['hi95']:.4f})", flush=True)  # fmt: skip
    print(f"V4_GATE={doc['verdict']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
