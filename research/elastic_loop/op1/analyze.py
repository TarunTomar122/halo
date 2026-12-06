#!/usr/bin/env python
"""OP1 endpoints (PLAN-op1-onpolicy-study.md v2 section 3), pre-declared; EXPLORATORY, never pooled with any gate.
EMBARGO (section 0): run only after A1's dev disposition (RELEASE or HOLD) or A1's end.

Input: the three single-arm eval records files (``--records ARM=PATH``, one per arm of recipe.yaml ``eval.arms``), the
frozen E set and its manifest (sha256 pinned), the final adapter's record (``--final_adapter``: its pinned weights and
config, the mask audit's counts) and the trainer rows' manifest (``--rows_manifest``). Before any record is read, its
run's fingerprint (``fingerprint.json`` beside it) must name the frozen E's bytes, the recipe's decoding and ONLY that
arm's pinned weights and config (op1_checks.fingerprint_problems); a foreign run is refused. Every record must be one of
E's items, rendered from its pinned prompt and graded against its pinned gold; an (arm, id) pair appears at most once.
A missing records file is an arm with no record: every endpoint that needs it is INCOMPLETE.

Primary: the paired accuracy difference p1-op1 minus p1-anneal over E's 120 unique matched pairs, from the grader's
``correct`` with a parse failure or a truncation scored wrong and kept in the denominator (``scored``: the grader can
grade a truncated output's boxed answer correct; the plan counts every truncation wrong, and the report gives how many
records that overrides), with the discordant counts b
(op1 right, anneal wrong) and c (op1 wrong, anneal right), the exact two-sided McNemar p (binomial on b + c) and a
paired 95 % CI (Newcombe's hybrid score interval for a difference of paired proportions). Completeness is PER
ENDPOINT: the primary (and its per-family split) needs the 120 pairs of p1-op1 and p1-anneal, whatever mini:3 holds;
each p1 arm's gap to mini:3 needs both arms complete. An endpoint missing any pair is reported INCOMPLETE and not
computed (never imputed); the per-arm tables of an incomplete run are labelled PARTIAL. The training denominators are
the audit's: the eligible rows, the trainer's held-out split and the rows actually trained. Secondary: per family (rescues
and regressions separately), each p1 arm's gap to mini:3, mean thinking tokens and seconds per item, truncations,
parse failures, the discordant items by family. No item text is read into the report or printed (ids only).

  python research/elastic_loop/op1/analyze.py --sets $OP1/sets --expected_sets_sha $EXPECTED_OP1_SETS_SHA256 \\
      --records p1anneal:1=$OP1/eval/p1anneal/records.jsonl --records p1op1:1=$OP1/eval/p1op1/records.jsonl \\
      --records mini:3=$OP1/eval/mini/records.jsonl --expected_parent_sha $EXPECTED_A1_SHA256 \\
      --expected_adapter_sha $EXPECTED_OP1_ADAPTER_SHA256 --final_adapter $OP1/train/final_adapter.json \\
      --rows_manifest $OP1/train_rows/train_rows_manifest.json --out_md $OP1/OP1_REPORT.md --json_out $OP1/op1_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import op1_checks
import recipe as rc

from competition import elastic_router as ER

Z95 = 1.959963984540054
POWER_NOTE = ("Power, stated in advance (plan section 3): with 10 % discordance a true +5 pp gain has about 31 % power "
              "at alpha = .05, with 20 % discordance about 17 %. A null result leaves a practically relevant gain "
              "UNRESOLVED; it is not evidence of no effect.")  # fmt: skip
FIREWALL = ("EXPLORATORY: OP1 is outside the registered protocol. Its adapter was never banked, routed, or evaluated "
            "on dev or test, and these results are never pooled with any gate. The claim is limited to the effect of "
            "the complete OP1 update (on-policy prefixes, the extra epoch and the arithmetic-only data together).")  # fmt: skip


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar p: twice the smaller binomial(b + c, 1/2) tail, capped at 1."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n
    return min(1.0, 2 * tail)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def newcombe_paired_ci(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float]:
    """95 % CI for p1 - p2 of paired binary outcomes (Newcombe 1998, method 10): ``a`` both right, ``b`` only the
    first right, ``c`` only the second right, ``d`` both wrong."""
    n = a + b + c + d
    if n == 0:
        return 0.0, 0.0
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denom = (a + b) * (c + d) * (a + c) * (b + d)
    if denom == 0:
        phi = 0.0
    else:
        num = a * d - b * c
        phi = (max(num - n / 2, 0.0) if num > 0 else num) / math.sqrt(denom)  # Newcombe's correction, AD > BC only
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    diff = p1 - p2
    return max(-1.0, diff - delta), min(1.0, diff + eps)


def load_records(specs: list[str], items: dict[str, dict], pins: dict[str, dict], arms: list[str], *,
                 e_sha: str | None = None, weights: dict | None = None) -> dict:  # fmt: skip
    """``{arm: {id: record}}``, refusing a record of another arm or item, a repeated (arm, id), another rendered
    prompt or another gold than the pinned ones. With ``e_sha`` (the frozen E's bytes) every arm whose file holds
    records must be its pinned run (``weights[arm]``; :func:`op1_checks.fingerprint_problems`) before any record is
    used. A missing file leaves the arm without records (its endpoints INCOMPLETE)."""
    out: dict[str, dict] = {arm: {} for arm in arms}
    seen_files = {}
    for spec in specs:
        arm, sep, path = spec.partition("=")
        if not sep or arm not in out or arm in seen_files:
            raise SystemExit(f"op1 analyze: --records {spec!r}: one ARM=PATH per arm of {arms}")
        seen_files[arm] = path
        rpath = Path(os.path.expanduser(path))
        rows = rc.read_jsonl(rpath) if rpath.is_file() else []
        if rows and e_sha is not None:
            bad = op1_checks.fingerprint_problems(rpath.parent, arm, e_sha, (weights or {}).get(arm))
            if bad:
                raise SystemExit(f"op1 analyze: {path} is not {arm}'s pinned run on the frozen E: {bad[:4]}")
        for r in rows:
            if r.get("arm") != arm:
                raise SystemExit(f"op1 analyze: {path} holds a record of arm {r.get('arm')!r}, not {arm}")
            rid = r.get("id")
            if rid not in items:
                raise SystemExit(f"op1 analyze: {path}: record {rid!r} is not an item of E")
            if rid in out[arm]:
                raise SystemExit(f"op1 analyze: {path}: ({arm}, {rid}) appears twice")
            if r.get("gold") != items[rid]["answer"]:
                raise SystemExit(f"op1 analyze: {path}: {rid} was graded against another gold")
            want = pins[rid].get("rendered_prompt_sha256")
            if want is None or ER.prompt_ids_digest(r.get("prompt_token_ids") or []) != want:
                raise SystemExit(f"op1 analyze: {path}: {rid} was not rendered from its pinned prompt")
            out[arm][rid] = r
    missing = [a for a in arms if a not in seen_files]
    if missing:
        raise SystemExit(f"op1 analyze: no --records for {missing}")
    return out


def scored(r: dict) -> bool:
    """The plan's score of one record: the grader's ``correct``, a parse failure or a truncation always wrong."""
    return bool(r["correct"]) and bool(r["parse_ok"]) and not r["truncated"]


def arm_stats(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {"n": 0}
    k = sum(scored(r) for r in recs)
    return {
        "n": n,
        "correct": k,
        "accuracy": k / n,
        "wilson95": wilson(k, n),
        "grader_correct_overridden": sum(bool(r["correct"]) and not scored(r) for r in recs),
        "truncated": sum(bool(r["truncated"]) for r in recs),
        "parse_failures": sum(not r["parse_ok"] for r in recs),
        "mean_thinking_tokens": sum(r["thinking_tokens"] for r in recs) / n,
        "mean_total_sec": sum(r["total_sec"] for r in recs) / n,
    }


def paired(x: dict, y: dict, ids: list[str]) -> dict:
    """x minus y over ``ids`` (every id complete in both arms)."""
    a = b = c = d = 0
    rescues, regressions = [], []
    for i in ids:
        xi, yi = scored(x[i]), scored(y[i])
        a += xi and yi
        d += not xi and not yi
        if xi and not yi:
            b += 1
            rescues.append(i)
        elif yi and not xi:
            c += 1
            regressions.append(i)
    n = len(ids)
    lo, hi = newcombe_paired_ci(a, b, c, d)
    return {
        "n": n, "both_right": a, "b": b, "c": c, "both_wrong": d,
        "difference": (b - c) / n if n else None, "ci95": [lo, hi], "mcnemar_exact_p": mcnemar_exact_p(b, c),
        "rescues": rescues, "regressions": regressions,
    }  # fmt: skip


def analyze(items: list[dict], recs: dict[str, dict]) -> dict:
    """The endpoints, each with its OWN completeness: the primary and its per-family split need every pair of the
    treatment and control; a gap to the reference needs both arms complete. An incomplete endpoint is not computed."""
    ev = rc.RECIPE["eval"]["primary"]
    treat, ctrl, ref = ev["treatment"], ev["control"], ev["reference"]
    ids = [it["id"] for it in items]
    fam = {it["id"]: rc.family_of(it) for it in items}
    complete = {arm: [i for i in ids if i in recs[arm]] for arm in recs}
    incomplete = {arm: len(ids) - len(v) for arm, v in complete.items() if len(v) != len(ids)}
    out = {
        "n_items": len(ids),
        "complete": not incomplete,
        "missing_by_arm": incomplete,
        "arms": {arm: arm_stats([recs[arm][i] for i in complete[arm]]) for arm in recs},
        "arms_by_family": {arm: {f: arm_stats([recs[arm][i] for i in complete[arm] if fam[i] == f])
                                 for f in rc.FAMILIES} for arm in recs},  # fmt: skip
    }

    def endpoint(x: str, y: str) -> dict:
        pair_ids = [i for i in ids if i in recs[x] and i in recs[y]]
        missing = {a: incomplete[a] for a in (x, y) if a in incomplete}
        if missing:
            return {"status": "INCOMPLETE: not computed (never imputed)", "matched_pairs": len(pair_ids),
                    "missing_by_arm": missing}  # fmt: skip
        return {"status": "complete", **paired(recs[x], recs[y], ids)}

    out["primary"] = {"treatment": treat, "control": ctrl, **endpoint(treat, ctrl)}
    if out["primary"]["status"] == "complete":
        out["per_family"] = {f: paired(recs[treat], recs[ctrl], [i for i in ids if fam[i] == f]) for f in rc.FAMILIES}
    else:
        out["per_family"] = None
    out["gap_to_reference"] = {arm: {"reference": ref, **endpoint(arm, ref)} for arm in (treat, ctrl)}
    out["endpoints"] = {"primary": out["primary"]["status"],
                        **{f"gap:{arm}": g["status"] for arm, g in out["gap_to_reference"].items()}}  # fmt: skip
    return out


def denominators(rows_manifest: dict, final: dict) -> dict:
    """The training denominators: the rollout attempts and the eligible rows (to_train_rows), the rows the trainer
    held out and actually trained (the passing mask audit's split, final_adapter.json); both records must name the
    same rows."""
    if final.get("rows_sha256") != rows_manifest.get("rows_sha256") or final.get("eligible_rows") != rows_manifest.get(
            "eligible_rows"):  # fmt: skip
        raise SystemExit("op1 analyze: final_adapter.json and the rows manifest name other rows")
    if final["trained_rows"] + final["held_out_rows"] != final["eligible_rows"]:
        raise SystemExit("op1 analyze: the audit's trained + held-out rows are not the eligible rows")
    return {"attempts": rows_manifest["attempts"], "eligible_rows": final["eligible_rows"],
            "held_out_rows": final["held_out_rows"], "trained_rows": final["trained_rows"],
            "excluded_by_family_correctness_reason": rows_manifest["excluded_by_family_correctness_reason"],
            "kept_by_family_correctness": rows_manifest["kept_by_family_correctness"]}  # fmt: skip


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f} pp"


def render_md(rep: dict, meta: dict) -> str:
    p = rep["primary"]
    lines = ["# OP1 (exploratory): one round of on-policy distillation of p1", "", FIREWALL, "",
             f"- Plan: {meta['plan']} {meta['plan_version']}; sets manifest {meta['sets_sha256'][:12]}; "
             f"E = {rep['n_items']} items.", f"- Records: " + ", ".join(f"{a} {s}" for a, s in meta["records"].items())]  # fmt: skip
    d = rep.get("training")
    if d:
        lines.append(f"- Training denominators: {d['attempts']} rollout attempts, {d['eligible_rows']} eligible rows, "
                     f"{d['held_out_rows']} held out by the trainer, {d['trained_rows']} trained (the mask audit's "
                     "split).")  # fmt: skip
    lines += ["", "## Primary", ""]
    if p["status"] != "complete":
        lines += [f"**{p['status']}** (missing items by arm: {p['missing_by_arm']}; matched pairs so far "
                  f"{p['matched_pairs']}).", ""]  # fmt: skip
    else:
        lines += [
            f"{p['treatment']} minus {p['control']} on {p['n']} matched pairs: **{pct(p['difference'])}** "
            f"(95 % CI {pct(p['ci95'][0])} to {pct(p['ci95'][1])}), discordant b = {p['b']} (op1 right only), "
            f"c = {p['c']} (anneal right only), exact McNemar p = {p['mcnemar_exact_p']:.4f}.", "",
        ]  # fmt: skip
    partial = "" if rep["complete"] else " (PARTIAL: an arm is incomplete; each endpoint states its own status)"
    lines += [POWER_NOTE, "", f"## Secondary{partial}", "", "| arm | n | correct | accuracy | truncated | "
              "parse failures | grader-correct scored wrong | mean thinking tokens | mean s / item |",
              "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for arm, s in rep["arms"].items():
        if s["n"]:
            lines.append(f"| {arm} | {s['n']} | {s['correct']} | {100 * s['accuracy']:.1f} % | {s['truncated']} | "
                         f"{s['parse_failures']} | {s['grader_correct_overridden']} | {s['mean_thinking_tokens']:.0f} | "
                         f"{s['mean_total_sec']:.1f} |")  # fmt: skip
        else:
            lines.append(f"| {arm} | 0 | INCOMPLETE: no record | | | | | | |")
    if rep["per_family"] is not None:
        lines += ["", "| family | pairs | difference | rescues (op1 only) | regressions (anneal only) | McNemar p |",
                  "|---|---|---|---|---|---|"]  # fmt: skip
        for f, s in rep["per_family"].items():
            lines.append(f"| {f} | {s['n']} | {pct(s['difference'])} | {s['b']} | {s['c']} | {s['mcnemar_exact_p']:.4f} |")
    else:
        lines += ["", "Per family: INCOMPLETE with the primary (not computed)."]
    lines += ["", "| p1 arm minus mini:3 | status | pairs | difference | 95 % CI |", "|---|---|---|---|---|"]
    for arm, s in rep["gap_to_reference"].items():
        if s["status"] == "complete":
            lines.append(f"| {arm} | complete | {s['n']} | {pct(s['difference'])} | {pct(s['ci95'][0])} to "
                         f"{pct(s['ci95'][1])} |")  # fmt: skip
        else:
            lines.append(f"| {arm} | INCOMPLETE (missing {s['missing_by_arm']}) | {s['matched_pairs']} | n/a | n/a |")
    if rep["per_family"] is not None:
        lines += ["", "Discordant items (ids only):", ""]
        for f, s in rep["per_family"].items():
            lines.append(f"- {f}: rescues {s['rescues'] or 'none'}; regressions {s['regressions'] or 'none'}")
    return "\n".join(lines) + "\n"


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", required=True)
    p.add_argument("--expected_sets_sha", required=True)
    p.add_argument("--records", action="append", default=[], help="ARM=records.jsonl, one per eval arm")
    p.add_argument("--expected_parent_sha", required=True, help="EXPECTED_A1_SHA256: p1anneal's weights")
    p.add_argument("--expected_adapter_sha", required=True, help="EXPECTED_OP1_ADAPTER_SHA256: p1op1's weights")
    p.add_argument("--final_adapter", required=True, help="$OP1/train/final_adapter.json (op1-train.sbatch)")
    p.add_argument("--rows_manifest", required=True, help="$OP1/train_rows/train_rows_manifest.json")
    p.add_argument("--out_md", required=True)
    p.add_argument("--json_out", required=True)
    a = p.parse_args(argv)
    for path in (a.out_md, a.json_out):
        rc.check_output_file(path)  # inside $H/op1 (resolved), never a registered tree, never through a symlink
    if a.expected_parent_sha != rc.RECIPE["training"]["parent_adapter_sha256"]:
        raise SystemExit("op1 analyze: --expected_parent_sha is not the recipe's checkpoint-77 adapter")
    final = json.loads(Path(os.path.expanduser(a.final_adapter)).read_bytes())
    if final.get("adapter_model.safetensors") != a.expected_adapter_sha:
        raise SystemExit("op1 analyze: final_adapter.json is not the pinned OP1 adapter")
    rows_manifest = json.loads(Path(os.path.expanduser(a.rows_manifest)).read_bytes())
    sets_dir = Path(os.path.expanduser(a.sets))
    files = rc.RECIPE["sets"]["files"]
    mblob = (sets_dir / files["manifest"]).read_bytes()
    if rc.sha256_bytes(mblob) != a.expected_sets_sha:
        raise SystemExit("op1 analyze: the sets manifest is not the pinned one")
    manifest = json.loads(mblob)
    eblob = (sets_dir / files["E"]).read_bytes()
    if rc.sha256_bytes(eblob) != manifest["sets"]["E"]["sha256"]:
        raise SystemExit("op1 analyze: the E file is not the manifest's")
    items = rc.read_jsonl(sets_dir / files["E"])
    pins = {pin["id"]: pin for pin in manifest["sets"]["E"]["items"]}
    arms = list(rc.RECIPE["eval"]["arms"])
    role = rc.RECIPE["eval"]["primary"]
    weights = {role["control"]: op1_checks.parent_pins(), role["reference"]: None,
               role["treatment"]: {k: final[k] for k in op1_checks.ADAPTER_FILES}}  # fmt: skip
    recs = load_records(a.records, {it["id"]: it for it in items}, pins, arms, e_sha=manifest["sets"]["E"]["sha256"],
                        weights=weights)  # fmt: skip
    rep = analyze(items, recs)
    rep["training"] = denominators(rows_manifest, final)
    meta = {"plan": manifest["plan"], "plan_version": manifest["plan_version"], "sets_sha256": a.expected_sets_sha,
            "records": {s.partition("=")[0]: (rc.sha256_file(os.path.expanduser(s.partition("=")[2]))[:12] if Path(
                os.path.expanduser(s.partition("=")[2])).is_file() else "MISSING") for s in a.records}}  # fmt: skip
    doc = {"meta": meta, **rep, "exploratory": FIREWALL, "power_note": POWER_NOTE}
    Path(a.json_out).write_text(json.dumps(doc, indent=1, sort_keys=True))
    Path(a.out_md).write_text(render_md(rep, meta))
    print(f"op1 analyze: endpoints {rep['endpoints']}; wrote {a.out_md} and {a.json_out}", flush=True)
    return doc


if __name__ == "__main__":
    main()
