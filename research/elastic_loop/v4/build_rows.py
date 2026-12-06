#!/usr/bin/env python
"""Router v4 training rows (BRIEF-v4-draft-retrain.md, Astra GO option A): the eligible OP1 R rollouts of p1 plus an
EQUAL number of p1 verified traces, drawn deterministically and stratified. CPU; never prints item text.

1. ``freeze``: the stopped OP1 rollout (497 of 768 R attempts) frozen as its OWN partial manifest (ids + per-attempt
   digests + the journal's sha256) BEFORE any filtering (op1/to_train_rows.py ``freeze_partial``; OP1's 768 path is
   unchanged).
2. ``build``: re-verify the freeze, then OP1's own checks on the frozen subset (``check_attempts`` with ``ids``: one
   attempt per id, the pinned rendered prompt, gold, parent adapter, cap and effort; ``parity_problems``: every attempt
   bound to its job's config and serial or batch-parity-clean generation; ``convert``: the exact round trip and OP1's
   structural exclusions: capped (generated length >= 1,024), malformed round trip, no transition, empty span, over
   max_length; never correctness), counted by family x correctness x reason. Then the verified pool (sha256-pinned
   s4p_p1 subset): its structural exclusions (capped, malformed, empty span) by domain, and a draw of exactly as many
   rows as there are eligible rollouts, stratified over its ``domain`` (largest-remainder proportional allocation),
   ascending sha256(id) within a stratum. Hard checks: unique ids, no id or prompt shared by the two sources, both
   cal-disjoint (ids; rollouts also by prompt token ids). Rows share one schema (``v4_source``, ``v4_family``,
   ``v4_correct`` metadata; the trained turn is the assistant's reasoning + answer). Writes the rows and a manifest
   (digests, counts by source x family, generated-token counts, uncovered cal families), outside the repository.
3. ``verify`` (the GPU job's first step, with ``--mini_tokenizer``): rebuild in memory with every eligible rollout's
   round trip recomputed by the Mini tokenizer and require the pinned rows' exact bytes.

  python research/elastic_loop/v4/build_rows.py freeze --sets $OP1/sets --attempts $OP1/rollouts/attempts_op1R.jsonl \\
      --out $V4/rows
  python research/elastic_loop/v4/build_rows.py build --sets $OP1/sets --attempts $OP1/rollouts/attempts_op1R.jsonl \\
      --partial $V4/rows/op1R_partial_manifest.json --expected_partial_sha $SHA \\
      --verified $V4/traces/verified_traces_s4p_p1.jsonl --cal cal_a1_mini3.jsonl --out $V4/rows
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import v4_common as V  # noqa: E402 - sets sys.path

import recipe as rc  # noqa: E402 - OP1
import to_train_rows as TR  # noqa: E402 - OP1's converter and checks

from competition import elastic_router as ER  # noqa: E402

D = V.RECIPE["data"]
VERIFIED_REASONS = ("capped", "malformed", "empty_span")  # report order


def log(*a) -> None:
    print("[v4 rows]", *a, flush=True)


def sha_id(i: str) -> str:
    return hashlib.sha256(str(i).encode()).hexdigest()


# --- the rollout half -------------------------------------------------------------------------------------------------


def v4_row(row: dict, *, source: str, family: str, correct: bool) -> dict:
    """One schema for both sources: the trainer reads ``messages`` / ``reasoning_effort``; the rest is metadata."""
    user, asst = row["messages"]
    return {
        "id": str(row["id"]),
        "domain": str(row["domain"]),
        "source": str(row.get("source")),
        "messages": [
            {"role": "user", "content": user["content"]},
            {"role": "assistant", "reasoning_content": asst["reasoning_content"], "content": asst["content"]},
        ],
        "reasoning_effort": D["verified_effort"],
        "thinking_tokens": int(row["thinking_tokens"]),
        "answer_tokens": int(row["answer_tokens"]),
        "total_tokens": int(row["total_tokens"]),
        "v4_source": source,
        "v4_family": family,
        "v4_correct": bool(correct),
    }


def rollout_rows(items: list[dict], pins: dict, attempts: list[dict], ids: set[str], configs: list[dict],
                 recheck=None) -> tuple[list[dict], dict, list[dict]]:  # fmt: skip
    """``(rows, report, subset items)``: OP1's checks and converter on the frozen subset."""
    roll = rc.RECIPE["rollout"]
    chosen = TR.check_attempts(attempts, items, pins, roll["arm"], rc.RECIPE["training"]["parent_adapter_sha256"],
                               ids=ids)  # fmt: skip
    bad = TR.parity_problems(list(chosen.values()), configs)
    V.need(not bad, f"the attempts are not bound to batch-parity evidence: {bad[:6]}")
    sub = [it for it in items if it["id"] in ids]
    rows, report = TR.convert(sub, chosen, effort=roll["effort"], recheck=recheck)
    out = [v4_row(r, source="op1_rollout", family=r["op1_family"], correct=r["op1_correct"]) for r in rows]
    report["rollout_stats"] = TR.rollout_stats(sub, chosen)
    return out, report, sub


# --- the verified half ------------------------------------------------------------------------------------------------


def verified_reasons(v: dict) -> list[str]:
    """Why a verified trace is no v4 row (empty: eligible), in :data:`VERIFIED_REASONS` order. Structural only."""
    out = []
    if not isinstance(v.get("total_tokens"), int) or v["total_tokens"] >= D["rollout_cap"]:
        out.append("capped")
    m = v.get("messages")
    t = v.get("teacher") if isinstance(v.get("teacher"), dict) else {}
    ok = (isinstance(m, list) and len(m) == 2 and isinstance(m[0], dict) and isinstance(m[1], dict)
          and m[0].get("role") == "user" and isinstance(m[0].get("content"), str) and m[0]["content"].strip() != ""
          and m[1].get("role") == "assistant"
          and all(isinstance(m[1].get(k), str) and m[1][k].strip() != "" for k in ("reasoning_content", "content"))
          and v.get("reasoning_effort") == D["verified_effort"]
          and t.get("model") == D["verified_teacher"]["model"] and t.get("passes") == D["verified_teacher"]["passes"]
          and isinstance(v.get("domain"), str) and isinstance(v.get("id"), str))  # fmt: skip
    if not ok:
        out.append("malformed")
    if not (isinstance(v.get("thinking_tokens"), int) and v["thinking_tokens"] >= 1
            and isinstance(v.get("answer_tokens"), int) and v["answer_tokens"] >= 1):  # fmt: skip
        out.append("empty_span")
    return out


def verified_pool(traces: list[dict]) -> tuple[list[dict], dict]:
    ids = [v.get("id") for v in traces]
    dup = sorted(str(k) for k, n in Counter(ids).items() if n > 1)
    V.need(not dup, f"the verified traces repeat {len(dup)} ids")
    keep, excl, hits = [], Counter(), Counter()
    for v in traces:
        why = verified_reasons(v)
        if why:
            excl[f"{v.get('domain')}|verified|{why[0]}"] += 1
            for w in why:
                hits[f"{v.get('domain')}|verified|{w}"] += 1
        else:
            keep.append(v)
    return keep, {"pool": len(traces), "eligible": len(keep),
                  "excluded_by_family_correctness_reason": dict(sorted(excl.items())),
                  "exclusion_hits_by_family_correctness_reason": dict(sorted(hits.items())),
                  "exclusion_reasons": list(VERIFIED_REASONS)}  # fmt: skip


def allocate(sizes: dict[str, int], n: int) -> dict[str, int]:
    """Largest-remainder proportional allocation of ``n`` over strata ``sizes`` (ties: stratum name), each quota at
    most its stratum's size."""
    total = sum(sizes.values())
    V.need(0 <= n <= total, f"cannot draw {n} rows from a pool of {total}")
    if n == 0:
        return {s: 0 for s in sizes}
    exact = {s: n * k / total for s, k in sizes.items()}
    out = {s: int(x) for s, x in exact.items()}
    rest = n - sum(out.values())
    for s in sorted(sizes, key=lambda s: (-(exact[s] - out[s]), s))[:rest]:
        out[s] += 1
    assert sum(out.values()) == n and all(out[s] <= sizes[s] for s in sizes)
    return dict(sorted(out.items()))


def draw_verified(pool: list[dict], n: int) -> tuple[list[dict], dict]:
    """``n`` rows of ``pool``, stratified by domain, ascending sha256(id) within each stratum (stratum order)."""
    by = defaultdict(list)
    for v in pool:
        by[v["domain"]].append(v)
    quota = allocate({s: len(rs) for s, rs in by.items()}, n)
    out = []
    for s in sorted(by):
        out += sorted(by[s], key=lambda v: sha_id(v["id"]))[: quota[s]]
    return out, quota


# --- checks and reports -----------------------------------------------------------------------------------------------


def disjointness(sub_items: list[dict], attempts: dict[str, dict], verified: list[dict], cal: list[dict]) -> dict:
    """Hard checks: no id or user prompt shared by the rollout items and the verified pool; neither shares an id with
    the cal records, and no rollout prompt's token ids equal a cal prompt's."""
    h = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    r_ids, v_ids, c_ids = {it["id"] for it in sub_items}, {v["id"] for v in verified}, {str(c["id"]) for c in cal}
    r_p = {h(it["prompt"]) for it in sub_items}
    v_p = {h(v["messages"][0]["content"]) for v in verified}
    c_tok = {ER.prompt_ids_digest(list(c["prompt_token_ids"])) for c in cal}
    a_tok = {ER.prompt_ids_digest(list(attempts[i]["prompt_token_ids"])) for i in r_ids}
    doc = {"rollout_verified_ids": len(r_ids & v_ids), "rollout_verified_prompts": len(r_p & v_p),
           "rollout_cal_ids": len(r_ids & c_ids), "verified_cal_ids": len(v_ids & c_ids),
           "rollout_cal_prompt_token_ids": len(a_tok & c_tok)}  # fmt: skip
    V.need(not any(doc.values()), f"the sources are not disjoint: {doc}")
    return doc


def cal_coverage(rows: list[dict]) -> dict:
    """Which cal families have same-benchmark training rows (gsm8k / proc_easy / proc -> gsm8k / proc; crux; math)."""
    to_cal = {"gsm8k": "gsm8k", "proc_easy": "proc", "proc": "proc", "crux": "crux", "math": "math"}
    covered = sorted({to_cal[r["v4_family"]] for r in rows if r["v4_family"] in to_cal})
    return {"covered": covered, "uncovered": [f for f in D["cal_families"] if f not in covered]}


def token_report(rows: list[dict]) -> dict:
    """Rows and generated (supervised assistant-span) tokens by source x family, per the harness's counts (the mask
    audit records the collator's exact per-row label counts)."""
    out: dict = {}
    for r in rows:
        e = out.setdefault(r["v4_source"], {}).setdefault(r["v4_family"], {"rows": 0, "tokens": 0, "thinking": 0})
        e["rows"] += 1
        e["tokens"] += r["total_tokens"]
        e["thinking"] += r["thinking_tokens"]
    tot = {s: {"rows": sum(e["rows"] for e in f.values()), "tokens": sum(e["tokens"] for e in f.values())}
           for s, f in out.items()}  # fmt: skip
    return {"by_source_family": {s: dict(sorted(f.items())) for s, f in sorted(out.items())}, "by_source": tot}


# --- the build --------------------------------------------------------------------------------------------------------


def load_inputs(a) -> dict:
    sets_dir = Path(a.sets)
    manifest, items = TR.load_sets(sets_dir, D["sets_manifest_sha256"])
    V.pinned_bytes(a.attempts, D["attempts_sha256"], "the OP1 R attempt journal")
    return {"manifest": manifest, "items": items, "pins": {p["id"]: p for p in manifest["sets"]["R"]["items"]}}


def build(a, recheck=None) -> tuple[bytes, dict]:
    inp = load_inputs(a)
    attempts_path = Path(a.attempts)
    partial, attempts = TR.load_partial(Path(a.partial), a.expected_partial_sha, attempts_path,
                                        D["sets_manifest_sha256"])  # fmt: skip
    V.need(partial["n"] == D["attempts_n"], f"the partial manifest holds {partial['n']} ids, not {D['attempts_n']}")
    ids = set(partial["ids"])
    configs = TR.rollout_configs(attempts_path, {x.get("job_id") for x in attempts})
    V.need(bool(configs), f"no rollout job config beside {attempts_path}")
    pins_cfg = {str(k): v for k, v in (V.RECIPE["data"].get("rollout_job_configs_sha256") or {}).items()}
    for job in sorted({str(x.get("job_id")) for x in attempts}):  # every producing job's parity evidence, pinned
        V.need(job in pins_cfg, f"rollout job {job}: no pinned config sha256 in recipe_v4.yaml")
        V.pinned_bytes(Path(attempts_path).parent / f"config_op1R.{job}.json", pins_cfg[job], f"config_op1R.{job}.json")
    r_rows, r_report, sub = rollout_rows(inp["items"], inp["pins"], attempts, ids, configs, recheck)
    V.need(bool(r_rows), "no eligible rollout row")
    jl = lambda blob: [json.loads(x) for x in blob.split(b"\n") if x.strip()]  # noqa: E731 - LF only
    traces = jl(V.pinned_bytes(a.verified, D["verified_traces_sha256"], "the p1 verified traces"))
    cal = jl(V.pinned_bytes(a.cal, D["cal_records_sha256"], "the cal-A stock records"))
    V.need(len(cal) == D["cal_records_n"], f"{len(cal)} cal records, not {D['cal_records_n']}")
    pool, v_report = verified_pool(traces)
    n_v = round(D["mix"]["ratio"] * len(r_rows))
    picked, quota = draw_verified(pool, n_v)
    v_rows = [v4_row(v, source="verified_trace", family=v["domain"], correct=True) for v in picked]
    disj = disjointness(sub, {x["id"]: x for x in attempts}, traces, cal)
    rows = r_rows + v_rows
    dup = [k for k, n in Counter(r["id"] for r in rows).items() if n > 1]
    V.need(not dup, f"{len(dup)} ids repeat across the rows")
    blob = V.jsonl_bytes(rows)
    doc = {
        "schema": "v4-train-rows-v1",
        "plan": V.RECIPE["plan"],
        "rows_file": D["rows_file"],
        "rows_sha256": V.sha256_bytes(blob),
        "rows": len(rows),
        "tokenizer_rechecked": bool(recheck),
        "inputs": {"sets_manifest_sha256": D["sets_manifest_sha256"], "attempts_sha256": D["attempts_sha256"],
                   "partial_manifest_sha256": a.expected_partial_sha,
                   "verified_traces_sha256": D["verified_traces_sha256"], "cal_records_sha256": D["cal_records_sha256"],
                   "rollout_jobs": configs},  # fmt: skip
        "parent_adapter_sha256": rc.RECIPE["training"]["parent_adapter_sha256"],
        "rollouts": r_report,
        "verified": {**v_report, "drawn": len(v_rows), "allocation_by_domain": quota,
                     "ids_sha256": V.digest(sorted(r["id"] for r in v_rows))},  # fmt: skip
        "rollout_ids_sha256": V.digest(sorted(r["id"] for r in r_rows)),
        "mix": D["mix"],
        "disjointness": disj,
        "tokens": token_report(rows),
        "cal_coverage": cal_coverage(rows),
    }
    return blob, doc


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("freeze", "build", "verify"):
        s = sub.add_parser(name)
        s.add_argument("--sets", required=True, help="the OP1 sets dir (manifest.json, op1_R_768.jsonl)")
        s.add_argument("--attempts", required=True, help="attempts_op1R.jsonl (its config_op1R.<job>.json beside it)")
        if name == "freeze":
            s.add_argument("--out", required=True)
            continue
        s.add_argument("--partial", required=True)
        s.add_argument("--expected_partial_sha", required=True)
        s.add_argument("--verified", required=True, help="verified_traces_s4p_p1.jsonl")
        s.add_argument("--cal", required=True, help="cal_a1_mini3.jsonl")
        s.add_argument("--mini_tokenizer", default=None, help="Mini's snapshot: re-check every eligible round trip")
        if name == "build":
            s.add_argument("--out", required=True)
        else:
            s.add_argument("--expected_rows_sha", required=True)
            s.add_argument("--record", default=None, help="write the verify record (JSON) here")
    a = p.parse_args(argv)
    if a.cmd == "freeze":
        inp = load_inputs(a)
        doc = TR.freeze_partial(Path(a.attempts), inp["items"], D["sets_manifest_sha256"], rc.RECIPE["rollout"]["arm"])
        V.need(doc["n"] == D["attempts_n"], f"the journal holds {doc['n']} attempts, not {D['attempts_n']}")
        data = V.canonical(doc) + b"\n"
        V.write_once(Path(a.out) / D["partial_file"], data)
        log(f"froze {doc['n']} of {doc['of_r']} R attempts")
        print(f"EXPECTED_V4_PARTIAL_SHA256={V.sha256_bytes(data)}")
        return doc
    recheck = None
    if a.mini_tokenizer:
        bad = V.mini_snapshot_problems(a.mini_tokenizer, "--mini_tokenizer")
        V.need(not bad, bad[0] if bad else "")
        recheck = TR.tokenizer_round_trip(a.mini_tokenizer, rc.RECIPE["rollout"]["effort"])
    blob, doc = build(a, recheck)
    if a.cmd == "verify":
        ok = doc["rows_sha256"] == a.expected_rows_sha
        rec = {"verify": ok, "rows_sha256": doc["rows_sha256"], "expected": a.expected_rows_sha, "rows": doc["rows"],
               "tokenizer_rechecked": doc["tokenizer_rechecked"]}  # fmt: skip
        if a.record:
            Path(a.record).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
        V.need(ok, f"the rebuilt rows {doc['rows_sha256'][:12]} are not the pinned {a.expected_rows_sha[:12]}")
        log(f"verified {doc['rows']} rows (tokenizer recheck: {doc['tokenizer_rechecked']})")
        return doc
    out = Path(a.out)
    V.write_once(out / D["rows_file"], blob)
    V.write_once(out / D["manifest_file"], V.canonical(doc) + b"\n")
    log(f"{doc['rows']} rows: {doc['tokens']['by_source']}; uncovered cal families {doc['cal_coverage']['uncovered']}")
    print(f"EXPECTED_V4_ROWS_SHA256={doc['rows_sha256']}")
    return doc


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
