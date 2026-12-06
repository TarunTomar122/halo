#!/usr/bin/env python
"""Regrade saved Elastic-Loop generations under the current grader (``competition.elastic_loop.GRADER_VERSION``)
without touching the originals: the v1 files and the scoreboards built from them stay in the audit trail.

records   eval ``records.jsonl`` files -> ``records_<current version>.jsonl`` beside each (``--suffix``): ``correct`` /
          ``parse_ok`` / ``pred`` / ``grade_method`` regraded from the saved full ``content``, the previous values
          kept as ``<key>_<previous version>`` (``--assume_previous`` for records that carry no ``grader_version``),
          plus ``grader_version`` / ``grader_version_previous``. Prints every flip.

traces    freeze one training file from generate_traces shards: every ``verified_traces_shard*.jsonl`` row whose attempt
          still passes under the current grader, plus every attempt (``attempts_shard*.jsonl``) rejected ONLY for
          ``wrong`` / ``unparsed`` that now grades correct (all other checks — truncation, natural transition, chat
          template round trip — are taken from the attempt as recorded; the row is rebuilt from the prompt file and the
          shard's teacher block). Refuses any ID in ``--eval_files``; writes ``--out`` read-only plus ``--out``.stats.json
          (sha256, row count, domain breakdown, token-length stats, regrade flips).

  python research/elastic_loop/regrade_records.py records base16/records.jsonl pilot_eval/*_merged/records.jsonl
  python research/elastic_loop/regrade_records.py traces --traces_dir ~/halo-inkling/data/elastic_loop/traces \\
      --prompts .../train_teacher_prompts_1200.jsonl,.../train_teacher_prompts_remaining.jsonl \\
      --eval_files .../dev_64.jsonl,... --out .../traces/verified_traces_s3.jsonl
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "scripts" / "benchmarks"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from competition import elastic_loop as E  # noqa: E402

REGRADABLE = {"wrong", "unparsed"}


def out_line(*parts) -> None:
    sys.stdout.write(" ".join(str(x) for x in parts) + "\n")


def read_jsonl(path) -> list[dict]:
    with open(os.path.expanduser(str(path))) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def regrade(r: dict) -> dict:
    """The current grader's verdict on a saved record (full ``content``, ``gold``, ``domain``, ``truncated``)."""
    return E.grade_item({"domain": r["domain"], "answer": r["gold"]}, r["content"], truncated=r["truncated"])


def regrade_record(r: dict, assume_previous: str | None = None) -> dict:
    """The record regraded; its previous verdict kept as ``<key>_<previous grader version>``. The previous version
    is the record's ``grader_version``; records written before eval records carried one need ``assume_previous``
    (``--assume_previous v2`` for cal_128 / dev_64 records made by the v2 eval). Older ``_vN`` copies stay."""
    g = regrade(r)
    out = dict(r)
    prev = r.get("grader_version") or assume_previous
    if not prev:
        raise SystemExit(f"{r['arm']} {r['id']}: no grader_version on the record; pass --assume_previous")
    if prev == E.GRADER_VERSION:
        raise SystemExit(f"{r['arm']} {r['id']}: already graded by {prev}")
    for key, gkey in (("correct", "correct"), ("parse_ok", "parse_ok"), ("pred", "pred"), ("grade_method", "method")):
        out[f"{key}_{prev}"] = r.get(key)
        out[key] = g[gkey]
    out["grader_version_previous"] = prev
    out["grader_version"] = E.GRADER_VERSION
    return out


def cmd_records(args) -> dict:
    report = {"grader_version": E.GRADER_VERSION, "files": {}}
    for path in args.paths:
        src = Path(os.path.expanduser(path))
        if src.name.endswith(f"{args.suffix}.jsonl"):
            raise SystemExit(f"{src} is already a regraded file")
        dst = src.with_name(src.stem + args.suffix + ".jsonl")
        if dst.exists() and not args.force:
            raise SystemExit(f"{dst} exists (an archived regrade?); pass --force to replace it")
        rows = [regrade_record(r, args.assume_previous) for r in read_jsonl(src)]
        flips = [
            {
                "arm": r["arm"],
                "id": r["id"],
                "before": r[f"correct_{r['grader_version_previous']}"],
                "after": r["correct"],
                "previous_grader": r["grader_version_previous"],
                "pred": r["pred"],
                "gold": r["gold"],
            }
            for r in rows
            if r["correct"] != r[f"correct_{r['grader_version_previous']}"]
        ]
        write_jsonl(dst, rows)
        if args.aggregate_only:  # sealed split: flip counts per arm and direction only, no item ids
            agg: dict[str, int] = {}
            for f in flips:
                k = f"{f['arm']} {f['before']}->{f['after']}"
                agg[k] = agg.get(k, 0) + 1
            report["files"][str(src)] = {"out": str(dst), "records": len(rows), "flip_counts": agg}
            out_line(f"{src} -> {dst}: {len(rows)} records, {len(flips)} flip(s) {agg}")
            continue
        report["files"][str(src)] = {"out": str(dst), "records": len(rows), "flips": flips}
        out_line(f"{src} -> {dst}: {len(rows)} records, {len(flips)} flip(s)")
        for f in flips:
            out_line(f"  {f['arm']} {f['id']}: {f['before']} -> {f['after']} (pred {f['pred']!r}, gold {f['gold']!r})")
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=1))
    return report


def length_stats(xs: list[int]) -> dict:
    if not xs:
        return {}
    s = sorted(xs)
    return {
        "mean": round(statistics.mean(s), 1),
        "median": statistics.median(s),
        "p95": s[min(len(s) - 1, round(0.95 * (len(s) - 1)))],
        "max": s[-1],
        "min": s[0],
    }


def cmd_traces(args) -> dict:
    from inkling2_elastic_eval import trace_row  # noqa: PLC0415 - row format shared with generate_traces

    tdir = Path(os.path.expanduser(args.traces_dir))
    prompts = {}
    for path in args.prompts.split(","):
        for it in read_jsonl(path.strip()):
            prompts.setdefault(it["id"], it)
    banned = set()
    for path in args.eval_files.split(","):
        banned |= {r["id"] for r in read_jsonl(path.strip())}
    rows, seen, flips = [], set(), {"dropped_v1_verified": [], "added_from_attempts": []}
    shards = sorted(glob.glob(str(tdir / "verified_traces_shard*.jsonl")))
    if not shards:
        raise SystemExit(f"no verified_traces_shard*.jsonl in {tdir}")
    per_shard = {}
    for vpath in shards:
        tag = re.search(r"verified_traces_(shard\w+)\.jsonl$", vpath).group(1)
        attempts = read_jsonl(tdir / f"attempts_{tag}.jsonl")
        by_id: dict[str, dict] = {}
        for a in attempts:
            by_id.setdefault(a["id"], a)  # first attempt (the one generate_traces judged)
        verified = read_jsonl(vpath)
        teacher = verified[0]["teacher"] if verified else None
        kept = added = dropped = 0
        for v in verified:
            a = by_id.get(v["id"])
            if a is None:
                raise SystemExit(f"{tag}: verified row {v['id']} has no attempt record")
            if not regrade(a)["correct"]:
                flips["dropped_v1_verified"].append(
                    {"shard": tag, "id": v["id"], "pred": a.get("pred"), "gold": a["gold"]}
                )
                dropped += 1
                continue
            if v["id"] not in seen:
                seen.add(v["id"])
                rows.append(v)
                kept += 1
        for a in attempts:
            reasons = set(a.get("reject_reasons") or [])
            if a.get("verified") or not reasons or not reasons <= REGRADABLE or a["id"] in seen:
                continue
            g = regrade(a)
            if not (g["correct"] and g["parse_ok"]):
                continue
            item = prompts.get(a["id"])
            if item is None:
                raise SystemExit(f"{tag}: newly passing attempt {a['id']} is in no --prompts file")
            if teacher is None:
                raise SystemExit(f"{tag}: no verified row to copy the teacher block from")
            row = trace_row(item, a, a.get("effort"), teacher)
            row["regraded"] = {"grader_version": E.GRADER_VERSION, "v1_reject_reasons": sorted(reasons)}
            seen.add(a["id"])
            rows.append(row)
            added += 1
            flips["added_from_attempts"].append({"shard": tag, "id": a["id"], "pred": g["pred"], "gold": a["gold"]})
        per_shard[tag] = {
            "attempts": len(attempts),
            "verified_v1": len(verified),
            "kept": kept,
            "added": added,
            "dropped": dropped,
        }
    leak = seen & banned
    if leak:
        raise SystemExit(f"freeze refused: {len(leak)} dev/cal/test IDs among the traces, e.g. {sorted(leak)[:3]}")
    out = Path(os.path.expanduser(args.out))
    if out.exists():
        raise SystemExit(f"{out} exists: the frozen dataset is immutable (remove it by hand to rebuild)")
    write_jsonl(out, rows)
    os.chmod(out, 0o444)
    stats = {
        "out": str(out),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),  # the frozen identity merge / --check_merged verify
        "grader_version": E.GRADER_VERSION,
        "rows": len(rows),
        "domains": {d: sum(r["domain"] == d for r in rows) for d in E.DOMAINS},
        "shards": per_shard,
        "total_tokens": length_stats([r["total_tokens"] for r in rows]),
        "thinking_tokens": length_stats([r["thinking_tokens"] for r in rows]),
        "eval_files": args.eval_files.split(","),
        "banned_ids": len(banned),
        "flips": flips,
    }
    Path(str(out) + ".stats.json").write_text(json.dumps(stats, indent=1))
    out_line(json.dumps({k: v for k, v in stats.items() if k != "flips"}, indent=1))
    out_line(f"flips: {len(flips['added_from_attempts'])} added, {len(flips['dropped_v1_verified'])} dropped")
    for f in flips["added_from_attempts"] + flips["dropped_v1_verified"]:
        out_line("  ", f)
    return stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("records")
    r.add_argument("paths", nargs="+")
    r.add_argument("--suffix", default=f"_{E.GRADER_VERSION}")
    r.add_argument("--assume_previous", default=None, help="grader version of records that carry none (e.g. v2)")
    r.add_argument("--aggregate_only", action="store_true", help="sealed splits: report flip counts, never item ids")
    r.add_argument("--force", action="store_true", help="replace an existing output file")
    r.add_argument("--report", default=None)
    t = sub.add_parser("traces")
    t.add_argument("--traces_dir", required=True)
    t.add_argument("--prompts", required=True, help="comma list of prompt JSONLs the shards were generated from")
    t.add_argument("--eval_files", required=True, help="comma list of dev / cal / test JSONLs whose IDs are refused")
    t.add_argument("--out", required=True)
    args = p.parse_args(argv)
    return {"records": cmd_records, "traces": cmd_traces}[args.cmd](args)


if __name__ == "__main__":
    main()
