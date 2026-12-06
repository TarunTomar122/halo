#!/usr/bin/env python3
"""Calibration records for the router-v2 speculative gate: dedupe the cumulative cal_a1 checkpoints into one file.

The cal_a1 eval wrote cumulative journals (``s*/ckpt-*/records.jsonl``): every checkpoint repeats the rows of the one
before it. ``merge_records`` keeps, for each ``(arm, id)``, the row of the LATEST file (files ordered by their shard
directory, then the checkpoint number, then the path; within one file the later line wins) and keeps only the fields
the gate needs: token ids, timings, counts and the outcome. No text (reasoning, content, prediction, gold) is kept.

    python3 cal_records.py --records '~/elastic-loop-data/cal_a1/s*/ckpt-*/records.jsonl' \
        --arm mini:3 --expect 180 --out ~/elastic-loop-data/cal_a1_mini3.jsonl

Prints counts, the family breakdown and the sha256 of the output; never a row's text. Stdlib only. Rows are split on
LF only (a U+2028 inside a JSON string is not a line break).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

KEEP_FIELDS = (
    "arm", "id", "domain", "source", "passes", "correct", "truncated", "parse_ok", "natural_transition",
    "prompt_token_ids", "generated_token_ids", "prompt_tokens", "total_tokens", "thinking_tokens", "answer_tokens",
    "prefill_sec", "decode_sec", "total_sec", "ms_per_tok", "switch_sec",
)  # fmt: skip
REQUIRED = ("arm", "id", "domain", "prompt_token_ids", "generated_token_ids", "total_sec", "prefill_sec", "decode_sec")
CKPT_RE = re.compile(r"ckpt-(\d+)(?:-|$)")


def family(domain: str) -> str:
    """``proc_*`` -> ``proc``, ``bfcl_*`` -> ``bfcl``; anything else as is (7 families on cal)."""
    for prefix in ("proc", "bfcl"):
        if domain == prefix or domain.startswith(prefix + "_"):
            return prefix
    return domain


def file_order_key(path: str) -> tuple:
    """Shard directory (the ckpt's parent), checkpoint number, path: later = newer."""
    p = Path(path)
    m = CKPT_RE.match(p.parent.name)
    if m is None:
        return (str(p.parent), -1, str(p))
    return (str(p.parent.parent), int(m.group(1)), str(p))


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, "rb") as f:
        for i, line in enumerate(f.read().split(b"\n")):
            if line.strip():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    raise SystemExit(f"FAILED: {path}: line {i + 1} is not JSON") from None
    return out


def expand(patterns: list[str] | str) -> list[str]:
    pats = [patterns] if isinstance(patterns, str) else list(patterns)
    paths = sorted({p for pat in pats for p in (glob.glob(pat) or ([pat] if Path(pat).is_file() else []))})
    if not paths:
        raise SystemExit(f"FAILED: no records file matches {pats}")
    return paths


def merge_records(patterns: list[str] | str, arm: str) -> list[dict]:
    """One row per id of ``arm`` (the latest file's), reduced to KEEP_FIELDS, sorted by id."""
    latest: dict[str, dict] = {}
    for path in sorted(expand(patterns), key=file_order_key):
        for r in read_jsonl(path):
            if r.get("arm") != arm:
                continue
            missing = [k for k in REQUIRED if k not in r]
            if missing:
                raise SystemExit(f"FAILED: {path}: a row of {arm} lacks {missing}")
            latest[str(r["id"])] = {k: r[k] for k in KEEP_FIELDS if k in r}
    return [latest[k] for k in sorted(latest)]


def dumps_rows(rows: list[dict]) -> bytes:
    return b"".join(json.dumps(r, sort_keys=True, separators=(",", ":")).encode() + b"\n" for r in rows)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", nargs="+", required=True, help="glob(s) of records.jsonl (quote them)")
    p.add_argument("--arm", default="mini:3")
    p.add_argument("--out", required=True)
    p.add_argument("--expect", type=int, default=None, help="refuse unless exactly this many unique ids")
    a = p.parse_args(argv)
    rows = merge_records(a.records, a.arm)
    if a.expect is not None and len(rows) != a.expect:
        raise SystemExit(f"FAILED: {len(rows)} unique ids of {a.arm}, expected {a.expect}")
    blob = dumps_rows(rows)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(blob)
    fams = Counter(family(r["domain"]) for r in rows)
    print(f"{len(rows)} rows of {a.arm} -> {a.out}")
    print("families:", json.dumps(dict(sorted(fams.items()))))
    print(f"sha256 {hashlib.sha256(blob).hexdigest()}")


if __name__ == "__main__":
    sys.exit(main())
