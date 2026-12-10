#!/usr/bin/env python3
"""Data for KV-bridge distillation (``examples/distillation/inkling2/mini-kv-bridge.yaml``): stock Mini's own 3-loop
answers, the p1 traces (``p1_traces_1024.jsonl``, 1,237 rows; published as ``tarat122/inkling-selfspec-p1-traces``),
minus every row that touches an evaluation set, split into a train file and a fixed held-out file.

Exclusion (each rule counted in the manifest): a trace is dropped when its ``id`` is in, or its normalized user prompt
equals the prompt of, any row of

* ``--cal_mixed`` (``cal_mixed_360.jsonl``: cal-A's 180 and cal-B's 180 items, the pool both calibration sets come from),
* ``--cal_a_records`` (``cal_a1_mini3.jsonl``, cal-A's records; ids only, these rows carry token ids),
* ``--test`` (``test_300.jsonl``, the sealed test),
* every id file in ``--id_file`` (one id per line: calA_90 / calA_90_ext / calA_60 manifests; or a JSON object with an
  ``ids`` list and optional ``excluded_ids``, e.g. ``calB_reserve.json``).

The held-out split is ``--heldout`` rows drawn with a fixed seed among rows whose answer is short enough to survive the
1,024-token cap with any prompt the traces hold (``thinking_tokens + answer_tokens <= --heldout_max_answer_tokens``);
the rest is the train file. Rows go out byte-identical to the input lines. Never prints item text.

    python scripts/before_training/prepare_kv_bridge_data.py --traces p1_traces_1024.jsonl \\
        --cal_mixed cal_mixed_360.jsonl --cal_a_records cal_a1_mini3.jsonl --test test_300.jsonl \\
        --id_file research/elastic_loop/loopthink/calA_90_ids.txt --id_file .../calA_90_ext_ids.txt \\
        --id_file research/elastic_loop/router_v2/v4_headline/calB_reserve.json --out data/kv_bridge
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower()
    return re.sub(r"\s+", " ", text).strip()


def user_prompt(row: dict) -> str | None:
    """The first user turn of ``messages``, else ``prompt``/``problem``; None when the row holds none."""
    for msg in row.get("messages") or []:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, list):
                content = " ".join(str(c.get("text", "")) for c in content if isinstance(c, dict))
            return str(content)
    for field in ("prompt", "problem", "question"):
        if row.get(field):
            return str(row[field])
    return None


def read_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def read_id_file(path: str | Path) -> set[str]:
    text = Path(path).read_text()
    if text.lstrip().startswith("{"):
        doc = json.loads(text)
        return {str(x) for x in doc.get("ids", [])} | {str(x) for x in doc.get("excluded_ids", [])}
    return {line.strip() for line in text.splitlines() if line.strip()}


def build(args) -> dict:
    trace_lines = [line for line in Path(args.traces).read_text().splitlines() if line.strip()]
    traces = [json.loads(line) for line in trace_lines]
    eval_ids: dict[str, set[str]] = {}
    eval_prompts: dict[str, set[str]] = {}
    sources = {}
    for name, path in (("cal_mixed", args.cal_mixed), ("cal_a_records", args.cal_a_records), ("test", args.test)):
        if not path:
            raise SystemExit(f"exclusion source {name} is required")
        rows = read_jsonl(path)
        eval_ids[name] = {str(r["id"]) for r in rows}
        eval_prompts[name] = {norm_text(p) for p in (user_prompt(r) for r in rows) if p}
        sources[name] = {"path": str(path), "sha256": sha256_file(path), "rows": len(rows),
                         "prompts": len(eval_prompts[name])}  # fmt: skip
    for path in args.id_file:
        ids = read_id_file(path)
        eval_ids[f"id_file:{Path(path).name}"] = ids
        sources[f"id_file:{Path(path).name}"] = {"path": str(path), "sha256": sha256_file(path), "ids": len(ids)}
    if not eval_ids:
        raise SystemExit("no exclusion source given")
    all_ids = set().union(*eval_ids.values())
    all_prompts = set().union(*eval_prompts.values()) if eval_prompts else set()

    kept, dropped = [], {"id": {}, "prompt": {}}
    seen_ids = set()
    duplicates = 0
    for line, row in zip(trace_lines, traces, strict=True):
        iid = str(row["id"])
        if iid in seen_ids:
            duplicates += 1
            continue
        seen_ids.add(iid)
        hit_id = sorted(name for name, ids in eval_ids.items() if iid in ids)
        prompt = user_prompt(row)
        hit_prompt = sorted(name for name, ps in eval_prompts.items() if prompt and norm_text(prompt) in ps)
        if hit_id or hit_prompt:
            for name in hit_id:
                dropped["id"][name] = dropped["id"].get(name, 0) + 1
            for name in hit_prompt:
                dropped["prompt"][name] = dropped["prompt"].get(name, 0) + 1
            continue
        kept.append((line, row))

    # independent re-check of what goes out
    for _, row in kept:
        if str(row["id"]) in all_ids:
            raise SystemExit(f"exclusion check FAILED: an evaluation id survived ({row['id']})")
        p = user_prompt(row)
        if p and norm_text(p) in all_prompts:
            raise SystemExit(f"exclusion check FAILED: an evaluation prompt survived (id {row['id']})")

    rng = random.Random(args.seed)
    short = [i for i, (_, r) in enumerate(kept)
             if int(r.get("thinking_tokens", 0)) + int(r.get("answer_tokens", 0)) <= args.heldout_max_answer_tokens]  # fmt: skip
    if len(short) < args.heldout:
        raise SystemExit(f"only {len(short)} rows qualify for the held-out split, need {args.heldout}")
    held = set(rng.sample(short, args.heldout))
    held_prompts = {norm_text(p) for i in held if (p := user_prompt(kept[i][1]))}
    leak = [kept[i][1]["id"] for i in range(len(kept)) if i not in held and (p := user_prompt(kept[i][1]))
            and norm_text(p) in held_prompts]  # fmt: skip
    if leak:
        raise SystemExit(
            f"split check FAILED: {len(leak)} train rows share a normalized prompt with the held-out split"
        )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train_path, held_path = out / "kv_bridge_train.jsonl", out / "kv_bridge_heldout64.jsonl"
    with open(train_path, "w") as ft, open(held_path, "w") as fh:
        for i, (line, _) in enumerate(kept):
            (fh if i in held else ft).write(line + "\n")
    domains = {}
    for i, (_, r) in enumerate(kept):
        split = "heldout" if i in held else "train"
        domains.setdefault(split, {}).setdefault(str(r.get("domain")), 0)
        domains[split][str(r.get("domain"))] += 1
    manifest = {
        "schema": "kv_bridge_data/v1",
        "traces": {"path": str(args.traces), "sha256": sha256_file(args.traces), "rows": len(traces)},
        "exclusion_sources": sources,
        "exclusion_union": {"ids": len(all_ids), "prompts": len(all_prompts)},
        "duplicate_trace_ids": duplicates,
        "dropped_by_id": dropped["id"],
        "dropped_by_prompt": dropped["prompt"],
        "dropped_total": len(traces) - duplicates - len(kept),
        "kept": len(kept),
        "train": {"path": str(train_path), "rows": len(kept) - len(held), "sha256": sha256_file(train_path)},
        "heldout": {
            "path": str(held_path),
            "rows": len(held),
            "sha256": sha256_file(held_path),
            "seed": args.seed,
            "max_answer_tokens": args.heldout_max_answer_tokens,
        },  # fmt: skip
        "domains": domains,
        "recheck": "every kept id and normalized prompt re-checked against the union: none present",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return manifest


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--traces", required=True, help="p1 traces JSONL (p1_traces_1024.jsonl)")
    p.add_argument("--cal_mixed", required=True, help="cal pool JSONL (cal_mixed_360.jsonl): ids and prompts excluded")
    p.add_argument("--cal_a_records", required=True, help="cal-A records JSONL: ids excluded")
    p.add_argument("--test", required=True, help="sealed test JSONL (test_300.jsonl): ids and prompts excluded")
    p.add_argument(
        "--id_file", action="append", default=[], help="id list, one per line, or JSON with ids/excluded_ids"
    )
    p.add_argument("--out", required=True, help="output directory: train, held-out and manifest.json")
    p.add_argument("--heldout", type=int, default=64, help="held-out rows")
    p.add_argument(
        "--heldout_max_answer_tokens", type=int, default=700, help="held-out rows: thinking + answer tokens cap"
    )
    p.add_argument("--seed", type=int, default=20261208, help="held-out draw seed")
    m = build(p.parse_args(argv))
    print(json.dumps({k: m[k] for k in ("dropped_by_id", "dropped_by_prompt", "dropped_total", "kept")}
                     | {"train_rows": m["train"]["rows"], "heldout_rows": m["heldout"]["rows"]}, indent=1))  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
