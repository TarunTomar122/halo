#!/usr/bin/env python3
"""25 freshly generated eval items for the KV_BRIDGE_ALL check: templated arithmetic from ``fresh/generators.py``
(the pinned ``arith`` family, domain gsm8k, graded by the production v6 grader), drawn from a new seed with every
structure used in turn. Each row passes the generator's own second-solver check (``arith_problems``) and is screened
by normalized prompt text and id against every file given with ``--screen`` (cal pool, test_300, training traces).
Writes the rows and a manifest; never prints item text.

    python3 research/elastic_loop/loopthink/make_kv_bridge_fresh.py --out fresh_kvb25.jsonl \\
        --screen cal_mixed_360.jsonl --screen test_300.jsonl --screen p1_traces_1024.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from fresh import generators as G  # noqa: E402

SEED = 20261208_7
STAGE = "kvb1208"


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", str(text)).lower()).strip()


def prompts_of(path: str) -> tuple[set[str], set[str]]:
    ids, prompts = set(), set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ids.add(str(r.get("id")))
        for m in r.get("messages") or []:
            if isinstance(m, dict) and m.get("role") == "user":
                prompts.add(norm(m.get("content", "")))
        for f in ("prompt", "problem"):
            if r.get(f):
                prompts.add(norm(r[f]))
    return ids, prompts


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=25)
    p.add_argument("--screen", action="append", default=[])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--stage", default=STAGE, help="the id stage tag (a new probe takes a new one)")
    a = p.parse_args(argv)
    seen_ids, seen_prompts = set(), set()
    for path in a.screen:
        i, q = prompts_of(path)
        seen_ids |= i
        seen_prompts |= q
    rng = random.Random(a.seed)
    rows, rejected = [], {"check": 0, "screen": 0, "dup": 0}
    k = 0
    while len(rows) < a.n:
        s = G.ARITH_STRUCTURES[k % len(G.ARITH_STRUCTURES)]
        row = G.arith_row(s, s.draw(rng), a.stage, k)
        k += 1
        if G.arith_problems(row):
            rejected["check"] += 1
            continue
        if row["id"] in seen_ids or norm(row["prompt"]) in seen_prompts or norm(row["problem"]) in seen_prompts:
            rejected["screen"] += 1
            continue
        if any(norm(r["problem"]) == norm(row["problem"]) for r in rows):
            rejected["dup"] += 1
            continue
        rows.append(row)
    out = Path(a.out)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    man = {"schema": "kv_bridge_fresh/v1", "generator": G.GENERATOR_VERSION, "family": "arith", "seed": a.seed,
           "stage": a.stage, "n": len(rows), "drawn": k, "rejected": rejected,
           "screens": {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in a.screen},
           "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
           "structures": sorted({r["template_id"] for r in rows})}  # fmt: skip
    Path(str(out) + ".manifest.json").write_text(json.dumps(man, indent=1) + "\n")
    print(json.dumps({k: man[k] for k in ("n", "drawn", "rejected", "structures", "sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
