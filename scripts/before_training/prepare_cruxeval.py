#!/usr/bin/env python
"""CRUXEval-O (output prediction, 800 functions) in the Silent-PyExec eval format, every gold output re-executed.

Downloads ``test.jsonl`` of ``cruxeval-org/cruxeval`` at a pinned commit (and checks its sha256), then writes
``cruxeval_o.jsonl``: one row per function with ``prompt`` (``silent_pyexec.PROMPT``, the same wording as the Play A
training rows, so the benchmark measures transfer to unseen functions, not to a new instruction), ``code``, ``call``
(``f(<input>)``), ``answer`` (CRUXEval's gold output literal), ``family: cruxeval`` and ``group: crux_<type>``.

Verification (CPU): each function runs in ``SafeExecutor("crux")`` (a separate process, wall-clock timeout, no I/O
builtins, imports limited to pure stdlib modules); its return value must equal the gold literal under
``strict_equal`` (type and value), ``grade_pyexec(repr(value), gold)`` and ``grade_pyexec(gold, gold)`` must both
pass. Anything short of 800/800 exits nonzero; ``cruxeval_o.verification.json`` lists every failure.

  python scripts/before_training/prepare_cruxeval.py --out_dir $EL_HOME/data/cruxeval
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition import silent_pyexec as P  # noqa: E402

REPO = "cruxeval-org/cruxeval"
REVISION = "b96af0450242eb4da433032b90998f25588a5d0f"  # main on 2024-01-23, the release's only data commit
FILE = "test.jsonl"
FILE_SHA256 = "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96"
EXPECTED_ROWS = 800


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(revision: str) -> Path:
    from huggingface_hub import hf_hub_download  # noqa: PLC0415 - not needed with --input_file

    return Path(hf_hub_download(REPO, FILE, repo_type="dataset", revision=revision))


def to_row(src: dict) -> dict:
    code = src["code"].rstrip()
    call = f"f({src['input']})"
    gold = ast.literal_eval(src["output"])
    return {
        "id": f"cruxeval-{src['id']}",
        "source_id": src["id"],
        "family": "cruxeval",
        "group": f"crux_{type(gold).__name__}",
        "code": code,
        "call": call,
        "answer": src["output"],
        "answer_type": type(gold).__name__,
        "prompt": P.prompt_for(code, call),
        "messages": [{"role": "user", "content": P.prompt_for(code, call)}],
    }


def verify(rows: list[dict], timeout_s: float) -> tuple[Counter, list[dict]]:
    counts, failures = Counter(), []
    with P.SafeExecutor("crux", timeout_s=timeout_s) as ex:
        for row in rows:
            gold = ast.literal_eval(row["answer"])
            res = ex.run(row["code"], row["call"])
            checks = {
                "executes": res.status == "ok",
                "matches_gold": res.status == "ok" and P.strict_equal(res.value, gold),
                "grader_accepts_repr": res.status == "ok"
                and P.grade_pyexec(repr(res.value), row["answer"])["correct"],
                "grader_accepts_gold": P.grade_pyexec(row["answer"], row["answer"])["correct"],
            }
            for k, v in checks.items():
                counts[f"{k}_{'ok' if v else 'FAIL'}"] += 1
            if not all(checks.values()):
                failures.append(
                    {
                        "id": row["id"],
                        "checks": checks,
                        "status": res.status,
                        "detail": res.detail,
                        "got": repr(res.value)[:200] if res.status == "ok" else None,
                        "gold": row["answer"][:200],
                    }
                )
    return counts, failures


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--revision", default=REVISION)
    p.add_argument("--input_file", default=None, help="a local copy of test.jsonl instead of the hub download")
    p.add_argument("--timeout_s", type=float, default=5.0)
    args = p.parse_args(argv)

    t0 = time.time()
    src_path = Path(os.path.expanduser(args.input_file)) if args.input_file else fetch(args.revision)
    sha = file_sha(src_path)
    if sha != FILE_SHA256:
        raise SystemExit(f"{src_path}: sha256 {sha} != pinned {FILE_SHA256}")
    with open(src_path) as f:
        src = [json.loads(line) for line in f if line.strip()]
    if len(src) != EXPECTED_ROWS:
        raise SystemExit(f"{len(src)} rows, expected {EXPECTED_ROWS}")
    rows = [to_row(r) for r in src]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("repeated id")
    counts, failures = verify(rows, args.timeout_s)

    out = Path(os.path.expanduser(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / "cruxeval_o.jsonl"
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    verified = counts.get("matches_gold_ok", 0)
    report = {
        "repo": REPO,
        "revision": args.revision,
        "file": FILE,
        "file_sha256": sha,
        "rows": len(rows),
        "verified": verified,
        "checks": dict(sorted(counts.items())),
        "failures": failures,
        "answer_types": dict(sorted(Counter(r["answer_type"] for r in rows).items())),
        "output": {"name": out_path.name, "sha256": file_sha(out_path)},
        "python": sys.version.split()[0],
        "seconds": round(time.time() - t0, 1),
    }
    (out / "cruxeval_o.verification.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=1))
    print(f"CRUXEval-O gold verification: {verified}/{len(rows)}")
    if failures:
        print(json.dumps(failures[:10], indent=1))
        raise SystemExit(f"{len(failures)} items failed verification")


if __name__ == "__main__":
    main()
