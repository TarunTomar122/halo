#!/usr/bin/env python
"""Build the Elastic-Loop Mini data: disjoint eval splits, train pools and the balanced teacher-trace prompt mix.
Runs on a CPU login node with internet (the hub downloads); deterministic for a given ``--seed``.

Writes to ``--out_dir`` (default ``~/halo-inkling/data/elastic_loop``), one JSONL row per item with ``id``, ``domain``
(math | gsm8k | crux | proc), ``source``, ``prompt``, ``answer`` (MATH/GSM8K: the gold answer string; Python: the
gold value's literal) and ``messages`` (the user turn):

  MATH-500 (``HuggingFaceH4/MATH-500`` test), stratified by subject x level:
    dev_math_32.jsonl, cal_math_64.jsonl, test_math_404.jsonl
  train_math_pool.jsonl   MATH train (``DigitalLearningGmbH/MATH-lighteval``, else ``EleutherAI/hendrycks_math``) +
                          GSM8K train (``openai/gsm8k`` main), deduplicated by normalized problem text within the pool
                          and against every MATH-500 problem
  CRUXEval-O (``--crux``, the verified 800 of ``prepare_cruxeval.py``): every ID an earlier experiment touched (found by
  scanning ``--scan_dirs`` for ``cruxeval-sample_N``, plus the first ``--crux_touched_prefix`` rows, the Play A v1
  CRUX-128 prefix) is excluded from eval; the untouched IDs are dealt by a keyed hash into
    dev_crux_32.jsonl, cal_crux_64.jsonl, test_crux_256.jsonl
  train_crux_pool.jsonl   every other CRUX item whose normalized code body matches no dev / cal / test function
  Procedural straight-line Python (``competition/elastic_loop.py``; train = composition set A, dev / test = set B):
    train_proc_pool.jsonl (512), dev_proc_32.jsonl (32), test_proc_128.jsonl (128)
  dev_64.jsonl            dev_math_32 and dev_crux_32 interleaved (math, crux, math, crux, ...)
  train_teacher_prompts_1200.jsonl  40 % MATH/GSM8K, 35 % train CRUX, 25 % train procedural, interleaved by smooth
                          weighted round robin so any prefix (and any i % N shard) is balanced
  manifest.json           counts, dataset revisions, file sha256s, touched CRUX IDs, every overlap check (all must be 0)

  python scripts/benchmarks/prepare_elastic_loop_data.py --out_dir ~/halo-inkling/data/elastic_loop
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from competition import elastic_loop as E  # noqa: E402
from competition import silent_pyexec as PX  # noqa: E402

HALO = Path(os.path.expanduser("~/halo-inkling"))
CRUX_ID = re.compile(r"cruxeval-sample_\d+")
SCAN_SUFFIXES = {".jsonl", ".json", ".txt", ".md", ".log", ".out", ".csv"}
SCAN_MAX_BYTES = 256 * 2**20


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def read_jsonl(path) -> list[dict]:
    with open(os.path.expanduser(str(path))) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> int:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_sha(repo: str) -> str | None:
    try:
        from huggingface_hub import HfApi  # noqa: PLC0415

        return HfApi().dataset_info(repo).sha
    except Exception as e:  # noqa: BLE001
        log(f"could not resolve the revision of {repo}: {type(e).__name__}: {e}")
        return None


def math_row(item_id: str, domain: str, source: str, problem: str, answer: str, **meta) -> dict:
    prompt = problem.strip() + E.MATH_SUFFIX
    return {
        "id": item_id,
        "domain": domain,
        "source": source,
        "problem": problem.strip(),
        "answer": answer,
        **meta,
        "prompt": prompt,
        "messages": [{"role": "user", "content": prompt}],
    }


def crux_row(row: dict) -> dict:
    out = dict(row)
    out["domain"] = "crux"
    out["source"] = "cruxeval-o"
    return out


# --------------------------------------------------------------------------------------------------------------------
# sources


def load_math500(rev: str | None) -> list[dict]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test", revision=rev)
    rows = [
        math_row(
            f"math500-{r['unique_id'].replace('/', '_').replace('.json', '')}",
            "math",
            "math500",
            r["problem"],
            r["answer"],
            subject=r["subject"],
            level=int(r["level"]),
            unique_id=r["unique_id"],
        )
        for r in ds
    ]
    if len(rows) != 500 or len({r["id"] for r in rows}) != 500:
        raise SystemExit(f"MATH-500: {len(rows)} rows / {len({r['id'] for r in rows})} ids, expected 500")
    return rows


def load_math_train() -> tuple[list[dict], dict]:
    from datasets import load_dataset  # noqa: PLC0415

    info = {}
    try:
        ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", "default", split="train")
        info["math_train_repo"] = "DigitalLearningGmbH/MATH-lighteval"
        src = [(r["problem"], r["solution"], r.get("type", ""), r.get("level", "")) for r in ds]
    except Exception as e:  # noqa: BLE001
        log(f"MATH-lighteval failed ({type(e).__name__}: {e}); using EleutherAI/hendrycks_math")
        info["math_train_repo"] = "EleutherAI/hendrycks_math"
        src = []
        for cfg in (
            "algebra",
            "counting_and_probability",
            "geometry",
            "intermediate_algebra",
            "number_theory",
            "prealgebra",
            "precalculus",
        ):
            for r in load_dataset("EleutherAI/hendrycks_math", cfg, split="train"):
                src.append((r["problem"], r["solution"], r.get("type", cfg), r.get("level", "")))
    info["math_train_rev"] = dataset_sha(info["math_train_repo"])
    rows, no_box = [], 0
    for i, (problem, solution, kind, level) in enumerate(src):
        ans = E.last_boxed(solution)
        if not ans:
            no_box += 1
            continue
        rows.append(
            math_row(
                f"mathtrain-{i:05d}", "math", info["math_train_repo"], problem, ans.strip(), subject=kind, level=level
            )
        )
    info["math_train_raw"], info["math_train_no_boxed"] = len(src), no_box
    return rows, info


def load_gsm8k() -> tuple[list[dict], dict]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("openai/gsm8k", "main", split="train")
    rows = [
        math_row(f"gsm8k-train-{i:05d}", "gsm8k", "openai/gsm8k", r["question"], E.gsm8k_gold(r["answer"]))
        for i, r in enumerate(ds)
    ]
    return rows, {"gsm8k_rev": dataset_sha("openai/gsm8k"), "gsm8k_raw": len(rows)}


def touched_crux_ids(scan_dirs: list[Path], skip_dirs: list[Path]) -> tuple[set[str], dict[str, int]]:
    """Every ``cruxeval-sample_N`` named in a text file under ``scan_dirs`` (except ``skip_dirs``), with the number of
    IDs each file contributed."""
    found, per_file = set(), {}
    skip = [d.resolve() for d in skip_dirs if d.exists()]
    for root in scan_dirs:
        if not root.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            here = Path(dirpath).resolve()
            if any(here == s or s in here.parents for s in skip):
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", ".venv", "hf", "checkpoints")]
            for name in filenames:
                path = Path(dirpath) / name
                if path.suffix not in SCAN_SUFFIXES:
                    continue
                try:
                    if path.stat().st_size > SCAN_MAX_BYTES:
                        continue
                    ids = set(CRUX_ID.findall(path.read_text(errors="ignore")))
                except OSError:
                    continue
                if ids:
                    found |= ids
                    per_file[str(path)] = len(ids)
    return found, per_file


# --------------------------------------------------------------------------------------------------------------------


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(HALO / "data" / "elastic_loop"))
    p.add_argument("--crux", default=str(HALO / "data" / "cruxeval" / "cruxeval_o.jsonl"))
    p.add_argument(
        "--scan_dirs",
        default=f"{HALO / 'data'},{HALO / 'results'},{HALO / 'logs'},{HALO / 'jobs'},{HALO / 'halo' / 'research'}",
        help="comma list of directories scanned for previously touched CRUXEval IDs",
    )
    p.add_argument("--crux_touched_prefix", type=int, default=128, help="first N rows of --crux count as touched")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--math500_rev", default=None)
    p.add_argument("--n_train_proc", type=int, default=512)
    p.add_argument("--n_dev_proc", type=int, default=32)
    p.add_argument("--n_test_proc", type=int, default=128)
    p.add_argument("--n_mix", type=int, default=1200)
    p.add_argument("--mix_shares", default="math=0.40,crux=0.35,proc=0.25")
    p.add_argument("--mix_gsm8k_share", type=float, default=0.4, help="share of GSM8K inside the math part")
    args = p.parse_args(argv)
    out = Path(os.path.expanduser(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    seed = f"elastic-loop-{args.seed}"
    manifest: dict = {"seed": args.seed, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}, "overlaps": {}}

    # ---- MATH-500 ---------------------------------------------------------------------------------------------------
    m500_rev = args.math500_rev or dataset_sha("HuggingFaceH4/MATH-500")
    manifest["math500_rev"] = m500_rev
    m500 = load_math500(m500_rev)
    msplit = E.stratified_split(
        m500, lambda r: (r["subject"], r["level"]), {"dev": 32, "cal": 64, "test": 404}, seed=seed + "-math500"
    )
    log("MATH-500 split", {k: len(v) for k, v in msplit.items()})
    m500_keys = {E.norm_text(r["problem"]) for r in m500}

    # ---- MATH / GSM8K train pool ------------------------------------------------------------------------------------
    mtrain, info = load_math_train()
    manifest.update(info)
    gsm, info = load_gsm8k()
    manifest.update(info)
    pool, seen, drops = [], set(), Counter()
    for r in mtrain + gsm:
        key = E.norm_text(r["problem"])
        if key in m500_keys:
            drops["matches_math500"] += 1
            continue
        if key in seen:
            drops["duplicate"] += 1
            continue
        seen.add(key)
        pool.append(r)
    manifest["math_pool_drops"] = dict(drops)
    log("math pool", len(pool), dict(drops), Counter(r["domain"] for r in pool))

    # ---- CRUXEval-O -------------------------------------------------------------------------------------------------
    crux = [crux_row(r) for r in read_jsonl(args.crux)]
    if len(crux) != 800 or len({r["id"] for r in crux}) != 800:
        raise SystemExit(f"{args.crux}: expected 800 unique rows")
    scan_dirs = [Path(os.path.expanduser(d)) for d in args.scan_dirs.split(",") if d]
    # never its own outputs: this builder's data and the Elastic-Loop results that read them
    own = [
        Path(os.path.expanduser(args.crux)).parent,
        out,
        HALO / "data" / "elastic_loop",
        HALO / "results" / "elastic",
    ]
    scanned, per_file = touched_crux_ids(scan_dirs, own)
    prefix = {r["id"] for r in crux[: args.crux_touched_prefix]}
    touched = (scanned | prefix) & {r["id"] for r in crux}
    manifest["crux_touched"] = {
        "n": len(touched),
        "from_scan": len(scanned),
        "from_prefix": len(prefix),
        "files": per_file,
        "ids": sorted(touched, key=lambda s: int(s.rsplit("_", 1)[1])),
    }
    log(f"CRUX touched: {len(touched)} ({len(scanned)} from {len(per_file)} files, {len(prefix)} prefix)")
    # CRUXEval reuses functions with different inputs: keep one item per normalized code body, so no two eval splits
    # share a function (the rest go to the train pool only if their code matches no eval function, i.e. never).
    untouched, eval_codes_seen = [], set()
    for r in E.keyed_order([r for r in crux if r["id"] not in touched], seed + "-crux"):
        key = E.norm_code(r["code"])
        if key not in eval_codes_seen:
            eval_codes_seen.add(key)
            untouched.append(r)
    need = 32 + 64 + 256
    if len(untouched) < need:
        raise SystemExit(f"only {len(untouched)} untouched CRUX items, need {need}")
    csplit = {"dev": untouched[:32], "cal": untouched[32:96], "test": untouched[96:need]}
    eval_crux_ids = {r["id"] for v in csplit.values() for r in v}
    eval_crux_codes = {E.norm_code(r["code"]) for v in csplit.values() for r in v}
    crux_pool, cdrops, pool_codes = [], Counter(), set()
    for r in E.keyed_order([r for r in crux if r["id"] not in eval_crux_ids], seed + "-cruxtrain"):
        key = E.norm_code(r["code"])
        if key in eval_crux_codes:
            cdrops["code_matches_eval"] += 1
            continue
        if key in pool_codes:
            cdrops["duplicate_code"] += 1
            continue
        pool_codes.add(key)
        crux_pool.append(r)
    manifest["crux_pool_drops"] = dict(cdrops)
    log("CRUX split", {k: len(v) for k, v in csplit.items()}, "train pool", len(crux_pool), dict(cdrops))

    # ---- procedural -------------------------------------------------------------------------------------------------
    with PX.SafeExecutor(mode="strict", timeout_s=2.0) as ex:
        ptrain = E.generate_proc("train", args.n_train_proc, args.seed, ex)
        avoid = {E.norm_code(r["code"]) for r in ptrain}
        pdev = E.generate_proc("dev", args.n_dev_proc, args.seed, ex, avoid_codes=avoid)
        avoid |= {E.norm_code(r["code"]) for r in pdev}
        ptest = E.generate_proc("test", args.n_test_proc, args.seed, ex, avoid_codes=avoid)
        # independent re-execution of every gold
        bad = [
            r["id"]
            for r in ptrain + pdev + ptest
            if not PX.strict_equal(ex.run(r["code"], r["call"]).value, ast.literal_eval(r["answer"]))
        ]
    if bad:
        raise SystemExit(f"procedural gold re-execution mismatches: {bad[:5]}")
    log("procedural", len(ptrain), len(pdev), len(ptest))

    # ---- dev_64 and the teacher-trace mix ---------------------------------------------------------------------------
    dev64 = E.interleave_weighted({"math": msplit["dev"], "crux": csplit["dev"]}, {"math": 32, "crux": 32})
    shares = {k: float(v) for k, v in (kv.split("=") for kv in args.mix_shares.split(","))}
    counts = {k: int(round(args.n_mix * v)) for k, v in shares.items()}
    counts["math"] += args.n_mix - sum(counts.values())
    n_gsm = int(round(counts["math"] * args.mix_gsm8k_share))
    math_only = E.keyed_order([r for r in pool if r["domain"] == "math"], seed + "-mixmath")
    gsm_only = E.keyed_order([r for r in pool if r["domain"] == "gsm8k"], seed + "-mixgsm")
    math_mix = E.interleave_weighted(
        {"math": math_only, "gsm8k": gsm_only}, {"math": counts["math"] - n_gsm, "gsm8k": n_gsm}
    )
    shortfall = max(0, counts["crux"] - len(crux_pool))
    if shortfall:
        log(f"train CRUX pool holds {len(crux_pool)} < {counts['crux']}: {shortfall} procedural items take the rest")
        counts["crux"] -= shortfall
        counts["proc"] += shortfall
    if counts["proc"] > len(ptrain):
        raise SystemExit(f"procedural train pool {len(ptrain)} < {counts['proc']}")
    mix = E.interleave_weighted({"math": math_mix, "crux": crux_pool, "proc": ptrain}, counts)
    manifest["mix_counts"] = {**counts, "gsm8k_inside_math": n_gsm, "crux_shortfall_to_proc": shortfall}

    files = {
        "dev_math_32.jsonl": msplit["dev"],
        "cal_math_64.jsonl": msplit["cal"],
        "test_math_404.jsonl": msplit["test"],
        "train_math_pool.jsonl": pool,
        "dev_crux_32.jsonl": csplit["dev"],
        "cal_crux_64.jsonl": csplit["cal"],
        "test_crux_256.jsonl": csplit["test"],
        "train_crux_pool.jsonl": crux_pool,
        "train_proc_pool.jsonl": ptrain,
        "dev_proc_32.jsonl": pdev,
        "test_proc_128.jsonl": ptest,
        "dev_64.jsonl": dev64,
        f"train_teacher_prompts_{args.n_mix}.jsonl": mix,
    }

    # ---- overlap checks ---------------------------------------------------------------------------------------------
    eval_files = [k for k in files if not k.startswith("train_")]
    train_files = [k for k in files if k.startswith("train_")]
    ov = manifest["overlaps"]

    def ids(name):
        return {r["id"] for r in files[name]}

    def keys(name):
        out = set()
        for r in files[name]:
            out.add(
                ("code", E.norm_code(r["code"]))
                if r["domain"] in E.PY_DOMAINS
                else ("text", E.norm_text(r["problem"]))
            )
        return out

    primary_eval = [k for k in eval_files if k != "dev_64.jsonl"]
    for i, a in enumerate(primary_eval):
        for b in primary_eval[i + 1 :]:
            ov[f"ids:{a}&{b}"] = len(ids(a) & ids(b))
            ov[f"content:{a}&{b}"] = len(keys(a) & keys(b))
    all_eval_ids = set().union(*(ids(k) for k in eval_files))
    all_eval_keys = set().union(*(keys(k) for k in eval_files))
    for t in train_files:
        ov[f"ids:{t}&eval"] = len(ids(t) & all_eval_ids)
        ov[f"content:{t}&eval"] = len(keys(t) & all_eval_keys)
    ov["math_pool&math500_text"] = len({E.norm_text(r["problem"]) for r in pool} & m500_keys)
    ov["crux_touched&crux_eval"] = len(touched & eval_crux_ids)
    ov["proc_signature:train&dev_test"] = len(
        {tuple(r["signature"]) for r in ptrain} & {tuple(r["signature"]) for r in pdev + ptest}
    )
    ov["dev64_not_in_dev_splits"] = len(ids("dev_64.jsonl") - ids("dev_math_32.jsonl") - ids("dev_crux_32.jsonl"))
    for name, rows in files.items():
        if len({r["id"] for r in rows}) != len(rows):
            ov[f"repeated_ids:{name}"] = len(rows) - len({r["id"] for r in rows})
    bad = {k: v for k, v in ov.items() if v}

    for name, rows in files.items():
        path = out / name
        write_jsonl(path, rows)
        manifest["files"][name] = {
            "n": len(rows),
            "sha256": file_sha(path),
            "domains": dict(Counter(r["domain"] for r in rows)),
        }
    manifest["dev_64_order_head"] = [r["domain"] for r in dev64[:8]]
    manifest["mix_order_head"] = [r["domain"] for r in mix[:20]]
    manifest["all_overlaps_zero"] = not bad
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    summary = {k: v["n"] for k, v in manifest["files"].items()}
    log("wrote", out, json.dumps(summary))
    log("mix counts", manifest["mix_counts"], "mix head", manifest["mix_order_head"])
    if bad:
        log("OVERLAP CHECK FAILED", bad)
        raise SystemExit(1)
    log(f"overlap checks: {len(ov)} checks, all 0")


if __name__ == "__main__":
    main()
