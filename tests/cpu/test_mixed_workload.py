"""Elastic-Loop mixed workload and expansion prompts (research/elastic_loop/NEON-adaptive-router-plan.md Sections 1 and
3): the procedural difficulty bands of ``competition/elastic_loop.py`` and the builder
``scripts/benchmarks/prepare_mixed_workload_data.py``, run end to end on a synthetic world (Stage-1 splits, a complete
general prep run, frozen Stage-3 traces, every benchmark "cached"). No torch, no network."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import threading
import types
from collections import Counter
from pathlib import Path

import pytest

from competition import capability_eval as CE
from competition import elastic_loop as E
from competition import elastic_router as ER
from competition import silent_pyexec as PX

BENCH_DIR = Path(__file__).resolve().parents[2] / "scripts" / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))
mw = importlib.import_module("prepare_mixed_workload_data")
prep = importlib.import_module("prepare_general_traces_data")
ev = importlib.import_module("inkling2_elastic_eval")

SPLIT_N = {"cal": 360, "dev": 160, "test": 680}
DATA_FILES = (*mw.SPLIT_FILES.values(), mw.EXPANSION_FILE)
PUBLISHED = (*DATA_FILES, mw.VARLOOP_FILE)  # the data files publish installs: also the VarLoop subset
BUILD_DOCS = ["decontam_report_v2.json", "manifest_mixed.json", "manifest_expansion.json"]
GENERAL_CREATED = "2026-12-02 10:00:00"
# the general prep run's sources: (domain, verified quota); 250 rows over the five domains, the general floor exactly
GENERAL_SOURCES = {"pif": ("gen_if", 60), "sci": ("gen_knowledge", 50), "oa": ("gen_chat", 60),
                   "tab": ("gen_structured", 40), "coc": ("gen_safety", 40)}  # fmt: skip


# --- the procedural difficulty bands ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def executor():
    with PX.SafeExecutor(mode="strict", timeout_s=2.0) as ex:
        yield ex


def test_med_band_is_the_original_generator(executor):
    """``band="med"`` is the default and draws the same stream, so the Stage-1 splits regenerate byte for byte."""
    a = E.generate_proc("test", 20, 0, executor)
    b = E.generate_proc("test", 20, 0, executor, band="med")
    assert a == b and all("band" not in r for r in a)
    assert {len(r["composition"]) for r in a} <= {4, 5, 6}


@pytest.mark.parametrize(("band", "ops", "min_fam"), [("easy", {2, 3}, 2), ("hard", {8, 9, 10}, 5)])
def test_easy_and_hard_bands(executor, band, ops, min_fam):
    spec = E.PROC_BANDS[band]
    for split, want in (("train_x", "A"), ("eval_x", "B")):
        rows = E.generate_proc(split, 30, 0, executor, band=band)
        assert all(r["band"] == band and r["composition_set"] == want for r in rows)
        assert {len(r["composition"]) for r in rows} <= ops
        assert all(len(set(r["composition"])) >= min_fam for r in rows)
        assert all(set(r["composition"]) & (E.ALIASING - spec.exclude) for r in rows)
        assert not any(set(r["composition"]) & spec.exclude for r in rows)
        assert all(r["code"].startswith("def f(a, b, d):") for r in rows)
        for r in rows[:5]:  # gold is what the program returns
            assert PX.strict_equal(executor.run(r["code"], r["call"]).value, eval(r["answer"]))  # noqa: S307
    assert E.PROC_BANDS["easy"].exclude == {"nested_alias", "dict_alias"}


# --- a synthetic world -----------------------------------------------------------------------------------------------
_VOCAB = [f"w{i}" for i in range(5000)]


def _text(tag: str, n: int = 24) -> str:
    """A random sentence (no 13-word run in common with any other tag's)."""
    r = random.Random(tag)
    return " ".join(r.choice(_VOCAB) for _ in range(n)) + "?"


def _w(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def _math(item_id, domain, problem, answer="1", **meta):
    prompt = problem + E.MATH_SUFFIX
    return {"id": item_id, "domain": domain, "source": "x", "problem": problem, "answer": answer, **meta,
            "prompt": prompt, "messages": [{"role": "user", "content": prompt}]}  # fmt: skip


def _crux(i, tag):
    code = f"def f(x):\n    y = x * {i} + {len(tag)}\n    return [y, {i % 7}]"
    prompt = PX.prompt_for(code, "f(3)")
    return {"id": f"cruxeval-sample_{tag}{i}", "domain": "crux", "source": "cruxeval-o", "code": code, "call": "f(3)",
            "answer": repr([3 * i + len(tag), i % 7]), "prompt": prompt,
            "messages": [{"role": "user", "content": prompt}]}  # fmt: skip


def _trace(row):
    return {"id": row["id"], "domain": row["domain"], "source": row.get("source"),
            "messages": [{"role": "user", "content": row["prompt"]},
                         {"role": "assistant", "reasoning_content": "r", "content": "a"}]}  # fmt: skip


SUBJECTS = ("algebra", "geometry", "number_theory")
PLANT_GSM = _text("planted-gsm")  # a GSM8K test question that is also a train-pool question
PLANT_IFEVAL = _text("planted-ifeval", 30)  # an unused IFEval prompt a MATH train problem quotes


def _benchmarks(math500, crux_all):
    fn = {"name": "f", "description": "d", "parameters": {"type": "dict", "properties": {"a": {"type": "integer"}}}}
    gsm = [{"question": _text(f"gsm-test-{i}"), "answer": "\n".join(["calc"] * (2 + i % 5)) + f"\n#### {i}"}
           for i in range(300)]  # fmt: skip
    gsm[7]["question"] = PLANT_GSM
    ifeval = [{"key": 1000 + i, "prompt": _text(f"ife-{i}", 30),
               "instruction_id_list": [f"g{j}:x" for j in range(1 + i % 4)], "kwargs": [{}] * (1 + i % 4)}
              for i in range(220)]  # fmt: skip
    ifeval[150]["prompt"] = PLANT_IFEVAL
    cats = ["math", "physics", "law", "history", "biology", "chemistry", "economics", "other", "business",
            "engineering", "psychology", "philosophy", "health", "computer science"]  # fmt: skip
    mmlu_pro = [{"question_id": 10 * c + j * 1000, "category": cat, "question": _text(f"mmlu-{c}-{j}"),
                 "options": [f"o{k}" for k in range(10)], "answer": "C", "answer_index": 2}
                for c, cat in enumerate(cats) for j in range(14)]  # fmt: skip
    bfcl = {k: [{"id": f"{k}_{i}", "question": [[{"role": "user", "content": _text(f"bfcl-{k}-{i}")}]],
                 "function": [fn]} for i in range(60)] for k in ("simple", "multiple")}  # fmt: skip
    for k in ("simple", "multiple"):
        bfcl[f"answer_{k}"] = [{"id": f"{k}_{i}", "ground_truth": [{"f": {"a": [i]}}]} for i in range(60)]
    return {
        "math500": {"test": [{"problem": r["problem"]} for r in math500]},
        "cruxeval": {"test": [{"code": r["code"]} for r in crux_all]},
        "gsm8k_test": {"test": gsm},
        "mbpp": {"test": [{"text": _text("mbpp"), "code": "def add(a, b):\n    return a + b"}], "validation": []},
        "humaneval": {"test": [{"prompt": "def inc(x):\n", "canonical_solution": "    return x + 1\n"}]},
        "ifeval": {"train": ifeval},
        "mmlu": {"test": [{"question": _text("mmlu")}], "validation": [], "dev": []},
        "mmlu_pro": {"test": mmlu_pro, "validation": []},
        "arc_challenge": {"test": [{"question": _text("arc")}], "validation": []},
        "bfcl_v3": bfcl,
    }


def _loader(cached):
    def load(b):
        if b.name not in cached:
            raise prep.Unavailable("not cached (test)")
        return cached[b.name], {"from": "hub_cache", "revision": "rev1"}

    return load


def seal_stage1(el: Path) -> None:
    """The ``manifest.json`` prepare_elastic_loop_data.py writes: the sha256 of every file it wrote."""
    files = {p.name: {"n": 0, "sha256": prep.file_sha(p)} for p in sorted(el.glob("*.jsonl"))}
    (el / "manifest.json").write_text(json.dumps({"files": files}))


def build_world(root: Path, mp: pytest.MonkeyPatch, *, edit_stage1=None, ifeval_extra=()) -> dict:
    """Stage-1 splits (prepare_elastic_loop_data.py's names and sizes), train pools, a teacher mix, frozen Stage-3
    traces, a complete general prep run with its capability sets, and a benchmark loader serving them all.
    ``edit_stage1(el)`` changes the Stage-1 files before they are sealed; ``ifeval_extra`` rows join the IFEval
    benchmark after the general prep drew its capability sets, before it recorded the benchmark's digest."""
    el, gen = root / "elastic", root / "elastic" / "general"
    gen.mkdir(parents=True)
    math500 = [_math(f"math500-test_{SUBJECTS[i % 3]}_{i}", "math", _text(f"m500-{i}"), subject=SUBJECTS[i % 3],
                     level=1 + i % 5) for i in range(500)]  # fmt: skip
    crux = [_crux(i, "e") for i in range(352)]
    crux_pool = [_crux(i, "train") for i in range(40)]
    with PX.SafeExecutor(mode="strict", timeout_s=2.0) as ex:
        ptrain = E.generate_proc("train", 60, 0, ex)
        avoid = {E.norm_code(r["code"]) for r in ptrain}
        pdev = E.generate_proc("dev", 32, 0, ex, avoid_codes=avoid)
        avoid |= {E.norm_code(r["code"]) for r in pdev}
        ptest = E.generate_proc("test", 128, 0, ex, avoid_codes=avoid)
    for name, rows in {
        "dev_math_32.jsonl": math500[:32], "cal_math_64.jsonl": math500[32:96], "test_math_404.jsonl": math500[96:],
        "dev_crux_32.jsonl": crux[:32], "cal_crux_64.jsonl": crux[32:96], "test_crux_256.jsonl": crux[96:],
        "dev_proc_32.jsonl": pdev, "test_proc_128.jsonl": ptest, "train_proc_pool.jsonl": ptrain,
        "train_crux_pool.jsonl": crux_pool,
        "dev_64.jsonl": E.interleave_weighted({"m": math500[:32], "c": crux[:32]}, {"m": 32, "c": 32}),
    }.items():  # fmt: skip
        _w(el / name, rows)
    if edit_stage1 is not None:
        edit_stage1(el)
    gsm_pool = [_math(f"gsm8k-train-{i:05d}", "gsm8k", _text(f"gsm-train-{i}"), "7") for i in range(420)]
    gsm_pool[3] = _math("gsm8k-train-00003", "gsm8k", PLANT_GSM, "7")
    math_pool = [_math(f"mathtrain-{i:05d}", "math", _text(f"mt-{i}"), "2", level=f"Level {1 + i % 5}")
                 for i in range(700)]  # fmt: skip
    math_pool.append(
        _math(
            "mathtrain-09999",
            "math",
            "Consider: " + " ".join(PLANT_IFEVAL.split()[5:20]) + " and solve it.",
            level="Level 1",
        )
    )
    math_pool.append(_math("mathtrain-09998", "math", _text("level-unknown"), level="Level ?"))
    _w(el / "train_math_pool.jsonl", gsm_pool + math_pool)
    mix = gsm_pool[:40] + math_pool[:60] + crux_pool[:20] + ptrain[:30]
    _w(el / "train_teacher_prompts_150.jsonl", mix)
    seal_stage1(el)
    s3 = [_trace(r) for r in mix[::2]]
    s3_path = _w(el / "verified_traces_s3.jsonl", s3)
    Path(str(s3_path) + ".stats.json").write_text(json.dumps({"rows": len(s3), "sha256": prep.file_sha(s3_path)}))
    crux_file = _w(root / "cruxeval_o.jsonl", crux + crux_pool)
    cached = _benchmarks(math500, crux + crux_pool)
    mp.setattr(prep, "load_benchmark", _loader(cached))
    # the general prep run: its prompt pool, capability sets, manifest and decontam report
    seed = "elastic-loop-general-0"
    evals = {
        "general_eval_ifeval_100.jsonl": prep.ifeval_set(cached["ifeval"]["train"], 100, seed + "|ifeval"),
        "general_eval_mmlu_pro_100.jsonl": prep.mmlu_pro_set(cached["mmlu_pro"]["test"], 7, 100, seed + "|mmlu_pro"),
        "general_eval_bfcl_v3_64.jsonl": prep.bfcl_set(cached["bfcl_v3"], 32, seed + "|bfcl_v3"),
    }
    cached["ifeval"]["train"] += list(ifeval_extra)
    pool = [{"id": f"tulu3-{src}-{i}", "domain": domain, "source": src, "prompt": _text(f"tulu-{src}-{i}"),
             "messages": [{"role": "user", "content": _text(f"tulu-{src}-{i}")}]}
            for src, (domain, quota) in GENERAL_SOURCES.items() for i in range(quota + 4)]  # fmt: skip
    files = {f"train_general_prompts_{len(pool)}.jsonl": pool, **evals}
    by_source = {src: quota for src, (_, quota) in GENERAL_SOURCES.items()}
    manifest = {"complete": True, "created": GENERAL_CREATED, "num_shards": 2, "files": {},
                "verified_quotas": {"by_source": by_source, "per_shard": prep.per_shard_counts(by_source, 2)}}  # fmt: skip
    for name, rows in files.items():
        manifest["files"][name] = {"n": len(rows), "sha256": prep.file_sha(_w(gen / name, rows))}
    (gen / "manifest_general.json").write_text(json.dumps(manifest))
    args = type("A", (), {"elastic_dir": str(el), "crux": str(crux_file), "s3_traces": s3_path})()
    _, bench_report, _, _ = prep.build_index(args)
    bench_report["s3_traces"].update(status="indexed", items=len(s3), sha256=prep.file_sha(s3_path))
    report = {"complete": True, "created": GENERAL_CREATED, "benchmarks": bench_report}
    (gen / "decontam_report.json").write_text(json.dumps(report))
    argv = ["--elastic_dir", str(el), "--general_dir", str(gen), "--crux", str(crux_file), "--s3_traces", str(s3_path)]
    return {"root": root, "el": el, "gen": gen, "argv": argv, "s3": s3, "pool": pool, "mix": mix, "cached": cached}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    with pytest.MonkeyPatch.context() as mp:
        w = build_world(tmp_path_factory.mktemp("world"), mp)
        out = w["root"] / "out"
        w["out"] = out
        w["result"] = mw.main([*w["argv"], "--out_dir", str(out), "--allow_missing", "gpqa"])
        w["rows"] = {name: [json.loads(x) for x in (out / name).read_text().splitlines()] for name in DATA_FILES}
        yield w


def _split(world, split):
    return world["rows"][mw.SPLIT_FILES[split]]


# --- composition -----------------------------------------------------------------------------------------------------
def test_composition_matches_the_plan(world):
    for i, split in enumerate(mw.SPLITS):
        rows = _split(world, split)
        assert len(rows) == SPLIT_N[split] == sum(c[i] for c in mw.COUNTS.values())
        assert Counter(r["family"] for r in rows) == {f: c[i] for f, c in mw.COUNTS.items()}
        assert {r["mixed_split"] for r in rows} == {split}
    assert mw.COUNTS == {
        "gsm8k": (60, 24, 96), "proc_easy": (40, 16, 64), "math": (64, 32, 112), "crux": (64, 32, 80),
        "proc_med": (20, 12, 32), "proc_hard": (20, 8, 32), "ifeval": (36, 14, 100), "mmlu_pro": (36, 14, 100),
        "bfcl": (20, 8, 64),
    }  # fmt: skip
    # BFCL is 64 of 680 (9.4 %), half simple / half multiple in cal and dev
    for split, n in (("cal", 10), ("dev", 4), ("test", 32)):
        assert Counter(r["domain"] for r in _split(world, split) if r["family"] == "bfcl") == {
            "bfcl_simple": n,
            "bfcl_multiple": n,
        }


def test_test_split_subsumes_the_264_capability_items_unchanged(world):
    test = {r["id"]: r for r in _split(world, "test")}
    labels = {"family", "stratum", "difficulty", "ladder", "ladder_rank", "grader", "origin", "mixed_split"}
    labels.add("pilot_inspected")
    n = 0
    for name in mw.CAPABILITY_TEST.values():
        for row in (json.loads(x) for x in (world["gen"] / name).read_text().splitlines()):
            got = test[row["id"]]
            assert {k: v for k, v in got.items() if k not in labels} == row and got["origin"] == name
            n += 1
    assert n == 264


def test_reuse_is_exactly_what_the_plan_allows(world):
    origins = {s: Counter(r["origin"] for r in _split(world, s)) for s in mw.SPLITS}
    assert origins["cal"]["cal_math_64.jsonl"] == 64 and origins["cal"]["cal_crux_64.jsonl"] == 64
    assert origins["dev"]["dev_math_32.jsonl"] == 32 and origins["dev"]["dev_crux_32.jsonl"] == 32
    assert origins["dev"]["dev_proc_32.jsonl"] == 12
    assert origins["test"]["test_math_404.jsonl"] == 112 and origins["test"]["test_crux_256.jsonl"] == 80
    assert origins["test"]["test_proc_128.jsonl"] == 32
    for split in ("cal", "dev"):  # no test_* / general_eval_* item ever enters cal or dev
        assert not [o for o in origins[split] if o.startswith(("test_", "general_eval_"))]
    assert not [o for o in origins["cal"] if o.startswith("dev_")]
    assert all(o.startswith(("test_", "general_eval_", "fresh:")) for o in origins["test"])
    # dev_64 rows 0..9 (the pilot) are flagged, and only they
    dev64 = [json.loads(x) for x in (world["el"] / "dev_64.jsonl").read_text().splitlines()]
    flagged = {r["id"] for r in _split(world, "dev") if r["pilot_inspected"]}
    assert flagged == {r["id"] for r in dev64[:10]}
    assert not any(r["pilot_inspected"] for s in ("cal", "test") for r in _split(world, s))
    assert world["result"]["manifest"]["reuse_violations"] == {}


# --- overlaps --------------------------------------------------------------------------------------------------------
def _keys(rows):
    return {mw.content_key(r) for r in rows}


def test_zero_overlap_between_splits_and_with_all_training_data(world):
    manifest = json.loads((world["out"] / "manifest_mixed.json").read_text())
    assert manifest["all_overlaps_zero"] and not any(manifest["overlaps"].values())
    assert len(manifest["overlaps"]) > 40
    splits = {s: _split(world, s) for s in mw.SPLITS}
    expansion = world["rows"][mw.EXPANSION_FILE]
    pool_files = ["train_math_pool.jsonl", "train_crux_pool.jsonl", "train_proc_pool.jsonl"]
    pools = [json.loads(x) for f in pool_files for x in (world["el"] / f).read_text().splitlines()]
    training = world["s3"] + world["pool"] + world["mix"] + expansion + pools
    for i, a in enumerate(mw.SPLITS):
        for b in mw.SPLITS[i + 1 :]:
            assert not {r["id"] for r in splits[a]} & {r["id"] for r in splits[b]}
            assert not _keys(splits[a]) & _keys(splits[b])
        assert not {r["id"] for r in splits[a]} & {r["id"] for r in training}
        assert not _keys(splits[a]) & _keys(training)
        # the code signature: every eval program is set B, its family set never a training program's
        proc = [r for r in splits[a] if r["domain"] == "proc"]
        assert all(r["composition_set"] == "B" for r in proc)
        train_sigs = {tuple(r["signature"]) for r in expansion + pools if r["domain"] == "proc"}
        assert not {tuple(r["signature"]) for r in proc} & train_sigs
    assert all(r["composition_set"] == "A" for r in expansion if r["domain"] == "proc")


def test_planted_contamination_is_excluded(world):
    texts = {E.norm_text(r.get("problem") or r["prompt"]) for s in mw.SPLITS for r in _split(world, s)}
    assert E.norm_text(PLANT_GSM) not in texts  # a GSM8K test item that is also a train question never becomes eval
    exp_ids = {r["id"] for r in world["rows"][mw.EXPANSION_FILE]}
    assert "gsm8k-train-00003" not in exp_ids  # ...nor does its train twin become an expansion prompt
    assert "mathtrain-09999" not in exp_ids  # quotes 15 words of an IFEval prompt (13-gram)
    assert "mathtrain-09998" not in exp_ids  # no level
    attempted = {r["id"] for r in world["mix"]}
    assert not exp_ids & attempted  # never a prompt an earlier teacher mix attempted
    report = json.loads((world["out"] / "decontam_report_v2.json").read_text())
    assert report["expansion"]["math_l1_3"]["drops"].get("decontam_ngram13", 0) >= 1
    assert report["fresh_eval_drops"]["gsm8k"]["content"] >= 1
    audit = report["training_audit"]  # every training-side row, screened forward against benchmarks and splits
    assert audit["hits"] == 0 and audit["rows"] == len(world["s3"]) + len(world["pool"]) + 700
    assert set(audit["template_ngram_hits"]["by_benchmark"]) <= {
        *(f"elastic:{n}" for n in ("dev_proc_32.jsonl", "test_proc_128.jsonl")),
        *(f"mixed:{n}[proc]" for n in mw.SPLIT_FILES.values()),
    }


# --- the screened text is the text the teacher reads (review finding 1) ----------------------------------------------
@pytest.fixture()
def fresh(tmp_path, monkeypatch):
    """A world of its own, for probes that plant data in its inputs."""
    return build_world(tmp_path / "w", monkeypatch)


def _rewrite(path: Path, fn) -> None:
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    _w(path, fn(rows))


def _held_out(world) -> dict:
    """A MATH-500 test question the mixed test split reuses."""
    test = [r for r in _split(world, "test") if r["origin"] == "test_math_404.jsonl"]
    return min(test, key=lambda r: r["id"])


@pytest.mark.parametrize("field", ["prompt", "messages"])
def test_a_held_out_question_in_the_prompt_is_refused(world, fresh, field):
    """The review's probe: a train-pool row with a clean ``problem`` and a held-out question in the field the teacher
    reads (``prompt``) or a ``messages`` that differs from it. The builder refuses the pool before any selection."""
    held = _held_out(world)
    el = fresh["el"]

    def plant(rows):
        row = next(r for r in rows if r["domain"] == "math" and r["level"] == "Level 1")
        if field == "prompt":
            row["prompt"] = held["prompt"]
        else:
            row["messages"] = [{"role": "user", "content": held["prompt"]}]
        return rows

    _rewrite(el / "train_math_pool.jsonl", plant)
    seal_stage1(el)
    want = "prompt is not problem" if field == "prompt" else "messages are not one user turn"
    with pytest.raises(SystemExit, match=f"train_math_pool.jsonl: 1 rows .*{want}"):
        mw.main([*fresh["argv"], "--out_dir", str(fresh["root"] / "o"), "--allow_missing", "gpqa"])
    assert not (fresh["root"] / "o" / "manifest_expansion.json").exists()


def test_train_hits_screen_the_prompt_the_teacher_reads(world):
    held = _held_out(world)
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "test_mixed_680.jsonl", [held])
    clean = _math("mathtrain-x", "math", _text("clean"), level="Level 1")
    assert mw.train_hits(index, clean) == ([], [])
    leaked = {**clean, "prompt": held["prompt"]}  # problem and messages still clean
    assert ("ngram13", "mixed:test_mixed_680.jsonl") in mw.train_hits(index, leaked)[0]
    assert ev.prompt_field_problems(leaked) == ["messages are not one user turn of the prompt",
                                                "prompt is not problem + MATH_SUFFIX"]  # fmt: skip
    proc = next(r for r in world["rows"][mw.EXPANSION_FILE] if r["domain"] == "proc")
    assert ev.prompt_field_problems(proc) == []
    assert ev.prompt_field_problems({**proc, "call": "f([9], [9], {})"}) == [
        "prompt is not the rendering of code and call"
    ]


def test_generate_traces_refuses_a_prompt_beside_another_text(world, tmp_path):
    rows = [dict(r) for r in world["rows"][mw.EXPANSION_FILE][:4]]
    rows[1]["messages"] = [{"role": "user", "content": _held_out(world)["prompt"]}]
    args = types.SimpleNamespace(data=str(_w(tmp_path / "p.jsonl", rows)), limit=None)
    with pytest.raises(SystemExit, match="1 rows carry another text than their prompt"):
        ev.cmd_generate(args)


# --- the final audit covers every training row (review finding 2) ----------------------------------------------------
def test_a_frozen_stage3_prompt_quoting_a_reused_test_question_fails_the_build(world, fresh):
    """The review's probe: a frozen Stage-3 training prompt sharing 13 consecutive words with a reused test question,
    under another id. Ids and normalized keys differ; the forward audit of the training rows finds it."""
    held = _held_out(world)
    words = held["problem"].split()
    s3_path = fresh["el"] / "verified_traces_s3.jsonl"
    quote = _trace({"id": "s3-quote", "domain": "math", "prompt": "Consider " + " ".join(words[2:16]) + " again."})
    _rewrite(s3_path, lambda rows: [*rows, quote])
    Path(str(s3_path) + ".stats.json").write_text(json.dumps({"rows": len(fresh["s3"]) + 1,
                                                              "sha256": prep.file_sha(s3_path)}))  # fmt: skip
    report_path = fresh["gen"] / "decontam_report.json"
    report = json.loads(report_path.read_text())
    report["benchmarks"]["s3_traces"]["sha256"] = prep.file_sha(s3_path)
    report_path.write_text(json.dumps(report))
    # the 14-word quote is also a near copy of the reused test question (its task stem, every number in it)
    want = r"OVERLAP CHECK FAILED \(full text-free diagnostic: .*\): \{'training_decontam_hits': 3, 'near_copy:training<-eval': 1\}"
    with pytest.raises(SystemExit, match=want) as e:
        mw.main([*fresh["argv"], "--out_dir", str(fresh["root"] / "o"), "--allow_missing", "gpqa"])
    for bench in ("math500", "elastic:test_math_404.jsonl", "mixed:test_mixed_680.jsonl"):
        assert f"'id': 's3-quote', 'domain': 'math', 'rule': 'ngram13', 'benchmark': '{bench}'" in str(e.value)
    assert not (fresh["root"] / "o" / "manifest_mixed.json").exists()
    # NEON-mixed-decontam-decisions.md C: fail closed with the complete, text-free evidence for a human decision
    assert not (fresh["root"] / "o" / "decontam_report_v2.json").exists()
    diag_text = (fresh["root"] / "o" / mw.DECONTAM_FAILURE).read_text()
    diag = json.loads(diag_text)
    assert diag["complete"] is False and diag["seed"] and diag["input_digests"]
    assert diag["failed_checks"] == {"training_decontam_hits": 3, "near_copy:training<-eval": 1}
    assert {(h["id"], h["source_set"], h["rule"], h["benchmark"]) for h in diag["training_decontam_hits"]} == {
        ("s3-quote", "s3_traces", "ngram13", b)
        for b in ("math500", "elastic:test_math_404.jsonl", "mixed:test_mixed_680.jsonl")
    }
    assert [(c["training_id"], c["source_set"]) for c in diag["training_near_copies"]] == [("s3-quote", "s3_traces")]
    assert " ".join(words[2:8]) not in diag_text and held["problem"][:40] not in diag_text  # ids only, never text


def test_the_stage3_file_must_be_the_general_preps(world, fresh):
    s3_path = fresh["el"] / "verified_traces_s3.jsonl"
    _rewrite(s3_path, lambda rows: rows[:-1])
    Path(str(s3_path) + ".stats.json").write_text(json.dumps({"rows": len(fresh["s3"]) - 1,
                                                              "sha256": prep.file_sha(s3_path)}))  # fmt: skip
    with pytest.raises(SystemExit, match="not the Stage-3 file the general prep run deduplicated against"):
        mw.main([*fresh["argv"], "--out_dir", str(fresh["root"] / "o"), "--allow_missing", "gpqa"])


@pytest.mark.parametrize("change", ["truncate_mix", "remove_mix", "edit_pool", "unrecorded"])
def test_stage1_inputs_are_the_recorded_ones(fresh, change):
    """The original teacher mix and the train pools are the Stage-1 build's (its manifest.json), not merely files
    matching a glob."""
    el = fresh["el"]
    if change == "truncate_mix":
        _rewrite(el / "train_teacher_prompts_150.jsonl", lambda rows: rows[:-1])
    elif change == "remove_mix":
        (el / "train_teacher_prompts_150.jsonl").rename(el / "train_teacher_prompts_remaining_75.jsonl")
    elif change == "edit_pool":
        _rewrite(el / "train_proc_pool.jsonl", lambda rows: rows[1:])
    else:
        (el / "manifest.json").unlink()
    with pytest.raises(SystemExit, match="manifest.json"):
        mw.main([*fresh["argv"], "--out_dir", str(fresh["root"] / "o"), "--allow_missing", "gpqa"])


def _general_run_with(src: Path, dst: Path, row: dict) -> Path:
    """A copy of the general prep run ``src`` whose pool's first row is ``row`` (the manifest records the new pool)."""
    shutil.copytree(src, dst)
    m = json.loads((dst / "manifest_general.json").read_text())
    name = next(n for n in m["files"] if n.startswith("train_general_prompts_"))
    rows = [json.loads(x) for x in (dst / name).read_text().splitlines()]
    m["files"][name]["sha256"] = prep.file_sha(_w(dst / name, [{**row, "id": rows[0]["id"]}, *rows[1:]]))
    (dst / "manifest_general.json").write_text(json.dumps(m))
    return dst / name


@pytest.mark.parametrize("swapped", [True, False])
def test_the_build_screens_and_records_one_read_of_the_general_run(world, fresh, tmp_path, swapped):
    """Confirm 3B, finding 1: general run B (one pool prompt an exact copy of a reused test question) installed
    just after the builder read the clean run A. The builder screened A and recorded B's manifest and pool digests;
    expansion generation and merge then accepted B under that build. It now reads the manifest and pool once
    (``ev.read_stage4_inputs``) and records exactly what it screened: A's digests, which B no longer matches. With B
    present throughout (``swapped=False``), the build is refused on the copy."""
    held = _held_out(world)
    gen, s3 = fresh["gen"], fresh["el"] / "verified_traces_s3.jsonl"
    copy = {"domain": "gen_chat", "source": "oa", "prompt": held["problem"],
            "messages": [{"role": "user", "content": held["problem"]}]}  # fmt: skip
    a_pool = next(gen.glob("train_general_prompts_*.jsonl"))
    a = {"manifest": prep.file_sha(gen / "manifest_general.json"), "pool": prep.file_sha(a_pool)}
    b_pool = _general_run_with(gen, tmp_path / "b", copy)
    out = fresh["root"] / "o"
    argv = [*fresh["argv"], "--out_dir", str(out), "--allow_missing", "gpqa"]
    if not swapped:
        os.replace(b_pool, a_pool)
        os.replace(tmp_path / "b" / "manifest_general.json", gen / "manifest_general.json")
        with pytest.raises(SystemExit, match="OVERLAP CHECK FAILED"):
            mw.main(argv)
        assert not (out / "manifest_mixed.json").exists()
        return
    real = ev.read_stage4_inputs

    def read_then_swap(s3_traces, general_manifest):
        got = real(s3_traces, general_manifest)
        if general_manifest is not None and not (tmp_path / "swapped").exists():
            (tmp_path / "swapped").touch()
            os.replace(b_pool, a_pool)
            os.replace(tmp_path / "b" / "manifest_general.json", gen / "manifest_general.json")
        return got

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "read_stage4_inputs", read_then_swap)
        assert mw.main(argv)["status"] == "published"
    assert (tmp_path / "swapped").exists() and prep.file_sha(a_pool) != a["pool"]  # B is installed now
    digests = json.loads((out / "manifest_mixed.json").read_text())["input_digests"]
    assert (digests["general_manifest"], digests["general_pool"]) == (a["manifest"], a["pool"])
    build = ev.load_expansion_build(str(out / "manifest_expansion.json"))
    problems = ev.bound_input_problems(build, str(s3), str(gen / "manifest_general.json"))
    assert {p.split()[0] for p in problems} == {"general_manifest", "general_pool"}  # merge refuses B under it


def test_check_merged_screens_general_prompts_against_fresh_procedural_programs(world):
    """A general prompt quoting a fresh procedural eval program evades the text-versus-code key comparison; the
    forward audit's code rule catches it, and a procedural train row takes the op-template exemption only as an
    authenticated set-A member."""
    hard = next(r for r in _split(world, "cal") if r["family"] == "proc_hard")
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "cal_mixed_360.jsonl", [hard])
    quote = {"id": "tulu3-oa-x", "domain": "gen_chat", "source": "oa",
             "prompt": "Explain what this does:\n```python\n" + hard["code"] + "\n```",
             "messages": [{"role": "user", "content": "Explain this"}]}  # fmt: skip
    res = prep.check_merged([quote], index, set(), {"proc": {}})
    assert ("code", "mixed:cal_mixed_360.jsonl[proc]") in {(h["rule"], h["benchmark"]) for h in res["hit_rows"]}
    exp = [r for r in world["rows"][mw.EXPANSION_FILE] if r["domain"] == "proc"]
    members = prep.expansion_proc_members({r["id"]: r for r in exp})
    assert set(members) == {r["id"] for r in exp}
    assert not prep.expansion_proc_members({r["id"]: {**r, "composition_set": "B"} for r in exp})
    assert not prep.check_merged(exp[:1], index, set(), {"proc": {}})["pass"]  # not_in_train_pool
    assert prep.check_merged(exp[:1], index, set(), {"proc": members})["pass"]


# --- determinism -----------------------------------------------------------------------------------------------------
def _shas(out: Path) -> dict[str, str]:
    return {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in DATA_FILES}


def _main(world, out: Path, *extra: str) -> dict:
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(prep, "load_benchmark", _loader(world["cached"]))
        return mw.main([*world["argv"], "--out_dir", str(out), "--allow_missing", "gpqa", *extra])


@pytest.fixture(scope="module")
def other(world):
    """A second complete build of the same world under another seed."""
    out = world["root"] / "other"
    _main(world, out, "--seed", "other")
    return out


def test_deterministic_and_never_overwrites_sealed_splits(world, other):
    out2 = world["root"] / "out2"
    assert _main(world, out2)["status"] == "published"
    assert _shas(out2) == _shas(world["out"])
    created = json.loads((out2 / "manifest_mixed.json").read_text())["created"]
    assert _main(world, out2)["status"] == "unchanged"  # same bytes: the published build is left as it is
    assert json.loads((out2 / "manifest_mixed.json").read_text())["created"] == created
    assert _shas(other)["cal_mixed_360.jsonl"] != _shas(world["out"])["cal_mixed_360.jsonl"]
    with pytest.raises(SystemExit, match="exist with other bytes"):  # another deal never replaces silently
        _main(world, out2, "--seed", "other")
    assert _shas(out2) == _shas(world["out"]) and not list(out2.glob(".staging-*"))
    assert _main(world, out2, "--seed", "other", "--overwrite")["status"] == "published"
    assert _shas(out2) == _shas(other)


# --- one build: manifests, splits and prompts bound together ---------------------------------------------------------
def _quotas(out: Path):
    return ev.load_quota_manifest(str(out / "manifest_expansion.json"), str(out / mw.EXPANSION_FILE), 2)


def test_manifests_bind_one_build(world):
    out = world["out"]
    exp = json.loads((out / "manifest_expansion.json").read_text())
    mixed = json.loads((out / "manifest_mixed.json").read_text())
    report = json.loads((out / "decontam_report_v2.json").read_text())
    shas = {n: prep.file_sha(out / n) for n in DATA_FILES}
    assert exp["eval_splits"] == {n: shas[n] for n in mw.SPLIT_FILES.values()}
    plan = {k: exp[k] for k in ev.PLAN_KEYS}
    want = ev.mixed_build_id(shas, mw.SEED, 2, plan, exp["input_digests"], cohort=mixed["varloop_cohort"])
    assert exp["build_id"] == mixed["build_id"] == report["build_id"] == want
    assert exp["shortfall_floor"] == mw.SHORTFALL_FLOOR and mixed["expansion"]["verified_quotas"] == _quotas(out)
    assert not ev.mixed_build_problems(str(out / "manifest_expansion.json"), exp)


@pytest.mark.parametrize(
    "swap",
    [("manifest_expansion.json", mw.EXPANSION_FILE), ("test_mixed_680.jsonl",), ("manifest_mixed.json",),
     ("decontam_report_v2.json",), ("manifest_expansion.json", mw.EXPANSION_FILE, "manifest_mixed.json")],
)  # fmt: skip
def test_a_mixed_generation_swap_is_refused(world, other, tmp_path, swap):
    """The review's probe: a valid expansion manifest and prompt file (or a split, or a manifest) of build B beside
    build A. The job's pre-flight and generate_traces (load_quota_manifest) refuse it before any model loads."""
    a = tmp_path / "a"
    shutil.copytree(world["out"], a)
    _quotas(a)  # the intact build loads
    for name in swap:
        shutil.copy(other / name, a / name)
    with pytest.raises(SystemExit, match="not bound to one complete mixed build"):
        _quotas(a)
    args = types.SimpleNamespace(
        data=str(a / mw.EXPANSION_FILE), limit=None, quota_manifest=str(a / "manifest_expansion.json"),
        num_shards=2, shard_idx=0, target_verified=285, partial_target=False,
    )  # fmt: skip
    with pytest.raises(SystemExit, match="not bound to one complete mixed build"):
        ev.cmd_generate(args)


def test_interrupted_publication_is_never_a_build(world, other, tmp_path):
    """A publication that fails after replacing two data files puts the prior build back whole (the re-review-2
    follow-up: an interrupted overwrite no longer loses it); a rerun publishes the new one."""
    p = tmp_path / "p"
    shutil.copytree(world["out"], p)
    real, calls = os.replace, []

    def dying(src, dst):
        calls.append(dst)
        if len(calls) > 2:
            raise OSError("disk full")
        real(src, dst)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mw.os, "replace", dying)
        with pytest.raises(OSError, match="disk full"):
            _main(world, p, "--seed", "other", "--overwrite")
    assert not list(p.glob(".staging-*")) and not (p / mw.PREVIOUS_BUILD).exists()
    assert _shas(p) == _shas(world["out"]) and _quotas(p)  # the prior build, whole and loadable
    assert _main(world, p, "--seed", "other", "--overwrite")["status"] == "published"
    assert _shas(p) == _shas(other) and _quotas(p)


def test_a_killed_publication_keeps_the_prior_build_aside(world, other, tmp_path):
    """A publisher killed outright mid-replacement (no handler runs): readers refuse the directory, the prior build
    waits in ``.previous-build``, and the next publication restores it first, so an unchanged rerun without
    ``--overwrite`` still refuses to replace the sealed splits and the prior build loads again."""
    p = tmp_path / "p"
    shutil.copytree(world["out"], p)
    real, calls = os.replace, []

    def killed(src, dst):
        calls.append(dst)
        if len(calls) > 2:
            raise KeyboardInterrupt  # stands for SIGKILL: the restore below never runs
        real(src, dst)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(mw.os, "replace", killed)
        mp.setattr(mw, "_restore_previous", lambda *a: None)
        with pytest.raises(KeyboardInterrupt):
            _main(world, p, "--seed", "other", "--overwrite")
    with pytest.raises(SystemExit, match="no manifest"):
        _quotas(p)
    assert sorted(x.name for x in (p / mw.PREVIOUS_BUILD).iterdir()) == sorted(
        [*PUBLISHED, *BUILD_DOCS, mw.SNAPSHOT_MARKER]
    )
    with pytest.raises(SystemExit, match="exist with other bytes"):
        _main(world, p, "--seed", "other")
    assert not (p / mw.PREVIOUS_BUILD).exists() and _shas(p) == _shas(world["out"]) and _quotas(p)
    assert _main(world, p)["status"] == "unchanged"


def test_simultaneous_writers_publish_one_build(world, other, tmp_path):
    """Two builders staging different builds into one directory at once: each stages privately, the lock admits one
    publication, the other is refused (its splits differ) and the published build is whole."""
    q = tmp_path / "q"
    q.mkdir()
    names = [*PUBLISHED, "decontam_report_v2.json", "manifest_mixed.json", "manifest_expansion.json"]
    stagings = []
    for src in (world["out"], other):
        st = Path(tempfile.mkdtemp(prefix=".staging-", dir=q))
        for name in names:
            shutil.copy(src / name, st / name)
        stagings.append(st)
    barrier, results = threading.Barrier(2), {}

    def write(i):
        barrier.wait()
        try:
            results[i] = mw.publish(q, stagings[i], list(PUBLISHED), names[len(PUBLISHED) :], False)
        except SystemExit as e:
            results[i] = str(e)

    threads = [threading.Thread(target=write, args=(i,)) for i in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    outcomes = sorted(results.values(), key=lambda r: r != "published")
    assert outcomes[0] == "published" and "exist with other bytes" in outcomes[1]
    winner = (world["out"], other)[next(i for i, r in results.items() if r == "published")]
    assert _shas(q) == _shas(winner) and _quotas(q)


# --- re-review 3, finding 3: a publication killed at ANY step keeps the prior build recoverable ---------------------
def _tree(d: Path) -> dict[str, bytes]:
    """The published files of ``d`` (everything but the lock, snapshots, staging and temporaries) by bytes."""
    return {x.name: x.read_bytes() for x in d.iterdir() if x.is_file() and not x.name.startswith(".")}


def _stage(out: Path, src: Path) -> Path:
    st = Path(tempfile.mkdtemp(prefix=".staging-", dir=out))
    for name in [*PUBLISHED, *BUILD_DOCS]:
        shutil.copy(src / name, st / name)
    return st


@contextlib.contextmanager
def _dead_from(n: int):
    """Every filesystem change from the ``n``-th on fails (``KeyboardInterrupt``): the process is dead from there, so
    neither the rest of the publication nor any failure handler changes a file (SIGKILL, without killing pytest)."""
    calls: list[str] = []

    def wrap(name, real):
        def f(*a, **kw):
            calls.append(name)
            if len(calls) >= n:
                raise KeyboardInterrupt
            return real(*a, **kw)

        return f

    with pytest.MonkeyPatch.context() as mp:
        for name in ("rename", "replace", "link", "unlink", "rmdir", "mkdir"):
            mp.setattr(os, name, wrap(name, getattr(os, name)))
        yield calls


def _no_leftovers(d: Path) -> bool:
    return not [x.name for x in d.iterdir() if x.name.startswith((mw.PREVIOUS_BUILD, ".restore-"))]


def test_a_publication_killed_at_any_step_keeps_the_prior_build(world, other, tmp_path):
    """Re-review 3, finding 3: the publisher of build B over sealed build A killed at EVERY filesystem step of the
    snapshot and the installation (the reviewer's probe: killed right after its first backup step). Afterwards A is
    intact or fully restorable: the next publication of B WITHOUT ``--overwrite`` restores A and is refused (before,
    the restoration of a partial backup deleted A's files and B then published without --overwrite), unless B had
    been completely installed. The sweep ends with an uninterrupted publication."""
    original, new = _tree(world["out"]), _tree(other)
    for n in range(1, 200):
        p = tmp_path / f"k{n}"
        shutil.copytree(world["out"], p)
        staging = _stage(p, other)
        try:
            with _dead_from(n):
                status = mw.publish(p, staging, list(PUBLISHED), BUILD_DOCS, True)
        except KeyboardInterrupt:
            pass
        else:
            assert status == "published" and _tree(p) == new and _no_leftovers(p) and _quotas(p)
            break
        killed = _tree(p)
        try:
            status = mw.publish(p, _stage(p, other), list(PUBLISHED), BUILD_DOCS, False)
        except SystemExit as e:
            assert "exist with other bytes" in str(e), (n, str(e))
            assert _tree(p) == original, n  # A whole: every file, byte for byte, nothing extra
        else:
            assert status == "unchanged" and killed == new, (n, status)  # B was completely installed already
        assert _no_leftovers(p) and _quotas(p), n
    assert n > 20  # the sweep reached the end of the publication


def test_a_restoration_killed_at_any_step_converges_to_the_prior_build(world, other, tmp_path):
    """Re-review 3, finding 3, restoration side: a publication killed mid-installation (A's snapshot sealed, the
    directory mixed), then the restoring publication killed at EVERY filesystem step. Each next publication without
    ``--overwrite`` finishes the restoration and refuses B, with A whole (before, a restoration killed after moving
    one file back made the next one delete A's files). A ``.previous-build`` with no completion marker (an older
    publisher's) is refused and never used to delete a live file."""
    original = _tree(world["out"])
    p0 = tmp_path / "p0"
    shutil.copytree(world["out"], p0)
    calls: list[str] = []
    with pytest.raises(KeyboardInterrupt):
        with pytest.MonkeyPatch.context() as mp:
            real = os.replace

            def replace(*a, **kw):  # dies at the first installed file (and nothing runs after it)
                calls.append("replace")
                raise KeyboardInterrupt

            mp.setattr(os, "replace", replace)
            mp.setattr(mw, "_restore_previous", lambda *a: None)
            mw.publish(p0, _stage(p0, other), list(PUBLISHED), BUILD_DOCS, True)
    assert calls and real is os.replace and _tree(p0) != original
    with pytest.raises(SystemExit, match="no manifest"):  # readers refuse the interrupted directory
        _quotas(p0)
    for m in range(1, 200):
        q = tmp_path / f"r{m}"
        shutil.copytree(p0, q)
        try:
            with _dead_from(m):
                mw.publish(q, _stage(q, other), list(PUBLISHED), BUILD_DOCS, False)
        except KeyboardInterrupt:
            pass
        except SystemExit as e:  # the restoration ran to the end: the overwrite guard refused B
            assert "exist with other bytes" in str(e) and _tree(q) == original and _no_leftovers(q)
            break
        with pytest.raises(SystemExit, match="exist with other bytes"):
            mw.publish(q, _stage(q, other), list(PUBLISHED), BUILD_DOCS, False)
        assert _tree(q) == original and _no_leftovers(q) and _quotas(q), m
    assert m > 10
    # an unmarked .previous-build (the reviewer's partial backup: the report only, moved out of the live build)
    u = tmp_path / "u"
    shutil.copytree(world["out"], u)
    (u / mw.PREVIOUS_BUILD).mkdir()
    os.rename(u / "decontam_report_v2.json", u / mw.PREVIOUS_BUILD / "decontam_report_v2.json")
    before = _tree(u)
    with pytest.raises(SystemExit, match="holds no complete snapshot"):
        mw.publish(u, _stage(u, other), list(PUBLISHED), BUILD_DOCS, False)
    assert _tree(u) == before and (u / mw.PREVIOUS_BUILD / "decontam_report_v2.json").exists()


@pytest.mark.parametrize(
    "contradiction", ["null_with_backups", "missing_name", "extra_name", "extra_file", "absent_with_sha", "valid"]
)
def test_recovery_refuses_a_snapshot_contradicting_its_marker(world, other, tmp_path, contradiction):
    """Confirm 3B, finding 2: an install of B over sealed build A interrupted after A's snapshot was sealed, then
    the snapshot's completion marker changed: every entry set to null while the backup files stay (the reviewer's
    probe: recovery unlinked A's live files and B published WITHOUT ``--overwrite``), a published name dropped or
    added, an unrecorded file in the snapshot, or a recorded file missing. Recovery now checks the marker against the
    exact published names and the snapshot (null: absent; a sha256: those bytes) and refuses before any file
    changes. The intact marker (``valid``) still restores A and the overwrite guard refuses B."""
    original = _tree(world["out"])
    p = tmp_path / "p"
    shutil.copytree(world["out"], p)
    with pytest.raises(KeyboardInterrupt):
        with pytest.MonkeyPatch.context() as mp:

            def replace(*a, **kw):  # dies at the first installed file
                raise KeyboardInterrupt

            mp.setattr(os, "replace", replace)
            mp.setattr(mw, "_restore_previous", lambda *a: None)
            mw.publish(p, _stage(p, other), list(PUBLISHED), BUILD_DOCS, True)
    snap = p / mw.PREVIOUS_BUILD
    marker = json.loads((snap / mw.SNAPSHOT_MARKER).read_text())
    names = marker["names"]
    # every published name, the exclusion list snapshot recorded absent (a build without a list)
    assert set(names) == {*PUBLISHED, *BUILD_DOCS, ev.EXCLUSIONS_FILE} and names[ev.EXCLUSIONS_FILE] is None
    assert all(v for n, v in names.items() if n != ev.EXCLUSIONS_FILE)
    if contradiction == "null_with_backups":
        names = {n: None for n in names}
    elif contradiction == "missing_name":
        names.pop(mw.EXPANSION_FILE)
    elif contradiction == "extra_name":
        names["notes.jsonl"] = None
    elif contradiction == "extra_file":
        (snap / "notes.jsonl").write_text("{}\n")
    elif contradiction == "absent_with_sha":
        (snap / mw.VARLOOP_FILE).unlink()
    (snap / mw.SNAPSHOT_MARKER).write_text(json.dumps({"names": names}))
    before = {**_tree(p), **{f"snap/{k}": v for k, v in _tree(snap).items()}}
    if contradiction == "valid":
        with pytest.raises(SystemExit, match="exist with other bytes"):
            mw.publish(p, _stage(p, other), list(PUBLISHED), BUILD_DOCS, False)
        assert _tree(p) == original and _no_leftovers(p) and _quotas(p)
        return
    with pytest.raises(SystemExit, match="contradicts its completion marker"):
        mw.publish(p, _stage(p, other), list(PUBLISHED), BUILD_DOCS, False)
    assert {**_tree(p), **{f"snap/{k}": v for k, v in _tree(snap).items()}} == before  # nothing changed
    assert (snap / mw.SNAPSHOT_MARKER).exists()


# --- re-review 3, finding 4: the Stage-4+ inputs merge and --check_merged use are the bytes they verified ----------
def _general_run(c, root: Path, prompt_of: dict[str, str]) -> tuple[Path, list[str]]:
    """A general prep run copied from the world's, with the pool prompts of ``prompt_of`` replaced (its manifest
    records the new pool), and its two general shards generated from that pool: ``(manifest, shard paths)``."""
    gen = root / "general"
    shutil.copytree(c.world["gen"], gen)
    m = json.loads((gen / "manifest_general.json").read_text())
    name = next(n for n in m["files"] if n.startswith("train_general_prompts_"))
    pool = [dict(r, prompt=prompt_of[r["id"]], messages=[{"role": "user", "content": prompt_of[r["id"]]}])
            if r["id"] in prompt_of else r for r in _rows_of(gen / name)]  # fmt: skip
    m["files"][name]["sha256"] = prep.file_sha(_w(gen / name, pool))
    (gen / "manifest_general.json").write_text(json.dumps(m))
    taken: Counter = Counter()
    general = []
    for r in pool:
        if taken[r["source"]] < GENERAL_SOURCES[r["source"]][1]:
            taken[r["source"]] += 1
            general.append(r)
    shards = []
    for k in (0, 1):
        items = general[k::2]
        attempts = [_attempt(it, f"{ENGLISH} ({it['id']})", THINKING) for it in items]
        shards.append(_shard(root / "shards", f"general{k}", k, attempts, items))
    return gen / "manifest_general.json", shards


def _swap_run(src: Path, dst: Path) -> None:
    """General run ``src``'s manifest and pool over ``dst``'s (the same file names)."""
    for x in src.parent.iterdir():
        if x.name == "manifest_general.json" or x.name.startswith("train_general_prompts_"):
            shutil.copy(x, dst.parent / x.name)


def test_a_general_run_swapped_after_the_digest_check_never_freezes(stage4, tmp_path):
    """Re-review 3, finding 4: merge (the Stage-4+ freeze) with run B's general shards and journals, and run A's
    manifest and pool, replaced by run B's (same ids, one prompt different) right AFTER the digest check accepted A.
    Merge now replays and checks membership on the bytes it hashed (A's), so B's row is refused; before, it validated
    B's row and froze a passing corpus under A's build id."""
    c = stage4
    x = c.world["pool"][0]["id"]
    run_a, _ = _general_run(c, tmp_path / "a", {})
    run_b, shards_b = _general_run(c, tmp_path / "b", {x: _text("run-b-prompt")})
    assert prep.file_sha(run_a) == c.build["manifest"]["input_digests"]["general_manifest"]
    real, swapped = ev.bound_input_problems, []

    def check_then_swap(*a, **kw):
        out = real(*a, **kw)
        _swap_run(run_b, run_a)
        swapped.append(out)
        return out

    s3 = str(c.world["el"] / "verified_traces_s3.jsonl")
    ns = _merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl", traces_files=",".join([s3, *shards_b]),
                   quota_manifest=str(run_a), p1_out=None)  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "bound_input_problems", check_then_swap)
        with pytest.raises(SystemExit, match="not the intended one"):
            ev.cmd_merge(ns)
    assert swapped == [[]] and not (tmp_path / "x.jsonl").exists()
    # the stable substitution stays refused by digest; the unswapped run A merges
    with pytest.raises(SystemExit, match=r"not the reviewed build's: \[.general_manifest"):
        ev.cmd_merge(ns)
    _swap_run(c.world["gen"] / "manifest_general.json", run_a)
    ok = _merge_ns(c, d=tmp_path, out=tmp_path / "ok.jsonl", quota_manifest=str(run_a), p1_out=None)
    assert ev.cmd_merge(ok)["corpus"]["pass"]


def test_a_general_run_swapped_around_the_independent_check_fails_it(stage4, tmp_path):
    """Re-review 3, finding 4, ``--check_merged``: run B's manifest and pool in place while the check parses them,
    run A's put back just before the digest check. The check now hashes the bytes it parsed (B's) and fails; before,
    it validated B's row and then accepted A's digests."""
    c = stage4
    x = c.world["pool"][0]["id"]
    w = c.world
    run_b, shards_b = _general_run(c, tmp_path / "b", {x: _text("run-b-prompt")})
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "a.jsonl", p1_out=None))
    b_row = next(r for p in shards_b for r in _rows_of(p) if r["id"] == x)
    _w(tmp_path / "b.jsonl", [b_row if r["id"] == x else r for r in _rows_of(tmp_path / "a.jsonl")])
    out = tmp_path / "check"
    shutil.copytree(w["gen"], out)  # the prep run's directory: its report receives post_merge
    run_a = out / "manifest_general.json"
    _swap_run(run_b, run_a)  # B in place while the check reads
    real, swapped = ev.bound_input_problems, []

    def swap_back_then_check(*a, **kw):
        _swap_run(w["gen"] / "manifest_general.json", run_a)
        swapped.append(True)
        return real(*a, **kw)

    argv = ["--out_dir", str(out), "--elastic_dir", str(w["el"]), "--crux", str(w["root"] / "cruxeval_o.jsonl"),
            "--s3_traces", str(w["el"] / "verified_traces_s3.jsonl"), "--allow_missing", "gpqa",
            "--check_merged", str(tmp_path / "b.jsonl"), "--general_shards", ",".join(shards_b),
            "--expansion_manifest", str(w["out"] / "manifest_expansion.json"),
            "--expansion_shards", ",".join(c.exp_shards)]  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "bound_input_problems", swap_back_then_check)
        with contextlib.suppress(SystemExit):
            prep.main(argv)
    res = json.loads((out / "decontam_report.json").read_text())["post_merge"]
    assert swapped and not res["pass"]
    assert any(p.startswith(("general_manifest", "general_pool")) for p in res["problems"]), res["problems"]


# --- re-review 3, findings 6 and 7: the VarLoop cohort, its subset file and the build identity ----------------------
def test_the_shared_cohort_selection_is_the_builders_previous_one(world):
    """Re-review 3, finding 7: the cohort selection moved to ``competition.elastic_router`` (router_gates recomputes
    it) deals exactly the ids the builder dealt before the move (its keyed stratified ``take`` per family), for the
    world's test split under two seeds and for a reordered split."""

    def before(test, seed):  # prepare_mixed_workload_data.varloop_cohort at e1be4a76
        picked = set()
        for family, n in mw.VARLOOP_COUNTS.items():
            rows = [r for r in test if r["family"] == family]
            picked |= {r["id"] for r in mw.take(rows, n, lambda r: (r["stratum"], str(r["difficulty"])),
                                                 f"{seed}|varloop|{family}")}  # fmt: skip
        return [r["id"] for r in test if r["id"] in picked]

    test = _split(world, "test")
    for seed in (mw.SEED, "other"):
        assert ER.varloop_cohort_ids(test, seed) == before(test, seed) == mw.varloop_cohort(test, seed)["ids"]
    shuffled = random.Random(3).sample(test, len(test))
    assert ER.varloop_cohort_ids(shuffled, mw.SEED) == before(shuffled, mw.SEED)
    assert set(ER.varloop_cohort_ids(shuffled, mw.SEED)) == set(before(test, mw.SEED))
    assert ER.VARLOOP_COUNTS == mw.VARLOOP_COUNTS == {
        "gsm8k": 40, "proc_easy": 24, "math": 48, "crux": 32, "proc_med": 16, "proc_hard": 16, "ifeval": 40,
        "mmlu_pro": 40, "bfcl": 24,
    }  # fmt: skip


def test_fails_closed_on_a_drifted_cache_or_incomplete_general_run(world, tmp_path):
    argv = [*world["argv"], "--out_dir", str(tmp_path / "o"), "--allow_missing", "gpqa"]
    with pytest.MonkeyPatch.context() as mp:
        cached = dict(world["cached"])
        cached["mmlu_pro"] = {"test": cached["mmlu_pro"]["test"][:-1], "validation": []}
        mp.setattr(prep, "load_benchmark", _loader(cached))
        with pytest.raises(SystemExit, match="not the general prep run's"):
            mw.main(argv)
        mp.setattr(prep, "load_benchmark", _loader({k: v for k, v in world["cached"].items() if k != "gsm8k_test"}))
        with pytest.raises(SystemExit, match="not cached"):
            mw.main(argv)
    assert not (tmp_path / "o" / "manifest_mixed.json").exists()


# --- labels ----------------------------------------------------------------------------------------------------------
def test_difficulty_strata_and_ladders(world):
    rows = [r for s in mw.SPLITS for r in _split(world, s)]
    by = {}
    for r in rows:
        by.setdefault(r["family"], []).append(r)
    assert {r["difficulty"] for r in by["proc_easy"]} <= {2, 3}
    assert {r["difficulty"] for r in by["proc_med"]} <= {4, 5, 6}
    assert {r["difficulty"] for r in by["proc_hard"]} <= {8, 9, 10}
    assert {(r["ladder"], r["ladder_rank"]) for f in ("proc_easy", "proc_med", "proc_hard") for r in by[f]} == {
        ("proc", 0),
        ("proc", 1),
        ("proc", 2),
    }
    assert all(r["stratum"] == f"math_L{r['level']}" == f"math_L{r['difficulty']}" for r in by["math"])
    ranks = {r["level"]: r["ladder_rank"] for r in by["math"]}
    assert ranks == {1: 1, 2: 1, 3: 2, 4: 2, 5: 3} and {r["ladder_rank"] for r in by["gsm8k"]} == {0}
    assert {r["stratum"] for r in by["math"] if r["mixed_split"] == "test"} == {f"math_L{k}" for k in range(1, 6)}
    assert all(r["difficulty"] == r["steps"] for r in by["gsm8k"])
    assert {r["stratum"] for r in by["ifeval"]} == {"ifeval_1c", "ifeval_2c", "ifeval_3c+"}
    assert all(r["stratum"] in ("mmlu_pro_stem", "mmlu_pro_other") for r in by["mmlu_pro"])
    assert {r["stratum"] for r in by["bfcl"]} == {"bfcl_simple", "bfcl_multiple"}
    cap = set(E.CAPABILITY_DOMAINS)
    assert all(r["grader"] == (CE.CAPABILITY_GRADER_VERSION if r["domain"] in cap else E.GRADER_VERSION) for r in rows)
    assert {r["grader"] for r in rows} == {"v6", "cap6"}
    # families are interleaved: every 40-row window of test holds at least 6 families
    test = _split(world, "test")
    assert all(len({r["family"] for r in test[i : i + 40]}) >= 6 for i in range(0, 640, 40))


# --- loadability and the expansion quota manifest --------------------------------------------------------------------
def test_every_file_loads_through_load_items(world):
    for name in DATA_FILES:
        items = ev.load_items(str(world["out"] / name), None)
        assert len(items) == len(world["rows"][name])
    for split in mw.SPLITS:  # an eval shard by absolute row range
        assert len(ev.load_items(str(world["out"] / mw.SPLIT_FILES[split]), None, 10, 50)) == 40


def test_expansion_prompts_and_quota_manifest(world):
    rows = world["rows"][mw.EXPANSION_FILE]
    assert len(rows) == 700 and Counter(r["source"] for r in rows) == {
        "gsm8k_train": 230,
        "math_train_l1_3": 200,
        "math_train_l4_5": 110,
        "proc_easy_train": 160,
    }
    assert {mw.math_level(r) for r in rows if r["source"] == "math_train_l1_3"} == {1, 2, 3}
    assert {mw.math_level(r) for r in rows if r["source"] == "math_train_l4_5"} == {4, 5}
    assert {len(r["composition"]) for r in rows if r["domain"] == "proc"} <= {2, 3}
    quotas = ev.load_quota_manifest(
        str(world["out"] / "manifest_expansion.json"), str(world["out"] / mw.EXPANSION_FILE), 2
    )
    assert quotas["by_source"] == {
        "gsm8k_train": 200,
        "math_train_l1_3": 160,
        "math_train_l4_5": 60,
        "proc_easy_train": 150,
    }
    assert sum(quotas["by_source"].values()) == 570 and [sum(q.values()) for q in quotas["per_shard"]] == [285, 285]
    with pytest.raises(SystemExit, match="interleaved for 2 shards"):
        ev.load_quota_manifest(str(world["out"] / "manifest_expansion.json"), None, 3)
    # generate_traces' own loop fills every shard's quotas exactly when all attempts verify; every shard prefix mixes
    for k in (0, 1):
        shard = rows[k::2]
        assert Counter(r["source"] for r in shard) == {s.source: s.pool // 2 for s in mw.EXPANSION}
        assert len({r["source"] for r in shard[:8]}) == 4
        quota = ev.VerifiedQuota(285, quotas["per_shard"][k])
        pending = list(shard)

        def run(chunk, quota=quota):
            for it in chunk:
                quota.take(it)

        assert ev.generate_loop(pending, quota, 4, run, lambda: False) == "target"
        assert quota.counts == quotas["per_shard"][k] and not quota.shortfall()


# --- the Stage-4 corpus with expansion rows: merge and the post-merge check (review follow-up) ------------------------
class _Tok:
    """A word-level stand-in for Mini's tokenizer: ids below 10 are the specials of ``_SP``, words get ids on first
    use. Its chat template renders ``[effort] <user> words <end>`` per user turn and an assistant turn as ``<thinking>
    words <end> <model> <text> words <end> <end_sampling>``, so a generation round-trips exactly as Mini's does."""

    def __init__(self):
        self.ids: dict[str, int] = {}
        self.words: list[str] = []

    def encode(self, text: str) -> list[int]:
        for w in text.split(" "):
            if w not in self.ids:
                self.ids[w] = 10 + len(self.words)
                self.words.append(w)
        return [self.ids[w] for w in text.split(" ")]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(self.words[i - 10] for i in ids)

    def apply_chat_template(self, messages, tokenize=True, return_dict=True, reasoning_effort=None, **kw):
        ids = [9] if reasoning_effort else []
        for m in messages:
            if m["role"] == "user":
                ids += [6, *self.encode(m["content"]), 4]
            else:
                ids += [3, *self.encode(m["reasoning_content"]), 4, 1, 2, *self.encode(m["content"]), 4, 5]
        return {"input_ids": ids}


_SP = {"<|message_model|>": 1, "<|content_text|>": 2, "<|content_thinking|>": 3, "<|end_message|>": 4,
       "<|content_model_end_sampling|>": 5, "<|message_user|>": 6, "<|message_system|>": 7, "<|endoftext|>": 8}  # fmt: skip
TOK = _Tok()
TEACHER_ID = {"path": "/mini", "adapter_sha256": None, "max_new_tokens": 1536, "grader_version": E.GRADER_VERSION}
TEACHER = {"model": "mini", "passes": 3, "path": "/mini", "adapter": None, "effort": "high", "max_new_tokens": 1536,
           "decoding": "greedy"}  # fmt: skip
ENGLISH = (
    "The mitochondria is the part of the cell that produces most of its energy. It does this by turning the sugar "
    "you eat and the oxygen you breathe into a molecule the cell can use, and it has its own small genome."
)
THINKING = "The user asks what mitochondria do. I should explain energy production simply and mention the genome."
LONG_THINKING = " ".join(["step"] * 1100)  # a 1,100-token proof: in the full corpus, beyond the p1 subset


def _attempt(item: dict, content: str, reasoning: str, *, arm=("mini", 3)) -> dict:
    """A journal attempt as ``generate_traces`` writes it: the generated ids of (reasoning, content) judged."""
    p_ids = ev.prompt_ids(TOK, item["prompt"], "high", _SP)
    toks = [3, *TOK.encode(reasoning), 4, 1, 2, *TOK.encode(content), 4]
    return ev.judge(TOK, _SP, ev.StopRule(_SP), item, p_ids, toks, arm=arm, effort="high", max_length=2048,
                    teacher_id=TEACHER_ID)  # fmt: skip


def _right(item: dict) -> str:
    return item["answer"] if item["domain"] == "proc" else f"So the answer is $\\boxed{{{item['answer']}}}$."


def _expansion_attempt(item: dict) -> dict:
    long = item.get("source") == "math_train_l4_5"
    return _attempt(item, _right(item), LONG_THINKING if long else "We work it out step by step.")


def _shard(d: Path, tag: str, k: int, attempts: list[dict], items: list[dict], *, teacher=TEACHER) -> str:
    """``generate_traces`` output of shard ``k``: the journal, the config and the verified rows."""
    d.mkdir(parents=True, exist_ok=True)
    _w(d / f"attempts_{tag}.jsonl", attempts)
    config = {"teacher": teacher, "teacher_id": TEACHER_ID, "args": {"shard_idx": k, "num_shards": 2}}
    (d / f"config_{tag}.json").write_text(json.dumps(config))
    by_id = {it["id"]: it for it in items}
    rows = [ev.trace_row(by_id[a["id"]], a, "high", teacher) for a in attempts if a["verified"]]
    return str(_w(d / f"verified_traces_{tag}.jsonl", rows))


def _rows_of(path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def _stage4_inputs(world, d: Path, *, skip=(), extra=(), **kw) -> types.SimpleNamespace:
    """The generation output of ``world``'s build in ``d``: every expansion per-shard quota and the 250 general rows
    (the prep quotas; the pool prompts ``skip`` passed over, the pool prompts ``extra`` generated too), two shards
    each, with their journals and configs (the teacher patches active)."""
    build = ev.load_expansion_build(str(world["out"] / "manifest_expansion.json"))
    exp_shards, picked = [], {}
    for k, quota in enumerate(build["quotas"]["per_shard"]):
        taken: Counter = Counter()
        items = []
        for rid, item in build["pool"].items():
            if build["shard_of"][rid] == k and taken[item["source"]] < quota[item["source"]]:
                taken[item["source"]] += 1
                items.append(item)
        picked[k] = items
        exp_shards.append(_shard(d, f"expansion{k}", k, [_expansion_attempt(it) for it in items], items))
    taken = Counter()
    general = []
    for r in world["pool"]:
        if r["id"] not in skip and taken[r["source"]] < GENERAL_SOURCES[r["source"]][1]:
            taken[r["source"]] += 1
            general.append(r)
    general += [r for r in world["pool"] if r["id"] in extra]
    gen_shards = []
    for k in (0, 1):
        items = general[k::2]
        attempts = [_attempt(it, f"{ENGLISH} ({it['id']})", THINKING) for it in items]
        gen_shards.append(_shard(d, f"general{k}", k, attempts, items))
    return types.SimpleNamespace(
        d=d, build=build, exp_shards=exp_shards, gen_shards=gen_shards, picked=picked, world=world, **kw
    )


@pytest.fixture(scope="module")
def stage4(world):
    """The intended Stage-4+ corpus inputs: the frozen Stage-3 file, 250 general rows (the prep quotas) in two shards,
    and the 570 expansion rows (every per-shard quota) in two shards, each with its journal and config."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "mini_path", lambda: "/mini")
        mp.setattr(ev, "teacher_tokenizer", lambda tokenizer_path=None: (TOK, _SP))
        yield _stage4_inputs(world, world["root"] / "s4", mp=mp)


def _merge_ns(c, *, d: Path, out: Path, exp_shards=None, exp_manifest=None, **kw):
    s3 = str(c.world["el"] / "verified_traces_s3.jsonl")
    base = {
        "out": str(out), "traces_dir": None, "traces_files": ",".join([s3, *c.gen_shards]), "eval_files": None,
        "shuffle_seed": 7, "quota_manifest": str(c.world["gen"] / "manifest_general.json"), "allow_shortfall": False,
        "s3_traces": s3, "max_length": 2048, "tokenizer_path": None, "teacher_passes": 3, "teacher_effort": "high",
        "teacher_max_new_tokens": 1536, "teacher_base": None,
        "expansion_manifest": str(exp_manifest or c.world["out"] / "manifest_expansion.json"),
        "expansion_shards": ",".join(exp_shards or c.exp_shards), "p1_out": str(d / "p1.jsonl"), "p1_max_tokens": 1024,
        "training_exclusions": None,
    }  # fmt: skip
    return types.SimpleNamespace(**{**base, **kw})


def _check(c, merged: Path, *, exp_shards=None, exp_manifest=None, p1=None, extra=(), expansion=True) -> dict:
    """``--check_merged`` of ``merged``; returns its ``post_merge`` record (it may fail)."""
    w = c.world
    argv = ["--out_dir", str(w["gen"]), "--elastic_dir", str(w["el"]), "--crux", str(w["root"] / "cruxeval_o.jsonl"),
            "--s3_traces", str(w["el"] / "verified_traces_s3.jsonl"), "--allow_missing", "gpqa",
            "--check_merged", str(merged), "--general_shards", ",".join(c.gen_shards), *extra]  # fmt: skip
    if expansion:
        argv += ["--expansion_manifest", str(exp_manifest or w["out"] / "manifest_expansion.json"),
                 "--expansion_shards", ",".join(exp_shards or c.exp_shards)]  # fmt: skip
    if p1 is not None:
        argv += ["--check_p1", str(p1)]
    path = w["gen"] / "decontam_report.json"
    path.write_text(json.dumps({k: v for k, v in json.loads(path.read_text()).items() if k != "post_merge"}))
    with contextlib.suppress(SystemExit):
        prep.main(argv)
    return json.loads(path.read_text())["post_merge"]


def test_stage4_corpus_with_expansion_rows_merges_and_checks(stage4, tmp_path):
    c = stage4
    stats = ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "all.jsonl"))
    n_s3 = len(c.world["s3"])
    assert stats["rows"] == n_s3 + 250 + 570 and stats["corpus"]["pass"]
    assert stats["corpus"]["expansion"] == {"expected": 570, "present": 570, "missing": []}
    assert stats["expansion"]["build_id"] == c.build["build_id"]
    assert {s: v["rows"] for s, v in stats["expansion"]["quotas"]["by_source"].items()} == {
        "gsm8k_train": 200, "math_train_l1_3": 160, "math_train_l4_5": 60, "proc_easy_train": 150,
    }  # fmt: skip
    # the p1 subset: the corpus rows of <= 1,024 rendered tokens, in corpus order; the long L4-5 proofs are out
    rows, p1 = _rows_of(tmp_path / "all.jsonl"), _rows_of(tmp_path / "p1.jsonl")
    assert stats["p1"]["rows"] == len(p1) == len(rows) - 60
    assert not any(r.get("source") == "math_train_l4_5" for r in p1)
    assert [r["id"] for r in p1] == [r["id"] for r in rows if r.get("source") != "math_train_l4_5"]
    res = _check(c, tmp_path / "all.jsonl", p1=tmp_path / "p1.jsonl")
    assert res["pass"] and res["problems"] == [] and res["hits"] == 0, (res["problems"], res["hit_rows"][:3])
    assert res["corpus"]["expansion"]["present"] == 570 and res["expansion"]["build_id"] == c.build["build_id"]
    assert res["p1"]["rows"] == len(p1)
    # the p1 file must be exactly that subset
    _w(tmp_path / "p1_bad.jsonl", [*p1[:-1], next(r for r in rows if r.get("source") == "math_train_l4_5")])
    bad = _check(c, tmp_path / "all.jsonl", p1=tmp_path / "p1_bad.jsonl")
    assert not bad["pass"] and any("not the <= 1024-token subset" in p for p in bad["problems"])
    with pytest.raises(SystemExit, match="--expansion_manifest and --expansion_shards go together"):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl", expansion_shards=None))
    assert not (tmp_path / "x.jsonl").exists()


def _copy_case(c, tmp_path: Path) -> tuple[Path, list[str], Path]:
    """A private copy of the expansion shards and of the mixed build: ``(shard dir, shard paths, manifest)``."""
    d, out = tmp_path / "shards", tmp_path / "build"
    shutil.copytree(c.d, d)
    shutil.copytree(c.world["out"], out)
    return d, [str(d / Path(p).name) for p in c.exp_shards], out / "manifest_expansion.json"


def _edit_shard(d: Path, k: int, *, rows=None, attempts=None, config=None) -> None:
    for name, fn in ((f"verified_traces_expansion{k}.jsonl", rows), (f"attempts_expansion{k}.jsonl", attempts)):
        if fn is not None:
            _w(d / name, fn(_rows_of(d / name)))
    if config is not None:
        path = d / f"config_expansion{k}.json"
        path.write_text(json.dumps(config(json.loads(path.read_text()))))


CASES = {
    # case: (what the merge refuses with, what the post-merge check reports)
    "altered_prompt": ("not the row the generator builds", "not the row the generator builds"),
    "altered_gold": ("not bound to one complete mixed build", "not bound to one complete mixed build"),
    "stale_prompt": ("generated from another prompt", "generated from another prompt"),
    "wrong_claimed_correct": ("no attempt verifies now", "no attempt verifies now"),
    "wrong_teacher": ("not the production policy", "not the production policy"),
    "misplaced_shard": ("a prompt of shard 0, not of shard 1", "a prompt of shard 0, not of shard 1"),
    "missing_shard": ("expansion shards [1] of 2 are not among", "expansion shards [1] of 2 are not among"),
    "excess_source": ("over its source's shard quota in journal order", "over its source's shard quota"),
    "shard_short": ("short of their quotas", "short of their quotas"),  # a genuine shortfall: never verified
    # the re-review-2 probes: a verified row lost from its shard file, and an emptied shard file, are broken shards
    # (refused even with the shortfall allowed, below), never a shortfall
    "lost_row": ("missing from the shard file (not a shortfall)", "missing from the shard file (not a shortfall)"),
    "emptied_shard": ("missing from the shard file (not a shortfall)", "missing from the shard file"),
    "copied_mixed_item": ("eval IDs among the traces", "rows of no intended set"),
    "substituted_row": ("not the row the generator builds", "content differs from their source's"),
    # the re-review's probes: 1,550 generated tokens under a 1,536-token teacher; an older verified attempt followed
    # by the current rejected one (resume drops the row)
    "over_budget": ("['over_max_new_tokens']", "['over_max_new_tokens']"),
    "stale_attempt": ("its latest attempt does not verify now", "its latest attempt does not verify now"),
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_merge_and_check_refuse_an_unintended_expansion_corpus(stage4, tmp_path, case):
    """The review's acceptance checks, each against both merge_traces and --check_merged."""
    c = stage4
    d, shards, manifest = _copy_case(c, tmp_path)
    good = ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "good.jsonl"))
    merged_rows = _rows_of(tmp_path / "good.jsonl")
    extra_files: list[str] = []
    first = c.picked[0][0]  # a gsm8k prompt of shard 0
    if case == "altered_prompt":  # the trained user message is not the prompt the journal attempt answers
        _edit_shard(d, 0, rows=lambda rows: [{**rows[0], "messages": [{"role": "user", "content": "What is 2+2?"},
                                                                       rows[0]["messages"][1]]}, *rows[1:]])  # fmt: skip
    elif case == "altered_gold":  # the pool's gold changed after the build sealed it
        pool = manifest.parent / mw.EXPANSION_FILE
        _rewrite(pool, lambda rows: [{**r, "answer": "8"} if r["id"] == first["id"] else r for r in rows])
    elif case == "stale_prompt":  # the attempt answered another prompt under this id
        other = {**first, "prompt": first["prompt"].replace("?", "!")}
        stale = _expansion_attempt(other)
        _edit_shard(d, 0, attempts=lambda a: [stale, *a[1:]])
    elif case == "wrong_claimed_correct":  # a wrong completion whose journal and row claim it verified
        wrong = {**_attempt(first, "So the answer is $\\boxed{8}$.", "We guess."), "verified": True,
                 "correct": True, "reject_reasons": []}  # fmt: skip
        _edit_shard(d, 0, attempts=lambda a: [wrong, *a[1:]],
                    rows=lambda r: [ev.trace_row(first, wrong, "high", TEACHER), *r[1:]])  # fmt: skip
    elif case == "wrong_teacher":  # shard 1 is a consistent mini:2 run
        teacher2 = {**TEACHER, "passes": 2}
        _edit_shard(d, 1, config=lambda cfg: {**cfg, "teacher": teacher2},
                    attempts=lambda a: [{**x, "arm": "mini:2"} for x in a],
                    rows=lambda r: [{**x, "teacher": teacher2} for x in r])  # fmt: skip
    elif case == "misplaced_shard":  # a shard-0 prompt's row and attempt moved into shard 1
        moved_row, moved_att = _rows_of(d / "verified_traces_expansion0.jsonl")[0], _expansion_attempt(first)
        _edit_shard(d, 0, rows=lambda r: r[1:], attempts=lambda a: a[1:])
        _edit_shard(d, 1, rows=lambda r: [*r, moved_row], attempts=lambda a: [*a, moved_att])
    elif case == "missing_shard":
        shards = shards[:1]
    elif case == "excess_source":  # one more verified gsm8k row in shard 0 than its quota
        spare = next(it for rid, it in c.build["pool"].items()
                     if c.build["shard_of"][rid] == 0 and it["source"] == "gsm8k_train"
                     and it not in c.picked[0])  # fmt: skip
        att = _expansion_attempt(spare)
        _edit_shard(d, 0, attempts=lambda a: [*a, att],
                    rows=lambda r: [*r, ev.trace_row(spare, att, "high", TEACHER)])  # fmt: skip
    elif case == "shard_short":  # the generation fell one row short: no attempt of that prompt verified
        _edit_shard(d, 0, rows=lambda r: r[1:], attempts=lambda a: a[1:])
    elif case == "lost_row":  # the row's verified attempt is in the journal, the row is not in the shard file
        _edit_shard(d, 0, rows=lambda r: r[1:])
    elif case == "emptied_shard":
        _edit_shard(d, 1, rows=lambda r: [])
    elif case == "copied_mixed_item":  # a sealed test item copied into the training rows
        item = next(r for r in _split(c.world, "test") if r["family"] == "gsm8k")
        copied = ev.trace_row(item, _attempt(item, _right(item), "Easy."), "high", TEACHER)
        extra_files = [str(_w(tmp_path / "copied.jsonl", [copied]))]
    elif case == "substituted_row":  # another completion in place of the generator's row

        def swap(rows):
            asst = {**rows[0]["messages"][1], "content": "So the answer is $\\boxed{8}$."}
            return [{**rows[0], "messages": [rows[0]["messages"][0], asst]}, *rows[1:]]

        _edit_shard(d, 0, rows=swap)
    elif case == "over_budget":  # 1,550 generated tokens, 1,590 rendered (<= max_length 2048), teacher cap 1,536
        long = _attempt(first, _right(first), " ".join(["step"] * 1540))
        assert long["total_tokens"] == 1550 and long["rendered_tokens"] <= 2048 and not long["verified"]
        assert long["reject_reasons"] == ["over_max_new_tokens"]
        long = {**long, "verified": True, "reject_reasons": []}  # the journal claims it verified
        _edit_shard(d, 0, attempts=lambda a: [long, *a[1:]],
                    rows=lambda r: [ev.trace_row(first, long, "high", TEACHER), *r[1:]])  # fmt: skip
    elif case == "stale_attempt":  # the row's attempt verified, a later attempt of the same prompt did not
        wrong = _attempt(first, "So the answer is $\\boxed{8}$.", "We guess.")
        _edit_shard(d, 0, attempts=lambda a: [*a, wrong])
    want_merge, want_check = CASES[case]
    traces = ",".join([str(c.world["el"] / "verified_traces_s3.jsonl"), *c.gen_shards, *extra_files])
    ns = _merge_ns(c, d=tmp_path, out=tmp_path / "bad.jsonl", exp_shards=shards, exp_manifest=manifest,
                   traces_files=traces)  # fmt: skip
    with pytest.raises(SystemExit, match=re.escape(want_merge)):
        ev.cmd_merge(ns)
    # the post-merge check of the intended file with the case's expansion rows and extra rows in place of the good ones
    intended = {r["id"] for p in c.exp_shards for r in _rows_of(p)}
    merged = [r for r in merged_rows if r["id"] not in intended]
    merged += [r for p in shards for r in _rows_of(p)] + [r for f in extra_files for r in _rows_of(f)]
    _w(tmp_path / "bad_merged.jsonl", merged)
    if case == "substituted_row":  # the shards are intact; only the merged file holds another row
        shutil.copy(c.d / "verified_traces_expansion0.jsonl", d / "verified_traces_expansion0.jsonl")
    res = _check(c, tmp_path / "bad_merged.jsonl", exp_shards=shards, exp_manifest=manifest)
    assert good["corpus"]["pass"] and not res["pass"]
    assert any(want_check in p for p in res["problems"]), res["problems"]


def test_expansion_shortfall_down_to_the_acceptance_floor(stage4, tmp_path):
    """``--allow_shortfall`` accepts expansion sources short of their quotas (prompts whose generation never
    verified), as for general rows, but never below the plan's acceptance floor (>= 170 GSM8K)."""
    c = stage4
    d, shards, manifest = _copy_case(c, tmp_path)
    first = c.picked[0][0]["id"]
    _edit_shard(d, 0, rows=lambda r: [x for x in r if x["id"] != first],
                attempts=lambda a: [x for x in a if x["id"] != first])  # fmt: skip
    ns = _merge_ns(c, d=tmp_path, out=tmp_path / "short.jsonl", exp_shards=shards, exp_manifest=manifest)
    with pytest.raises(SystemExit, match=r"expansion sources short of their quotas \(total\) \{'gsm8k_train': 1\}"):
        ev.cmd_merge(ns)
    stats = ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "short.jsonl", exp_shards=shards,
                                   exp_manifest=manifest, allow_shortfall=True))  # fmt: skip
    assert stats["corpus"]["expansion"]["expected"] == 569
    res = _check(c, tmp_path / "short.jsonl", exp_shards=shards, exp_manifest=manifest, extra=("--allow_shortfall",))
    assert res["pass"], res["problems"]
    # the re-review-2 probes, with the shortfall allowed: a verified row lost from its shard file (569 of 570, its
    # journal attempt kept) and an emptied shard file are refused as broken shards, before any quota or floor
    for k, keep in ((0, lambda r: r[1:]), (1, lambda r: [])):
        lost = tmp_path / f"lost{k}"
        shutil.copytree(d, lost)
        _edit_shard(lost, k, rows=keep)
        lost_shards = [str(lost / Path(x).name) for x in shards]
        with pytest.raises(SystemExit, match=re.escape("missing from the shard file (not a shortfall)")):
            ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "lost.jsonl", exp_shards=lost_shards,
                                   exp_manifest=manifest, allow_shortfall=True))  # fmt: skip
        build = ev.load_expansion_build(str(manifest))
        _, _, problems = ev.verified_expansion_rows(lost_shards, build, max_length=2048, policy=ev.production_policy(),
                                                    judge_attempt=ev.attempt_judge())  # fmt: skip
        assert any(f"verified_traces_expansion{k}.jsonl: " in p and "missing from the shard file" in p
                   for p in problems), problems  # fmt: skip
    gsm = {it["id"] for it in c.picked[0] if it["source"] == "gsm8k_train"}
    _edit_shard(d, 0, rows=lambda r: [x for x in r if x["id"] not in gsm],
                attempts=lambda a: [x for x in a if x["id"] not in gsm])  # 100 of 200 GSM8K rows left  # fmt: skip
    with pytest.raises(SystemExit, match="expansion group gsm8k: 100 rows, below the acceptance floor 170"):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "short.jsonl", exp_shards=shards,
                               exp_manifest=manifest, allow_shortfall=True))  # fmt: skip


def test_replay_enforces_the_trainer_max_length(stage4, tmp_path):
    """Every replayed expansion row must render within the trainer's ``max_length``: the 1,100-token L4-5 proofs
    pass at 2,048 and fail at 1,024."""
    with pytest.raises(SystemExit, match=r"\['over_max_length'\]"):
        ev.cmd_merge(_merge_ns(stage4, d=tmp_path, out=tmp_path / "short.jsonl", max_length=1024))
    assert not (tmp_path / "short.jsonl").exists()


# --- expansion rows enter only through the authenticated replay (re-review finding 5) ---------------------------------
def test_the_reserved_expansion_sources_are_the_builders():
    assert set(ev.EXPANSION_SOURCES) == {s.source for s in mw.EXPANSION}


@pytest.mark.parametrize("how", ["shard_file", "renamed_rows", "path_only", "config_only", "pool_rows"])
def test_expansion_output_never_bypasses_the_replay(stage4, tmp_path, how):
    """The re-review's probe: the generator's own ``verified_traces_expansion0.jsonl``, holding one synthetic
    held-out prompt with no journal, manifest or second shard, given through ``--traces_files`` alone; and the same
    output recognized by its reserved source, its shard path, the config beside it, or (with the authenticated
    build) its pool ids. merge_traces refuses each before writing anything."""
    c = stage4
    held = _held_out(c.world)
    row = _trace({**held, "id": "gsm8k-train-99999", "source": "gsm8k_train"})
    kw = {"quota_manifest": None, "s3_traces": None, "expansion_manifest": None, "expansion_shards": None,
          "p1_out": None, "shuffle_seed": None}  # fmt: skip
    if how == "shard_file":
        path = _w(tmp_path / "verified_traces_expansion0.jsonl", [row])
    elif how == "renamed_rows":
        path = _w(tmp_path / "rows.jsonl", [row])
    elif how == "path_only":
        path = _w(tmp_path / "verified_traces_expansion0.jsonl", [{**row, "source": "x"}])
    elif how == "config_only":
        path = _w(tmp_path / "verified_traces_shard0.jsonl", [{**row, "source": "x"}])
        run = {"data": str(c.world["out"] / mw.EXPANSION_FILE),
               "quota_manifest": str(c.world["out"] / "manifest_expansion.json")}  # fmt: skip
        (tmp_path / "config_shard0.json").write_text(json.dumps({"args": run}))
    else:  # the intended Stage-4 merge, plus shard 0's verified rows again under another name, source stripped
        path = _w(tmp_path / "copy.jsonl", [{**r, "source": "x"} for r in _rows_of(c.exp_shards[0])])
        kw = {"traces_files": ",".join([str(c.world["el"] / "verified_traces_s3.jsonl"), *c.gen_shards, str(path)])}
    kw.setdefault("traces_files", str(path))
    with pytest.raises(SystemExit, match="is expansion generation output"):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "bypass.jsonl", **kw))
    assert not (tmp_path / "bypass.jsonl").exists()


def test_the_post_merge_check_refuses_expansion_rows_without_the_build(stage4, tmp_path):
    """A merged file holding the expansion rows, checked without ``--expansion_manifest``: its reserved-source rows
    are no replayed expansion row."""
    c = stage4
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "all.jsonl", p1_out=None))
    res = _check(c, tmp_path / "all.jsonl", expansion=False)
    assert not res["pass"]
    assert any("570 rows of the reserved expansion sources that are no replayed expansion row" in p
               for p in res["problems"]), res["problems"]  # fmt: skip


# --- near copies across the splits (re-review finding 2) --------------------------------------------------------------
LOWERCASE = "Your entire response should be in English, and in all lowercase letters. No capital letters are allowed."
COPIED = "Write a limerick about a cat who learns to play the violin in a small seaside town during the long winter."


def _ifeval(rid: str, prompt: str, ids: list[str], kwargs: list[dict]) -> dict:
    return {"id": rid, "domain": "ifeval", "prompt": prompt, "instruction_id_list": ids, "kwargs": kwargs,
            "origin": "fresh:ifeval"}  # fmt: skip


def test_a_copied_task_under_a_new_title_and_instruction_is_a_near_copy():
    """The re-review's probe: a calibration question copied into test under a new id, a title and another trailing
    instruction (no shared id or normalized text: zero overlaps before). And its control: two unrelated tasks sharing
    only an IFEval instruction sentence are no near copy once the standard instructions are masked (unmasked, the
    shared sentence alone would make them one)."""
    cal = _ifeval("ifeval-1", f"{COPIED} Answer with at least 120 words.", ["length_constraints:number_words"],
                  [{"relation": "at least", "num_words": 120}])  # fmt: skip
    copy = _ifeval("ifeval-2", f"<<The Fiddling Feline>>\n\n{COPIED} Wrap your entire response with double quotation "
                   "marks.", ["startend:quotation"], [{}])  # fmt: skip
    lower = ["change_case:english_lowercase"]
    a = _ifeval("ifeval-3", f"Write a short poem about the ocean at dawn for my grandmother. {LOWERCASE}", lower, [{}])
    b = _ifeval("ifeval-4", f"Describe how a bicycle gear system works to a curious child. {LOWERCASE}", lower, [{}])
    bare = _ifeval("ifeval-5", LOWERCASE, lower, [{}])  # no task left once masked: reported for review
    assert mw.content_key(cal) != mw.content_key(copy)
    ov, violations, detail = mw.near_copy_checks({"cal": [cal, a], "dev": [b, bare], "test": [copy]}, {})
    assert ov == {"near_copy:cal&dev": 0, "near_copy:cal&test": 1, "near_copy:dev&test": 0} and not violations
    assert detail["pairs"] == {"cal&test": [("ifeval-1", "ifeval-2", "shingles")]}
    assert detail["short_stems"] == {"cal": [], "dev": ["ifeval-5"], "test": []}
    raw = mw.NearCopyIndex()  # the control without masking: the shared instruction makes the unrelated pair a match
    raw.add("ifeval-3", [tuple(E.decontam_words(a["prompt"]))])
    assert raw.matches([tuple(E.decontam_words(b["prompt"]))]) == [("ifeval-3", "shingles")]
    # the standard instructions are masked in any row, with any arguments: a GSM8K-style copy is the same stem
    gsm = {"id": "gsm8k-x", "domain": "gsm8k", "problem": f"{COPIED} Answer with less than 300 words."}
    assert mw.task_stem(gsm) == mw.task_stem(cal) == [tuple(E.decontam_words(COPIED))]
    # against earlier eval files: a fresh row nearly copying a sealed one is a violation
    _, violations, _ = mw.near_copy_checks({"cal": [], "dev": [], "test": [copy]}, {"cal_x_1.jsonl": [cal]})
    assert violations == {"near_copy:test<-cal_x_1.jsonl": 1}


def test_a_fresh_near_copy_of_a_sealed_item_is_replaced_and_logged(tmp_path, monkeypatch):
    """An unused IFEval prompt copying a capability test item under a title and another instruction: the builder
    drops the fresh copy (the next keyed candidate takes its place), logs the pair, and publishes the plan's counts
    with every near-copy check 0."""
    base = prep.ifeval_set(_benchmarks([], [])["ifeval"]["train"], 100, "elastic-loop-general-0|ifeval")[0]
    copy = {"key": 9000, "prompt": f"<<A New Title>>\n\n{base['prompt']} {LOWERCASE}",
            "instruction_id_list": [*base["instruction_id_list"], "change_case:english_lowercase"],
            "kwargs": [*base["kwargs"], {}]}  # fmt: skip
    w = build_world(tmp_path / "w", monkeypatch, ifeval_extra=[copy])
    res = mw.main([*w["argv"], "--out_dir", str(tmp_path / "o"), "--allow_missing", "gpqa"])
    report = json.loads((tmp_path / "o" / "decontam_report_v2.json").read_text())
    replaced = report["near_copy"]["fresh_replaced"]
    assert replaced == [{"family": "ifeval", "id": "ifeval-9000", "copy_of": base["id"], "rule": "shingles"}]
    assert base["id"] in {r["id"] for r in res["splits"]["test"]}
    assert report["fresh_eval_drops"]["ifeval"]["near_copy"] == 1
    assert replaced[0]["id"] not in {r["id"] for s in mw.SPLITS for r in res["splits"][s]}
    assert all(not v for k, v in res["manifest"]["overlaps"].items() if k.startswith("near_copy"))
    assert Counter(r["family"] for r in res["splits"]["cal"])["ifeval"] == 36


def test_a_near_copy_between_reused_sealed_splits_fails_the_build(tmp_path, monkeypatch):
    """A reused dev MATH problem that is a calibration problem under a new title and an IFEval instruction: no id or
    normalized text is shared, the sealed splits cannot be redealt, so the build fails and names the pair."""

    def plant(el: Path) -> None:
        cal = [json.loads(x) for x in (el / "cal_math_64.jsonl").read_text().splitlines()]
        problem = f"A New Title. {cal[0]['problem']} Answer with at least 120 words."
        _rewrite(el / "dev_math_32.jsonl", lambda rows: [_math(rows[0]["id"], "math", problem, rows[0]["answer"],
                 subject=rows[0]["subject"], level=rows[0]["level"]), *rows[1:]])  # fmt: skip

    w = build_world(tmp_path / "w", monkeypatch, edit_stage1=plant)
    with pytest.raises(SystemExit, match="OVERLAP CHECK FAILED") as e:
        mw.main([*w["argv"], "--out_dir", str(tmp_path / "o"), "--allow_missing", "gpqa"])
    msg = str(e.value)
    assert "'near_copy:cal&dev': 1" in msg and "'near_copy:dev<-cal_math_64.jsonl': 1" in msg
    assert "'near_copy:cal<-dev_math_32.jsonl': 1" in msg and "'shingles')" in msg
    assert not (tmp_path / "o" / "manifest_mixed.json").exists()
    diag = json.loads((tmp_path / "o" / mw.DECONTAM_FAILURE).read_text())
    assert set(diag["split_near_copies"]) >= {"cal&dev", "near_copy:dev<-cal_math_64.jsonl"}
    assert diag["training_near_copies"] == [] and diag["training_decontam_hits"] == []


# --- one build per reader, whatever is published meanwhile (re-review finding 3) -------------------------------------
def _swap_in(dst: Path, src: Path) -> None:
    """Build ``src``'s files over ``dst``'s, one by one, ignoring the publication lock."""
    for name in [*PUBLISHED, *BUILD_DOCS]:
        shutil.copy(src / name, dst / name)


def test_generation_refuses_a_build_published_while_it_reads(world, other, tmp_path):
    """The re-review's interleaving: generate_traces reads build A's prompts, build B is published, then the quota
    manifest is checked. The check binds the digest of the bytes generation parsed, so B's manifest refuses A's rows
    (before, B's check passed and A's rows were generated)."""
    a = tmp_path / "a"
    shutil.copytree(world["out"], a)
    real, swapped = ev._read_bytes, []

    def read(path):
        blob = real(path)
        if Path(str(path)).name == mw.EXPANSION_FILE and not swapped:
            swapped.append(path)
            _swap_in(a, other)
        return blob

    args = types.SimpleNamespace(
        data=str(a / mw.EXPANSION_FILE), limit=None, quota_manifest=str(a / "manifest_expansion.json"),
        num_shards=2, shard_idx=0, target_verified=285, partial_target=False,
    )  # fmt: skip
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "_read_bytes", read)
        with pytest.raises(SystemExit, match="not the prompt file"):
            ev.cmd_generate(args)
    assert swapped and _quotas(a)  # B itself is a whole build


def test_a_merge_reader_holds_off_publication_and_reads_one_build(world, other, tmp_path):
    """Build B published (by the builder's own publish, under the exclusive lock) while merge loads build A: the
    reader holds the lock shared over its whole read, so the publisher waits, the reader gets A's id with A's pool
    and splits, and the next reader gets B whole."""
    a = tmp_path / "a"
    shutil.copytree(world["out"], a)
    manifest = str(a / "manifest_expansion.json")
    want = ev.load_expansion_build(manifest)
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=a))
    for name in [*PUBLISHED, *BUILD_DOCS]:
        shutil.copy(other / name, staging / name)
    real, done, threads, results = ev._read_bytes, threading.Event(), [], {}

    def publish():
        results["status"] = mw.publish(a, staging, list(PUBLISHED), BUILD_DOCS, True)
        done.set()

    def read(path):
        if Path(str(path)).name == ev.MIXED_MANIFEST and not threads:  # inside the reader's shared lock
            threads.append(threading.Thread(target=publish))
            threads[0].start()
            results["blocked"] = not done.wait(0.5)
        return real(path)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "_read_bytes", read)
        got = ev.load_expansion_build(manifest)
    threads[0].join(10)
    assert results == {"blocked": True, "status": "published"}
    assert (got["build_id"], got["pool"], got["eval_rows"]) == (want["build_id"], want["pool"], want["eval_rows"])
    after = ev.load_expansion_build(manifest)
    assert after["build_id"] == json.loads((other / "manifest_expansion.json").read_text())["build_id"]
    assert after["build_id"] != want["build_id"] and after["pool"] != want["pool"]


@pytest.mark.parametrize("when", ["during", "after"])
def test_a_build_swapped_under_a_merge_reader_is_refused_or_whole(world, other, tmp_path, when):
    """A writer that ignores the lock swaps build B in while merge reads build A: in the middle of the read (the
    first split already B's) the reader refuses; after the read (where the re-review's swap returned A's build id
    with B's pool) the reader returns A whole, since everything it returns comes from the bytes it verified."""
    a = tmp_path / "a"
    shutil.copytree(world["out"], a)
    manifest = str(a / "manifest_expansion.json")
    want = ev.load_expansion_build(manifest)
    real_read, real_build = ev._read_bytes, ev.read_mixed_build

    def read(path):
        if when == "during" and Path(str(path)).name == mw.SPLIT_FILES["cal"]:
            _swap_in(a, other)
        return real_read(path)

    def build(*a_, **kw):
        blobs = real_build(*a_, **kw)
        if when == "after":
            _swap_in(a, other)
        return blobs

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ev, "_read_bytes", read)
        mp.setattr(ev, "read_mixed_build", build)
        if when == "during":
            with pytest.raises(SystemExit, match="not bound to one complete mixed build"):
                ev.load_expansion_build(manifest)
        else:
            got = ev.load_expansion_build(manifest)
            assert (got["build_id"], got["pool"], got["eval_rows"]) == (want["build_id"], want["pool"],
                                                                        want["eval_rows"])  # fmt: skip


# --- re-review 2 (astra-rereview2-mixed-4ee73bd7.md) -----------------------------------------------------------------
QUESTION = "How many corners do three triangles and two rectangles have?"
SEALED_Q = f"Answer briefly. {QUESTION} Explain."  # the same ten-word question between other instructions
COPY_Q = f"Quick puzzle: {QUESTION} Show work."
BOILERPLATE = "Compute the exact value of the following expression in simplest form:"


def test_a_wrapped_sealed_question_is_never_selected_and_fails_the_training_audit(monkeypatch):
    """The reviewer's probe: the same ten-word question wrapped in different leading and trailing instructions in a
    sealed math row and a GSM8K expansion candidate. Content keys differ and no Neon rule fires; with the sealed row
    indexed and its id and content key banned, the production selector picked the candidate in a one-slot slice and
    the training audit returned zero hits. Now the selector screens candidates against every sealed split and
    earlier eval file (never selected) and the training audit vetoes the copy."""
    sealed = _math("math500-test_algebra_x", "math", SEALED_Q)
    cand = _math("gsm8k-train-77777", "gsm8k", COPY_Q, "7")
    assert mw.content_key(sealed) != mw.content_key(cand)
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "test_mixed_680.jsonl", [sealed])
    assert mw.train_hits(index, cand) == ([], [])
    assert prep.check_merged([_trace(cand)], index, {sealed["id"]}, {})["hits"] == 0  # the Neon rules miss it
    monkeypatch.setattr(mw, "EXPANSION", (mw.Slice("gsm8k", "gsm8k_train", "gsm8k", 1, 1),))

    def select(copies):  # the production selector, one slot, the sealed row indexed and its id and key banned
        return mw.build_expansion(
            [cand], [], index=index, dedup=E.NearDupIndex(), banned_ids={sealed["id"]},
            banned_keys={mw.content_key(sealed)}, copies=copies, seed="s", num_shards=1,
        )  # fmt: skip

    assert [r["id"] for r in select(mw.NearCopyIndex())[0]] == [cand["id"]]  # unscreened: the reviewer's outcome
    with pytest.raises(SystemExit, match=r"only 0/1 prompts pass.*'near_copy_eval': 1") as e:
        select(mw.eval_near_copy_index([sealed]))
    assert f"'copy_of': '{sealed['id']}', 'rule': 'shingles'" in str(e.value)
    copies, ambiguous = mw.training_near_copies([_trace(cand)], mw.eval_near_copy_index([sealed]))
    assert copies == [(sealed["id"], cand["id"], "shingles")] and ambiguous == []


def test_math_boilerplate_is_no_near_copy():
    """The reviewer's false positive: two sealed questions sharing the boilerplate "Compute the exact value of the
    following expression in simplest form" and ending in ``2 + 3`` and ``9 / 3`` are two tasks. Known boilerplate is
    masked (no match at all); shared wording outside the list with other numbers or another expression is only an
    ambiguous match, listed for review and never vetoing the build; the same expression is a copy."""
    a = _math("math-a", "math", f"{BOILERPLATE} 2 + 3")
    b = _math("math-b", "math", f"{BOILERPLATE} 9 / 3")
    assert mw.task_stem(a) == [("2", "3")] and mw.task_stem(b) == [("9", "3")]
    ov, violations, detail = mw.near_copy_checks({"cal": [a], "dev": [], "test": [b]}, {})
    assert not any(ov.values()) and not violations and detail["ambiguous"] == {}
    lead = "Using the usual order of operations and writing out every intermediate step, determine the value of"
    c, d = _math("math-c", "math", f"{lead} 2 + 3"), _math("math-d", "math", f"{lead} 9 / 3")
    ov, violations, detail = mw.near_copy_checks({"cal": [c], "dev": [], "test": [d]}, {})
    assert ov["near_copy:cal&test"] == 0 and detail["ambiguous"] == {"cal&test": [("math-c", "math-d", "shingles")]}
    _, violations, _ = mw.near_copy_checks({"cal": [], "dev": [], "test": [{**d, "origin": "fresh:x"}]},
                                           {"cal_x_1.jsonl": [c]})  # fmt: skip
    assert violations == {}
    same = _math("math-e", "math", f"Hint: {lead} 2 + 3")  # the same expression under a new lead-in: a copy
    ov, _, detail = mw.near_copy_checks({"cal": [c], "dev": [], "test": [same]}, {})
    assert ov["near_copy:cal&test"] == 1 and detail["pairs"] == {"cal&test": [("math-c", "math-e", "shingles")]}
    assert mw.distinctive(c, mw.task_stem(c)) == Counter({"2": 1, "+": 1, "3": 1})


# --- re-review 3 (astra-rereview3-mixed-90a61c3c.md) findings 1, 2 and 5 ---------------------------------------------
EQUATION = "Solve 3x + 5 = 26."
WRAPPED_EQUATION = "For homework: Solve 3x + 5 = 26. Show working."
CORNERS = "How many corners do three triangles and two rectangles have?"
QUOTES = "Wrap your entire response with double quotation marks."
WORDS_120 = "Answer with at least 120 words."


def _select_one(cand: dict, sealed: dict, copies) -> list[dict]:
    """The production expansion selector, one gsm8k slot, the sealed row indexed (Neon rules) and its id and key
    banned (monkeypatch ``mw.EXPANSION`` first)."""
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "test_mixed_680.jsonl", [sealed])
    return mw.build_expansion(
        [cand], [], index=index, dedup=E.NearDupIndex(), banned_ids={sealed["id"]},
        banned_keys={mw.content_key(sealed)}, copies=copies, seed="s", num_shards=1,
    )[0]  # fmt: skip


def test_a_short_sealed_equation_wrapped_in_a_candidate_is_a_copy(monkeypatch):
    """Finding 1's probe: the sealed row "Solve 3x + 5 = 26." and a GSM8K candidate "For homework: Solve 3x + 5 = 26.
    Show working." (both gold 7). The stem is under the ten-word shingle cutoff, the wrapper defeats stem equality and
    the equation is under the 30-character substring cutoff, so the candidate was selected and the final audit found
    no copy. Now the intact expression inside the wrapper is a ``span`` copy: never selected, and both the training
    audit and ``check_merged`` (the independent freeze check) flag it, either way round."""
    sealed = _math("test-gsm8k-eq", "gsm8k", EQUATION, "7")
    cand = _math("gsm8k-train-00044", "gsm8k", WRAPPED_EQUATION, "7")
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "test_mixed_680.jsonl", [sealed])
    assert mw.train_hits(index, cand) == ([], [])  # the Neon rules miss it
    monkeypatch.setattr(mw, "EXPANSION", (mw.Slice("gsm8k", "gsm8k_train", "gsm8k", 1, 1),))
    assert [r["id"] for r in _select_one(cand, sealed, mw.NearCopyIndex())] == [cand["id"]]  # unscreened
    with pytest.raises(SystemExit, match=r"only 0/1 prompts pass.*'near_copy_eval': 1") as e:
        _select_one(cand, sealed, mw.eval_near_copy_index([sealed]))
    assert f"'copy_of': '{sealed['id']}', 'rule': 'span'" in str(e.value)
    copies = mw.training_near_copies([_trace(cand)], mw.eval_near_copy_index([sealed]))
    assert copies == ([(sealed["id"], cand["id"], "span")], [])
    assert mw.task_span(sealed) == [("3x", "+", "5", "=", "26")]  # the complete expression, operators kept
    merged = prep.check_merged([_trace(cand)], index, {sealed["id"]}, {}, near_copies=prep.near_copy_screen([sealed]))
    assert merged["hit_rows"] == [{"id": cand["id"], "domain": "gsm8k", "rule": "near_copy_span",
                                   "benchmark": sealed["id"]}] and not merged["pass"]  # fmt: skip
    # either way round: a short training equation inside a longer sealed question, and under a numbered title
    rev = mw.training_near_copies([_math("t-short", "gsm8k", EQUATION)], mw.eval_near_copy_index([cand]))
    assert rev == ([(cand["id"], "t-short", "span")], [])
    titled = _math("t-titled", "gsm8k", f"Exercise 9. {EQUATION}")
    assert mw.training_near_copies([titled], mw.eval_near_copy_index([sealed]))[0] == [
        (sealed["id"], "t-titled", "exact")
    ]  # title stripped
    minus = _math("t-minus", "gsm8k", "Solve 3x - 5 = 26.")  # the same words, another operator: never a copy
    assert mw.training_near_copies([minus], mw.eval_near_copy_index([sealed])) == ([], [(sealed["id"], "t-minus",
                                                                                         "exact")])  # fmt: skip


@pytest.mark.parametrize(
    ("sealed", "train"),
    [
        (EQUATION, "For homework: Solve 3x + 5 = 29. Show working."),  # another number
        (EQUATION, "For homework: Solve 2x + 7 = 19. Show working."),  # the same wrapper and verb only
        (EQUATION, "Solve 3x + 5 = 260."),  # 26 is no token of 260
        (EQUATION, "Please solve 3x + 5 = 26 - x for x."),  # the expression goes on
        (EQUATION, "Now solve 10 - 3x + 5 = 26 instead."),  # another expression around it
        ("What is the capital of France?", "Quiz: What is the capital of France? Answer briefly."),  # no expression
        ("Compute 2 + 3.", "Compute 2 + 3 + 7, then halve it."),  # a longer sum is another task
    ],
)
def test_a_short_span_needs_identifying_content_and_whole_tokens(sealed, train):
    """Finding 1's negative controls: a short span is a copy only when the whole expression, its operators and its
    numbers stand intact in the other text; a shared wrapper, verb or generic short question is not one."""
    index = mw.eval_near_copy_index([_math("e", "gsm8k", sealed)])
    assert mw.training_near_copies([_math("t", "gsm8k", train)], index)[0] == []


def test_wrapper_numbers_do_not_downgrade_a_copied_question():
    """Finding 2's probe: a sealed row "Question 1. <question> <instruction A>" and a general row "Exercise 9.
    <question> <instruction B>". The shingles matched, but the distinctive numbers of the WHOLE prompts (1 vs 9)
    made the pair only ambiguous, so the build published and the freeze passed. Now the numbers of the matched task
    span (``three``, ``two``) decide: a copy, in the training audit, between sealed splits and in ``check_merged``.
    A number changed inside the span stays ambiguous (decision A), as do other expressions after shared wording."""
    sealed = _ifeval("ifeval-q1", f"Question 1. {CORNERS} {WORDS_120}", ["length_constraints:number_words"],
                     [{"relation": "at least", "num_words": 120}])  # fmt: skip
    general = {"id": "tulu3-oa-9", "domain": "gen_chat", "source": "oa", "prompt": f"Exercise 9. {CORNERS} {QUOTES}",
               "messages": [{"role": "user", "content": f"Exercise 9. {CORNERS} {QUOTES}"}]}  # fmt: skip
    stems = [mw.near_copy_key(sealed), mw.text_near_copy_keys(general)[0]]
    # the titles are stripped and the spelled-out numbers read as digits: no wrapper number is left to compare
    assert [k[1] for k in stems] == [Counter({"3": 1, "2": 1})] * 2
    assert mw.training_near_copies([general], mw.eval_near_copy_index([sealed])) == (
        [("ifeval-q1", "tulu3-oa-9", "exact")], [])  # fmt: skip
    test = _ifeval("ifeval-q9", f"Exercise 9. {CORNERS} {QUOTES}", ["startend:quotation"], [{}])
    ov, _, detail = mw.near_copy_checks({"cal": [sealed], "dev": [], "test": [test]}, {})
    assert ov["near_copy:cal&test"] == 1 and detail["ambiguous"] == {}
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "test_mixed_680.jsonl", [sealed])
    merged = prep.check_merged([general], index, {sealed["id"]}, {}, near_copies=prep.near_copy_screen([sealed]))
    assert [(h["id"], h["rule"], h["benchmark"]) for h in merged["hit_rows"]] == [
        ("tulu3-oa-9", "near_copy_exact", "ifeval-q1")]  # fmt: skip
    # a number changed inside the matched span: two tasks, listed for review, never a copy
    longer = f"{CORNERS[:-1]} in total when they are all drawn on one sheet of paper?"
    a = _ifeval("ifeval-a", f"Question 1. {longer}", [], [])
    b = {**general, "id": "tulu3-oa-10", "prompt": f"Exercise 9. {longer.replace('two', 'five')}", "messages": []}
    assert mw.training_near_copies([b], mw.eval_near_copy_index([a])) == ([], [("ifeval-a", "tulu3-oa-10",
                                                                              "shingles")])  # fmt: skip
    assert merged["near_copy_ambiguous"] == []
    amb = prep.check_merged([b], E.DecontamIndex(), set(), {}, near_copies=prep.near_copy_screen([a]))
    assert amb["pass"] and amb["near_copy_ambiguous"] == [{"eval_id": "ifeval-a", "training_id": "tulu3-oa-10",
                                                           "rule": "shingles"}]  # fmt: skip


def test_the_freeze_check_finds_both_copies_on_its_own(stage4, tmp_path):
    """Findings 1 and 2 at the Stage-4+ freeze: ``--check_merged`` alone (not the builder) flags a general row copying
    a sealed equation inside a wrapper and one copying a sealed question under another numbered title."""
    c = stage4
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "good.jsonl"))
    el = tmp_path / "elastic"
    shutil.copytree(c.world["el"], el)
    _w(el / "test_probe_2.jsonl", [_math("probe-eq", "gsm8k", EQUATION, "7"),
                                   _math("probe-q", "gsm8k", f"Question 1. {CORNERS} Explain.", "18")])  # fmt: skip
    planted = [{"id": f"tulu3-oa-{90 + i}", "domain": "gen_chat", "source": "oa",
                "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "a"}]}
               for i, text in enumerate((WRAPPED_EQUATION, f"Exercise 9. {CORNERS} Show work."))]  # fmt: skip
    _w(tmp_path / "all.jsonl", [*_rows_of(tmp_path / "good.jsonl"), *planted])
    res = _check(c, tmp_path / "all.jsonl", extra=["--elastic_dir", str(el)])
    near = {(h["id"], h["rule"], h["benchmark"]) for h in res["hit_rows"] if h["rule"].startswith("near_copy")}
    assert near == {("tulu3-oa-90", "near_copy_span", "probe-eq"), ("tulu3-oa-91", "near_copy_shingles", "probe-q")}
    assert not res["pass"]
    clean = _check(c, tmp_path / "good.jsonl", extra=["--elastic_dir", str(el)])  # the intended corpus: no copy
    assert not [h for h in clean["hit_rows"] if h["rule"].startswith("near_copy")]


def _set_b_program(seed: int, avoid: set[str]) -> dict:
    with PX.SafeExecutor(mode="strict", timeout_s=2.0) as ex:
        return E.generate_proc("eval_probe", 1, seed, ex, avoid_codes=avoid)[0]


def test_a_stage1_pool_program_of_set_b_fails_the_build_closed(tmp_path, monkeypatch):
    """Finding 5's probe: before Stage-1 is sealed, one train-pool member gets a valid medium set-B program while
    keeping its set-A labels. Its file digest is authentic (decision B), and before the build published with
    ``proc_train_not_set_A`` 0. Now the code-level medium / set-A check of the authenticated pool fails the build
    closed and names the id (decision C); no row is dropped."""
    planted = {}

    def plant(el: Path) -> None:
        def swap(rows):
            row = rows[45]  # in no teacher mix: no Stage-3 trace trained on it
            prog = _set_b_program(7, {E.norm_code(r["code"]) for r in rows})
            planted["id"] = row["id"]
            rows[45] = {**row, **{k: prog[k] for k in ("code", "call", "answer", "prompt")}}
            if "messages" in row:
                rows[45]["messages"] = [{"role": "user", "content": prog["prompt"]}]
            return rows

        _rewrite(el / "train_proc_pool.jsonl", swap)

    w = build_world(tmp_path / "w", monkeypatch, edit_stage1=plant)
    with pytest.raises(SystemExit, match="OVERLAP CHECK FAILED") as e:
        mw.main([*w["argv"], "--out_dir", str(tmp_path / "o"), "--allow_missing", "gpqa"])
    assert "'proc_train_pool_not_med_A': 1" in str(e.value) and planted["id"] in str(e.value)
    assert not (tmp_path / "o" / "manifest_mixed.json").exists()
    diag = json.loads((tmp_path / "o" / mw.DECONTAM_FAILURE).read_text())
    assert diag["failed_checks"]["proc_train_pool_not_med_A"] == 1
    assert diag["procedural_composition"] == {"proc_train_pool_not_med_A": [planted["id"]],
                                              "proc_med_eval_not_med_B": []}  # fmt: skip


def test_reused_medium_eval_programs_are_verified_from_their_code(world):
    """Finding 5, the eval side: every proc_med row of the mixed splits (reused dev_proc_32 / test_proc_128 rows and
    fresh ones) must be a medium set-B program by its code; one carrying a set-A program under set-B labels fails."""
    pool = [json.loads(x) for x in (world["el"] / "train_proc_pool.jsonl").read_text().splitlines()]
    splits = {s: _split(world, s) for s in mw.SPLITS}
    assert mw.proc_pool_composition_failures(pool, splits) == {"proc_train_pool_not_med_A": [],
                                                               "proc_med_eval_not_med_B": []}  # fmt: skip
    assert world["result"]["manifest"]["overlaps"]["proc_med_eval_not_med_B"] == 0
    reused = next(r for r in splits["test"] if r["family"] == "proc_med")
    set_a = pool[50]
    bad = {**reused, **{k: set_a[k] for k in ("code", "call", "answer", "prompt")}}  # set-B labels kept
    tampered = {**splits, "test": [bad if r["id"] == reused["id"] else r for r in splits["test"]]}
    assert mw.proc_pool_composition_failures(pool, tampered)["proc_med_eval_not_med_B"] == [reused["id"]]


# --- confirm of re-review 3 A (astra-confirm-mixed-rereview3-a.md): findings 1-5 and the notation probes -------------
QUIZ_EQUATION = f"Quiz: {EQUATION}"
PREAMBLE = "Read the following practice problem"
TIMES = "How many edges do four squares and three pentagons have, times {}?"  # its own question


def _general(rid: str, text: str) -> dict:
    return {"id": rid, "domain": "gen_chat", "source": "oa", "prompt": text,
            "messages": [{"role": "user", "content": text}]}  # fmt: skip


def _merged_near(rows: list[dict], sealed: list[dict]) -> dict:
    """``check_merged`` (the independent freeze check) of ``rows`` with ``sealed`` indexed and near-copy screened."""
    index = E.DecontamIndex()
    prep.index_mixed_rows(index, "test_mixed_680.jsonl", sealed)
    return prep.check_merged(rows, index, {r["id"] for r in sealed}, {}, near_copies=prep.near_copy_screen(sealed))


def test_an_equation_under_two_titles_is_a_copy_before_selection_and_at_freeze(monkeypatch):
    """Confirm finding 1: only ``Quiz:`` added before the sealed ``Solve 3x + 5 = 26.``, the candidate ``For homework:
    Solve 3x + 5 = 26. Show working.`` (both gold 7). The span held the surrounding prose, so neither whole run stood
    in the other: the candidate was selected, the audit found no copy and the freeze passed. Now the complete
    expression on each side is compared: dropped before selection, a ``span`` copy in the training audit and a hard
    hit at ``check_merged``, either way round."""
    sealed = _math("test-gsm8k-quiz", "gsm8k", QUIZ_EQUATION, "7")
    cand = _math("gsm8k-train-00044", "gsm8k", WRAPPED_EQUATION, "7")
    assert mw.task_span(sealed) == mw.task_span(cand) == [("3x", "+", "5", "=", "26")]
    monkeypatch.setattr(mw, "EXPANSION", (mw.Slice("gsm8k", "gsm8k_train", "gsm8k", 1, 1),))
    with pytest.raises(SystemExit, match=r"only 0/1 prompts pass.*'near_copy_eval': 1") as e:
        _select_one(cand, sealed, mw.eval_near_copy_index([sealed]))
    assert f"'copy_of': '{sealed['id']}', 'rule': 'span'" in str(e.value)
    assert mw.training_near_copies([_trace(cand)], mw.eval_near_copy_index([sealed])) == (
        [(sealed["id"], cand["id"], "span")], [])  # fmt: skip
    merged = _merged_near([_trace(cand)], [sealed])
    assert [(h["id"], h["rule"], h["benchmark"]) for h in merged["hit_rows"]] == [
        (cand["id"], "near_copy_span", sealed["id"])] and not merged["pass"]  # fmt: skip
    reverse = mw.training_near_copies([_math("t-quiz", "gsm8k", QUIZ_EQUATION)], mw.eval_near_copy_index([cand]))
    assert reverse == ([(cand["id"], "t-quiz", "span")], [])


@pytest.mark.parametrize(
    "train",
    [
        "For homework: Solve 3x + 5 = 29. Show working.",  # another number
        "For homework: Solve 3x + 5 = 260. Show working.",  # 26 is no token of 260
        "For homework: Solve 3x + 5 = 26 - x. Show working.",  # the expression goes on
        "For homework: Solve 10 - 3x + 5 = 26. Show working.",  # another expression around it
        "For homework: Solve 2(3x + 5) = 26. Show working.",  # grouped under a factor: not redundant parentheses
        "For homework: Solve 3x - 5 = 26. Show working.",  # another operator
    ],
)
def test_a_titled_equation_is_no_copy_of_another_expression(train):
    """Confirm finding 1's negative controls under the two titles: comparing complete expressions keeps their
    mathematical boundaries, so a changed number, a continued or embedded expression or another operator is no copy
    (nor is ``2 + 3`` inside ``2 + 3 + 7``, below the identifying size anyway)."""
    index = mw.eval_near_copy_index([_math("e", "gsm8k", QUIZ_EQUATION)])
    assert mw.training_near_copies([_math("t", "gsm8k", train)], index)[0] == []
    short = mw.eval_near_copy_index([_math("e2", "gsm8k", "Quiz: Compute 2 + 3 + 7.")])
    assert mw.training_near_copies([_math("t", "gsm8k", "For homework: compute 2 + 3. Show working.")], short)[0] == []


def test_minus_and_plus_stay_ambiguous():
    """``3x - 5`` against ``3x + 5`` with the same words: an ``exact`` stem match whose operators differ stays
    ambiguous (decision A: dropped as an expansion candidate, listed for review when retained), never a copy."""
    index = mw.eval_near_copy_index([_math("e", "gsm8k", "Quiz: Solve 3x + 5 = 26.")])
    assert mw.training_near_copies([_math("t", "gsm8k", "Quiz: Solve 3x - 5 = 26.")], index) == ([], [("e", "t",
                                                                                                    "exact")])  # fmt: skip


@pytest.mark.parametrize(("ours", "theirs"), [("Question 1.", "Exercise 9."), ("Problem 3:", "Q4)"),
                                              ("Question 12)", "Task 7:")])  # fmt: skip
def test_a_titled_question_after_a_shared_preamble_is_a_copy(ours, theirs):
    """Confirm finding 2: the same five words before both numbered titles made a shared shingle before them, so the
    matched span took in 1 and 9 and the pair was only ambiguous: the build and the freeze kept the general row.
    Identifiable numbered titles are now stripped wherever they stand: a hard copy in the training audit, between
    sealed splits and at ``check_merged``."""
    sealed = _ifeval("ifeval-q1", f"{PREAMBLE} {ours} {CORNERS} {WORDS_120}", ["length_constraints:number_words"],
                     [{"relation": "at least", "num_words": 120}])  # fmt: skip
    general = _general("tulu3-oa-9", f"{PREAMBLE} {theirs} {CORNERS} {QUOTES}")
    assert mw.task_stem(sealed) == mw.text_near_copy_keys(general)[0][0]  # the titles are gone, nothing else
    assert mw.training_near_copies([general], mw.eval_near_copy_index([sealed])) == (
        [("ifeval-q1", "tulu3-oa-9", "exact")], [])  # fmt: skip
    test = _ifeval("ifeval-q9", f"{PREAMBLE} {theirs} {CORNERS} {QUOTES}", ["startend:quotation"], [{}])
    ov, _, detail = mw.near_copy_checks({"cal": [sealed], "dev": [], "test": [test]}, {})
    assert ov["near_copy:cal&test"] == 1 and detail["ambiguous"] == {}
    merged = _merged_near([general], [sealed])
    assert [(h["id"], h["rule"], h["benchmark"]) for h in merged["hit_rows"]] == [
        ("tulu3-oa-9", "near_copy_exact", "ifeval-q1")] and not merged["pass"]  # fmt: skip


def test_the_stage1_proc_pool_is_checked_by_its_role_not_its_label(world):
    """Confirm finding 3, the check: a ``train_proc_pool.jsonl`` row labelled ``crux`` or without a domain was skipped
    by the medium set-A check, while freeze membership takes every row of the file as procedural. Every row of the
    file is now checked: a missing or other domain fails its id even when its program is a valid medium set-A one."""
    pool = [json.loads(x) for x in (world["el"] / "train_proc_pool.jsonl").read_text().splitlines()]
    splits = {s: _split(world, s) for s in mw.SPLITS}
    unlabelled = {k: v for k, v in pool[3].items() if k != "domain"}
    tampered = [pool[0], {**pool[1], "domain": "crux"}, unlabelled, *pool[4:]]
    assert not E.proc_band_problems(pool[1], "med", "A") and not E.proc_band_problems(unlabelled, "med", "A")
    assert mw.proc_pool_composition_failures(tampered, splits)["proc_train_pool_not_med_A"] == [pool[1]["id"],
                                                                                                pool[3]["id"]]  # fmt: skip


def test_a_set_b_pool_program_labelled_crux_fails_the_build_closed(tmp_path, monkeypatch):
    """Confirm finding 3's probe: the Set B injection of re-review 3 #5 with its Set A labels, and the pool row's
    domain changed to ``crux`` before sealing. The builder published with every overlap count 0. Now the row is
    checked by its role in the file and the build fails closed with its id (no row dropped)."""
    planted = {}

    def plant(el: Path) -> None:
        def swap(rows):
            row = rows[45]  # in no teacher mix
            prog = _set_b_program(7, {E.norm_code(r["code"]) for r in rows})
            planted["id"] = row["id"]
            rows[45] = {**row, **{k: prog[k] for k in ("code", "call", "answer", "prompt")}, "domain": "crux"}
            if "messages" in row:
                rows[45]["messages"] = [{"role": "user", "content": prog["prompt"]}]
            return rows

        _rewrite(el / "train_proc_pool.jsonl", swap)

    w = build_world(tmp_path / "w", monkeypatch, edit_stage1=plant)
    with pytest.raises(SystemExit, match="OVERLAP CHECK FAILED") as e:
        mw.main([*w["argv"], "--out_dir", str(tmp_path / "o"), "--allow_missing", "gpqa"])
    assert "'proc_train_pool_not_med_A': 1" in str(e.value) and planted["id"] in str(e.value)
    assert not (tmp_path / "o" / "manifest_mixed.json").exists()
    diag = json.loads((tmp_path / "o" / mw.DECONTAM_FAILURE).read_text())
    assert diag["procedural_composition"]["proc_train_pool_not_med_A"] == [planted["id"]]


def _older_build(world, dst: Path, edit) -> Path:
    """A copy of the fixture build with its docs edited by ``edit(docs)`` and its build id re-derived consistently (as
    an older builder wrote it); the expansion manifest's path."""
    shutil.copytree(world["out"], dst)
    docs = {n: json.loads((dst / n).read_text()) for n in BUILD_DOCS}
    edit(docs)
    m, mixed = docs["manifest_expansion.json"], docs["manifest_mixed.json"]
    files = {k: v["sha256"] for k, v in mixed["files"].items()}
    new = ev.mixed_build_id(files, m["seed"], m["num_shards"], {k: m.get(k) for k in ev.PLAN_KEYS},
                            m["input_digests"], cohort=mixed["varloop_cohort"])  # fmt: skip
    for n, doc in docs.items():
        doc["build_id"] = new
        (dst / n).write_text(json.dumps(doc, indent=1))
    return dst / mw.EXPANSION_MANIFEST


def _no_screening(docs):
    for plan in (docs["manifest_expansion.json"], docs["manifest_mixed.json"]["expansion"]):
        del plan["screening"]
    del docs["decontam_report_v2.json"]["screening"]
    for k in ("near_copy:training<-eval", "proc_train_pool_not_med_A", "proc_med_eval_not_med_B"):
        del docs["manifest_mixed.json"]["overlaps"][k]  # the checks an older builder did not run


def _older_policy(docs):
    for doc in (docs["manifest_expansion.json"], docs["manifest_mixed.json"]["expansion"],
                docs["decontam_report_v2.json"]):  # fmt: skip
        doc["screening"]["policy"] = "nc-r3"


def _dropped_check(docs):
    del docs["manifest_mixed.json"]["overlaps"]["proc_train_pool_not_med_A"]


OLDER = {"no_screening": (_no_screening, "screening None is not this code's"),
         "older_policy": (_older_policy, "screening .*'nc-r3'.* is not this code's"),
         "dropped_check": (_dropped_check, r"overlaps do not hold every check 0 .*proc_train_pool_not_med_A")}  # fmt: skip


@pytest.mark.parametrize("case", sorted(OLDER))
def test_an_older_complete_build_is_refused_at_generation(world, tmp_path, monkeypatch, case):
    """Confirm finding 4, generation: an internally consistent complete build without the screening revision (or of
    an older one, or without one of its checks' counts), its id re-derived, reached the tokenizer through the
    generation preflight. The build id now binds ``ev.MIXED_SCREENING_POLICY`` and its zero check counts, and the
    preflight (``load_quota_manifest``, ``generate_traces``) refuses any other build before the tokenizer."""
    edit, why = OLDER[case]
    manifest = _older_build(world, tmp_path / "b", edit)
    built = json.loads((world["out"] / mw.EXPANSION_MANIFEST).read_text())
    assert built["screening"] == {"policy": ev.MIXED_SCREENING_POLICY,
                                  "zero_checks": dict.fromkeys(ev.MIXED_ZERO_CHECKS, 0)}  # fmt: skip
    with pytest.raises(SystemExit, match=why):
        _quotas(tmp_path / "b")
    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=_no_tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    with pytest.raises(SystemExit, match=why):
        ev.cmd_generate(_gen_args(tmp_path / "b", manifest))


def test_an_older_complete_build_is_refused_at_freeze(stage4, tmp_path):
    """Confirm finding 4, freeze: the same older build is refused by ``merge_traces`` (``cmd_merge``) and by the
    independent ``--check_merged``, whose replay of an old corpus would otherwise rely on checks the build never ran."""
    c = stage4
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "good.jsonl"))  # the current build freezes
    manifest = _older_build(c.world, tmp_path / "b", _no_screening)
    with pytest.raises(SystemExit, match="screening None is not this code's"):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "old.jsonl", exp_manifest=manifest))
    res = _check(c, tmp_path / "good.jsonl", exp_manifest=manifest)
    assert not res["pass"] and any("screening None is not this code's" in p for p in res["problems"])


def test_a_changed_final_operand_is_ambiguous_not_a_copy(monkeypatch):
    """Confirm finding 5 (a false positive): the same spelled-out question ending ``times 2?`` and ``times 4?``. The multiplier lay past the last shared shingle, so the audit and the freeze check called
    it a hard copy and stopped the build. The matched task now runs through the end of its sentence and its ordered
    quantities and operators are compared: ambiguous, so an expansion candidate is dropped and a retained row is
    listed for review; the freeze passes."""
    sealed = _ifeval("ifeval-x2", f"Question 1. {TIMES.format(2)} {WORDS_120}", ["length_constraints:number_words"],
                     [{"relation": "at least", "num_words": 120}])  # fmt: skip
    general = _general("tulu3-oa-x4", f"Exercise 9. {TIMES.format(4)} {QUOTES}")
    assert mw.training_near_copies([general], mw.eval_near_copy_index([sealed])) == (
        [], [("ifeval-x2", "tulu3-oa-x4", "shingles")])  # fmt: skip
    merged = _merged_near([general], [sealed])
    assert merged["pass"] and merged["near_copy_ambiguous"] == [
        {"eval_id": "ifeval-x2", "training_id": "tulu3-oa-x4", "rule": "shingles"}]  # fmt: skip
    cand = _math("gsm8k-train-x4", "gsm8k", f"Exercise 9. {TIMES.format(4)}", "28")
    monkeypatch.setattr(mw, "EXPANSION", (mw.Slice("gsm8k", "gsm8k_train", "gsm8k", 1, 1),))
    with pytest.raises(SystemExit, match=r"only 0/1 prompts pass.*'near_copy_eval_ambiguous': 1"):
        _select_one(cand, sealed, mw.eval_near_copy_index([sealed]))
    # bounded confirm (af5bb3bf): a line wrap before the multiplier on both sides is a soft wrap, still ambiguous
    wrapped_sealed = _ifeval("ifeval-w2", f"Question 1. {TIMES.format(2).replace('times ', 'times' + chr(10))} "
                             f"{WORDS_120}", ["length_constraints:number_words"],
                             [{"relation": "at least", "num_words": 120}])  # fmt: skip
    wrapped = _general("tulu3-oa-w4", f"Exercise 9. {TIMES.format(4).replace('times ', 'times' + chr(10))} {QUOTES}")
    assert mw.training_near_copies([wrapped], mw.eval_near_copy_index([wrapped_sealed])) == (
        [], [("ifeval-w2", "tulu3-oa-w4", "shingles")])  # fmt: skip
    assert _merged_near([wrapped], [wrapped_sealed])["pass"]
    # NEON-ambiguous-classification.md: a lone line break is a soft wrap. An unpunctuated copied question with a
    # DIFFERENT instruction on its own next line is AMBIGUOUS (listed for the mandatory pre-GPU audit, caught per
    # Decision 1; an expansion candidate would be dropped); capitalized continuations of distinct tasks
    # (``after\nMay 2?`` / ``after\nJune 4?``) never give a false hard veto
    nl = chr(10)
    c20 = _ifeval("ifeval-c20", f"Question 1. {CORNERS[:-1]}{nl}Use 20 words.", ["length_constraints:number_words"],
                  [{"relation": "at least", "num_words": 120}])  # fmt: skip
    c50 = _general("tulu3-oa-c50", f"Exercise 9. {CORNERS[:-1].replace('three', '3').replace('two', '2')}{nl}"
                   "Answer in 50 words.")  # fmt: skip
    assert mw.training_near_copies([c50], mw.eval_near_copy_index([c20])) == (
        [], [("ifeval-c20", "tulu3-oa-c50", "shingles")])  # fmt: skip
    merged = _merged_near([c50], [c20])
    assert merged["pass"] and merged["near_copy_ambiguous"] == [
        {"eval_id": "ifeval-c20", "training_id": "tulu3-oa-c50", "rule": "shingles"}]  # fmt: skip
    # the same with the question mark before the break: a sentence boundary, a hard copy
    c20p = _ifeval("ifeval-c20p", f"Question 1. {CORNERS}{nl}Use 20 words.", ["length_constraints:number_words"],
                   [{"relation": "at least", "num_words": 120}])  # fmt: skip
    c50p = _general("tulu3-oa-c50p", f"Exercise 9. {CORNERS.replace('three', '3').replace('two', '2')}{nl}"
                    "Answer in 50 words.")  # fmt: skip
    assert mw.training_near_copies([c50p], mw.eval_near_copy_index([c20p]))[0] == [("ifeval-c20p", "tulu3-oa-c50p",
                                                                                    "shingles")]  # fmt: skip
    may = "How many tickets did the school sell for the spring concert after"  # 12 words: under the 13-gram rule
    s_may = _ifeval("ifeval-may", f"Question 1. {may}{nl}May 2? {WORDS_120}", ["length_constraints:number_words"],
                    [{"relation": "at least", "num_words": 120}])  # fmt: skip
    t_june = _general("tulu3-oa-june", f"Exercise 9. {may}{nl}June 4? {QUOTES}")
    assert mw.training_near_copies([t_june], mw.eval_near_copy_index([s_may]))[0] == []
    assert _merged_near([t_june], [s_may])["pass"]
    # the same multiplier, or spelled out (``times two?``): the same task, a copy
    for text in (TIMES.format(2), TIMES.format("two"), TIMES.format("2").replace("four", "4")):
        same = _general("tulu3-oa-x2", f"Exercise 9. {text} {QUOTES}")
        assert mw.training_near_copies([same], mw.eval_near_copy_index([sealed]))[0] == [("ifeval-x2", "tulu3-oa-x2",
                                                                                          "exact")]  # fmt: skip


NOTATION = [  # (sealed, training): the same task in another notation (only that), a copy
    ("Compute 12 \\cdot 7 + 5.", "For homework: compute 12 * 7 + 5. Show working."),
    ("Compute 12 \\times 7 + 5.", "For homework: compute 12 * 7 + 5. Show working."),
    ("Find 12 \\div 4 + 5.", "For homework: find 12 / 4 + 5. Show working."),
    ("Solve \\frac{x}{3} + 5 = 26.", "For homework: solve x/3 + 5 = 26. Show working."),
    ("Solve \\dfrac{x+1}{3} + 5 = 26.", "For homework: solve (x+1)/3 + 5 = 26. Show working."),
    (EQUATION, "For homework: **Solve 3x + 5 = 26.** Show working."),
    (EQUATION, "For homework: *Solve 3x + 5 = 26.* Show working."),
    (EQUATION, "For homework: __Solve 3x + 5 = 26.__ Show working."),  # a guard: "_" was never a token
    (EQUATION, "For homework: Solve 3 x + 5 = 26. Show working."),
    (EQUATION, "For homework: Solve (3x + 5) = 26. Show working."),
    (EQUATION, "For homework: Solve ((3x + 5 = 26)). Show working."),
    # bounded confirm (af5bb3bf): parentheses precedence makes redundant, a tab in "3<tab>x", "one" as an operand
    ("Quiz: Solve 3 * x + 5 = 26.", "For homework: Solve (3 * x) + 5 = 26. Show working."),
    ("Quiz: Solve 12 - 4 + 3 = x.", "For homework: Solve (12 - 4) + 3 = x. Show working."),
    ("Quiz: Solve 2 * 3 * 4 = x.", "For homework: Solve 2 * (3 * 4) = x. Show working."),
    (EQUATION, "For homework: Solve 3\tx + 5 = 26. Show working."),
    ("Quiz: Solve 3x + 1 = 22.", "For homework: Solve 3x + one = 22. Show working."),
    ("Quiz: Solve (-2) * 3 + x = 26.", "For homework: Solve -2 * 3 + x = 26. Show working."),  # same value
    # bounded confirm 3 (3cba3cd6): a signed exponent after ^ is the same value with or without its group
    ("Quiz: Solve 2 ^ (-3) + x = 26.", "For homework: Solve 2 ^ -3 + x = 26. Show working."),
    ("Quiz: Solve x * (-3) + 5 = 26.", "For homework: Solve x * -3 + 5 = 26. Show working."),
]
NOTATION_DISTINCT = [  # (sealed, training): another expression after normalization, never a copy
    ("Quiz: Compute 12 \\cdot 7 + 5.", "For homework: compute 12 + 7 + 5. Show working."),
    ("Quiz: Solve \\frac{x+1}{3} + 5 = 26.", "For homework: solve x + 1/3 + 5 = 26. Show working."),
    ("Quiz: Solve \\frac{x}{3} + 5 = 26.", "For homework: solve 3/x + 5 = 26. Show working."),
    (QUIZ_EQUATION, "For homework: Solve 2 * 3x + 5 = 26. Show working."),  # a star between operands multiplies
    (QUIZ_EQUATION, "For homework: Solve 2(3x + 5) = 26. Show working."),
    (QUIZ_EQUATION, "For homework: Solve 3 xy + 5 = 26. Show working."),  # no one-letter variable
    # precedence keeps a group that changes the value; "one" stays a different operand from 2
    ("Quiz: Solve 3 * x + 5 = 26.", "For homework: Solve 3 * (x + 5) = 26. Show working."),
    ("Quiz: Solve 12 - 4 - 3 = x.", "For homework: Solve 12 - (4 - 3) = x. Show working."),
    ("Quiz: Solve 12 / 4 / 2 = x.", "For homework: Solve 12 / (4 / 2) = x. Show working."),
    ("Quiz: Solve 2 ^ 3 ^ 2 = x.", "For homework: Solve (2 ^ 3) ^ 2 = x. Show working."),
    ("Quiz: Solve 3x + 2 = 22.", "For homework: Solve 3x + one = 22. Show working."),
    # bounded confirm 2 (55b45b42): a signed power base keeps its group, (-2)^2 = 4 is not -2^2 = -4
    ("Quiz: Solve (-2) ^ 2 + x = 26.", "For homework: Solve -2 ^ 2 + x = 26. Show working."),
    ("Quiz: Solve x + (-2) ^ 2 = 26.", "For homework: Solve x + -2 ^ 2 = 26. Show working."),
    ("Quiz: Solve 2 ^ (-3) ^ 2 + x = 26.", "For homework: Solve 2 ^ -3 ^ 2 + x = 26. Show working."),  # 2^9, 2^-9
    ("Quiz: Solve 2 ^ (-2 * 3) + x = 26.", "For homework: Solve 2 ^ -2 * 3 + x = 26. Show working."),
]


@pytest.mark.parametrize(("sealed", "train"), NOTATION)
def test_a_notation_variant_of_a_sealed_task_is_a_copy(sealed, train):
    """The confirm report's notation probes that both checks missed: LaTeX ``\\cdot`` / ``\\times`` / ``\\div`` /
    ``\\frac`` (grouping kept), Markdown emphasis around the copied task (no longer read as multiplication beside
    it), ``3 x`` for ``3x`` and redundant parentheses. Each is now a ``span`` copy in the training audit and at
    ``check_merged``."""
    eval_row, row = _math("e", "gsm8k", sealed), _math("t", "gsm8k", train)
    assert mw.training_near_copies([row], mw.eval_near_copy_index([eval_row])) == ([("e", "t", "span")], [])
    assert [h["rule"] for h in _merged_near([row], [eval_row])["hit_rows"]] == ["near_copy_span"]


@pytest.mark.parametrize(("sealed", "train"), NOTATION_DISTINCT)
def test_notation_normalization_merges_no_distinct_expressions(sealed, train):
    """The normalizations' negative controls: another operator, another grouping, a real multiplication star, a
    factor before parentheses or a two-letter name stays another expression."""
    index = mw.eval_near_copy_index([_math("e", "gsm8k", sealed)])
    assert mw.training_near_copies([_math("t", "gsm8k", train)], index)[0] == []


def test_spelled_out_numbers_make_a_candidate():
    """The confirm report's last probe: ``three`` and ``two`` written as ``3`` and ``2`` in the corners question shared
    no shingle, so neither check saw the pair. Number words (zero, two..twenty, the tens, hundred; not "one", mostly a
    pronoun) now read as digits before shingling: a copy in the audit and at ``check_merged``; another number stays
    ambiguous."""
    sealed = _ifeval("ifeval-q1", f"Question 1. {CORNERS} {WORDS_120}", ["length_constraints:number_words"],
                     [{"relation": "at least", "num_words": 120}])  # fmt: skip
    digits = _general("tulu3-oa-d", "Exercise 9. How many corners do 3 triangles and 2 rectangles have? Show work.")
    assert mw.training_near_copies([digits], mw.eval_near_copy_index([sealed])) == (
        [("ifeval-q1", "tulu3-oa-d", "shingles")], [])  # fmt: skip
    assert [h["rule"] for h in _merged_near([digits], [sealed])["hit_rows"]] == ["near_copy_shingles"]
    other = _general("tulu3-oa-5", "Exercise 9. How many corners do 3 triangles and 5 rectangles have? Show work.")
    assert mw.training_near_copies([other], mw.eval_near_copy_index([sealed])) == (
        [], [("ifeval-q1", "tulu3-oa-5", "shingles")])  # fmt: skip
    assert mw.near_copy_tokens("one of the twenty-two")[0] == ["one", "of", "the", "20", "-", "2"]
    assert mw.near_copy_tokens("3x + one = 22")[0] == ["3x", "+", "1", "=", "22"]  # an operand next to an operator
    assert mw.near_copy_tokens("line one\nline two")[1] == [False, False, False, False]  # a lone break is soft
    assert mw.near_copy_tokens("line one\n\nline two")[1] == [False, True, False, False]  # a blank line ends
    assert mw.near_copy_tokens("line one\nLine two")[1] == [False, False, False, False]  # a capital: still a wrap


def test_the_freeze_check_finds_the_confirm_probes_on_its_own(stage4, tmp_path):
    """Confirm findings 1, 2 and 5 through the real ``--check_merged``: general rows copying a sealed equation under
    another title and a titled question after a shared preamble are hard hits; the changed final operand is only
    listed for review."""
    c = stage4
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "good.jsonl"))
    el = tmp_path / "elastic"
    shutil.copytree(c.world["el"], el)
    _w(el / "test_probe_3.jsonl", [_math("probe-eq", "gsm8k", QUIZ_EQUATION, "7"),
                                   _math("probe-q", "gsm8k", f"{PREAMBLE} Question 1. {CORNERS} Explain.", "18"),
                                   _math("probe-x2", "gsm8k", f"Question 1. {TIMES.format(2)} Explain your reasoning.",
                                         "62")])  # fmt: skip
    planted = [{"id": f"tulu3-oa-{90 + i}", "domain": "gen_chat", "source": "oa",
                "messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "a"}]}
               for i, text in enumerate((WRAPPED_EQUATION, f"{PREAMBLE} Exercise 9. {CORNERS} Explain.",
                                         f"Exercise 9. {TIMES.format(4)} Show work."))]  # fmt: skip
    _w(tmp_path / "all.jsonl", [*_rows_of(tmp_path / "good.jsonl"), *planted])
    res = _check(c, tmp_path / "all.jsonl", extra=["--elastic_dir", str(el)])
    near = {(h["id"], h["rule"], h["benchmark"]) for h in res["hit_rows"] if h["rule"].startswith("near_copy")}
    assert near == {("tulu3-oa-90", "near_copy_span", "probe-eq"), ("tulu3-oa-91", "near_copy_exact", "probe-q")}
    assert {"eval_id": "probe-x2", "training_id": "tulu3-oa-92", "rule": "shingles"} in res["near_copy_ambiguous"]
    assert not res["pass"]


# --- re-review 3 finding 8: an incomplete expansion manifest is never a prep run's -----------------------------------
class _TokenizerLoaded(Exception):
    pass


def _no_tokenizer(*a, **k):
    raise _TokenizerLoaded


def _gen_args(build: Path, manifest: Path | None) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        data=str(build / mw.EXPANSION_FILE), limit=None, quota_manifest=str(manifest) if manifest else None,
        num_shards=2, shard_idx=0, target_verified=285, partial_target=False, arms="mini:3", out=str(build / "t"),
        shard_name=None,
    )  # fmt: skip


def _probe_manifest(build: Path, *, name: str = mw.EXPANSION_MANIFEST, kind: bool = True) -> Path:
    """The reviewer's specimen: ``build_id`` and ``eval_splits`` removed, shard 0's GSM8K quota set to 0, written
    as ``name`` beside the build (``kind`` kept or dropped)."""
    m = json.loads((build / mw.EXPANSION_MANIFEST).read_text())
    for k in ("build_id", "eval_splits", *(() if kind else ("kind",))):
        m.pop(k)
    m["verified_quotas"]["per_shard"][0]["gsm8k_train"] = 0
    path = build / name
    path.write_text(json.dumps(m, indent=1))
    return path


@pytest.mark.parametrize("mark", ["file_name", "kind", "prompt_sources", "no_manifest"])
def test_an_incomplete_expansion_manifest_is_refused_before_the_tokenizer(world, tmp_path, monkeypatch, mark):
    """Finding 8's probe: with ``build_id`` and ``eval_splits`` removed (kind and the reserved name kept) and shard 0's
    GSM8K quota 0, ``generate_traces`` read it as a prep run's manifest and reached tokenizer loading. Now any mark of
    an expansion run (the file name, ``kind``, or the prompts' reserved expansion sources) holds it to the full build
    validation, refused before any model or tokenizer loads. The intact build still reaches the tokenizer."""
    build = tmp_path / "b"
    shutil.copytree(world["out"], build)
    fake = types.ModuleType("transformers")
    fake.AutoTokenizer = types.SimpleNamespace(from_pretrained=_no_tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", fake)
    with pytest.raises(_TokenizerLoaded):  # the control: the complete build passes the CPU preflight
        ev.cmd_generate(_gen_args(build, build / mw.EXPANSION_MANIFEST))
    manifest = {
        "file_name": lambda: _probe_manifest(build, kind=False),
        "kind": lambda: _probe_manifest(build, name="quotas.json"),
        "prompt_sources": lambda: _probe_manifest(build, name="quotas.json", kind=False),
        "no_manifest": lambda: None,
    }[mark]()
    want = {"file_name": "not bound to one complete mixed build", "kind": "not bound to one complete mixed build",
            "prompt_sources": "need their mixed build's expansion manifest",
            "no_manifest": "need --quota_manifest"}[mark]  # fmt: skip
    with pytest.raises(SystemExit, match=want):
        ev.cmd_generate(_gen_args(build, manifest))
    assert ev.is_expansion_manifest(str(build / mw.EXPANSION_MANIFEST), {})  # the reserved name alone


def test_the_job_preflight_refuses_an_incomplete_expansion_manifest(world, tmp_path):
    """Finding 8, the job: the sbatch preflight on the specimen stopped on a KeyError of its print statement. It now
    loads the build first and stops with the reason; the complete build prints its id and shard quotas."""
    import subprocess  # noqa: PLC0415

    job = Path(__file__).resolve().parents[2] / "research" / "elastic_loop" / "jobs" / "halo-el-gen-expansion.sbatch"
    script = next(s for s in re.findall(r'\$PY -c "(.*?)"\n', job.read_text(), re.S) if "load_quota_manifest" in s)
    build = tmp_path / "b"
    shutil.copytree(world["out"], build)

    def run() -> subprocess.CompletedProcess:
        code = script
        for var, value in (("$MANIFEST", build / mw.EXPANSION_MANIFEST), ("$PROMPTS", build / mw.EXPANSION_FILE),
                           ("$NSHARDS", 2), ("$SHARD", 0)):  # fmt: skip
            code = code.replace(var, str(value))
        root = BENCH_DIR.parents[1]
        env = {**os.environ, "PYTHONPATH": str(root)}
        return subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True)

    ok = run()
    assert ok.returncode == 0 and ok.stdout.startswith("build "), ok.stderr
    _probe_manifest(build)
    bad = run()
    assert bad.returncode != 0 and "KeyError" not in bad.stderr
    assert "not the expansion manifest of a mixed build (no build_id)" in bad.stderr


def test_jsonl_readers_keep_a_u2028_prompt(tmp_path):
    """The builder's UTF-8 writer leaves U+2028 literal inside a string; every JSONL reader of a build (the byte
    reader of generation and merge, the snapshot reader) splits on b"\\n" only."""
    rows = [{"id": "a", "prompt": "line one line two end"}, {"id": "b", "prompt": "plain"}]
    path = tmp_path / "p.jsonl"
    prep.write_jsonl(path, rows)
    blob = path.read_bytes()
    assert " ".encode() in blob and len(blob.decode().splitlines()) == 4  # what the old reader split on
    assert ev._jsonl_rows(blob) == rows
    assert prep.read_rows_file(str(path)) == rows


def test_a_quota_edited_in_both_manifests_is_refused(world, tmp_path):
    """The reviewer's probe: one source's quota lowered consistently in both manifests (by source and per shard),
    the build id and report untouched; and the same with the build id re-derived. The job's pre-flight and
    generate_traces check the plan against the expansion plan itself, and the build id binds the plan."""
    for rederive in (False, True):
        a = tmp_path / f"a{rederive}"
        shutil.copytree(world["out"], a)
        docs = {n: json.loads((a / n).read_text()) for n in BUILD_DOCS}
        for plan in (docs["manifest_expansion.json"], docs["manifest_mixed.json"]["expansion"]):
            plan["verified_quotas"]["by_source"]["proc_easy_train"] -= 1
            plan["verified_quotas"]["per_shard"][1]["proc_easy_train"] -= 1
        if rederive:
            m = docs["manifest_expansion.json"]
            files = {k: v["sha256"] for k, v in docs["manifest_mixed.json"]["files"].items()}
            new = ev.mixed_build_id(files, m["seed"], 2, {k: m.get(k) for k in ev.PLAN_KEYS}, m["input_digests"])
            for doc in docs.values():
                doc["build_id"] = new
        for n, doc in docs.items():
            (a / n).write_text(json.dumps(doc))
        with pytest.raises(SystemExit, match="verified_quotas .* is not the expansion plan's") as e:
            _quotas(a)
        assert rederive or "the build id is not the one" in str(e.value)
        args = types.SimpleNamespace(
            data=str(a / mw.EXPANSION_FILE), limit=None, quota_manifest=str(a / "manifest_expansion.json"),
            num_shards=2, shard_idx=1, target_verified=285, partial_target=False,
        )  # fmt: skip
        with pytest.raises(SystemExit, match="not the expansion plan's"):
            ev.cmd_generate(args)


def test_the_build_id_binds_the_plan_and_input_digests(world, tmp_path):
    out = world["out"]
    exp = json.loads((out / "manifest_expansion.json").read_text())
    mixed = json.loads((out / "manifest_mixed.json").read_text())
    digests = exp["input_digests"]
    assert digests == mixed["input_digests"]
    assert digests["s3_traces"] == prep.file_sha(world["el"] / "verified_traces_s3.jsonl")
    assert digests["general_manifest"] == prep.file_sha(world["gen"] / "manifest_general.json")
    pool_name = next(n for n in json.loads((world["gen"] / "manifest_general.json").read_text())["files"]
                     if n.startswith("train_general_prompts_"))  # fmt: skip
    assert digests["general_pool"] == prep.file_sha(world["gen"] / pool_name)
    assert {"stage1:train_math_pool.jsonl", "stage1:test_math_404.jsonl", "general:general_eval_ifeval_100.jsonl",
            "stage1:train_teacher_prompts_150.jsonl"} <= set(digests)  # fmt: skip
    files = {n: prep.file_sha(out / n) for n in DATA_FILES}
    plan = {k: exp[k] for k in ev.PLAN_KEYS}
    assert (
        exp["build_id"]
        == ev.mixed_build_id(files, mw.SEED, 2, plan, digests, cohort=mixed["varloop_cohort"])
        != ev.mixed_build_id(files, mw.SEED, 2, plan, digests)
        != ev.mixed_build_id(files, mw.SEED, 2)
    )
    assert exp["general_floor"] == ev.GENERAL_FLOOR and not ev.expansion_plan_problems(exp)
    # another Stage-3 digest recorded consistently in both manifests: the build id no longer derives
    a = tmp_path / "a"
    shutil.copytree(out, a)
    for n in ("manifest_expansion.json", "manifest_mixed.json"):
        doc = json.loads((a / n).read_text())
        doc["input_digests"]["s3_traces"] = "0" * 64
        (a / n).write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="the build id is not the one the build's files, seed, quota plan and input"):
        _quotas(a)


def test_the_expansion_plan_is_the_builders():
    assert {
        s.source: {"target_verified": s.target_verified, "pool": s.pool} for s in mw.EXPANSION
    } == ev.EXPANSION_PLAN
    assert mw.SHORTFALL_FLOOR == ev.EXPANSION_SHORTFALL_FLOOR
    assert ev.GENERAL_FLOOR == {"total": 250, "per_domain": 15, "per_source": 10, "gen_if": 60}  # + router plan Step 1


def test_a_preexpansion_baseline_shard_is_an_ordinary_input(stage4, tmp_path):
    """The ordinary-input guard matches the expansion shard names exactly: a non-expansion shard whose tag merely
    contains "expansion" merges; the generator's own ``verified_traces_expansion<N>.jsonl`` is still refused."""
    c = stage4
    rows = _rows_of(c.world["el"] / "verified_traces_s3.jsonl")[:3]
    base = _w(tmp_path / "verified_traces_preexpansion_baseline.jsonl", rows)
    assert ev.expansion_input_problems(str(base), rows, None) == []
    assert ev.expansion_input_problems(str(tmp_path / "verified_traces_expansion3.jsonl"), rows, None) == [
        "an expansion shard file"
    ]
    assert ev.expansion_input_problems(str(tmp_path / "verified_traces_expansion_x.jsonl"), rows, None) == []
    kw = {"quota_manifest": None, "s3_traces": None, "expansion_manifest": None, "expansion_shards": None,
          "p1_out": None, "shuffle_seed": None, "traces_files": str(base)}  # fmt: skip
    stats = ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "plain.jsonl", **kw))
    assert stats["rows"] == 3 and stats["corpus"] is None


def _general_copy(c, tmp_path: Path, drop: set[str]) -> list[str]:
    """Copies of the general shards (rows and journal) without the prompts ``drop``: a genuine shortfall."""
    out = []
    for path in c.gen_shards:
        p = Path(path)
        tag = p.name.removeprefix("verified_traces_").removesuffix(".jsonl")
        for name in (p.name, f"attempts_{tag}.jsonl", f"config_{tag}.json"):
            shutil.copy(p.parent / name, tmp_path / name)
        for name in (p.name, f"attempts_{tag}.jsonl"):
            _w(tmp_path / name, [r for r in _rows_of(tmp_path / name) if r["id"] not in drop])
        out.append(str(tmp_path / p.name))
    return out


def test_the_freeze_enforces_the_general_floor(stage4, tmp_path):
    """NEON-general-yield.md's final merge gate on the Stage-4+ freeze (with the mixed build), even with
    ``--allow_shortfall``: >= 250 general rows, >= 15 per domain, >= 60 gen_if, >= 10 per source. Before, zero general rows passed
    the shortfall-enabled merge."""
    c = stage4
    s3 = str(c.world["el"] / "verified_traces_s3.jsonl")
    tab = sorted(r["id"] for p in c.gen_shards for r in _rows_of(p) if r["source"] == "tab")
    pif = sorted(r["id"] for p in c.gen_shards for r in _rows_of(p) if r["source"] == "pif")
    for drop, want in (
        (set(tab[:1]), r"249 verified general rows, below the general floor 250"),
        (set(tab[:31]), r"general domains below the floor of 15 rows: \{'gen_structured': 9\}"),
        (set(tab[:31]), r"general sources below the floor of 10 rows: \{'tab': 9\}"),
        (set(pif[:1]), r"59 verified gen_if rows, below the gen_if floor 60"),  # NEON-adaptive-router-plan.md Step 1
    ):
        shards = _general_copy(c, tmp_path, drop)
        ns = _merge_ns(c, d=tmp_path, out=tmp_path / "f.jsonl", traces_files=",".join([s3, *shards]),
                       allow_shortfall=True)  # fmt: skip
        with pytest.raises(SystemExit, match=want):
            ev.cmd_merge(ns)
    ns = _merge_ns(c, d=tmp_path, out=tmp_path / "f.jsonl", traces_files=s3, allow_shortfall=True)
    with pytest.raises(SystemExit, match="0 verified general rows, below the general floor 250"):
        ev.cmd_merge(ns)
    assert not (tmp_path / "f.jsonl").exists()
    # the post-merge check of the freeze reports the same
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "all.jsonl", p1_out=None))
    rows = [r for r in _rows_of(tmp_path / "all.jsonl") if r["id"] != tab[0]]
    _w(tmp_path / "short.jsonl", rows)
    keep = c.gen_shards
    c.gen_shards = _general_copy(c, tmp_path, {tab[0]})
    try:
        res = _check(c, tmp_path / "short.jsonl", extra=("--allow_shortfall",))
    finally:
        c.gen_shards = keep
    assert not res["pass"] and any("below the general floor 250" in p for p in res["problems"]), res["problems"]
    assert ev.general_floor_problems([], {"tab": 40}) == [
        "0 verified general rows, below the general floor 250",
        "general domains below the floor of 15 rows: "
        "{'gen_if': 0, 'gen_knowledge': 0, 'gen_chat': 0, 'gen_structured': 0, 'gen_safety': 0}",
        "0 verified gen_if rows, below the gen_if floor 60",
        "general sources below the floor of 10 rows: {'tab': 0}",
    ]


def test_the_freeze_binds_the_stage3_and_general_inputs(stage4, tmp_path):
    """Merge opens the Stage-3 file and the general pool itself; with the mixed build both must be the inputs the
    build was reviewed against (its ``input_digests``, bound into its build id)."""
    c = stage4
    build = c.build
    s3 = c.world["el"] / "verified_traces_s3.jsonl"
    gm = c.world["gen"] / "manifest_general.json"
    assert ev.bound_input_problems(build, str(s3), str(gm)) == []
    other_s3 = _w(tmp_path / "verified_traces_s3.jsonl", [*_rows_of(s3), _trace(_math("s3-x", "math", "1+1?"))])
    Path(str(other_s3) + ".stats.json").write_text(json.dumps({"rows": len(c.world["s3"]) + 1,
                                                               "sha256": prep.file_sha(other_s3)}))  # fmt: skip
    assert [p.split(" ")[0] for p in ev.bound_input_problems(build, str(other_s3), str(gm))] == ["s3_traces"]
    traces = ",".join([str(other_s3), *c.gen_shards])
    with pytest.raises(SystemExit, match=r"Stage-4\+ inputs are not the reviewed build's: \[.s3_traces"):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl", traces_files=traces, s3_traces=str(other_s3)))
    gen = tmp_path / "general"
    shutil.copytree(c.world["gen"], gen)
    m = json.loads((gen / "manifest_general.json").read_text())
    (gen / "manifest_general.json").write_text(json.dumps({**m, "note": "another run"}))
    assert [p.split(" ")[0] for p in ev.bound_input_problems(build, str(s3), str(gen / "manifest_general.json"))] == [
        "general_manifest"
    ]
    with pytest.raises(SystemExit, match=r"not the reviewed build's: \[.general_manifest"):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl",
                               quota_manifest=str(gen / "manifest_general.json")))  # fmt: skip
    assert not (tmp_path / "x.jsonl").exists()


# --- the human-reviewed training exclusion list (NEON-mixed-decontam-decisions.md C) ----------------------------------
EXCLUDED_S3 = "s3-quote"  # a frozen Stage-3 trace quoting a reused test question
EXCLUDED_POOL = "mathtrain-07777"  # a never-trained math pool row whose question is a sealed MMLU-Pro test item
NO_LIST_FAILURE = {"content:test&train_math_pool.jsonl": 1, "training_decontam_hits": 3, "near_copy:training<-eval": 1}


def _plant_collisions(w: dict, held: dict, *, s3_id: str = EXCLUDED_S3) -> dict:
    """The real build's failure shape in world ``w``: Stage-3 decontam hits (a frozen trace, id ``s3_id``, quoting 14
    words of the reused test question ``held``) and ``content:test&train_math_pool.jsonl`` (a math pool row, in no
    teacher mix, whose question IS a sealed MMLU-Pro test item). The Stage-3 file, its .stats.json, the general run's
    dedup pin and the Stage-1 manifest are re-recorded, as a genuine freeze would have them."""
    el, gen = w["el"], w["gen"]
    quote = _trace({"id": s3_id, "domain": "math",
                    "prompt": "Consider " + " ".join(held["problem"].split()[2:16]) + " again."})  # fmt: skip
    _add_s3(w, [quote])
    mmlu = _rows_of(gen / "general_eval_mmlu_pro_100.jsonl")[0]
    twin = _math(EXCLUDED_POOL, "math", mmlu["question"], level="Level 2")
    _rewrite(el / "train_math_pool.jsonl", lambda rows: [*rows, twin])
    seal_stage1(el)
    return {"quote": quote, "mmlu_id": mmlu["id"]}


def _add_s3(w: dict, rows: list[dict]) -> None:
    """Append ``rows`` to world ``w``'s frozen Stage-3 file, re-recording its .stats.json and the general run's pin."""
    s3_path = w["el"] / "verified_traces_s3.jsonl"
    _rewrite(s3_path, lambda old: [*old, *rows])
    n = len(_rows_of(s3_path))
    Path(str(s3_path) + ".stats.json").write_text(json.dumps({"rows": n, "sha256": prep.file_sha(s3_path)}))
    report_path = w["gen"] / "decontam_report.json"
    report = json.loads(report_path.read_text())
    report["benchmarks"]["s3_traces"]["sha256"] = prep.file_sha(s3_path)
    report_path.write_text(json.dumps(report))


def _edit_general_pool(w: dict, fn) -> None:
    """Rewrite world ``w``'s general prompt pool (``fn(rows)``), re-recording its sha256 in the prep manifest."""
    gen = w["gen"]
    m = json.loads((gen / "manifest_general.json").read_text())
    name = next(n for n in m["files"] if n.startswith("train_general_prompts_"))
    _rewrite(gen / name, fn)
    m["files"][name]["sha256"] = prep.file_sha(gen / name)
    (gen / "manifest_general.json").write_text(json.dumps(m))
    w["pool"] = _rows_of(gen / name)


def _key_digests(row: dict) -> list[str]:
    """The text-free task digests a build pins per excluded row (``ev.task_key_digests``), derived here."""
    return sorted(hashlib.sha256(k.encode()).hexdigest() for k in ev.task_keys(row))


def _digests_of(rows: list[dict]) -> set[str]:
    return {d for r in rows for d in _key_digests(r)}


def _row(rid: str, source_set: str, **kw) -> dict:
    return {"id": rid, "source_set": source_set, "rules": ["content"], "matched": ["reviewed"],
            "justification": "reviewed", **kw}  # fmt: skip


DEFAULT_ROWS = [
    _row(EXCLUDED_S3, "s3_traces", rules=["ngram13", "near_copy_shingles"],
         matched=["math500", "elastic:test_math_404.jsonl", "mixed:test_mixed_680.jsonl"],
         justification="quotes a reused MATH-500 test question verbatim"),
    _row(EXCLUDED_POOL, "train_math_pool", matched=["general_eval_mmlu_pro_100.jsonl"],
         justification="its question is a sealed MMLU-Pro item"),
]  # fmt: skip


def _exclusions(path: Path, rows: list[dict] | None = None, **doc) -> Path:
    """A reviewed exclusion list naming both planted rows (or ``rows``), ``doc`` overriding its fields."""
    base = {
        "version": 1,
        "reviewed_by": "test seat",
        "decision": "research/elastic_loop/NEON-mixed-decontam-decisions.md",
    }
    path.write_text(json.dumps({**base, "rows": DEFAULT_ROWS if rows is None else rows, **doc}))
    return path


def _build(w: dict, out: Path, lst: Path | None = None) -> dict:
    return _main(w, out, *(["--training_exclusions", str(lst)] if lst is not None else []))


@pytest.fixture(scope="module")
def excluded(stage4, world, tmp_path_factory):
    """A world with both collisions: its build fails closed without a list (the failure diagnostic kept), then
    builds with a reviewed list naming the two rows; plus that build's generation output (stage4's teacher)."""
    root = tmp_path_factory.mktemp("excluded")
    with pytest.MonkeyPatch.context() as mp:
        w = build_world(root, mp)
        w["planted"] = _plant_collisions(w, _held_out(world))
        w["out"] = root / "out"
        argv = [*w["argv"], "--out_dir", str(w["out"]), "--allow_missing", "gpqa"]
        with pytest.raises(SystemExit, match="OVERLAP CHECK FAILED"):
            mw.main(argv)
        w["failure"] = json.loads((w["out"] / mw.DECONTAM_FAILURE).read_text())
        w["list"] = _exclusions(root / "training_exclusions.json")
        w["result"] = mw.main([*argv, "--training_exclusions", str(w["list"])])
        yield _stage4_inputs(w, root / "s4")


def _pin(w: dict) -> dict:
    return json.loads((w["out"] / "manifest_expansion.json").read_text())[ev.EXCLUSIONS_KEY]


def test_a_reviewed_exclusion_list_binds_the_build(excluded, world, tmp_path):
    """Without a list the build fails closed (decision C); with the reviewed list it builds: the excluded rows leave
    every training check, the list's bytes are published in the build, their sha256 joins the input digests, the pin
    (sha256, ids, counts, content digests) is in both manifests and the build id, the report records it text-free,
    and the sealed splits are the ones dealt without the collisions."""
    w = excluded.world
    assert w["failure"]["failed_checks"] == NO_LIST_FAILURE and w["failure"][ev.EXCLUSIONS_KEY] is None
    assert {(h["id"], h["source_set"]) for h in w["failure"]["training_decontam_hits"]} == {(EXCLUDED_S3, "s3_traces")}
    mixed, exp = w["result"]["manifest"], w["result"]["manifest_expansion"]
    sha = prep.file_sha(w["list"])
    ids = {"s3_traces": [EXCLUDED_S3], "general_pool": [], "train_math_pool": [EXCLUDED_POOL]}
    pin = mixed[ev.EXCLUSIONS_KEY]
    assert exp[ev.EXCLUSIONS_KEY] == pin and set(pin) == set(ev.EXCLUSION_PIN_KEYS)
    assert pin["file"] == ev.EXCLUSIONS_FILE and pin["sha256"] == sha and pin["ids"] == ids
    assert pin["counts"]["s3_traces"] == {"rows": len(w["s3"]) + 1, "excluded": 1, "kept": len(w["s3"])}
    assert pin["counts"]["train_math_pool"]["excluded"] == 1 and pin["counts"]["general_pool"]["excluded"] == 0
    pooled = next(r for r in _rows_of(w["el"] / "train_math_pool.jsonl") if r["id"] == EXCLUDED_POOL)
    assert pin["key_digests"] == {"s3_traces": {EXCLUDED_S3: _key_digests(w["planted"]["quote"])}, "general_pool": {},
                                  "train_math_pool": {EXCLUDED_POOL: _key_digests(pooled)}}  # fmt: skip
    assert ev.task_keys(pooled) == {f"text:{E.norm_text(pooled['problem'])}"}
    assert (w["out"] / ev.EXCLUSIONS_FILE).read_bytes() == w["list"].read_bytes()
    assert exp["input_digests"][ev.EXCLUSIONS_KEY] == mixed["input_digests"][ev.EXCLUSIONS_KEY] == sha
    files = {n: prep.file_sha(w["out"] / n) for n in DATA_FILES}
    bound = (files, mw.SEED, 2, {k: exp[k] for k in ev.PLAN_KEYS}, exp["input_digests"])
    assert (
        exp["build_id"]
        == ev.mixed_build_id(*bound, cohort=mixed["varloop_cohort"], exclusions=pin)
        != ev.mixed_build_id(*bound, cohort=mixed["varloop_cohort"])
    )
    assert mixed["overlaps"]["content:test&train_math_pool.jsonl"] == 0 and not ev.screening_problems(
        exp, mixed, json.loads((w["out"] / "decontam_report_v2.json").read_text())
    )
    assert EXCLUDED_POOL not in {r["id"] for r in _rows_of(w["out"] / mw.EXPANSION_FILE)}
    report_text = (w["out"] / "decontam_report_v2.json").read_text()
    report = json.loads(report_text)
    record = report[ev.EXCLUSIONS_KEY]
    assert {k: record[k] for k in ev.EXCLUSION_PIN_KEYS} == pin and record["path"] == str(w["list"])
    assert [r["id"] for r in record["rows"]] == [EXCLUDED_S3, EXCLUDED_POOL] and "justification" not in report_text
    assert report["training_audit"]["hits"] == 0
    assert report["training_audit"]["rows"] == len(w["s3"]) + len(w["pool"]) + 700  # the excluded row is not screened
    assert not (w["out"] / mw.DECONTAM_FAILURE).exists()
    for name in mw.SPLIT_FILES.values():  # the list changes what is checked, never what is dealt
        assert prep.file_sha(w["out"] / name) == prep.file_sha(world["out"] / name)
    # the pin is bound: dropped from both manifests and the report, the build no longer verifies
    a = tmp_path / "a"
    shutil.copytree(w["out"], a)
    for n in BUILD_DOCS:
        doc = json.loads((a / n).read_text())
        doc.pop(ev.EXCLUSIONS_KEY)
        (a / n).write_text(json.dumps(doc))
    with pytest.raises(SystemExit, match="evidence of a list .* in a build that pins none"):
        _quotas(a)


def test_without_a_list_the_build_id_derives_as_before(world):
    """No list (the flag omitted, or ``none``): no pin in the manifests or report, no snapshot, no input digest, and
    the build id is exactly the digest 717ee352 derived (no training_exclusions key in it)."""
    out = world["out"]
    exp, mixed = (json.loads((out / n).read_text()) for n in ("manifest_expansion.json", "manifest_mixed.json"))
    report = json.loads((out / "decontam_report_v2.json").read_text())
    assert ev.EXCLUSIONS_KEY not in exp and ev.EXCLUSIONS_KEY not in mixed and ev.EXCLUSIONS_KEY not in report
    assert ev.EXCLUSIONS_KEY not in exp["input_digests"] and not (out / ev.EXCLUSIONS_FILE).exists()
    files = {n: prep.file_sha(out / n) for n in DATA_FILES}
    plan = {k: exp[k] for k in ev.PLAN_KEYS}
    doc = {"files": files, "seed": mw.SEED, "num_shards": 2, "plan": plan, "inputs": exp["input_digests"],
           "varloop_cohort": mixed["varloop_cohort"]}  # fmt: skip
    before = hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]
    assert exp["build_id"] == before
    assert ev.mixed_build_id(files, mw.SEED, 2, plan, exp["input_digests"], cohort=mixed["varloop_cohort"],
                             exclusions=None) == before  # fmt: skip
    assert ev.read_training_exclusions(None) is None and ev.read_training_exclusions("none") is None


def test_an_omitted_flag_applies_no_list(excluded, tmp_path, monkeypatch):
    """Review finding 4: with a valid list at the reviewed list's checkout path and the flag omitted (or ``none``),
    the collision build still fails closed with the full diagnostic; only ``--training_exclusions <path>`` applies a
    list (the ``excluded`` build)."""
    w = excluded.world
    monkeypatch.setattr(ev, "TRAINING_EXCLUSIONS", w["list"])  # a list valid for this world, where the default was
    for extra in ((), ("--training_exclusions", "none")):
        out = tmp_path / f"o{len(extra)}"
        with pytest.raises(SystemExit, match="OVERLAP CHECK FAILED"):
            _main(w, out, *extra)
        failure = json.loads((out / mw.DECONTAM_FAILURE).read_text())
        assert failure["failed_checks"] == NO_LIST_FAILURE and failure[ev.EXCLUSIONS_KEY] is None
        assert not (out / "manifest_expansion.json").exists()
    assert ev.training_exclusions_path(None) is None and w["result"]["manifest"][ev.EXCLUSIONS_KEY]


def test_a_pool_exclusion_must_be_pool_only(excluded, world, tmp_path, monkeypatch):
    """Review finding 1: a ``train_math_pool`` exclusion whose id or normalized content is a raw Stage-3 trace or a
    teacher-mix prompt (trained, or offered to the teacher) is refused before anything is filtered; a pool-only one
    (``mathtrain-07777``, the ``excluded`` build) is applied and never enters the expansion."""
    w = build_world(tmp_path / "w", monkeypatch)
    _plant_collisions(w, _held_out(world))
    alias = _math("review-mix-alias", "gsm8k", w["mix"][5]["problem"], "7")  # a mix-only prompt under a new id
    _rewrite(w["el"] / "train_math_pool.jsonl", lambda rows: [*rows, alias])
    seal_stage1(w["el"])
    assert w["mix"][0]["id"] in {r["id"] for r in w["s3"]} and w["mix"][1]["id"] not in {r["id"] for r in w["s3"]}
    for rid, where in (
        (w["mix"][0]["id"], ["s3_traces", "train_teacher_prompts_150.jsonl"]),  # gsm8k-train-00000: trained
        (w["mix"][1]["id"], ["train_teacher_prompts_150.jsonl"]),  # gsm8k-train-00001: attempted only
        ("review-mix-alias", ["train_teacher_prompts_150.jsonl"]),  # by content
    ):
        lst = _exclusions(tmp_path / "l.json", [*DEFAULT_ROWS, _row(rid, "train_math_pool")])
        with pytest.raises(SystemExit, match="not pool-only.*" + re.escape(f"'{rid}': {where}")):
            _build(w, tmp_path / "o", lst)
        assert not (tmp_path / "o" / "manifest_expansion.json").exists()
    # the pool-only exclusion: applied, and absent from the finished expansion by id and content
    expansion = _rows_of(excluded.world["out"] / mw.EXPANSION_FILE)
    key = _pin(excluded.world)["key_digests"]["train_math_pool"][EXCLUDED_POOL]
    assert EXCLUDED_POOL not in {r["id"] for r in expansion} and not set(key) & _digests_of(expansion)


def test_excluded_content_never_returns_under_another_id(excluded, world, tmp_path, monkeypatch):
    """Review finding 2 (build): an excluded pool row's twin (another id, the same task) is never selected as an
    expansion prompt, and a general prompt sharing an excluded general row's content is refused for adjudication
    (the list is never extended silently); excluding both twins builds."""
    w = build_world(tmp_path / "w", monkeypatch)
    _plant_collisions(w, _held_out(world))
    twin = next(r for r in excluded.world["result"]["expansion"] if r["source"] == "gsm8k_train")  # selected normally
    alias = _math("review-pool-alias", "gsm8k", twin["problem"], "7")
    _rewrite(w["el"] / "train_math_pool.jsonl", lambda rows: [*rows, alias])
    seal_stage1(w["el"])
    pif0 = next(r for r in w["pool"] if r["id"] == "tulu3-pif-0")
    _edit_general_pool(w, lambda rows: [{**r, "prompt": pif0["prompt"], "messages": pif0["messages"]}
                                        if r["id"] == "tulu3-pif-1" else r for r in rows])  # fmt: skip
    one = [*DEFAULT_ROWS, _row("review-pool-alias", "train_math_pool"), _row("tulu3-pif-0", "general_pool")]
    # both general twins excluded: it builds, and the pool alias's twin is not selected (by id or content)
    built = _build(w, tmp_path / "o", _exclusions(tmp_path / "both.json", [*one, _row("tulu3-pif-1", "general_pool")]))
    ids = {r["id"] for r in built["expansion"]}
    assert twin["id"] not in ids and "review-pool-alias" not in ids
    assert not set(_key_digests(twin)) & _digests_of(built["expansion"])
    pin = built["manifest"][ev.EXCLUSIONS_KEY]
    assert pin["ids"]["general_pool"] == ["tulu3-pif-0", "tulu3-pif-1"]
    assert pin["counts"]["general_pool"]["kept"] == len(w["pool"]) - 2
    # one twin excluded: the other, still an active general prompt, is refused for adjudication
    with pytest.raises(SystemExit, match=re.escape("['tulu3-pif-1 (content of tulu3-pif-0)']")):
        _build(w, tmp_path / "o1", _exclusions(tmp_path / "one.json", one))
    assert not (tmp_path / "o1" / "manifest_expansion.json").exists()


def test_a_listed_id_resolves_to_exactly_one_raw_row(excluded, world, tmp_path, monkeypatch):
    """Review finding 3: two raw Stage-3 traces under the listed id (each quoting another held-out item) are refused
    before filtering; a pool repeating an id is refused by its loader (so no id-keyed dict hides a repeat). One row
    per id (the ``excluded`` build) applies; the freeze side: ``test_corpus_membership_refuses_exclusion_evasions``."""
    w = build_world(tmp_path / "w", monkeypatch)
    _plant_collisions(w, _held_out(world))
    other = max((r for r in _split(world, "test") if r["origin"] == "test_math_404.jsonl"), key=lambda r: r["id"])
    _add_s3(w, [_trace({"id": EXCLUDED_S3, "domain": "math",
                        "prompt": "Consider " + " ".join(other["problem"].split()[2:16]) + " again."})])  # fmt: skip
    with pytest.raises(SystemExit, match=re.escape("{'s3_traces': {'s3-quote': 2}}")):
        _build(w, tmp_path / "o", _exclusions(tmp_path / "l.json"))
    assert not (tmp_path / "o" / "manifest_expansion.json").exists()
    # the general pool loader: one row per id
    _edit_general_pool(w, lambda rows: [*rows, {**rows[0], "prompt": "another prompt", "messages": []}])
    with pytest.raises(SystemExit, match=r"1 repeated ids, e.g. \['tulu3-pif-0'\]"):
        ev.load_prompt_pool(str(w["gen"] / "manifest_general.json"))


def test_the_build_publishes_and_verifies_its_list_snapshot(excluded, world, tmp_path):
    """Review finding 5: the bytes read are published in the build; a moved build whose source list is gone is
    verified and applied from its own snapshot (merge needs no flag; a flag of the same bytes is accepted, another
    list or ``none`` refused); a missing, replaced or inconsistent snapshot, emptied report rows or counts, edited
    pinned ids or input digest, or a stray snapshot beside a build without a list are each refused."""
    w = excluded.world
    blob = w["list"].read_bytes()
    moved = tmp_path / "moved"
    shutil.copytree(w["out"], moved)
    hidden = w["list"].with_suffix(".hidden")
    w["list"].rename(hidden)
    try:
        build = ev.load_expansion_build(str(moved / "manifest_expansion.json"))
        assert build["exclusions"]["blob"] == blob and build["exclusions"]["ids"] == _pin(w)["ids"]
        stats = ev.cmd_merge(_merge_ns(excluded, d=tmp_path, out=tmp_path / "m.jsonl", p1_out=None,
                                       exp_manifest=moved / "manifest_expansion.json"))  # fmt: skip
        assert stats["corpus"]["pass"] and stats[ev.EXCLUSIONS_KEY]["sha256"] == prep.file_sha(
            moved / ev.EXCLUSIONS_FILE
        )
    finally:
        hidden.rename(w["list"])
    assert ev.freeze_exclusions(build, str(w["list"]))["blob"] == blob
    other = _exclusions(tmp_path / "other.json", DEFAULT_ROWS[:1])
    for value, want in ((str(other), r"other.json \(sha256 \w+\) is not the list"), ("none", "no list is not the")):
        with pytest.raises(SystemExit, match=want):
            ev.freeze_exclusions(build, value)

    def tampered(name: str, edit) -> Path:
        a = tmp_path / name
        shutil.copytree(w["out"], a)
        edit(a)
        return a

    def docs(edit):
        def apply(a: Path) -> None:
            for n in BUILD_DOCS:
                doc = json.loads((a / n).read_text())
                edit(n, doc)
                (a / n).write_text(json.dumps(doc))

        return apply

    def report(edit):
        return docs(lambda n, doc: edit(doc[ev.EXCLUSIONS_KEY]) if n == "decontam_report_v2.json" else None)

    def ids(n, doc):
        if ev.EXCLUSIONS_KEY in doc:
            doc[ev.EXCLUSIONS_KEY]["ids"]["s3_traces"] = []

    def digest(n, doc):
        doc.get("input_digests", {}).pop(ev.EXCLUSIONS_KEY, None)

    cases = {
        "missing": (lambda a: (a / ev.EXCLUSIONS_FILE).unlink(), "snapshot of its exclusion list is missing"),
        "replaced": (
            lambda a: (a / ev.EXCLUSIONS_FILE).write_bytes(other.read_bytes()),
            r"sha256 \w+ is not the pinned",
        ),
        "rows": (report(lambda r: r.update(rows=[])), "does not record the rows, reviewer and decision"),
        "counts": (report(lambda r: r.update(counts={})), "records other training_exclusions than the build's pin"),
        "ids": (docs(ids), "the pinned ids are not the ids of training_exclusions.json"),
        "digest": (docs(digest), r"input_digests\['training_exclusions'\] None is not the pinned list's sha256"),
    }
    for name, (edit, want) in cases.items():
        with pytest.raises(SystemExit, match=want):
            _quotas(tampered(name, edit))
    stray = tampered("stray", lambda a: None)
    shutil.rmtree(stray)
    shutil.copytree(world["out"], stray)
    (stray / ev.EXCLUSIONS_FILE).write_bytes(blob)
    with pytest.raises(SystemExit, match="evidence of a list .* in a build that pins none"):
        _quotas(stray)


def test_the_freeze_drops_exactly_the_excluded_stage3_rows(excluded, tmp_path):
    """merge_traces (the list given explicitly: the snapshot's bytes) leaves the frozen Stage-3 file byte-immutable,
    drops its excluded row from the corpus and still requires every other row, and writes the freeze evidence beside
    the merged file (review finding 7: ``<merged>.stats.json`` with the list sha256, excluded Stage-3 ids, raw and
    retained Stage-3 counts of the authenticated frozen file)."""
    c = excluded
    s3 = c.world["el"] / "verified_traces_s3.jsonl"
    before = s3.read_bytes()
    stats = ev.cmd_merge(
        _merge_ns(c, d=tmp_path, out=tmp_path / "all.jsonl", training_exclusions=str(c.world["list"]))
    )
    n_s3 = len(c.world["s3"])
    assert s3.read_bytes() == before
    assert stats["corpus"]["pass"] and stats["corpus"]["stage3"] == {"expected": n_s3, "present": n_s3, "missing": []}
    ids = {r["id"] for r in _rows_of(tmp_path / "all.jsonl")}
    assert stats["rows"] == n_s3 + 250 + 570 and not ids & {EXCLUDED_S3, EXCLUDED_POOL}
    sidecar = json.loads((tmp_path / "all.jsonl.stats.json").read_text())
    assert sidecar == stats and sidecar["sha256"] == prep.file_sha(tmp_path / "all.jsonl")
    assert sidecar["rows"] == len(_rows_of(tmp_path / "all.jsonl"))
    assert {k: sidecar[ev.EXCLUSIONS_KEY][k] for k in _evidence(c)} == _evidence(c)
    assert sidecar[ev.EXCLUSIONS_KEY]["dropped"] == {"s3_traces": 1, "general_pool": 0}


def _evidence(c) -> dict:
    n_s3 = len(c.world["s3"])
    return {"sha256": prep.file_sha(c.world["list"]), "excluded_s3_ids": [EXCLUDED_S3], "raw_s3_rows": n_s3 + 1,
            "retained_s3_rows": n_s3}  # fmt: skip


def test_the_post_merge_check_records_the_freeze_evidence(excluded, tmp_path):
    """``--check_merged`` passes the frozen corpus on its own (the build's snapshot, or the same bytes given) and
    records the freeze evidence in ``post_merge`` (review finding 7)."""
    c = excluded
    lst = str(c.world["list"])
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "all.jsonl", training_exclusions=lst))
    res = _check(c, tmp_path / "all.jsonl", p1=tmp_path / "p1.jsonl", extra=["--training_exclusions", lst])
    assert res["pass"] and res["problems"] == [] and res["hits"] == 0, (res["problems"], res["hit_rows"][:3])
    assert res["corpus"]["excluded"]["present"] == [] and res["corpus"]["stage3"]["expected"] == len(c.world["s3"])
    assert res[ev.EXCLUSIONS_KEY] == _evidence(c)
    res = _check(c, tmp_path / "all.jsonl")  # no flag: the build's own snapshot
    assert res["pass"] and res[ev.EXCLUSIONS_KEY] == _evidence(c)


def test_the_freeze_refuses_another_list_or_an_excluded_row(excluded, stage4, tmp_path):
    """merge_traces and ``--check_merged`` each refuse: a list of other bytes than the build's snapshot, ``none``
    where it pinned one, a list where it pinned none (or with no build), an excluded row in the corpus, and a missing
    non-excluded Stage-3 row."""
    c, lst = excluded, str(excluded.world["list"])
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "good.jsonl", p1_out=None))
    good = _rows_of(tmp_path / "good.jsonl")
    tampered = json.loads(Path(lst).read_text())
    tampered["rows"][0]["justification"] += " (edited)"
    (tmp_path / "tampered.json").write_text(json.dumps(tampered))
    for value, want in (
        (str(tmp_path / "tampered.json"), r"tampered.json \(sha256 \w+\) is not the list the reviewed build pinned"),
        ("none", "no list is not the list the reviewed build pinned"),
    ):
        with pytest.raises(SystemExit, match=want):
            ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl", training_exclusions=value, p1_out=None))
        res = _check(c, tmp_path / "good.jsonl", extra=["--training_exclusions", value])
        assert not res["pass"] and any(re.search(want, p) for p in res["problems"]), res["problems"]
    with pytest.raises(SystemExit, match=r"is not the list the reviewed build pinned \(no list"):
        ev.cmd_merge(_merge_ns(stage4, d=tmp_path, out=tmp_path / "x.jsonl", training_exclusions=lst, p1_out=None))
    with pytest.raises(SystemExit, match="--training_exclusions binds to a mixed build"):
        ev.cmd_merge(_merge_ns(stage4, d=tmp_path, out=tmp_path / "x.jsonl", training_exclusions=lst, p1_out=None,
                               expansion_manifest=None, expansion_shards=None))  # fmt: skip
    res = _check(stage4, tmp_path / "good.jsonl", expansion=False, extra=["--training_exclusions", lst])
    assert not res["pass"] and "--training_exclusions binds to a mixed build (--expansion_manifest)" in res["problems"]
    # the excluded Stage-3 row brought back through another input, or appended to the merged file
    quote = c.world["planted"]["quote"]
    traces = ",".join([str(c.world["el"] / "verified_traces_s3.jsonl"), *c.gen_shards,
                       str(_w(tmp_path / "quote.jsonl", [quote]))])  # fmt: skip
    want = r"1 rows the reviewed training exclusion list excludes \(training_exclusions\), e.g. \['s3-quote'\]"
    with pytest.raises(SystemExit, match=want):
        ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl", p1_out=None, traces_files=traces))
    assert not (tmp_path / "x.jsonl").exists()
    _w(tmp_path / "with.jsonl", [*good, quote])
    res = _check(c, tmp_path / "with.jsonl")
    assert not res["pass"] and any(re.search(want, p) for p in res["problems"]), res["problems"]
    assert res["corpus"]["excluded"]["present"] == [EXCLUDED_S3]
    # a Stage-3 row the list does not name stays required
    kept = next(r["id"] for r in c.world["s3"])
    _w(tmp_path / "without.jsonl", [r for r in good if r["id"] != kept])
    res = _check(c, tmp_path / "without.jsonl")
    assert not res["pass"] and any(f"1 frozen Stage-3 rows missing, e.g. ['{kept}']" in p for p in res["problems"])


@pytest.fixture(scope="module")
def shared(stage4, world, tmp_path_factory):
    """A build whose excluded Stage-3 trace has the id of a general pool prompt (``tulu3-oa-0``) and which excludes
    two general prompts (``tulu3-pif-0`` / ``-1``); generation output once with the ``tulu3-oa-0`` general row
    (``bad``) and once without it (``good``), both with two extra pif rows, so the general floor holds after the
    intended removal of the two excluded verified rows."""
    root = tmp_path_factory.mktemp("shared")
    with pytest.MonkeyPatch.context() as mp:
        w = build_world(root, mp)
        w["planted"] = _plant_collisions(w, _held_out(world), s3_id="tulu3-oa-0")
        w["out"] = root / "out"
        rows = [{**DEFAULT_ROWS[0], "id": "tulu3-oa-0"}, DEFAULT_ROWS[1], _row("tulu3-pif-0", "general_pool"),
                _row("tulu3-pif-1", "general_pool")]  # fmt: skip
        w["list"] = _exclusions(root / "training_exclusions.json", rows)
        w["result"] = mw.main([*w["argv"], "--out_dir", str(w["out"]), "--allow_missing", "gpqa",
                               "--training_exclusions", str(w["list"])])  # fmt: skip
        extra = ("tulu3-pif-60", "tulu3-pif-61")
        yield types.SimpleNamespace(
            bad=_stage4_inputs(w, root / "bad", extra=extra),
            good=_stage4_inputs(w, root / "good", skip=("tulu3-oa-0",), extra=extra),
        )


def _merge_shared(c, tmp_path: Path, name: str) -> dict:
    return ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / name, p1_out=None,
                                  training_exclusions=str(c.world["list"])))  # fmt: skip


SHARED_PRESENT = r"rows the reviewed training exclusion list excludes \(training_exclusions\), e.g. \['tulu3-oa-0'\]"
SHARED_INPUT = r"excluded ids among the verified general / expansion shard rows .*\['tulu3-oa-0'\]"


def test_merge_refuses_an_excluded_id_in_any_shard(shared, tmp_path):
    """Review finding 6 (merge): an excluded Stage-3 id carried by a legitimately replayed general row is refused (the
    union of excluded ids, whatever shard carries one); the intended removal of verified general rows listed under
    ``general_pool`` still freezes."""
    stats = _merge_shared(shared.good, tmp_path, "good.jsonl")
    ids = {r["id"] for r in _rows_of(tmp_path / "good.jsonl")}
    assert stats["corpus"]["pass"] and stats[ev.EXCLUSIONS_KEY]["dropped"] == {"s3_traces": 1, "general_pool": 2}
    assert not ids & {"tulu3-oa-0", "tulu3-pif-0", "tulu3-pif-1"} and stats["general"] == 250
    with pytest.raises(SystemExit, match=SHARED_PRESENT):
        _merge_shared(shared.bad, tmp_path, "bad.jsonl")
    assert not (tmp_path / "bad.jsonl").exists()


def test_check_merged_refuses_an_excluded_id_in_any_shard(shared, tmp_path):
    """Review finding 6 (``--check_merged``): the same corpus with the ``tulu3-oa-0`` general row, and its shard
    input, are refused; the intended removal passes."""
    lst = ["--training_exclusions", str(shared.good.world["list"])]
    _merge_shared(shared.good, tmp_path, "good.jsonl")
    res = _check(shared.good, tmp_path / "good.jsonl", extra=lst)
    assert res["pass"] and res["problems"] == [], res["problems"]
    oa0 = next(r for p in shared.bad.gen_shards for r in _rows_of(p) if r["id"] == "tulu3-oa-0")
    _w(tmp_path / "bad.jsonl", [*(r for r in _rows_of(tmp_path / "good.jsonl") if r["id"] != "tulu3-oa-60"), oa0])
    res = _check(shared.bad, tmp_path / "bad.jsonl", extra=lst)
    assert not res["pass"] and res["corpus"]["excluded"]["present"] == ["tulu3-oa-0"], res["problems"]
    assert res["corpus"]["excluded"]["inputs"] == ["tulu3-oa-0"]
    for want in (SHARED_PRESENT, SHARED_INPUT):
        assert any(re.search(want, p) for p in res["problems"]), res["problems"]


def test_corpus_membership_with_exclusions(world):
    s3 = world["s3"]
    none = {"s3_traces": {}, "general_pool": {}, "train_math_pool": {}}
    pin = {"sha256": "0" * 64, "ids": {"s3_traces": [s3[0]["id"]], "general_pool": [], "train_math_pool": []},
           "key_digests": none}  # fmt: skip
    res = ev.corpus_membership(s3[1:], s3, {}, exclusions=pin)
    assert res["pass"] and res["stage3"] == {"expected": len(s3) - 1, "present": len(s3) - 1, "missing": []}
    assert res["excluded"]["raw_s3_rows"] == len(s3) and res["excluded"]["retained_s3_rows"] == len(s3) - 1
    assert not ev.corpus_membership(s3, s3, {}, exclusions=pin)["pass"]  # the excluded row present
    assert not ev.corpus_membership(s3[2:], s3, {}, exclusions=pin)["pass"]  # another row missing
    stale = {**pin, "ids": {**pin["ids"], "s3_traces": ["s3-nowhere"]}}
    res = ev.corpus_membership(s3, s3, {}, exclusions=stale)
    assert res["problems"] == ["1 excluded Stage-3 ids that are not exactly one row of the frozen Stage-3 file (a "
                               "stale exclusion list), e.g. ['s3-nowhere']"]  # fmt: skip
    assert ev.corpus_membership(s3, s3, {})["pass"] and "excluded" not in ev.corpus_membership(s3, s3, {})


@pytest.mark.parametrize("probe", ["expansion_input", "s3_twin", "general_twin", "raw_repeat"])
def test_corpus_membership_refuses_exclusion_evasions(world, probe):
    """Review findings 6, 2 and 3 at the freeze (``corpus_membership``, which merge and ``--check_merged`` share): an
    excluded id among the expansion shard rows, a row sharing an excluded row's content under another id (Stage-3 or
    general), and a repeated raw Stage-3 id hidden by the exclusion; each refused, the plain corpus passing."""
    s3 = world["s3"]
    none = {"s3_traces": {}, "general_pool": {}, "train_math_pool": {}}
    pin = {"sha256": "0" * 64, "ids": {"s3_traces": [s3[0]["id"]], "general_pool": [], "train_math_pool": []},
           "key_digests": none}  # fmt: skip
    assert ev.corpus_membership(s3[1:], s3, {}, exclusions=pin)["pass"]
    if probe == "expansion_input":  # finding 6: the excluded Stage-3 id as a replayed expansion row
        row = {**s3[0], "source": "gsm8k_train"}
        res = ev.corpus_membership([*s3[1:], row], s3, {}, {s3[0]["id"]: row}, exclusions=pin)
        assert not res["pass"] and res["excluded"]["inputs"] == [s3[0]["id"]], res["problems"]
        assert res["excluded"]["present"] == [s3[0]["id"]]
    elif probe == "s3_twin":  # finding 2: a frozen row sharing the excluded row's content under another id
        twin = {**s3[0], "id": "s3-twin"}
        digests = {**pin, "key_digests": {**none, "s3_traces": {s3[0]["id"]: _key_digests(s3[0])}}}
        res = ev.corpus_membership([*s3[1:], twin], [*s3, twin], {}, exclusions=digests)
        assert not res["pass"] and res["excluded"]["twins"] == [f"s3-twin (content of {s3[0]['id']})"]
    elif probe == "general_twin":  # finding 2: a verified general row sharing an excluded general prompt's content
        p0 = world["pool"][0]
        general = {p0["id"]: _trace(p0), "tulu3-pif-x": _trace({**p0, "id": "tulu3-pif-x"})}  # replayed rows
        gpin = {**pin, "ids": {**pin["ids"], "s3_traces": [], "general_pool": [p0["id"]]},
                "key_digests": {**none, "general_pool": {p0["id"]: _key_digests(p0)}}}  # fmt: skip
        res = ev.corpus_membership([*s3, general["tulu3-pif-x"]], s3, general, exclusions=gpin)
        assert not res["pass"] and res["excluded"]["twins"] == [f"tulu3-pif-x (content of {p0['id']})"]
        assert len(res["problems"]) == 1, res["problems"]
        assert ev.exclusion_twins(gpin["key_digests"], s3) == []
    else:  # finding 3: a second raw row under the excluded id, hidden by dropping both
        res = ev.corpus_membership(s3[1:], [*s3, {**s3[0], "messages": []}], {}, exclusions=pin)
        assert "the frozen Stage-3 file repeats an id" in res["problems"]
        assert any("not exactly one row of the frozen Stage-3 file" in p for p in res["problems"])


# --- Astra's confirm of c1e7ef76: task identity, an id listed under two sets, concurrent merges ----------------------
# What c1e7ef76 dealt on this fixture: the sealed splits and VarLoop subset of every build, and the expansion prompts
# of a build without a list. The exclusion checks key on ``ev.task_keys`` and never change these bytes (early VarLoop
# runs are admitted only on unchanged split bytes: NEON-early-evals.md Decision 5).
C1E7EF76_FILES = {
    "cal_mixed_360.jsonl": "4778d85c10a397a3129d219c4269d25032b0d759ab564d32c645b0316d010a73",
    "dev_mixed_160.jsonl": "46e3a07014a77d3830228dd5190e864a87ed743edefff6f5ea39cef60f66d73e",
    "test_mixed_680.jsonl": "9290c9ea9f6c5b5481e82b7804725ac636c533803eb83d4139b3ff8656530736",
    "train_expansion_prompts_700.jsonl": "f7b9af9f778ae4c714898e88b012b50cbf05aa20a274407d5d56e35292ffe152",
    "test_mixed_varloop_280.jsonl": "05370e8fb36bccaf1151066cd801dc3f0eba0ad9bb91c4bfaa5d88b461d8779d",
}


def test_the_exclusion_checks_never_change_what_is_dealt(world, excluded):
    """The split files and the no-list expansion are byte-identical to c1e7ef76's; a list build deals those splits."""
    assert {n: prep.file_sha(world["out"] / n) for n in PUBLISHED} == C1E7EF76_FILES
    sealed = (*mw.SPLIT_FILES.values(), mw.VARLOOP_FILE)
    assert {n: prep.file_sha(excluded.world["out"] / n) for n in sealed} == {n: C1E7EF76_FILES[n] for n in sealed}


def test_task_keys_cover_every_representation_of_a_task():
    """A respaced instruction, a stale ``problem`` and an unrelated ``question`` each still share a task identity
    with the original row; ``content_key`` (what the splits are dealt by) is left as it was."""
    problem = _text("task-keys")
    pool = _math("p", "math", problem)
    respaced = _trace(
        {"id": "t", "domain": "math", "prompt": "  ".join(problem.upper().split()) + E.MATH_SUFFIX + " "}
    )
    stale = {**pool, "id": "m", "problem": _text("stale")}
    unrelated = {**_trace(pool), "id": "q", "question": _text("unrelated")}
    for other in (respaced, stale, unrelated):
        assert ev.task_keys(pool) & ev.task_keys(other), other["id"]
        assert set(_key_digests(pool)) & set(_key_digests(other))
    assert mw.content_key(respaced) != mw.content_key(pool) and mw.content_key(stale) != mw.content_key(pool)
    assert not ev.task_keys(pool) & ev.task_keys(_math("o", "math", _text("another")))
    crux = _crux(3, "keys")
    assert f"code:{E.norm_code(crux['code'])}" in ev.task_keys({**crux, "code": None})  # the prompt's program


def test_a_pool_exclusion_is_refused_under_any_rendering(world, tmp_path, monkeypatch):
    """Confirm finding 1: a listed pool row whose rendered prompt is in two teacher mixes under new ids, each with a
    stale ``problem``, and (separately) in the raw Stage-3 traces under a new id with one trailing space, is not
    pool-only: refused before publication."""
    w = build_world(tmp_path / "w", monkeypatch)
    _plant_collisions(w, _held_out(world))
    pooled = next(r for r in _rows_of(w["el"] / "train_math_pool.jsonl") if r["id"] == "mathtrain-00650")
    assert pooled["id"] not in {r["id"] for r in w["mix"]} | {r["id"] for r in w["s3"]}
    lst = _exclusions(tmp_path / "l.json", [*DEFAULT_ROWS, _row(pooled["id"], "train_math_pool")])
    mix, mix2 = w["el"] / "train_teacher_prompts_150.jsonl", w["el"] / "train_teacher_prompts_2.jsonl"
    before = mix.read_bytes()
    stale = {**pooled, "problem": _text("stale-problem")}
    _rewrite(mix, lambda rows: [*rows, {**stale, "id": "mix-alias-a"}])
    _w(mix2, [{**stale, "id": "mix-alias-b"}])
    seal_stage1(w["el"])
    found = {pooled["id"]: [mix.name, mix2.name]}
    with pytest.raises(SystemExit, match="not pool-only.*" + re.escape(str(found))):
        _build(w, tmp_path / "o", lst)
    assert not (tmp_path / "o" / "manifest_expansion.json").exists()
    mix.write_bytes(before)
    mix2.unlink()
    seal_stage1(w["el"])
    _add_s3(w, [_trace({**pooled, "id": "s3-alias", "prompt": pooled["prompt"] + " "})])
    with pytest.raises(SystemExit, match="not pool-only.*" + re.escape(str({pooled["id"]: ["s3_traces"]}))):
        _build(w, tmp_path / "o", lst)
    assert not (tmp_path / "o" / "manifest_expansion.json").exists()


TWIN_A, TWIN_B = "s3-listed-a", "s3-listed-b"
TWINS = [f"tulu3-pif-0 (content of {TWIN_A})", f"tulu3-pif-1 (content of {TWIN_B})"]


@pytest.fixture(scope="module")
def twins(stage4, tmp_path_factory):
    """Two listed Stage-3 traces and their general twins: ``tulu3-pif-0`` copies ``s3-listed-a``'s problem upper-cased
    and re-spaced with one space after the math instruction; ``s3-listed-b`` carries an unrelated ``question`` field
    and ``tulu3-pif-1`` its byte-identical user message. The build is published as c1e7ef76's twin check let it
    (that check switched off here only), with its generation output, for the freeze checks to refuse on their own."""
    root = tmp_path_factory.mktemp("twins")
    with pytest.MonkeyPatch.context() as mp:
        w = build_world(root, mp)
        a = _trace(_math(TWIN_A, "math", _text("listed-a")))
        b = {**_trace(_math(TWIN_B, "math", _text("listed-b"))), "question": _text("unrelated-b")}
        _add_s3(w, [a, b])
        copies = {
            "tulu3-pif-0": "  ".join(_text("listed-a").upper().split()) + E.MATH_SUFFIX + " ",
            "tulu3-pif-1": b["messages"][0]["content"],
        }
        _edit_general_pool(w, lambda rows: [{**r, "prompt": t, "messages": [{"role": "user", "content": t}]}
                                            if (t := copies.get(r["id"])) else r for r in rows])  # fmt: skip
        w["list"] = _exclusions(root / "l.json", [_row(TWIN_A, "s3_traces"), _row(TWIN_B, "s3_traces")])
        w["out"] = root / "out"
        w["build_argv"] = [*w["argv"], "--allow_missing", "gpqa", "--training_exclusions", str(w["list"])]
        with pytest.MonkeyPatch.context() as off:
            off.setattr(ev, "exclusion_twins", lambda key_digests, rows: [])
            mw.main([*w["build_argv"], "--out_dir", str(w["out"])])
        yield _stage4_inputs(w, root / "s4")


def test_the_build_refuses_a_general_twin_of_an_excluded_trace(twins, tmp_path):
    """Confirm finding 2 (build): both general twins are refused for adjudication, naming the retained ids."""
    with pytest.raises(SystemExit, match=re.escape(str(TWINS))):
        mw.main([*twins.world["build_argv"], "--out_dir", str(tmp_path / "o")])
    assert not (tmp_path / "o" / "manifest_expansion.json").exists()


def test_the_freeze_refuses_a_general_twin_of_an_excluded_trace(twins, tmp_path, monkeypatch):
    """Confirm finding 2 (merge and ``--check_merged``): the verified general twins are refused, naming the retained
    ids, against the build's pinned task digests (a corpus merged without that check is refused by the post-merge
    check on its own)."""
    with pytest.raises(SystemExit, match=re.escape(str(TWINS))):
        ev.cmd_merge(_merge_ns(twins, d=tmp_path, out=tmp_path / "x.jsonl", p1_out=None))
    assert not (tmp_path / "x.jsonl").exists()
    with monkeypatch.context() as off:
        off.setattr(ev, "exclusion_twins", lambda key_digests, rows: [])
        ev.cmd_merge(_merge_ns(twins, d=tmp_path, out=tmp_path / "m.jsonl", p1_out=None))
    res = _check(twins, tmp_path / "m.jsonl")
    assert not res["pass"] and res["corpus"]["excluded"]["twins"] == TWINS, res["problems"]
    assert any(str(TWINS) in p for p in res["problems"]), res["problems"]


@pytest.fixture(scope="module")
def overlapping(shared, tmp_path_factory):
    """Confirm finding 6: ``tulu3-oa-0`` listed under both ``s3_traces`` (the planted trace) and ``general_pool`` (its
    pool prompt), each one distinct raw row; generation output with the replayed ``tulu3-oa-0`` general row and one
    more ``oa`` row (``bad``: the floor met without it) and without it (``good``)."""
    root = tmp_path_factory.mktemp("overlapping")
    w = {**shared.bad.world, "out": root / "out"}
    rows = [{**DEFAULT_ROWS[0], "id": "tulu3-oa-0"}, DEFAULT_ROWS[1], _row("tulu3-oa-0", "general_pool")]
    w["list"] = _exclusions(root / "l.json", rows)
    mw.main(
        [*w["argv"], "--out_dir", str(w["out"]), "--allow_missing", "gpqa", "--training_exclusions", str(w["list"])]
    )
    return types.SimpleNamespace(
        bad=_stage4_inputs(w, root / "bad", extra=("tulu3-oa-60",)),
        good=_stage4_inputs(w, root / "good", skip=("tulu3-oa-0",)),
    )


def test_an_id_listed_in_two_sets_never_escapes_the_shard_input_check(overlapping, tmp_path):
    """Confirm finding 6: the replayed general row of an id excluded as a Stage-3 trace is refused by merge and by
    ``--check_merged`` although the same id is also listed under ``general_pool`` (checked before that drop)."""
    want = r"1 excluded ids among the verified general / expansion shard rows .*\['tulu3-oa-0'\]"
    with pytest.raises(SystemExit, match=want):
        _merge_shared(overlapping.bad, tmp_path, "bad.jsonl")
    assert not (tmp_path / "bad.jsonl").exists()
    stats = _merge_shared(overlapping.good, tmp_path, "good.jsonl")  # the same corpus, the row never generated
    assert stats["corpus"]["pass"] and stats[ev.EXCLUSIONS_KEY]["dropped"] == {"s3_traces": 1, "general_pool": 0}
    lst = ["--training_exclusions", str(overlapping.good.world["list"])]
    assert _check(overlapping.good, tmp_path / "good.jsonl", extra=lst)["pass"]
    res = _check(overlapping.bad, tmp_path / "good.jsonl", extra=lst)  # the shards that replay it
    assert not res["pass"] and res["corpus"]["excluded"]["inputs"] == ["tulu3-oa-0"], res["problems"]
    assert len(res["problems"]) == 1 and re.search(want, res["problems"][0]), res["problems"]


def test_concurrent_merges_to_one_path_publish_one_writers_files(world, tmp_path, monkeypatch):
    """Confirm finding 7: one merge paused just after replacing its output while a second merge of fewer rows to the
    same path runs: the second waits for the first's whole publication, and the final sidecar's counts and digest
    are the final bytes'."""
    out = tmp_path / "m.jsonl"
    inputs = {"first": _w(tmp_path / "a.jsonl", world["s3"][:5]), "second": _w(tmp_path / "b.jsonl", world["s3"][5:8])}

    def ns(name: str) -> types.SimpleNamespace:
        return types.SimpleNamespace(
            out=str(out), traces_dir=None, traces_files=str(inputs[name]), eval_files=None, shuffle_seed=None,
            quota_manifest=None, s3_traces=None, expansion_manifest=None, expansion_shards=None,
            training_exclusions=None, p1_out=None, p1_max_tokens=1024, tokenizer_path=None, allow_shortfall=False,
        )  # fmt: skip

    replaced, resume, errors = threading.Event(), threading.Event(), []
    write = ev._write_rows

    def paused(path, rows):
        digest = write(path, rows)
        if threading.current_thread().name == "first" and Path(path) == out:
            replaced.set()
            resume.wait(30)
        return digest

    def run(name: str) -> None:
        try:
            ev.cmd_merge(ns(name))
        except BaseException as e:  # noqa: BLE001 - reported below
            errors.append(e)

    monkeypatch.setattr(ev, "_write_rows", paused)
    first = threading.Thread(target=run, args=("first",), name="first")
    second = threading.Thread(target=run, args=("second",), name="second")
    first.start()
    assert replaced.wait(30)
    second.start()
    second.join(1.0)  # c1e7ef76: the second merge publishes here, under the paused first
    resume.set()
    first.join(30)
    second.join(30)
    assert not errors and not first.is_alive() and not second.is_alive(), errors
    final = _rows_of(out)
    sidecar = json.loads(Path(f"{out}.stats.json").read_text())
    assert sidecar["sha256"] == prep.file_sha(out) and sidecar["rows"] == len(final) == 3
    assert sidecar["files"] == {str(inputs["second"]): 3}


@pytest.mark.parametrize(
    ("rows", "want"),
    [
        (
            [{"id": "s3-nowhere", "source_set": "s3_traces"}],
            r"not exactly one row of their source set .*: \{'s3_traces': \{'s3-nowhere': 0\}\}",
        ),
        (
            [{"id": EXCLUDED_POOL, "source_set": "general_pool"}],
            r"not exactly one row of their source set .*: \{'general_pool': \{'mathtrain-07777': 0\}",
        ),
        ([{"id": EXCLUDED_S3, "source_set": "expansion"}], r"source_set 'expansion' is not one of"),
        ([{"id": EXCLUDED_S3, "source_set": "s3_traces", "text": "the quoted question"}], r"keys .* are not"),
    ],
)
def test_the_builder_refuses_a_stale_or_malformed_list(excluded, tmp_path, rows, want):
    w = excluded.world
    full = [{"rules": ["ngram13"], "matched": ["math500"], "justification": "reviewed", **r} for r in rows]
    with pytest.raises(SystemExit, match=want):
        _build(w, tmp_path / "o", _exclusions(tmp_path / "l.json", full))
    assert not (tmp_path / "o" / "manifest_mixed.json").exists()


GOOD_ROW = {"id": "a", "source_set": "s3_traces", "rules": ["ngram13"], "matched": ["math500"], "justification": "j"}


@pytest.mark.parametrize(
    ("doc", "want"),
    [
        ({"note": "x"}, r"keys \['decision', 'note', 'reviewed_by', 'rows', 'version'\] are not"),
        ({"version": 2}, "version 2 is not the integer 1"),
        ({"version": True}, "version True is not the integer 1"),
        ({"version": 1.0}, r"version 1\.0 is not the integer 1"),  # review finding 8
        ({"reviewed_by": " "}, "reviewed_by is not a non-empty string"),
        ({"decision": None}, "decision is not a non-empty string"),
        ({"rows": []}, "rows is not a non-empty list"),
        ({"rows": [{**GOOD_ROW, "justification": "  "}]}, r"rows\[0\] \('a'\): justification is not a non-empty"),
        ({"rows": [{**GOOD_ROW, "id": ""}]}, "id is not a non-empty string"),
        ({"rows": [{**GOOD_ROW, "id": {"x": 1}}]}, r"rows\[0\] \(\{'x': 1\}\): id is not a non-empty string"),  # 8
        ({"rows": [{**GOOD_ROW, "source_set": ["s3_traces"]}]}, r"source_set \['s3_traces'\] is not one of"),  # 8
        ({"rows": [{**GOOD_ROW, "rules": [["ngram13"]]}]}, "rules is not a non-empty list of distinct"),
        ({"rows": [{k: v for k, v in GOOD_ROW.items() if k != "matched"}]}, "matched is not a non-empty list"),
        ({"rows": [{**GOOD_ROW, "rules": []}]}, "rules is not a non-empty list"),
        ({"rows": [{**GOOD_ROW, "matched": ["math500", "math500"]}]}, "matched is not a non-empty list of distinct"),
        ({"rows": [{**GOOD_ROW, "source_set": "general"}]}, "source_set 'general' is not one of"),
        (
            {"rows": [GOOD_ROW, {**GOOD_ROW, "justification": "again"}]},
            r"rows\[1\] .*s3_traces id 'a' is listed twice",
        ),
        ({"rows": ["a"]}, r"rows\[0\] is not an object"),
    ],
)
def test_a_malformed_exclusion_list_is_refused(tmp_path, doc, want):
    doc = dict(doc)
    path = _exclusions(tmp_path / "l.json", doc.pop("rows", [GOOD_ROW]), **doc)
    with pytest.raises(SystemExit, match=f"not a valid training exclusion list: .*{want}"):
        ev.read_training_exclusions(str(path))


def test_the_post_merge_check_records_a_malformed_list(excluded, tmp_path):
    """Review finding 8: an explicitly supplied list with an object id or an array source set is a recorded
    ``--check_merged`` problem (the schema diagnostic), never an unhandled exception; so is merge's refusal."""
    c = excluded
    ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "good.jsonl", p1_out=None,
                           training_exclusions=str(c.world["list"])))  # fmt: skip
    for name, row in (("id", {**DEFAULT_ROWS[0], "id": {"x": 1}}), ("set", {**DEFAULT_ROWS[0], "source_set": []})):
        lst = str(_exclusions(tmp_path / f"{name}.json", [row, DEFAULT_ROWS[1]]))
        res = _check(c, tmp_path / "good.jsonl", extra=["--training_exclusions", lst])
        assert not res["pass"] and any("not a valid training exclusion list" in p for p in res["problems"])
        with pytest.raises(SystemExit, match="merge refused: .*not a valid training exclusion list"):
            ev.cmd_merge(_merge_ns(c, d=tmp_path, out=tmp_path / "x.jsonl", training_exclusions=lst, p1_out=None))


def test_the_exclusion_list_reader(tmp_path, monkeypatch):
    # the schema admits one id in two sets (the builder then requires a pool exclusion to be pool-only)
    both = [GOOD_ROW, {**GOOD_ROW, "source_set": "train_math_pool"}]
    _exclusions(tmp_path / "l.json", both)
    monkeypatch.setattr(ev, "TRAINING_EXCLUSIONS", tmp_path / "l.json")  # present at the reviewed list's path
    assert ev.read_training_exclusions(None) is None and ev.read_training_exclusions("none") is None
    got = ev.read_training_exclusions(str(tmp_path / "l.json"))
    assert got["ids"] == {"s3_traces": ["a"], "general_pool": [], "train_math_pool": ["a"]}
    assert got["sha256"] == prep.file_sha(tmp_path / "l.json") and got["blob"] == (tmp_path / "l.json").read_bytes()
    (tmp_path / "dup.json").write_text('{"version": 1, "version": 1, "reviewed_by": "r", "decision": "d", "rows": []}')
    with pytest.raises(SystemExit, match=r"not a training exclusion list: repeated key in an object: \['version'\]"):
        ev.read_training_exclusions(str(tmp_path / "dup.json"))
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SystemExit, match="not a training exclusion list"):
        ev.read_training_exclusions(str(tmp_path / "bad.json"))
    with pytest.raises(SystemExit, match="no such file"):
        ev.read_training_exclusions(str(tmp_path / "absent.json"))
    # the committed reviewed list parses under the schema as it is
    real = ev.read_training_exclusions(str(ev.ROOT / "research" / "elastic_loop" / "training_exclusions.json"))
    assert {s: len(v) for s, v in real["ids"].items()} == {"s3_traces": 5, "general_pool": 0, "train_math_pool": 2}


def test_the_proc_exemption_reads_the_code_not_the_label(world):
    """The reviewer's probe: a row labeled set A (and 3 easy ops) whose program is ``slice_assign, append,
    index_assign``, a composition that hashes to set B. Signature, set and band are recomputed from the code before
    the op-template exemption: it is refused; the builder's own proc_easy programs keep it."""
    import random as _random  # noqa: PLC0415

    actual, label = ("slice_assign", "append", "index_assign"), ["alias", "del_item", "del_item"]
    assert E.composition_set(actual) == "B" and E.composition_set(label) == "A"
    code, call = E.render_program(_random.Random(0), actual)
    row = {"id": "proc-train_easy-9999-x", "domain": "proc", "source": "proc_easy_train", "code": code, "call": call,
           "prompt": PX.prompt_for(code, call), "composition": label, "signature": sorted(set(label)),
           "composition_set": "A"}  # fmt: skip
    assert E.proc_composition(code) == actual
    why = E.proc_band_problems(row, "easy", "A")
    assert "its code's op set ['append', 'index_assign', 'slice_assign'] is composition set B, not A" in why
    assert prep.expansion_proc_members({row["id"]: row}) == {}
    assert not mw.template_exempt(row, "ngram13", "mixed:test_mixed_680.jsonl[proc]")
    res = prep.check_merged(
        [_trace(row)], E.DecontamIndex(), set(), {"proc": prep.expansion_proc_members({row["id"]: row})}
    )
    assert [h["rule"] for h in res["hit_rows"]] == ["not_in_train_pool"]
    # unlabeled, the code still decides; the builder's own programs pass
    assert E.proc_band_problems({k: v for k, v in row.items() if k not in ("composition", "signature",
                                                                         "composition_set")})  # fmt: skip
    exp = [r for r in world["rows"][mw.EXPANSION_FILE] if r["domain"] == "proc"]
    assert all(not E.proc_band_problems(r, "easy", "A") for r in exp)
    assert mw.template_exempt(exp[0], "ngram13", "mixed:test_mixed_680.jsonl[proc]")
    assert E.proc_composition(exp[0]["code"].replace("    return", "    print(a)\n    return")) is None
