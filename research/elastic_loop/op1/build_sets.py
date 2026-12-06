#!/usr/bin/env python
"""OP1 sets R (rollout prompts) and E (evaluation items), frozen in a manifest BEFORE any rollout
(PLAN-op1-onpolicy-study.md v2 section 2.2). CPU only, deterministic, fail closed; counts and seed in recipe.yaml.

  E  60 GSM8K-train holdout + 60 proc_easy set-B programs (``fresh.generators.proc_stream``, stage ``OP1``, easy band;
     the registered stage-preparation wrapper is NOT used, so no probe seed is reserved)
  R  384 GSM8K-train + 384 proc_easy set-A programs (``generate_proc`` on the OP1 ``train*`` split, ``band="easy"``)

GSM8K candidates are the ``gsm8k`` rows of the Stage-1 ``train_math_pool.jsonl`` (authenticated by the Stage-1
``manifest.json``, which pins the openai/gsm8k revision), in canonical order (ascending train index), visited in the
seed-42 keyed order ``sha256(key|id)``; a rejected candidate is skipped and the next one refills its slot, E first,
then R; a shortfall fails closed. Procedural programs: strict executor, composition set validated from the CODE
(``E.proc_band_problems``), gold re-executed, typed-literal grading checked; refill is the stream's next program.

Every candidate is screened (:class:`Screen`, machine-only: no item text is printed) against every source and every
item accepted so far (within and across R / E): ids; normalized task and code keys (``ev.task_keys``); procedural
signatures read from the code (R's never an eval's or E's, E's never a training row's or R's); near copies
(``NearCopyIndex``, the build's stems; an ambiguous match is dropped too); decontamination (``DecontamIndex``: exact,
substring, 13-gram, 8-gram, code), indexed BY CONTENT as the training-side check indexes evals
(``prep.index_elastic_rows``): a Python row by its program, a math row by its problem (the answer suffix stripped), any
other row by its prompt texts. A 13- / 8-word template run (``prep.TEMPLATE_RULES``) shared with a PROCEDURAL entry is
exempt only when the candidate's own code check passes (its op families, band and composition set read back from its
code: ``E.proc_band_problems``, as ``prepare_mixed_workload_data.template_exempt``); any other hit rejects. With the Mini
tokenizer the candidate's rendered prompt ids must also differ from every hand-probe record's ``prompt_token_ids``.
Sources (all required, each verified before it is read; recipe.yaml ``sources``): the training corpora (Stage-4 all,
its p1 subset, the anneal corpus and the g20 corpus, each by its pinned sha256; the Stage-3 rows by the build's
``input_digests["s3_traces"]``), the mixed build (its ``manifest_mixed.json`` the complete build ``b45c170aa2e0a881``,
the id re-derived from the manifest's files, seed, plan, ``input_digests``, cohort and exclusions; its splits and
VarLoop subset by the registered subset inventory's digests), EVERY registered tier subset (the committed inventory,
itself pinned by sha256, lists each with its sha256), every Stage-1 / general eval split the build registered, each by
its ``input_digests`` entry (``stage1:<name>`` / ``general:<name>``; the GSM8K pool too), cal_128 (screened, recorded
as unregistered), the prior fresh probes (the standalone namespace's
``fresh/probes/<stage>/probe_<stage>.jsonl``, each verified against its ``binding_<stage>.json``; the namespace's full
resolved path exactly the producer's ``$H/results/elastic/mixed/probes_standalone/<build>``, ``$H`` from ``--home``; each stage on its own: data and binding together, or neither and
no draw evidence of that stage; no probe at all only with ``--allow_no_prior_probes``, when the namespace shows no draw
evidence or is verifiably absent, the case recorded) and the 20-item hand probe:
its items file (20 distinct items, the prompts screened in full) and its records file (the 60 records, every item under
each of the 3 arms, each record's ``prompt_token_ids`` its item's rendered prompt at the record's effort).

  python research/elastic_loop/op1/build_sets.py --data_root $H/data/elastic_loop \\
      --subsets_dir $H/data/elastic_loop/subsets/b45c170aa2e0a881 \\
      --probe_root $H/results/elastic/mixed/probes_standalone/b45c170aa2e0a881 \\
      --home $H \\
      --hand_probe_items <user_probe_20 items.jsonl> \\
      --hand_probe_records $H/results/elastic/exploratory/user_probe_20/records.jsonl \\
      --mini_tokenizer "$SNAP" --out $H/op1/sets

Writes (read-only, the manifest last): op1_E_120.jsonl, op1_R_768.jsonl (harness rows with gold), manifest.json
(ordered ids, prompt / rendered-prompt / gold digests per item, source digests, GSM8K revision, generator settings,
code digests, rejection counts by set x family x reason). Prints the manifest's sha256 (pin it in the jobs).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import recipe as rc  # noqa: E402 - sets sys.path for the imports below

import inkling2_elastic_eval as ev  # noqa: E402 - torch-free until a model loads
import prepare_general_traces_data as prep  # noqa: E402
import prepare_mixed_workload_data as mixed  # noqa: E402

from competition import elastic_loop as E  # noqa: E402
from competition import elastic_router as ER  # noqa: E402
from competition import silent_pyexec as PX  # noqa: E402
from fresh import generators as G  # noqa: E402

SCHEMA = "op1-sets-v2.1"
TRAINING = {
    "s4p_all": "traces/verified_traces_s4p_all.jsonl",
    "s4p_p1": "traces/verified_traces_s4p_p1.jsonl",
    "anneal_concise512": "traces/verified_traces_s4p_p1_concise512.jsonl",
    "s4p_all_g20": "traces/verified_traces_s4p_all_g20.jsonl",
    "s3_traces": "traces/verified_traces_s3.jsonl",
}
POOL = "train_math_pool.jsonl"
STAGE1_MANIFEST = "manifest.json"
CAL128 = "cal_128.jsonl"
GSM8K_ID = re.compile(r"gsm8k-train-(\d{5})")
CODE_FILES = (
    "research/elastic_loop/op1/build_sets.py",
    "research/elastic_loop/op1/recipe.py",
    "research/elastic_loop/op1/recipe.yaml",
    "research/elastic_loop/fresh/generators.py",
    "competition/elastic_loop.py",
    "competition/silent_pyexec.py",
    "scripts/benchmarks/inkling2_elastic_eval.py",
    "scripts/benchmarks/prepare_mixed_workload_data.py",
    "scripts/benchmarks/prepare_general_traces_data.py",
)


def log(*a) -> None:
    print("[op1 sets]", *a, flush=True)


@dataclass(frozen=True)
class Source:
    name: str
    kind: str  # "training" | "eval"
    path: str
    sha256: str
    rows: list


def read_source(name: str, kind: str, path: Path) -> Source:
    """One required JSONL source, read once (the digest is of the bytes parsed); missing, a symlink or empty: refused."""
    if not path.is_file() or path.is_symlink():
        raise SystemExit(f"op1 sets: required source {name} ({path}) is missing or a symlink: refused")
    blob = path.read_bytes()
    rows = ev._jsonl_rows(blob)
    if not rows:
        raise SystemExit(f"op1 sets: required source {name} ({path}) is empty: refused")
    return Source(name, kind, str(path), rc.sha256_bytes(blob), rows)


def read_source_json(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f"op1 sets: {path} is missing: refused")
    return json.loads(path.read_text())


def check_pin(src: Source, want: str | None, what: str) -> Source:
    if want is None or src.sha256 != want:
        raise SystemExit(f"op1 sets: {src.name} ({src.path}) is not the pinned {what} "
                         f"{(want or 'none')[:12]}: refused (a stale or foreign source)")  # fmt: skip
    return src


def subset_inventory() -> dict:
    """The registered subset inventory (committed in the tree), verified against its pinned sha256 and build."""
    pins = rc.RECIPE["sources"]
    path = rc.ROOT / pins["subset_inventory"]
    if not path.is_file() or rc.sha256_file(path) != pins["subset_inventory_sha256"]:
        raise SystemExit(f"op1 sets: {path} is not the pinned subset inventory "
                         f"{pins['subset_inventory_sha256'][:12]}: refused")  # fmt: skip
    inv = json.loads(path.read_bytes())
    if inv.get("build_id") != pins["build_id"] or not inv.get("subsets") or not inv.get("build_files"):
        raise SystemExit(f"op1 sets: the subset inventory is not one of build {pins['build_id']}: refused")
    return inv


def build_sources(data_root: Path, inv: dict) -> tuple[list[Source], dict]:
    """The mixed build's split files and VarLoop subset, each pinned by the subset inventory; the build's manifest
    (``mixed/manifest_mixed.json``) must be the complete build the pins name and record the same split digests."""
    pins = rc.RECIPE["sources"]
    mdir = data_root / "mixed"
    mpath = mdir / ev.MIXED_MANIFEST
    if not mpath.is_file() or mpath.is_symlink():
        raise SystemExit(f"op1 sets: the build manifest {mpath} is missing or a symlink: refused")
    mblob = mpath.read_bytes()
    mm = json.loads(mblob)
    if mm.get("build_id") != pins["build_id"] or mm.get("complete") is not True:
        raise SystemExit(f"op1 sets: {mpath} is not the complete build {pins['build_id']}: refused")
    if derived_build_id(mm) != pins["build_id"] or not isinstance(mm.get("input_digests"), dict):
        raise SystemExit(f"op1 sets: {mpath}'s files, seed, plan, input digests, cohort and exclusions do not derive "
                         f"the build id {pins['build_id']} (ev.mixed_build_id): refused")  # fmt: skip
    out = []
    for name, want in sorted(inv["build_files"].items()):
        if ((mm.get("files") or {}).get(name) or {}).get("sha256") != want:
            raise SystemExit(f"op1 sets: {mpath} does not record {name} at the registered {want[:12]}: refused")
        out.append(check_pin(read_source(f"mixed/{name}", "eval", mdir / name), want, "build split"))
    cohort = (mm.get("varloop_cohort") or {}).get("sha256")
    if cohort != inv.get("varloop_cohort_sha256"):
        raise SystemExit(f"op1 sets: {mpath}'s VarLoop cohort is not the registered one: refused")
    out.append(check_pin(read_source(f"mixed/{mixed.VARLOOP_FILE}", "eval", mdir / mixed.VARLOOP_FILE), cohort,
                         "VarLoop subset"))  # fmt: skip
    return out, {"path": str(mpath), "sha256": rc.sha256_bytes(mblob), "build_id": mm["build_id"],
                 "input_digests": dict(mm["input_digests"])}  # fmt: skip


def derived_build_id(mm: dict) -> str | None:
    """The build id ``manifest_mixed.json`` derives (the producer's ``ev.mixed_build_id`` over its files, seed,
    expansion plan, input digests, VarLoop cohort and training-exclusion pin), or ``None`` when it lacks a part: equal
    to the pinned build id, its ``input_digests`` are the registered build's."""
    try:
        plan = mm["expansion"]
        return ev.mixed_build_id({n: v["sha256"] for n, v in mm["files"].items()}, mm["seed"], plan["num_shards"],
                                 {k: plan.get(k) for k in ev.PLAN_KEYS}, mm["input_digests"],
                                 cohort=mm.get(ev.VARLOOP_KEY), exclusions=mm.get(ev.EXCLUSIONS_KEY))  # fmt: skip
    except (KeyError, TypeError, AttributeError):
        return None


EVAL_INPUT = re.compile(r"(stage1:(dev|cal|test)_.*|general:general_eval_.*)\.jsonl")


def input_key(path: Path, data_root: Path) -> str:
    """``path``'s key in the build's ``input_digests`` (``prepare_mixed_workload_data.build_input_digests``)."""
    return f"{'general' if path.parent == data_root / 'general' else 'stage1'}:{path.name}"


def authenticate_inputs(sources: dict[str, Source], paths: dict[str, Path], data_root: Path, digests: dict) -> dict:
    """Every Stage-1 / general eval input the build registered (``stage1:{dev,cal,test}_*``, ``general:general_eval_*``,
    always the Stage-1 splits ``mixed.EXISTING`` and capability sets ``mixed.CAPABILITY_TEST``) must be present and
    hold the bytes the build's ``input_digests`` record; another eval file found (e.g. ``cal_128``, derived from two
    registered splits) is screened too and named. Returns the record for the manifest."""
    need = {f"stage1:{n}" for n in mixed.EXISTING} | {f"general:{n}" for n in mixed.CAPABILITY_TEST.values()}
    need |= {k for k in digests if EVAL_INPUT.fullmatch(k)}
    missing = sorted(k for k in need if digests.get(k) is None)
    if missing:
        raise SystemExit(f"op1 sets: the build's input_digests record no digest for {missing[:6]}: refused")
    keyed = {input_key(paths[n], data_root): n for n in sources}
    absent = sorted(need - set(keyed))
    if absent:
        raise SystemExit(f"op1 sets: the build's eval inputs {absent[:6]} are not under {data_root}: refused")
    for key, name in sorted(keyed.items()):
        if key in digests:
            check_pin(sources[name], digests[key], f"build input {key}")
    return {"authenticated": sorted(k for k in keyed if k in digests),
            "unregistered_screened": sorted(k for k in keyed if k not in digests)}  # fmt: skip


def subset_sources(subsets_dir: Path, inv: dict) -> tuple[list[Source], list[str]]:
    """EVERY registered subset (the inventory's full list, each by its sha256); a missing or changed one refuses.
    Any other JSONL file there is screened too and named in the manifest."""
    out = []
    for name, e in sorted(inv["subsets"].items()):
        out.append(check_pin(read_source(f"subsets/{name}", "eval", subsets_dir / name), e.get("sha256"),
                             "registered subset"))  # fmt: skip
    extra = sorted(str(p.relative_to(subsets_dir)) for p in subsets_dir.rglob("*.jsonl")) if subsets_dir.is_dir() else []
    extra = [n for n in extra if n not in inv["subsets"]]
    out += [read_source(f"subsets/{n}", "eval", subsets_dir / n) for n in extra]
    return out, extra


# --- the prior fresh probes (research/elastic_loop/fresh/standalone.py) ----------------------------------------------
# The standalone probes' namespace is <results>/elastic/mixed/probes_standalone/<build> (standalone.ns_dir); each
# stage's data is fresh/probes/<STAGE>/probe_<STAGE>.jsonl (standalone.stage_paths -> probe.probe_paths under
# fresh_root()), bound by binding_<stage>.json (its data_sha256) after the inventory_<stage>.json screen inventory;
# the seed reservation and manifest are fresh/probes/<STAGE>/seed_<STAGE>.json / manifest_<STAGE>.json, the evaluator's
# runs runs/<stage>/, the report reports/report_<stage>.json and the submitter's attempt ledger
# ledger/<kind>-<stage>-<n>.json (standalone._lp: attempt, submit, start, end, void, noack, acct).
PROBE_STAGES = ("a", "b")  # standalone.STAGES (their data dirs upper-case: slurm.fresh_probes.FRESH)
NS_TAIL = ("elastic", "mixed", "probes_standalone")  # + the build id: standalone.ns_dir()
PROBE_DATA = "fresh/probes/*/probe_*.jsonl"
DRAW_EVIDENCE = ("binding_*.json", "inventory_*.json", "fresh/probes/*/probe_*.jsonl", "fresh/probes/*/manifest_*.json",
                 "fresh/probes/*/seed_*.json", "runs/*", "reports/report_*.json",
                 *(f"ledger/*-{s}-*.json" for s in PROBE_STAGES))  # fmt: skip


def canonical_namespace(home) -> Path:
    """The producer's namespace, derived as standalone.ns_dir() does from the site home:
    ``<home>/results/elastic/mixed/probes_standalone/<build>`` (cluster_plan.Site.results_mixed + the build id)."""
    return Path(os.path.expanduser(str(home))) / "results" / Path(*NS_TAIL) / rc.RECIPE["sources"]["build_id"]


def stage_evidence(ns: Path, stage: str) -> list[str]:
    """Every trace in ``ns`` that stage ``stage`` was drawn (or a draw was under way): its binding, screen inventory,
    any file in its probe directory (data, seed reservation, manifest, evaluator output), its runs, its report and
    any record of its attempt ledger (``ledger/<kind>-<stage>-<n>.json``: a reserved attempt is a draw)."""
    up = stage.upper()
    cands = [ns / f"binding_{stage}.json", ns / f"inventory_{stage}.json", ns / "reports" / f"report_{stage}.json"]
    out = [str(p.relative_to(ns)) for p in cands if p.exists() or p.is_symlink()]
    if (ns / "ledger").is_symlink():
        out.append("ledger")
    elif (ns / "ledger").is_dir():
        out += sorted(str(p.relative_to(ns)) for p in (ns / "ledger").glob(f"*-{stage}-*.json"))
    for d in (ns / "fresh" / "probes" / up, ns / "runs" / stage):
        if d.is_symlink():
            out.append(str(d.relative_to(ns)))
        elif d.is_dir():  # any file (an empty directory alone is no draw)
            out += [str(p.relative_to(ns)) for p in sorted(d.rglob("*")) if p.is_symlink() or not p.is_dir()]
        elif d.exists():
            out.append(str(d.relative_to(ns)))
    return out


def namespace_problems(ns: Path, home=None) -> list[str]:
    """Why ``ns`` is not the registered build's standalone namespace (empty: it is): its FULL resolved path must be
    the producer's :func:`canonical_namespace` of the site ``home`` (default ``rc.home()``: ``$EL_HOME``), resolved
    the same way (another results tree with the same ``elastic/mixed/probes_standalone/<build>`` suffix refuses), and
    ``ns`` no symlink."""
    want = canonical_namespace(rc.home() if home is None else home)
    out = []
    got, want_real = os.path.realpath(ns), os.path.realpath(want)
    if got != want_real:
        out.append(f"{ns} resolves to {got}, not the producer's namespace {want} ({want_real})")
    if ns.is_symlink():
        out.append(f"{ns} is a symlink")
    if ns.exists() and not ns.is_dir():
        out.append(f"{ns} is no directory")
    return out


def _bound_stage(ns: Path, stage: str, data: Path, bpath: Path) -> tuple[Source, dict]:
    if not bpath.is_file() or bpath.is_symlink():
        raise SystemExit(f"op1 sets: {bpath} is no regular file: refused")
    try:
        want = json.loads(bpath.read_bytes()).get("data_sha256")
    except (ValueError, AttributeError):
        raise SystemExit(f"op1 sets: {bpath} is not a binding record: refused") from None
    up = stage.upper()
    src = check_pin(read_source(f"probe/{up}/{data.name}", "eval", data), want, f"probe {up} data bound by {bpath.name}")
    return src, {"binding": bpath.name, "binding_sha256": rc.sha256_file(bpath)}


def probe_sources(ns: Path | None, extra: list[Path], allow_none: bool, home=None) -> tuple[list[Source], dict]:
    """Every prior fresh probe's data under the standalone namespace ``ns`` (anchored to the registered build:
    :func:`namespace_problems`), stage by stage, each stage on its own: data and binding together (the data the
    binding's ``data_sha256``), or neither and no draw evidence of that stage (:func:`stage_evidence`). Data without
    its binding, a binding without its data, a stage with neither but with draw evidence, or a probe file of an
    unknown stage refuses. Plus ``extra`` files. With no probe at all, ``allow_none`` is accepted only when the
    anchored namespace exists without any draw evidence, or is verifiably absent at the canonical path
    (``<results>/elastic/mixed`` is a directory, the namespace does not exist); the case that applied is recorded."""
    if ns is None:
        raise SystemExit("op1 sets: the prior-probe check needs --probe_root (the standalone namespace "
                         "<results>/elastic/mixed/probes_standalone/<build>): refused")  # fmt: skip
    bad = namespace_problems(ns, home)
    if bad:
        raise SystemExit(f"op1 sets: --probe_root {ns} is not the registered build's standalone namespace: {bad}: "
                         "refused")  # fmt: skip
    record: dict = {"namespace": str(ns), "canonical": str(canonical_namespace(rc.home() if home is None else home)),
                    "build_id": rc.RECIPE["sources"]["build_id"], "files": [], "bound": {},
                    "stages": {}}  # fmt: skip
    if ns.is_dir():  # a probe or binding of a stage the producer does not know is never skipped silently
        known = {f"fresh/probes/{s.upper()}/probe_{s.upper()}.jsonl" for s in PROBE_STAGES}
        stray = sorted(str(p.relative_to(ns)) for p in ns.glob(PROBE_DATA) if str(p.relative_to(ns)) not in known)
        stray += sorted(p.name for p in ns.glob("binding_*.json") if p.stem.removeprefix("binding_") not in PROBE_STAGES)
        if stray:
            raise SystemExit(f"op1 sets: {ns} holds probe files of no known stage {stray[:6]}: refused")
    out = []
    for stage in PROBE_STAGES:
        up = stage.upper()
        data = ns / "fresh" / "probes" / up / f"probe_{up}.jsonl"
        bpath = ns / f"binding_{stage}.json"
        has_data, has_binding = data.exists() or data.is_symlink(), bpath.exists() or bpath.is_symlink()
        if has_data and not has_binding:
            raise SystemExit(f"op1 sets: probe {up}'s data {data} has no {bpath.name}: an unbound probe is refused")
        if has_binding and not has_data:
            raise SystemExit(f"op1 sets: {bpath} binds probe {up}, whose data file is missing: refused")
        if has_data:
            src, bound = _bound_stage(ns, stage, data, bpath)
            record["bound"][up] = bound
            record["stages"][up] = {"state": "bound", "data_sha256": src.sha256, **bound}
            out.append(src)
            continue
        evidence = stage_evidence(ns, stage) if ns.is_dir() else []
        if evidence:
            raise SystemExit(f"op1 sets: probe {up} has no data and no binding, but {ns} holds its draw evidence "
                             f"{evidence[:6]}: a probe was drawn and its data is missing: refused")  # fmt: skip
        record["stages"][up] = {"state": "never_drawn", "evidence_found": []}
    out += [read_source(f"probe/{p.parent.name}/{p.name}", "eval", p) for p in extra]
    record["files"] = sorted(s.name for s in out)
    if out:
        if allow_none:
            raise SystemExit("op1 sets: --allow_no_prior_probes, but prior probe files exist: refused")
        record["none_declared"] = False
        return out, record
    if not allow_none:
        raise SystemExit("op1 sets: no prior probe file under --probe_root <ns>/fresh/probes/<stage>/: refused (if no "
                         "fresh probe was ever drawn, say so with --allow_no_prior_probes: the namespace is checked "
                         "for draw evidence and the manifest records it)")  # fmt: skip
    mixed_dir = ns.parent.parent  # <results>/elastic/mixed: the registered results tree the namespace lives in
    if ns.is_dir():
        evidence = sorted(str(p.relative_to(ns)) for g in DRAW_EVIDENCE for p in ns.glob(g))
        if evidence:
            raise SystemExit(f"op1 sets: --allow_no_prior_probes, but {ns} holds draw evidence {evidence[:6]}: a probe "
                             "was drawn and its data is missing: refused")  # fmt: skip
        case = "namespace_present_no_evidence"
    elif ns.is_symlink() or ns.parent.is_symlink() or (ns.parent.exists() and not ns.parent.is_dir()) or (
            not mixed_dir.is_dir() or mixed_dir.is_symlink()):  # fmt: skip
        raise SystemExit(f"op1 sets: --allow_no_prior_probes, but {ns} is absent and {mixed_dir} is no results "
                         "directory: the absence cannot be verified at the canonical path (a mistyped --probe_root?): "
                         "refused")  # fmt: skip
    else:
        case = "namespace_absent_at_canonical_path"
    record.update(none_declared=True, absence=case, absence_checked={
        "namespace_exists": ns.is_dir(), "probes_standalone_exists": ns.parent.is_dir(),
        "results_mixed_exists": mixed_dir.is_dir(), "globs": list(DRAW_EVIDENCE),
        "stage_evidence": {s.upper(): [] for s in PROBE_STAGES}, "found": []})  # fmt: skip
    return out, record


def hand_probe_problems(items: list[dict], records: list[dict], render=None) -> list[str]:
    """Why the hand-probe pair is not ONE complete disclosed probe (empty: it is): ``hand_probe.items`` distinct
    items, each with an id and a prompt; ``hand_probe.items x hand_probe.arms`` records, each (arm, id) once, every
    item under every arm; and (``render``: ``(prompt, effort) -> rendered prompt-id digest``) every record's
    ``prompt_token_ids`` the rendering of its item's prompt at the record's effort."""
    want = rc.RECIPE["sources"]["hand_probe"]
    out = []
    if not all(isinstance(r.get("id"), str) and ev.row_prompts(r) and isinstance(r.get("prompt"), str) for r in items):
        out.append("an item without an id or a prompt")
        return out
    by_id = {r["id"]: r for r in items}
    if len(by_id) != len(items) or len(items) != want["items"]:
        out.append(f"{len(by_id)} distinct items in {len(items)} rows, not {want['items']}")
    if not all(isinstance(r.get("prompt_token_ids"), list) and r["prompt_token_ids"] for r in records):
        out.append("a record without prompt_token_ids")
        return out
    keys = [(r.get("arm"), r.get("id")) for r in records]
    arms = sorted({str(a) for a, _ in keys})
    if len(set(keys)) != len(keys):
        out.append("a repeated (arm, id) record")
    if not {i for _, i in keys} <= set(by_id):
        out.append("records name ids the items file does not hold")
    if len(arms) != want["arms"] or set(keys) != {(a, i) for a in arms for i in by_id} or len(records) != want[
            "items"] * want["arms"]:  # fmt: skip
        out.append(f"{len(records)} records over arms {len(arms)}, not every one of {want['items']} items under "
                   f"{want['arms']} arms")  # fmt: skip
    if render is not None:
        bad = sum(1 for r in records if r.get("id") in by_id and (not isinstance(r.get("effort"), str) or render(
            by_id[r["id"]]["prompt"], r["effort"]) != ER.prompt_ids_digest(r["prompt_token_ids"])))  # fmt: skip
        if bad:
            out.append(f"{bad} records whose prompt_token_ids are not their item's rendered prompt")
    return out


def gather_sources(data_root: Path, subsets_dir: Path, probe_root: Path | None, probe_files: list[Path],
                   hand_items: Path, hand_records: Path, *, allow_no_probes: bool = False,
                   render=None, record: dict | None = None, home=None) -> list[Source]:  # fmt: skip
    """Every training corpus and registered eval / probe file the plan names; each required and, where a pin exists,
    verified against it (the training corpora, the build's splits and manifest, EVERY registered subset, the bound
    probe data); fail closed. The hand probe's items and records must be one complete probe
    (:func:`hand_probe_problems`). ``record`` (a dict) receives what was verified, for the manifest."""
    pins = rc.RECIPE["sources"]
    inv = subset_inventory()
    built, build_rec = build_sources(data_root, inv)
    digests = build_rec["input_digests"]
    out = []
    for n, p in TRAINING.items():  # the Stage-4 corpora by their pins, the Stage-3 rows by the build's input digest
        src = read_source(n, "training", data_root / p)
        want = pins["training_sha256"].get(n) if n != "s3_traces" else digests.get("s3_traces")
        out.append(check_pin(src, want, "training corpus" if n != "s3_traces" else "Stage-3 file the build recorded"))
    subsets, extra_subsets = subset_sources(subsets_dir, inv)
    probes, probe_rec = probe_sources(probe_root, probe_files, allow_no_probes, home)
    evals = {n: data_root / n for n in (*mixed.EXISTING, CAL128)}
    evals.update({p.name: p for p in prep.elastic_eval_files(data_root)})
    evals.update({f"general/{n}": data_root / "general" / n for n in mixed.CAPABILITY_TEST.values()})
    evals.update({f"general/{p.name}": p for p in sorted((data_root / "general").glob("general_eval_*.jsonl"))})
    inputs = {n: read_source(n, "eval", p) for n, p in sorted(evals.items())}
    inputs_rec = authenticate_inputs(inputs, evals, data_root, digests)
    hand = {n: read_source(n, "eval", p) for n, p in (("hand_probe/items", hand_items),
                                                      ("hand_probe/records", hand_records))}  # fmt: skip
    out += [*inputs.values(), *hand.values()] + built + subsets + probes
    by_name = {s.name: s for s in out}
    bad = hand_probe_problems(by_name["hand_probe/items"].rows, by_name["hand_probe/records"].rows, render)
    if bad:
        raise SystemExit(f"op1 sets: the hand probe ({hand_items}, {hand_records}) is not one complete probe: {bad}")
    if record is not None:
        record.update(build=build_rec, build_inputs={**inputs_rec, "s3_traces": digests["s3_traces"]},
                      subset_inventory={"path": pins["subset_inventory"],
                      "sha256": pins["subset_inventory_sha256"], "registered": len(inv["subsets"]),
                      "unregistered_screened": extra_subsets}, prior_probes=probe_rec,
                      hand_probe={"items": len(by_name["hand_probe/items"].rows),
                                  "records": len(by_name["hand_probe/records"].rows),
                                  "rendered_prompts_matched": render is not None},
                      pinned=sorted(n for n in pins["training_sha256"]))  # fmt: skip
    return out


def strip_suffix(text: str) -> str:
    return text[: -len(E.MATH_SUFFIX)] if text.endswith(E.MATH_SUFFIX) else text


def prompt_texts(row: dict) -> list[str]:
    """Every user-facing text of a row, strings only: its prompts (``ev.row_prompts``), ``problem`` and ``question``;
    a registered BFCL row's ``question`` is a nested list of messages, screened by its rendered user prompt (the
    producer's ``prepare_general_traces_data._bfcl_text``)."""
    out = [*ev.row_prompts(row), row.get("problem"), row.get("question")]
    if isinstance(row.get("question"), list):
        out.append(prep._bfcl_text(row))
    return [t for t in out if isinstance(t, str) and t]


def code_of(row: dict) -> str | None:
    """The program of a Python row: its ``code`` field, else the one fenced in its prompt (a trace row has no field)."""
    if isinstance(row.get("code"), str):
        return row["code"]
    for text in ev.row_prompts(row):
        if m := ev._FENCED_PY.search(text):
            return m.group(1)
    return None


def proc_signature(row: dict) -> tuple[str, ...] | None:
    """The op-family signature read back from a procedural row's CODE (labels never trusted)."""
    if row.get("domain") != "proc" or (code := code_of(row)) is None:
        return None
    comp = E.proc_composition(code)
    return E.signature(comp) if comp else None


class Screen:
    """Accept / reject, machine-only (only reasons and counts come out). Indexed: every source, then every accepted
    OP1 item under the origin ``op1_R`` / ``op1_E`` (so within- and cross-set matches are named apart)."""

    # a candidate of a role may not share a procedural signature with these origins
    FORBIDDEN_SIGS = {"R": ("eval", "op1_E"), "E": ("training", "op1_R")}

    def __init__(self, sources: list[Source], render=None):
        self.ids: dict[str, str] = {}
        self.keys: dict[str, str] = {}
        self.sigs: dict[str, set] = {}
        self.prompt_ids: dict[str, str] = {}  # rendered prompt-id digest -> origin (eval records: no prompt text)
        self.render = render
        self.decontam = E.DecontamIndex()
        self.near = mixed.NearCopyIndex()
        for s in sources:
            for r in s.rows:
                self._index(r, s.kind)

    def _index(self, r: dict, origin: str) -> None:
        if isinstance(r.get("id"), str):
            self.ids.setdefault(r["id"], origin)
        for k in ev.task_keys(r):
            self.keys.setdefault(k, origin)
        if isinstance(r.get("prompt_token_ids"), list) and r["prompt_token_ids"]:
            self.prompt_ids.setdefault(ER.prompt_ids_digest(r["prompt_token_ids"]), origin)
        code = code_of(r) if r.get("domain") in E.PY_DOMAINS or "code" in r else None
        if code is not None:  # by content (prep.index_elastic_rows): the program, never the shared prompt wrapper
            self.decontam.add(f"{origin}|{'proc' if r.get('domain') == 'proc' else 'py'}", code, code=code)
        else:
            for text in dict.fromkeys(t for t in prompt_texts(r) if isinstance(t, str) and t):
                self.decontam.add(f"{origin}|text", strip_suffix(text))
        near = [k for k in (mixed.near_copy_key(r), *mixed.text_near_copy_keys(r)) if k is not None]
        for key in near:
            self.near.add(f"{origin}|{r.get('id')}", *key)
        if (sig := proc_signature(r)) is not None:
            self.sigs.setdefault(origin, set()).add(sig)

    @staticmethod
    def _named(reason: str, origin: str) -> str:
        return f"op1_{reason}" if origin.startswith("op1_") else reason

    def reason(self, row: dict, role: str, code_ok: bool) -> str | None:
        """Why ``row`` (a candidate of set ``role``) is rejected, or ``None``. ``code_ok``: the candidate's own code
        check passed (a procedural program of its band and composition set, read from its code); only then may it
        share a 13- / 8-word op-template run with a procedural entry."""
        if row["id"] in self.ids:
            return self._named("id", self.ids[row["id"]])
        if self.render is not None and (o := self.prompt_ids.get(self.render(row["prompt"]))) is not None:
            return self._named("rendered_prompt", o)
        hit = next((k for k in sorted(ev.task_keys(row)) if k in self.keys), None)
        if hit is not None:
            return self._named("content", self.keys[hit])
        sig = proc_signature(row)
        if sig is not None:
            bad = [o for o in self.FORBIDDEN_SIGS[role] if sig in self.sigs.get(o, ())]
            if bad:
                return self._named("signature", bad[0])
        near = mixed.near_copy_key(row)
        if near is not None:
            found, unclear = self.near.screen(*near)
            if found:
                return self._named("near_copy", str(found[0][0]))
            if unclear:
                return self._named("near_copy_ambiguous", str(unclear[0][0]))
        texts = [row.get("problem")] if row["domain"] in E.MATH_DOMAINS else ev.row_prompts(row)
        for rule, bench in dict.fromkeys(h for t in texts if t for h in self.decontam.hits(strip_suffix(t))):
            if not template_exempt(row, rule, bench, code_ok):
                return self._named(f"decontam_{rule}", bench)
        return None

    def accept(self, row: dict, role: str) -> None:
        self._index(row, f"op1_{role}")
        if self.render is not None:
            self.prompt_ids.setdefault(self.render(row["prompt"]), f"op1_{role}")


def template_exempt(row: dict, rule: str, bench: str, code_ok: bool) -> bool:
    """A procedural candidate may share a 13- / 8-word op-template run (``prep.TEMPLATE_RULES``) with a PROCEDURAL
    entry only (any origin: both are composed from the same op templates), and only when its own code check passed."""
    return row.get("domain") == "proc" and code_ok and rule in prep.TEMPLATE_RULES and bench.endswith("|proc")


# --- candidates ------------------------------------------------------------------------------------------------------


def gsm8k_candidates(pool: list[dict], key: str) -> list[dict]:
    """The pool's GSM8K-train rows in canonical order (ascending train index), then in the keyed seed order."""
    rows = []
    for r in pool:
        m = GSM8K_ID.fullmatch(str(r.get("id")))
        if r.get("domain") == "gsm8k":
            if m is None:
                raise SystemExit(f"op1 sets: a gsm8k pool row has a non-canonical id {r.get('id')!r}: refused")
            rows.append((int(m.group(1)), r))
    rows.sort(key=lambda t: t[0])
    if len({i for i, _ in rows}) != len(rows):
        raise SystemExit("op1 sets: repeated GSM8K train index in the pool: refused")
    return sorted((r for _, r in rows), key=lambda r: rc.sha256_bytes(f"{key}|{r['id']}".encode()))


def gsm8k_problems(row: dict) -> list[str]:
    out = list(ev.prompt_field_problems(row))
    gold = row.get("answer")
    if not isinstance(gold, str) or not gold.strip():
        out.append("no gold")
    elif not E.grade_item({"domain": "gsm8k", "answer": gold}, f"The answer is $\\boxed{{{gold}}}$.")["correct"]:
        out.append("gold not gradeable")
    return out


def proc_problems(row: dict, want_set: str, executor) -> list[str]:
    """Why a procedural row is not a gradeable easy-band program of ``want_set``: band and set from its CODE, gold
    re-executed in the strict executor, typed-literal grader accepts the gold and refuses the other sequence type."""
    if want_set == "B":
        return G.proc_problems(row, executor)
    out = list(E.proc_band_problems(row, rc.RECIPE["sets"]["proc_band"], want_set))
    res = executor.run(row["code"], row["call"])
    gold = ast.literal_eval(row["answer"])
    if res.status != "ok" or not PX.strict_equal(res.value, gold):
        out.append("gold does not re-execute to its answer")
    if not E.grade_python(row["answer"], row["answer"])["correct"]:
        out.append("the typed-literal grader refuses the gold literal")
    if isinstance(gold, (list, tuple)):
        flipped = repr(tuple(gold) if isinstance(gold, list) else list(gold))
        if E.grade_python(flipped, row["answer"])["correct"]:
            out.append("the typed-literal grader accepts the other sequence type")
    return out


def invalid_reason(problem: str) -> str:
    """A rejection-count key for a candidate's own check: the problem with its numbers masked (no item text)."""
    return "invalid:" + re.sub(r"-?\d+", "N", problem)[:80]


def fill(cands, n: int, role: str, family: str, screen: Screen, problems, rejections: Counter) -> list[dict]:
    """The first ``n`` candidates (in order) that pass their own checks and the screen; each accepted joins the
    screen at once. A shortfall fails closed. A procedural candidate reaches the screen only after its code check
    (band, composition set, gold re-executed, typed-literal grading) passed, which is what its ``code_ok`` says."""
    picked = []
    for cand in cands if n > 0 else ():
        bad = problems(cand)
        if bad:
            rejections[invalid_reason(bad[0])] += 1
            continue
        why = screen.reason(cand, role, code_ok=cand.get("domain") == "proc" and not bad)
        if why is not None:
            rejections[why] += 1
            continue
        row = {**cand, "op1_set": role, "op1_family": family}
        screen.accept(row, role)
        picked.append(row)
        if len(picked) >= n:  # stop before pulling another: a shared stream's next candidate stays for the next fill
            break
    if len(picked) < n:
        raise SystemExit(f"op1 sets: {role} {family}: only {len(picked)}/{n} candidates pass; rejections "
                         f"{dict(rejections)}: refused (no hand replacement)")  # fmt: skip
    return picked


def build(sources: list[Source], pool: list[dict], counts: dict, executor, *, seed: int = rc.RECIPE["seed"],
          render=None) -> dict:  # fmt: skip
    """``{"E": rows, "R": rows, "rejections": {...}}``: E filled first, then R, family by family. ``render``
    (``prompt -> rendered prompt-id digest``) adds the rendered-prompt screen."""
    cfg = rc.RECIPE["sets"]
    screen = Screen(sources, render)
    gsm = gsm8k_candidates(pool, cfg["gsm8k_selection_key"])
    avoid = {E.norm_code(c) for s in sources for r in s.rows if r.get("domain") in E.PY_DOMAINS and (c := code_of(r))}
    rej: dict = {}
    out: dict = {}
    gsm_iter = iter(gsm)  # one stream: E's skipped / taken candidates are never revisited by R
    for role in cfg["fill_order"]:
        want = counts[role]
        rej[role] = {f: Counter() for f in rc.FAMILIES}
        got_g = fill(gsm_iter, want["gsm8k"], role, "gsm8k", screen, gsm8k_problems, rej[role]["gsm8k"])
        limit = cfg["proc_draw_factor"] * want["proc_easy"]
        if role == "E":
            stream = G.proc_stream(cfg["proc_E_stage"], cfg["proc_band"], seed, executor, avoid, limit)
            want_set = "B"
        else:
            stream = E.generate_proc(cfg["proc_R_split"], limit, seed, executor, avoid_codes=avoid,
                                     band=cfg["proc_band"])  # fmt: skip
            want_set = "A"
        got_p = fill(stream, want["proc_easy"], role, "proc_easy", screen,
                     lambda r, s=want_set: proc_problems(r, s, executor), rej[role]["proc_easy"])  # fmt: skip
        avoid |= {E.norm_code(r["code"]) for r in got_p}
        out[role] = E.interleave_weighted({"gsm8k": got_g, "proc_easy": got_p},
                                          {"gsm8k": len(got_g), "proc_easy": len(got_p)})  # fmt: skip
    out["rejections"] = {r: {f: dict(sorted(c.items())) for f, c in v.items()} for r, v in rej.items()}
    return out


# --- manifest --------------------------------------------------------------------------------------------------------


def renderer(mini_tokenizer: str | None, effort: str):
    """``(prompt, effort=<the rollout's>) -> rendered prompt-id digest`` with the Mini tokenizer (the harness's
    rendering), or ``None``."""
    if mini_tokenizer is None:
        return None
    from transformers import AutoTokenizer  # noqa: PLC0415 - the cluster's venv; CPU tests pass --no_render

    tok = AutoTokenizer.from_pretrained(mini_tokenizer, local_files_only=True)
    sp = ev.special_ids(tok)
    return lambda prompt, eff=effort: ER.prompt_ids_digest(ev.prompt_ids(tok, prompt, eff, sp))


def item_pin(row: dict, render) -> dict:
    return {
        "id": row["id"],
        "family": row["op1_family"],
        "domain": row["domain"],
        "prompt_sha256": rc.sha256_bytes(row["prompt"].encode()),
        "rendered_prompt_sha256": render(row["prompt"]) if render else None,
        "gold_sha256": rc.digest(row["answer"]),
    }


def code_digests() -> dict:
    return {p: rc.sha256_file(rc.ROOT / p) for p in CODE_FILES}


def write_frozen(path: Path, blob: bytes) -> None:
    """Write once, read-only, confined (no symlink followed: :func:`recipe.write_once`); an existing file must
    already hold exactly these bytes."""
    if path.exists() and not path.is_symlink() and path.read_bytes() != blob:
        raise SystemExit(f"op1 sets: {path} exists with other bytes: the frozen sets are never rewritten")
    rc.write_once(path, blob)


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True, help="$H/data/elastic_loop")
    p.add_argument("--subsets_dir", required=True, help="the registered tier subsets (data/elastic_loop/subsets/<build>)")
    p.add_argument("--probe_root", default=None, help="the standalone probes' namespace, exactly "
                   "<results>/elastic/mixed/probes_standalone/<build> (the registered build): each stage's "
                   "fresh/probes/<stage>/probe_<stage>.jsonl verified against its binding_<stage>.json")  # fmt: skip
    p.add_argument("--home", default=None, help="the site home $H whose results tree holds the producer's namespace "
                   "(default $EL_HOME, else ~/halo-inkling: as the jobs and standalone.py set it)")  # fmt: skip
    p.add_argument("--probe_file", action="append", default=[], help="an extra prior probe file (repeatable)")
    p.add_argument("--allow_no_prior_probes", action="store_true",
                   help="no fresh probe was ever drawn: accepted only when the anchored --probe_root holds no draw "
                   "evidence (binding, screen inventory, seed reservation, manifest, data, runs or report), or is "
                   "absent while <results>/elastic/mixed exists; which case applied is recorded")  # fmt: skip
    p.add_argument("--hand_probe_items", required=True, help="the disclosed 20-item hand probe's items (prompts)")
    p.add_argument("--hand_probe_records", required=True,
                   help="its eval records (results/elastic/exploratory/user_probe_20/records.jsonl)")  # fmt: skip
    p.add_argument("--out", required=True)
    p.add_argument("--mini_tokenizer", default=None, help="Mini's snapshot dir: pins the rendered-prompt digests")
    p.add_argument("--no_render", action="store_true", help="tests only: no rendered-prompt digests (jobs refuse it)")
    a = p.parse_args(argv)
    if (a.mini_tokenizer is None) == (not a.no_render):
        raise SystemExit("op1 sets: pass --mini_tokenizer (or, in tests only, --no_render)")
    if a.mini_tokenizer is not None and (bad := rc.mini_snapshot_problems(a.mini_tokenizer, "--mini_tokenizer")):
        raise SystemExit(f"op1 sets: {bad[0]}: refused")
    out = rc.check_output(a.out)  # inside $H/op1, never a registered tree
    data_root = Path(os.path.expanduser(a.data_root))
    cfg, recipe = rc.RECIPE["sets"], rc.RECIPE
    render = renderer(a.mini_tokenizer, recipe["rollout"]["effort"])
    verified: dict = {}
    sources = gather_sources(data_root, Path(os.path.expanduser(a.subsets_dir)),
                             Path(os.path.expanduser(a.probe_root)) if a.probe_root else None,
                             [Path(os.path.expanduser(f)) for f in a.probe_file],
                             Path(os.path.expanduser(a.hand_probe_items)),
                             Path(os.path.expanduser(a.hand_probe_records)),
                             allow_no_probes=a.allow_no_prior_probes, render=render, record=verified,
                             home=a.home)  # fmt: skip
    pool_src = read_source("train_math_pool", "pool", data_root / POOL)
    stage1 = read_source_json(data_root / STAGE1_MANIFEST)
    recorded = ((stage1.get("files") or {}).get(POOL) or {}).get("sha256")
    if recorded != pool_src.sha256 or not stage1.get("gsm8k_rev"):
        raise SystemExit(f"op1 sets: {POOL} is not the file the Stage-1 manifest records, or no pinned gsm8k_rev: "
                         "refused")  # fmt: skip
    if verified["build"]["input_digests"].get(f"stage1:{POOL}") != pool_src.sha256:
        raise SystemExit(f"op1 sets: {POOL} is not the Stage-1 pool the mixed build recorded (input_digests): refused")
    with PX.SafeExecutor(mode=cfg["executor"]["mode"], timeout_s=cfg["executor"]["timeout_s"]) as ex:
        sets = build(sources, pool_src.rows, cfg, ex, render=render)
    out = rc.check_output_dir(out)  # created confined, no symlink inside
    files, pins = {}, {}
    for role in ("E", "R"):
        blob = rc.jsonl_bytes(sets[role])
        name = cfg["files"][role]
        write_frozen(out / name, blob)
        files[role] = {"file": name, "sha256": rc.sha256_bytes(blob), "n": len(sets[role]),
                       "by_family": dict(Counter(r["op1_family"] for r in sets[role]))}  # fmt: skip
        pins[role] = [item_pin(r, render) for r in sets[role]]
    manifest = {
        "schema": SCHEMA,
        "plan": recipe["plan"],
        "plan_version": recipe["plan_version"],
        "seed": recipe["seed"],
        "recipe": cfg,
        "rendering": {"tokenizer": a.mini_tokenizer, "effort": recipe["rollout"]["effort"]} if render else None,
        "sets": {role: {**files[role], "ids": [r["id"] for r in sets[role]], "items": pins[role]} for role in files},
        "gsm8k": {"pool": str(data_root / POOL), "pool_sha256": pool_src.sha256,
                  "stage1_manifest_sha256": rc.sha256_file(data_root / STAGE1_MANIFEST),
                  "revision": stage1["gsm8k_rev"], "canonical_order": "ascending openai/gsm8k train index",
                  "selection": f"sha256('{cfg['gsm8k_selection_key']}|' + id) ascending; a rejected candidate is "
                               "skipped and the next refills; E then R from one stream"},  # fmt: skip
        "proc": {"holdout_key": E.HOLDOUT_KEY, "R_split": cfg["proc_R_split"],
                 "E_split": G.proc_split(cfg["proc_E_stage"], cfg["proc_band"]), "band": cfg["proc_band"],
                 "seed": recipe["seed"], "generator": G.GENERATOR_VERSION, "grader": E.GRADER_VERSION,
                 "executor": cfg["executor"]},  # fmt: skip
        "screen": {"policy": ev.MIXED_SCREENING_POLICY, "rules": ["id", "rendered_prompt", "content", "signature",
                   "near_copy", "near_copy_ambiguous", "decontam_*"], "decontam_index": "by content: Python rows by "
                   "program, math by problem, other rows by prompt", "template_exemption": "13- / 8-word runs vs "
                   "procedural entries only, after the candidate's code check passed", "rendered_prompt_screen":
                   bool(render), "op1_prefix": "a match with an item accepted earlier in R / E"},  # fmt: skip
        "sources": [{"name": s.name, "kind": s.kind, "path": s.path, "sha256": s.sha256, "rows": len(s.rows)}
                    for s in sources],  # fmt: skip
        "verified_sources": {k: v for k, v in verified.items() if k != "prior_probes"},
        "prior_probes": {"root": a.probe_root, **verified["prior_probes"]},
        "rejections": sets["rejections"],
        "code": code_digests(),
    }
    blob = rc.canonical(manifest) + b"\n"
    write_frozen(out / cfg["files"]["manifest"], blob)
    sha = rc.sha256_bytes(blob)
    log({role: files[role] for role in files}, "rejections", sets["rejections"])
    log(f"manifest {out / cfg['files']['manifest']} sha256 {sha}")
    print(f"EXPECTED_OP1_SETS_SHA256={sha}")
    return manifest


if __name__ == "__main__":
    main()
