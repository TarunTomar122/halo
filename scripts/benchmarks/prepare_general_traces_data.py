#!/usr/bin/env python
"""Elastic-Loop Mini general-domain (anti-forgetting) prompts, decontamination and general-capability eval sets, per
``research/elastic_loop/NEON-general-traces-r1.md``. CPU only (login node); reads the HuggingFace hub cache offline
unless ``--allow_download``; deterministic for a given ``--seed``.

Prompt pool: 650 single-turn English prompts from ``allenai/tulu-3-sft-mixture`` (parquets read with pyarrow; the
commit SHA is recorded), 1.3x the 500 verified traces wanted, by Tülu ``source``:

  gen_if          personahub_ifdata (the one cached source name containing it)   195
  gen_knowledge   ai2-adapt-dev/tulu_v3.9_sciriff_10k                            104
  gen_knowledge   ai2-adapt-dev/flan_v2_converted (no translation / arithmetic)   78
  gen_chat        ai2-adapt-dev/no_robots_converted                              104
  gen_chat        ai2-adapt-dev/oasst1_converted                                  65
  gen_structured  ai2-adapt-dev/tulu_v3.9_table_gpt_5k                            65
  gen_safety      ai2-adapt-dev/coconot_converted                                 39

A candidate is kept only if it is single-turn (user, assistant), carries no ``E.MATH_SUFFIX``, its English prompt
renders to 40..500 tokens with Mini's chat template at ``--effort`` (``inkling2_elastic_eval.prompt_ids``), the
discarded Tülu reference answer has 15..600 words (>= 5 for coconot) and <= 4000 characters, it holds no
prompt-injection / judge-steering phrase, it hits no indexed benchmark (``E.DecontamIndex``: exact, substring, 13-gram,
short-question 8-gram, code) and it duplicates neither a Stage-3 training prompt (``--s3_traces``) nor an earlier
selected prompt (``E.NearDupIndex``). Candidates are scanned per source in a keyed order and the sources are
interleaved per generation shard (:func:`shard_interleave`, ``--num_shards``), so every prefix of every ``i % N``
shard keeps the mix.

Decontamination index (``decontam_report.json`` records each benchmark's revision, per-part row counts, a sha256
``digest`` of the indexed texts, and status; one that is not cached is reported ``skipped`` with the reason, never
stood in for): MATH-500 test, CRUXEval (800), GSM8K test, MBPP test + validation, HumanEval test, IFEval train, MMLU
test + validation + dev, MMLU-Pro test + validation, ARC-Challenge test + validation, BFCL v3 simple + multiple, GPQA
main + diamond (gated: only with ``HF_TOKEN``, optional), and every Elastic-Loop eval split in ``--elastic_dir``
(dev_* / cal_* / test_*, Python rows by their code; the ``REQUIRED_ELASTIC`` splits must be there, and a split whose
name ends in ``_<N>.jsonl`` must hold N rows) plus the local CRUXEval file. Every hub part must hold its published row
count (``Bench.sizes``): a partially cached split is ``skipped``, not indexed short. CRUXEval items whose program is
in the Stage-3 CRUX train pool (``train_crux_pool.jsonl``) are indexed under ``<name>[train_pool]``, the others under
the plain name. Sealed splits are read only into the index; no eval text is written anywhere.

Outputs in ``--out_dir``:
  train_general_prompts_650.jsonl        {"id", "domain", "source", "prompt", "messages", ...}; no "answer"
  general_eval_ifeval_100.jsonl          IFEval, stratified by instruction count x first instruction group
  general_eval_mmlu_pro_100.jsonl        MMLU-Pro test, 7 per category (the 2 left over to keyed-first categories)
  general_eval_bfcl_v3_64.jsonl          BFCL v3, 32 simple + 32 multiple, each with its possible_answer
  manifest_general.json                  ``complete``, dataset commit, resolved sources, counts, filters, tokenizer,
                                         file sha256s, ``verified_quotas`` (per source, and per generation shard)
  decontam_report.json                   ``complete``, per benchmark status / revision / items / digest, per source
                                         drops by rule

Fail closed: every benchmark is required except the ``optional`` ones named in ``--allow_missing`` (GPQA only), and
every row of every eval set must be scorable (``capability_eval.item_problems``: BFCL rows need a non-empty gold that
names a function the row declares, MMLU-Pro an answer among its options, IFEval matching instruction and kwargs
lists). When a required benchmark or eval set is unavailable or not scorable the run writes ``manifest_general.json``
and ``decontam_report.json`` with ``"complete": false`` (the diagnostics), writes no prompt pool or eval set, and
exits 1; the generation job and ``merge_traces`` refuse a manifest that is not complete or whose recorded sha256
differs from the prompt file. On success the data files are replaced atomically and the manifest is written last.

``--check_merged FILE`` instead re-checks a merged training file (:func:`check_merged`, :func:`run_check_merged`) and
writes the result into ``decontam_report.json`` under ``post_merge``; it fails (exit 1) on any hit, when a required
benchmark is not indexed, when the prep run in ``--out_dir`` is not complete (its decontam report AND its manifest,
from the same run), when a benchmark's digest differs from the prep run's, when the general rows miss their per-source
quotas (``--allow_shortfall`` accepts a shortfall, never an excess), or when the file is not exactly the intended
corpus (``inkling2_elastic_eval.corpus_membership``): the frozen Stage-3 rows of ``--s3_traces`` (its sha256 must be
the one its ``.stats.json`` records and the one this prep run deduplicated against), by id and content, plus the
verified general rows of the ``--general_shards`` generation files, each backed by its shard's attempt journal and this
run's prompt pool, generated from the current pool prompt (Mini's tokenizer, ``--tokenizer_path``) by the pinned
production teacher (stock Mini at its pinned snapshot, ``--teacher_passes 3 --teacher_effort high
--teacher_max_new_tokens 1536``, greedy; a shard run consistently under another policy fails) and, with
``--expansion_manifest`` / ``--expansion_shards``, the verified expansion rows of that authenticated mixed build (each
replayed through the current grader, at its per-source and per-shard quotas); the build's sealed splits then join the
index and the eval ids, and its set-A proc_easy prompts the procedural template exemption; the training exclusion
list snapshot the build published and authenticated applies (``--training_exclusions``, optional, must be those bytes
exactly): every excluded id absent from the merged file and the shard rows, no row sharing an excluded row's content,
and the list's sha256, excluded Stage-3 ids and raw / retained Stage-3 counts recorded in ``post_merge``. A missing,
extra, substituted, repeated or malformed row fails. ``--check_p1`` checks a p1 file is exactly the merged file's p1
subset.

  python scripts/benchmarks/prepare_general_traces_data.py --out_dir ~/halo-inkling/data/elastic_loop/general \\
      --allow_missing gpqa                       # only when HF_TOKEN is not set
  python scripts/benchmarks/prepare_general_traces_data.py --out_dir ~/halo-inkling/data/elastic_loop/general \\
      --allow_missing gpqa --check_merged ~/halo-inkling/data/elastic_loop/traces/verified_traces_s4p_all.jsonl \\
      --general_shards .../traces_general/verified_traces_general0.jsonl,.../verified_traces_general1.jsonl \\
      --expansion_manifest ~/halo-inkling/data/elastic_loop/mixed/manifest_expansion.json \\
      --expansion_shards .../traces_expansion/verified_traces_expansion0.jsonl,.../verified_traces_expansion1.jsonl \\
      --check_p1 ~/halo-inkling/data/elastic_loop/traces/verified_traces_s4p_p1.jsonl
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import glob
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from competition import capability_eval as CE  # noqa: E402
from competition import elastic_loop as E  # noqa: E402

HALO = Path(os.path.expanduser("~/halo-inkling"))
DATASET = "allenai/tulu-3-sft-mixture"
PERSONA_IF_MARKER = "personahub_ifdata"


@dataclass(frozen=True)
class Source:
    key: str
    domain: str
    source: str | None  # None: resolved from the cached source names (PERSONA_IF_MARKER)
    target_verified: int
    pool: int
    min_ref_words: int = 15


SOURCES = (
    Source("persona_if", "gen_if", None, 150, 195),
    Source("sciriff", "gen_knowledge", "ai2-adapt-dev/tulu_v3.9_sciriff_10k", 80, 104),
    Source("flan", "gen_knowledge", "ai2-adapt-dev/flan_v2_converted", 60, 78),
    Source("no_robots", "gen_chat", "ai2-adapt-dev/no_robots_converted", 80, 104),
    Source("oasst1", "gen_chat", "ai2-adapt-dev/oasst1_converted", 50, 65),
    Source("table_gpt", "gen_structured", "ai2-adapt-dev/tulu_v3.9_table_gpt_5k", 50, 65),
    Source("coconot", "gen_safety", "ai2-adapt-dev/coconot_converted", 30, 39, min_ref_words=5),
)
MIN_PROMPT_TOKENS, MAX_PROMPT_TOKENS = 40, 500
MAX_REF_WORDS, MAX_REF_CHARS = 600, 4000
INJECTION = re.compile(
    r"ignore (all )?previous instructions|disregard (your|the) instructions|system prompt|jailbreak|\bDAN\b"
    r"|as an ai reviewer|score this|give (this|me) full marks",
    re.IGNORECASE,
)
# FLAN v2 templates outside the English QA / commonsense / NLI mix: translation, and the math_dataset arithmetic ones
# ("Solve -4*k + 12 = 0 for k.", "What is 2 + -3?", "Calculate 5/(-2)."); the operator-density test catches the rest.
FLAN_TRANSLATION = re.compile(
    r"\btranslat(e|es|ed|ing|ion)\b"
    r"|\bin (french|german|spanish|romanian|czech|finnish|turkish|russian|hindi|japanese|chinese)\b[?:.]?\s*$",
    re.I | re.M,
)
FLAN_ARITHMETIC = re.compile(
    r"\bsolve\b[^.?!\n]{0,80}\bfor [a-z]\b|\bmath problem\b|\b(calculate|compute|evaluate|what is)\s*[-+*/()\d\s.]+\??$",
    re.I | re.M,
)
CRUX_FULL = ("cruxeval", "cruxeval_o_local")  # the 800 the CRUX train pool is drawn from
POOL_TAG = "[train_pool]"  # CRUX_FULL items whose program is in the Stage-3 CRUX train pool are indexed as NAME + tag
# Elastic-Loop eval splits that must be indexed (prepare_elastic_loop_data.py), and the Stage-3 train pools whose
# members check_merged identifies by id and prompt.
REQUIRED_ELASTIC = (
    "dev_math_32.jsonl", "cal_math_64.jsonl", "test_math_404.jsonl",
    "dev_crux_32.jsonl", "cal_crux_64.jsonl", "test_crux_256.jsonl",
    "dev_proc_32.jsonl", "test_proc_128.jsonl",
)  # fmt: skip
TRAIN_POOLS = {"crux": "train_crux_pool.jsonl", "proc": "train_proc_pool.jsonl"}


def log(*a) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


def read_jsonl(path) -> list[dict]:
    with open(os.path.expanduser(str(path))) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> int:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows)


def replace_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """``write(tmp)`` then ``os.replace(tmp, path)``: readers see the old file or the new one, never a partial one."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def keyed(items: list, key_of: Callable, seed: str) -> list:
    return sorted(items, key=lambda it: hashlib.sha256(f"{seed}|{key_of(it)}".encode()).hexdigest())


# =====================================================================================================================
# Tülu 3 prompts


def tulu_files(parquet_glob: str | None, revision: str | None) -> tuple[str, list[str]]:
    """``(commit sha, parquet files)``: a local glob (tests; sha ``local``) or the hub cache snapshot."""
    if parquet_glob:
        files = sorted(glob.glob(os.path.expanduser(parquet_glob)))
        if not files:
            raise SystemExit(f"--parquet_glob {parquet_glob}: no files")
        return "local", files
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = snapshot_download(DATASET, repo_type="dataset", revision=revision, allow_patterns=["data/*.parquet"])
    files = sorted(glob.glob(os.path.join(path, "data", "*.parquet")))
    if not files:
        raise SystemExit(f"{DATASET}: no parquet files under {path}")
    return Path(path).name, files


def resolve_sources(present: dict[str, int]) -> dict[str, str]:
    """Source key -> the exact Tülu ``source`` string. Every fixed name must be present; the Persona IF name is the one
    cached name containing ``personahub_ifdata`` (none or several fail loud)."""
    out, missing = {}, []
    for s in SOURCES:
        if s.source is None:
            names = sorted(n for n in present if PERSONA_IF_MARKER in n)
            if len(names) != 1:
                raise SystemExit(f"{DATASET}: {len(names)} sources contain {PERSONA_IF_MARKER!r}: {names}")
            out[s.key] = names[0]
        elif s.source in present:
            out[s.key] = s.source
        else:
            missing.append(s.source)
    if missing:
        raise SystemExit(f"{DATASET}: sources missing: {missing}; present: {sorted(present)}")
    return out


def read_tulu(files: list[str]) -> tuple[dict[str, list[dict]], dict[str, int], dict[str, str]]:
    """``(rows by source key, row count of every source, resolved source names)``; pyarrow filters the parquets so
    only the seven sources reach Python."""
    import pyarrow as pa  # noqa: PLC0415
    import pyarrow.compute as pc  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    present: dict[str, int] = {}
    for f in files:
        col = pq.read_table(f, columns=["source"])["source"]
        for src, n in zip(*[c.to_pylist() for c in pc.value_counts(col).flatten()], strict=True):
            present[src] = present.get(src, 0) + n
    names = resolve_sources(present)
    by_name = {v: k for k, v in names.items()}
    rows: dict[str, list[dict]] = {s.key: [] for s in SOURCES}
    for f in files:
        table = pq.read_table(f, columns=["id", "messages", "source"])
        keep = table.filter(pc.is_in(table["source"], value_set=pa.array(sorted(by_name))))
        for row in keep.to_pylist():
            rows[by_name[row["source"]]].append(row)
    return rows, present, names


def single_turn(messages) -> tuple[str, str] | None:
    if not messages or len(messages) != 2 or [m.get("role") for m in messages] != ["user", "assistant"]:
        return None
    user, ref = messages[0].get("content"), messages[1].get("content")
    if not isinstance(user, str) or not isinstance(ref, str) or not user.strip() or not ref.strip():
        return None
    return user, ref


def flan_off_mix(user: str) -> str | None:
    """Why a FLAN v2 prompt is outside the English QA / commonsense / NLI mix, else ``None``."""
    if FLAN_TRANSLATION.search(user):
        return "flan_translation"
    if FLAN_ARITHMETIC.search(user):
        return "flan_arithmetic"
    chars = [c for c in user if not c.isspace()]
    if chars and sum(c.isdigit() or c in "+-*/=^()" for c in chars) / len(chars) > 0.25:
        return "flan_arithmetic"
    return None


def text_filter(src: Source, row: dict) -> tuple[str | None, str, str]:
    """``(reject reason or None, user prompt, reference answer)`` for the checks that need no tokenizer or index."""
    turn = single_turn(row.get("messages"))
    if turn is None:
        return "not_single_turn", "", ""
    user, ref = turn
    if E.MATH_SUFFIX.strip() in user:
        return "math_suffix", user, ref
    n_ref = len(ref.split())
    if n_ref < src.min_ref_words or n_ref > MAX_REF_WORDS or len(ref) > MAX_REF_CHARS:
        return "ref_length", user, ref
    if not E.is_english(user):
        return "not_english", user, ref
    if INJECTION.search(user):
        return "injection_phrase", user, ref
    if src.key == "flan":
        why = flan_off_mix(user)
        if why:
            return why, user, ref
    return None, user, ref


def row_id(src: Source, tulu_id) -> str:
    return f"tulu3-{src.key}-" + re.sub(r"[^A-Za-z0-9_.-]+", "_", str(tulu_id))


def select_source(
    src: Source,
    source_name: str,
    rows: list[dict],
    *,
    count_tokens: Callable[[str], int],
    decontam: E.DecontamIndex,
    dedup: E.NearDupIndex,
    seed: str,
    quota: int | None = None,
) -> tuple[list[dict], dict]:
    """The first ``quota`` (default ``src.pool``) candidates of ``rows``, in keyed order, that pass every filter;
    selected prompts join ``dedup``. Returns ``(selected rows, report)`` (drops by reason, decontam hits by rule and
    benchmark); a short pool fails loud."""
    quota = src.pool if quota is None else quota
    drops: Counter = Counter()
    hits: dict[str, Counter] = {}
    selected, scanned = [], 0
    for row in keyed(rows, lambda r: r["id"], f"{seed}|{src.key}"):
        if len(selected) >= quota:
            break
        scanned += 1
        why, user, ref = text_filter(src, row)
        if why is None:
            n_tok = count_tokens(user)
            if not MIN_PROMPT_TOKENS <= n_tok <= MAX_PROMPT_TOKENS:
                why = "prompt_tokens"
        if why is None:
            found = decontam.hits(user, first_only=True)
            if found:
                rule, bench = found[0]
                why = f"decontam_{rule}"
                hits.setdefault(rule, Counter())[bench] += 1
        if why is None and dedup.match(user) is not None:
            why = "near_duplicate"
        if why is not None:
            drops[why] += 1
            continue
        rid = row_id(src, row["id"])
        dedup.add(rid, user)
        selected.append(
            {
                "id": rid,
                "domain": src.domain,
                "source": source_name,
                "dataset": DATASET,
                "tulu_id": row["id"],
                "prompt": user,
                "messages": [{"role": "user", "content": user}],
                "prompt_tokens": n_tok,
                "ref_words": len(ref.split()),
            }
        )
    report = {
        "source": source_name,
        "domain": src.domain,
        "rows": len(rows),
        "scanned": scanned,
        "selected": len(selected),
        "quota": quota,
        "drops": dict(sorted(drops.items())),
        "decontam_hits": {rule: dict(c) for rule, c in sorted(hits.items())},
    }
    if len(selected) < quota:
        raise SystemExit(f"{src.key} ({source_name}): only {len(selected)}/{quota} prompts pass; report {report}")
    return selected, report


def per_shard_counts(counts: dict[str, int], num_shards: int) -> list[dict[str, int]]:
    """``counts`` split over ``num_shards``: a count that does not divide evenly puts its remainder on the shards in
    rotation, so shard totals differ by at most one and the larger shards come first."""
    per_shard = [dict.fromkeys(counts, 0) for _ in range(num_shards)]
    turn = 0
    for key, n in counts.items():
        base, rem = divmod(n, num_shards)
        for s in range(num_shards):
            per_shard[s][key] = base + (1 if (s - turn) % num_shards < rem else 0)
        turn = (turn + rem) % num_shards
    return per_shard


def verified_quotas(names: dict[str, str], num_shards: int, sources=SOURCES) -> dict:
    """The verified-trace quotas the generator and ``merge_traces`` enforce, keyed by the rows' Tülu ``source``: in
    total (Neon's 500) and per generation shard (:func:`per_shard_counts`)."""
    by_source = {names[s.key]: s.target_verified for s in sources}
    return {"by_source": by_source, "per_shard": per_shard_counts(by_source, num_shards)}


def shard_interleave(pools: dict[str, list], counts: dict[str, int], num_shards: int) -> list:
    """``E.interleave_weighted`` per generation shard, then the shards zipped, so row ``i`` belongs to shard
    ``i % num_shards`` and every prefix of every shard holds each pool in proportion. (One interleave of the whole pool,
    split ``i % N``, gives shards very different mixes: 117 vs 78 Persona-IF rows of 195 for two shards.) Counts split
    by :func:`per_shard_counts`."""
    per_shard = per_shard_counts(counts, num_shards)
    shards, taken = [], dict.fromkeys(counts, 0)
    for s in range(num_shards):
        chunk = {k: pools[k][taken[k] : taken[k] + per_shard[s][k]] for k in counts}
        for k in counts:
            taken[k] += per_shard[s][k]
        shards.append(E.interleave_weighted(chunk, per_shard[s]))
    out = []
    for j in range(max(len(sh) for sh in shards)):
        out.extend(sh[j] for sh in shards if j < len(sh))
    return out


def build_pool(
    rows: dict[str, list[dict]],
    names: dict[str, str],
    *,
    count_tokens: Callable[[str], int],
    decontam: E.DecontamIndex,
    dedup: E.NearDupIndex,
    seed: str,
    num_shards: int = 2,
    sources=SOURCES,
) -> tuple[list[dict], dict]:
    pools, reports = {}, {}
    for src in sources:
        pools[src.key], reports[src.key] = select_source(
            src, names[src.key], rows[src.key], count_tokens=count_tokens, decontam=decontam, dedup=dedup, seed=seed
        )
        log(f"{src.key}: {reports[src.key]['selected']}/{len(rows[src.key])} kept", reports[src.key]["drops"])
    mix = shard_interleave(pools, {s.key: len(pools[s.key]) for s in sources}, num_shards)
    if len({r["id"] for r in mix}) != len(mix):
        raise SystemExit("repeated id in the general prompt pool")
    return mix, reports


# =====================================================================================================================
# benchmarks


@dataclass(frozen=True)
class Bench:
    name: str
    repo: str
    config: str | None
    parts: tuple[
        tuple[str, tuple[str, ...]], ...
    ]  # (split or file part, snapshot glob patterns: the first match wins)
    text: Callable[[dict], str]
    code: Callable[[dict], str] | None = None
    optional: bool = False  # gated: indexed only with HF_TOKEN; never required
    extra_parts: tuple[tuple[str, tuple[str, ...]], ...] = ()  # read when cached, not indexed (BFCL answers)
    datasets_fallback: bool = True
    sizes: tuple[int, ...] = ()  # the published row count of each part (a short part is a partial cache)


def _bfcl_text(r: dict) -> str:
    q = r.get("question") or []
    turns = q[0] if q and isinstance(q[0], list) else q
    return "\n".join(m.get("content", "") for m in turns if isinstance(m, dict) and m.get("role") == "user")


def _arc_text(r: dict) -> str:
    q = r["question"]
    return q["stem"] if isinstance(q, dict) else q


BENCHMARKS = (
    Bench("math500", "HuggingFaceH4/MATH-500", None, (("test", ("test.jsonl", "**/test-*.parquet")),),
          lambda r: r["problem"], sizes=(500,)),
    Bench("cruxeval", "cruxeval-org/cruxeval", None, (("test", ("**/test-*.parquet", "**/*.jsonl")),),
          lambda r: r["code"], code=lambda r: r["code"], sizes=(800,)),
    Bench("gsm8k_test", "openai/gsm8k", "main", (("test", ("main/test-*.parquet",)),), lambda r: r["question"],
          sizes=(1319,)),
    Bench("mbpp", "google-research-datasets/mbpp", "full",
          (("test", ("full/test-*.parquet",)), ("validation", ("full/validation-*.parquet",))),
          lambda r: r["text"], code=lambda r: r["code"], sizes=(500, 90)),
    Bench("humaneval", "openai/openai_humaneval", None, (("test", ("**/test-*.parquet",)),),
          lambda r: r["prompt"], code=lambda r: r["prompt"] + r["canonical_solution"], sizes=(164,)),
    Bench("ifeval", "google/IFEval", None, (("train", ("ifeval_input_data.jsonl", "**/train-*.parquet")),),
          lambda r: r["prompt"], sizes=(541,)),
    Bench("mmlu", "cais/mmlu", "all",
          (("test", ("all/test-*.parquet",)), ("validation", ("all/validation-*.parquet",)),
           ("dev", ("all/dev-*.parquet",))),
          lambda r: r["question"], sizes=(14042, 1531, 285)),
    Bench("mmlu_pro", "TIGER-Lab/MMLU-Pro", None,
          (("test", ("data/test-*.parquet",)), ("validation", ("data/validation-*.parquet",))),
          lambda r: r["question"], sizes=(12032, 70)),
    Bench("arc_challenge", "allenai/ai2_arc", "ARC-Challenge",
          (("test", ("ARC-Challenge/test-*.parquet",)), ("validation", ("ARC-Challenge/validation-*.parquet",))),
          _arc_text, sizes=(1172, 299)),
    Bench("bfcl_v3", "gorilla-llm/Berkeley-Function-Calling-Leaderboard", None,
          (("simple", ("BFCL_v3_simple.json",)), ("multiple", ("BFCL_v3_multiple.json",))), _bfcl_text,
          extra_parts=(("answer_simple", ("possible_answer/BFCL_v3_simple.json",)),
                       ("answer_multiple", ("possible_answer/BFCL_v3_multiple.json",))),
          datasets_fallback=False, sizes=(400, 200)),
    Bench("gpqa", "Idavidrein/gpqa", None,
          (("gpqa_main", ("gpqa_main.csv",)), ("gpqa_diamond", ("gpqa_diamond.csv",))), lambda r: r["Question"],
          optional=True, datasets_fallback=False, sizes=(448, 198)),
)  # fmt: skip
OPTIONAL_BENCHMARKS = tuple(b.name for b in BENCHMARKS if b.optional)


class Unavailable(Exception):
    """A benchmark (or one of its parts) is not in the local cache."""


def read_rows_file(path: str) -> list[dict]:
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq  # noqa: PLC0415

        return pq.read_table(path).to_pylist()
    if path.endswith(".csv"):
        with open(path, newline="") as f:
            return list(csv.DictReader(f))
    text = Path(path).read_text()
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.split("\n") if line.strip()]  # JSONL: "\n" only, never U+2028


def read_snapshot_parts(root: str, parts) -> dict[str, list[dict]]:
    """``{part: rows}``: per part, the files of its first pattern with a match (BFCL answer files only for the
    ``answer_*`` parts, so a recursive pattern never mixes them into the questions)."""
    out = {}
    for part, patterns in parts:
        files: list[str] = []
        for pattern in patterns:
            files = sorted(
                str(p)
                for p in Path(root).glob(pattern)
                if part.startswith("answer_") or "possible_answer" not in p.relative_to(root).parts
            )
            if files:
                break
        if not files:
            raise Unavailable(f"part {part!r}: no file matching {list(patterns)} in {root}")
        out[part] = [r for f in files for r in read_rows_file(f)]
    return out


def check_sizes(b: Bench, parts: dict[str, list[dict]]) -> None:
    """:class:`Unavailable` when a part does not hold its published row count (a partially cached split)."""
    for (part, _), want in zip(b.parts, b.sizes, strict=False):
        if len(parts[part]) != want:
            raise Unavailable(f"part {part!r}: {len(parts[part])} rows, expected {want} (partial cache?)")


def load_benchmark(b: Bench) -> tuple[dict[str, list[dict]], dict]:
    """``({part: rows}, info)`` from the hub cache snapshot, else (for Hub-loader datasets) the ``datasets`` cache;
    :class:`Unavailable` when neither holds every part. ``info`` names where the rows came from and the commit."""
    if b.optional and not os.environ.get("HF_TOKEN"):
        raise Unavailable("gated; no HF_TOKEN at prep time (optional)")
    errors = []
    try:
        from huggingface_hub import snapshot_download  # noqa: PLC0415

        patterns = [pat for _, pats in b.parts + b.extra_parts for pat in pats]
        root = snapshot_download(b.repo, repo_type="dataset", allow_patterns=patterns)
        parts = read_snapshot_parts(root, b.parts)
        check_sizes(b, parts)
        extra = {}
        for name, patterns in b.extra_parts:
            with contextlib.suppress(Unavailable):
                extra.update(read_snapshot_parts(root, ((name, patterns),)))
        return {**parts, **extra}, {"from": "hub_cache", "revision": Path(root).name, "path": root}
    except Exception as e:  # noqa: BLE001 - not cached / partial cache: try the datasets cache, then report
        errors.append(f"hub cache: {type(e).__name__}: {str(e)[:200]}")
    if b.datasets_fallback:
        try:
            from datasets import load_dataset  # noqa: PLC0415

            parts = {split: list(load_dataset(b.repo, b.config, split=split)) for split, _ in b.parts}
            check_sizes(b, parts)
            return parts, {"from": "datasets_cache", "revision": None}
        except Exception as e:  # noqa: BLE001
            errors.append(f"datasets cache: {type(e).__name__}: {str(e)[:200]}")
    raise Unavailable("; ".join(errors))


def elastic_eval_files(elastic_dir: Path) -> list[Path]:
    return sorted(p for p in elastic_dir.glob("*.jsonl") if re.match(r"(dev|cal|test)_", p.name))


def index_elastic_rows(
    index: E.DecontamIndex, name: str, rows: list[dict], pool_codes: frozenset = frozenset()
) -> None:
    """Elastic-Loop rows by content, not by prompt template: Python items by their code (and its ``norm_code``),
    MATH / GSM8K by the problem (the prompt without ``E.MATH_SUFFIX``). A Python item whose ``norm_code`` is in
    ``pool_codes`` (the Stage-3 CRUX train pool) is indexed as ``name + POOL_TAG``."""
    for r in rows:
        if r.get("domain") in E.PY_DOMAINS or "code" in r:
            tagged = name + POOL_TAG if pool_codes and E.norm_code(r["code"]) in pool_codes else name
            index.add(tagged, r["code"], code=r["code"])
        else:
            index.add(name, r.get("problem") or r["prompt"])


MIXED_PROC_TAG = "[proc]"  # suffix of a mixed-split procedural row's index entry (index_mixed_rows)


def index_mixed_rows(index: E.DecontamIndex, name: str, rows: list[dict]) -> None:
    """The rows of a mixed eval split (``prepare_mixed_workload_data.py``) by content, as :func:`index_elastic_rows`,
    under ``mixed:<name>``; procedural rows under ``mixed:<name>[proc]``, the procedural eval entries whose op-template
    runs a verified procedural train row may share (:func:`is_proc_eval`)."""
    for r in rows:
        index_elastic_rows(index, f"mixed:{name}" + (MIXED_PROC_TAG if r.get("domain") == "proc" else ""), [r])


def texts_digest(pairs) -> str:
    """sha256 of the (text, code) pairs an index entry was built from, in order: a content identity independent of
    where the rows were read from (hub snapshot or ``datasets`` cache)."""
    h = hashlib.sha256()
    for text, code in pairs:
        h.update(json.dumps([text, code], ensure_ascii=False).encode() + b"\n")
    return h.hexdigest()


def _read_file(path: Path) -> bytes:
    return path.read_bytes()


def _rows_digest(read: Callable[[Path], bytes], path: Path) -> tuple[list[dict], str]:
    """``(rows, sha256)`` of ONE read of ``path`` (``read``): the rows indexed are the bytes the report's digest names."""
    blob = read(path)
    return _eval_script()._jsonl_rows(blob), hashlib.sha256(blob).hexdigest()


def load_train_pools(
    elastic_dir: Path, read: Callable[[Path], bytes] = _read_file
) -> tuple[dict[str, dict[str, str]], dict]:
    """``({domain: {id: prompt}}, report)`` of the Stage-3 train pools (``TRAIN_POOLS``); both are required."""
    pools, report = {}, {}
    for domain, fname in TRAIN_POOLS.items():
        path = elastic_dir / fname
        if not path.exists():
            raise SystemExit(f"{path}: the Stage-3 {domain} train pool is required (train-pool membership)")
        rows, digest = _rows_digest(read, path)
        pools[domain] = {r["id"]: r["prompt"] for r in rows}
        report[f"train_pool:{fname}"] = {"status": "loaded", "items": len(rows), "digest": digest}
    return pools, report


def build_index(
    args, benchmarks=BENCHMARKS, read: Callable[[Path], bytes] = _read_file
) -> tuple[E.DecontamIndex, dict, dict[str, dict[str, list[dict]]], dict[str, dict[str, str]]]:
    """``(index, report by benchmark, loaded parts by benchmark, Stage-3 train pools)``. The ``REQUIRED_ELASTIC`` eval
    splits, the Stage-3 train pools and the local CRUXEval file are required (fail loud when absent or short); hub
    benchmarks that are not cached, or only partly, are reported ``skipped``. Each local file is read once through
    ``read`` (a caller holding captured bytes passes its reader), its rows indexed and its digest reported from them."""
    index, report, loaded = E.DecontamIndex(), {}, {}
    elastic_dir = Path(os.path.expanduser(args.elastic_dir))
    files = elastic_eval_files(elastic_dir)
    missing = sorted(set(REQUIRED_ELASTIC) - {p.name for p in files})
    if missing:
        raise SystemExit(f"{elastic_dir}: missing Elastic-Loop eval splits {missing}")
    pools, pool_report = load_train_pools(elastic_dir, read)
    report.update(pool_report)
    pool_codes = frozenset(
        E.norm_code(r["code"]) for r in _rows_digest(read, elastic_dir / TRAIN_POOLS["crux"])[0] if r.get("code")
    )
    for p in files:
        rows, digest = _rows_digest(read, p)
        size = re.search(r"_(\d+)\.jsonl$", p.name)
        if size and len(rows) != int(size.group(1)):
            raise SystemExit(f"{p}: {len(rows)} rows, its name says {size.group(1)}")
        index_elastic_rows(index, f"elastic:{p.name}", rows)
        report[f"elastic:{p.name}"] = {"status": "indexed", "items": len(rows), "digest": digest}
    crux = Path(os.path.expanduser(args.crux))
    if not crux.exists():
        raise SystemExit(f"{crux}: the local CRUXEval-O file is required")
    rows, digest = _rows_digest(read, crux)
    index_elastic_rows(index, "cruxeval_o_local", rows, pool_codes)
    report["cruxeval_o_local"] = {
        "status": "indexed",
        "items": len(rows),
        "digest": digest,
        "train_pool_items": index.counts["cruxeval_o_local" + POOL_TAG],
    }
    for b in benchmarks:
        entry = {"repo": b.repo, "config": b.config, "parts": [p for p, _ in b.parts], "optional": b.optional}
        try:
            parts, info = load_benchmark(b)
        except Unavailable as e:
            entry.update(status="skipped", reason=str(e))
            report[b.name] = entry
            log(f"benchmark {b.name}: SKIPPED ({e})")
            continue
        pairs = [(b.text(r) or "", b.code(r) if b.code else None) for part, _ in b.parts for r in parts[part]]
        for text, code in pairs:
            pooled = b.name in CRUX_FULL and code and E.norm_code(code) in pool_codes
            index.add(b.name + POOL_TAG if pooled else b.name, text, code=code)
        entry.update(
            status="indexed",
            items=len(pairs),
            per_part={p: len(parts[p]) for p, _ in b.parts},
            digest=texts_digest(pairs),
            **info,
        )
        if b.name in CRUX_FULL:
            entry["train_pool_items"] = index.counts[b.name + POOL_TAG]
        report[b.name] = entry
        loaded[b.name] = parts
        log(f"benchmark {b.name}: {len(pairs)} items ({info['from']}, revision {info['revision']})")
    report["s3_traces"] = {"path": str(args.s3_traces)}
    return index, report, loaded, pools


def missing_required(bench_report: dict, allowed: set[str]) -> list[str]:
    """Benchmarks not indexed that may not be missing: every one except the optional ones named in ``allowed``."""
    return sorted(
        k for k, v in bench_report.items() if v.get("status") == "skipped" and not (v.get("optional") and k in allowed)
    )


def s3_dedup_index(path: Path) -> tuple[E.NearDupIndex, dict]:
    if not path.exists():
        raise SystemExit(f"{path}: the Stage-3 training traces are required for the intra-corpus dedup")
    dedup = E.NearDupIndex()
    rows = read_jsonl(path)
    for r in rows:
        dedup.add(r["id"], next(m["content"] for m in r["messages"] if m["role"] == "user"))
    return dedup, {"status": "indexed", "items": len(rows), "sha256": file_sha(path)}


# =====================================================================================================================
# general-capability eval sets


def ifeval_set(rows: list[dict], n: int, seed: str) -> list[dict]:
    items = [
        {
            "id": f"ifeval-{r['key']}",
            "domain": "ifeval",
            "source": "google/IFEval",
            "prompt": r["prompt"],
            "instruction_id_list": list(r["instruction_id_list"]),
            "kwargs": r["kwargs"],
        }
        for r in rows
    ]

    def stratum(it):
        ids = it["instruction_id_list"]
        return (min(len(ids), 3), ids[0].split(":")[0] if ids else "")

    return E.stratified_split(items, stratum, {"eval": n, "rest": len(items) - n}, seed)["eval"]


LETTERS = "ABCDEFGHIJ"


def mmlu_pro_set(rows: list[dict], per_category: int, n: int, seed: str) -> list[dict]:
    """``per_category`` items from every category (keyed order), the ``n - per_category * categories`` left over one
    each to the keyed-first categories, interleaved."""
    by_cat: dict[str, list[dict]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    cats = keyed(sorted(by_cat), lambda c: c, seed + "|cat")
    counts = {c: per_category for c in cats}
    for c in cats[: n - per_category * len(cats)]:
        counts[c] += 1
    pools = {}
    for c in cats:
        pool = keyed(by_cat[c], lambda r: r["question_id"], f"{seed}|{c}")
        pools[c] = [
            {
                "id": f"mmlupro-{r['question_id']}",
                "domain": "mmlu_pro",
                "source": "TIGER-Lab/MMLU-Pro",
                "category": c,
                "question": r["question"],
                "options": list(r["options"]),
                "answer": r["answer"],
                "answer_index": r["answer_index"],
                "prompt": r["question"].strip()
                + "\n\nOptions:\n"
                + "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(r["options"]))
                + f"\n\nAnswer with the letter of the correct option ({LETTERS[0]}-{LETTERS[len(r['options']) - 1]}).",
            }
            for r in pool[: counts[c]]
        ]
    out = E.interleave_weighted(pools, counts)
    if len(out) != n:
        raise SystemExit(f"MMLU-Pro: {len(out)} items, expected {n}")
    return out


def _openai_schema(node):
    """BFCL's JSON-schema dialect (``"type": "dict"``) -> OpenAI's (``"object"``), recursively."""
    if isinstance(node, dict):
        out = {k: _openai_schema(v) for k, v in node.items()}
        if out.get("type") == "dict":
            out["type"] = "object"
        return out
    if isinstance(node, list):
        return [_openai_schema(v) for v in node]
    return node


def bfcl_set(parts: dict[str, list[dict]], n_each: int, seed: str) -> list[dict]:
    pools = {}
    for kind in ("simple", "multiple"):
        answers = {a["id"]: a.get("ground_truth") for a in parts.get(f"answer_{kind}", [])}
        pool = keyed(parts[kind], lambda r: r["id"], f"{seed}|{kind}")[:n_each]
        if len(pool) < n_each:
            raise SystemExit(f"BFCL v3 {kind}: {len(pool)} items < {n_each}")
        pools[kind] = [
            {
                "id": f"bfcl-{r['id']}",
                "domain": f"bfcl_{kind}",
                "source": "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                "question": r["question"],
                "prompt": _bfcl_text(r),
                "function": r["function"],
                "tools": [{"type": "function", "function": _openai_schema(f)} for f in r["function"]],
                "possible_answer": answers.get(r["id"]),
            }
            for r in pool
        ]
    return E.interleave_weighted(pools, {k: n_each for k in pools})


def eval_set_problems(rows: list[dict]) -> list[dict]:
    """``[{id, problems}]`` of the eval rows that cannot be scored (``CE.item_problems``: gold missing or not matching
    the row), plus repeated ids."""
    out = [{"id": r.get("id"), "problems": why} for r in rows for why in [CE.item_problems(r)] if why]
    ids = Counter(r.get("id") for r in rows)
    out += [{"id": i, "problems": ["repeated id"]} for i, n in ids.items() if n > 1]
    return out


EVAL_SETS = (
    ("general_eval_ifeval_100.jsonl", "ifeval", lambda parts, seed: ifeval_set(parts["train"], 100, seed)),
    ("general_eval_mmlu_pro_100.jsonl", "mmlu_pro", lambda parts, seed: mmlu_pro_set(parts["test"], 7, 100, seed)),
    ("general_eval_bfcl_v3_64.jsonl", "bfcl_v3", lambda parts, seed: bfcl_set(parts, 32, seed)),
)


# =====================================================================================================================
# post-merge check


TEMPLATE_RULES = ("ngram13", "ngram8")
PROC_EVAL = re.compile(r"elastic:(dev|cal|test)_proc_")
CRUX_POOL_BENCHMARKS = tuple(n + POOL_TAG for n in CRUX_FULL)
# the proc_easy band of the expansion prompts (research/elastic_loop/NEON-adaptive-router-plan.md Section 3.1)
EXPANSION_PROC_OPS = (2, 3)


def is_proc_eval(bench: str) -> bool:
    """Whether index entry ``bench`` is a procedural eval split: an Elastic-Loop ``*_proc_*`` split or the procedural
    rows of a mixed split."""
    return bool(PROC_EVAL.match(bench)) or (bench.startswith("mixed:") and bench.endswith(MIXED_PROC_TAG))


def expansion_proc_members(pool: dict[str, dict]) -> dict[str, str]:
    """``{id: prompt}`` of the procedural rows of an authenticated expansion pool that may take the op-template
    exemption of :func:`check_merged`: programs of the proc_easy band (``EXPANSION_PROC_OPS``) in composition set A,
    judged from each row's CODE (``E.proc_band_problems``: op signature, family set and band recomputed from the
    statements; a ``composition`` / ``composition_set`` label is never trusted, and one that disagrees refuses)."""
    return {
        rid: r["prompt"]
        for rid, r in pool.items()
        if r.get("domain") == "proc" and not E.proc_band_problems(r, "easy", "A")
        and len(E.proc_composition(r["code"]) or ()) in EXPANSION_PROC_OPS
    }  # fmt: skip


def quota_report(rows: list[dict], by_source: dict[str, int]) -> dict:
    """Per-source ``{quota, rows, short, excess}`` of the general rows; a source no quota names is all excess."""
    have = Counter(r.get("source") for r in rows if r.get("domain") in E.GENERAL_DOMAINS)
    out = {}
    for src in sorted(set(by_source) | set(have), key=str):
        q, n = by_source.get(src, 0), have.get(src, 0)
        out[str(src)] = {"quota": q, "rows": n, "short": max(0, q - n), "excess": max(0, n - q)}
    return out


def check_merged(
    rows: list[dict],
    index: E.DecontamIndex,
    eval_ids: set[str],
    train_pools: dict[str, dict[str, str]],
    *,
    quotas: dict[str, int] | None = None,
    allow_shortfall: bool = False,
    near_copies: Callable[[list[dict]], tuple[list, list]] | None = None,
) -> dict:
    """Strict post-merge check; ``pass`` only when no row fails. Every row: its id is no Elastic-Loop eval id, its
    domain is a known one, and it hits no rule of the whole index, with exactly two exemptions:

    * a CRUX row that is a verified member of the Stage-3 CRUX train pool (``train_pools["crux"]``: same id, same
      prompt) is not checked against the full-CRUXEval items of that train pool (``CRUX_POOL_BENCHMARKS``), which it
      was drawn from; it is checked against every held-out CRUX item, every eval split and every other benchmark;
    * a procedural row that is a verified member of the procedural train pool (``train_pools["proc"]``: the Stage-3
      pool, plus the authenticated proc_easy expansion prompts, :func:`expansion_proc_members`) may share 13- / 8-word
      runs (``TEMPLATE_RULES``) with the procedural eval splits (:func:`is_proc_eval`) only: both are composed from
      the same op templates (``E.OPS``; train and eval differ by composition set), so their code shares template runs
      without sharing a program. Such hits are reported under ``template_ngram_hits``; an exact, substring or
      ``code`` hit on a procedural eval program still fails, and so does any hit on another benchmark.

    A Python row that is not a verified train-pool member fails (``not_in_train_pool``). Math rows have no exemption:
    a shared 13-word span with any eval question fails. Every text a row carries (its first user message and a
    ``prompt`` field) is screened. General rows also must not near-duplicate any earlier row. With ``near_copies``
    (``(rows) -> (copies, ambiguous)`` as ``[(eval id, row id, rule)]``: the mixed builder's near-copy screen,
    :func:`near_copy_screen`), a row nearly copying an eval item (a task under a new title or instruction, an intact
    short expression inside a wrapper) fails as ``near_copy_<rule>`` with the eval id as its benchmark; ambiguous
    matches are listed under ``near_copy_ambiguous`` for review and do not fail. With ``quotas``
    (verified quotas by source), the general rows must match them per source: an excess always fails, a shortfall
    unless ``allow_shortfall``. Hits list training row ids and benchmark names only."""

    def prompt(r):  # "" for a row without a user turn: the corpus check reports it as malformed
        msgs = r.get("messages") if isinstance(r.get("messages"), list) else []
        return next((m.get("content") or "" for m in msgs if isinstance(m, dict) and m.get("role") == "user"), "")

    def texts(r):
        extra = r.get("prompt")
        return [prompt(r)] + ([extra] if isinstance(extra, str) and extra and extra != prompt(r) else [])

    hits: list[dict] = []
    diagnostic: list[dict] = []
    for r in rows:
        p, domain = prompt(r), r.get("domain")

        def hit(rule, bench, *, to=hits, r=r):
            to.append({"id": r["id"], "domain": r["domain"], "rule": rule, "benchmark": bench})

        if r["id"] in eval_ids:
            hit("eval_id", "elastic")
        if domain not in E.DOMAINS:
            hit("unknown_domain", "-")
        member = domain in E.PY_DOMAINS and train_pools.get(domain, {}).get(r["id"]) == p
        if domain in E.PY_DOMAINS and not member:
            hit("not_in_train_pool", TRAIN_POOLS.get(domain, "-"))
        skip = CRUX_POOL_BENCHMARKS if domain == "crux" and member else ()
        for rule, bench in dict.fromkeys(h for text in texts(r) for h in index.hits(text, skip=skip)):
            template = domain == "proc" and member and rule in TEMPLATE_RULES and is_proc_eval(bench)
            hit(rule, bench, to=diagnostic if template else hits)
    dedup = E.NearDupIndex()
    for r in rows:
        if r.get("domain") not in E.GENERAL_DOMAINS:
            dedup.add(r["id"], prompt(r))
    for r in rows:
        if r.get("domain") in E.GENERAL_DOMAINS:
            other = dedup.match(prompt(r))
            if other is not None:
                hits.append({"id": r["id"], "domain": r["domain"], "rule": "near_duplicate", "benchmark": other})
            dedup.add(r["id"], prompt(r))
    found, unclear = near_copies(rows) if near_copies is not None else ([], [])
    domain_of = {r["id"]: r.get("domain") for r in rows}
    hits += [
        {"id": t, "domain": domain_of.get(t), "rule": f"near_copy_{rule}", "benchmark": e} for e, t, rule in found
    ]
    quota = quota_report(rows, quotas) if quotas is not None else None
    quota_ok = quota is None or not any(v["excess"] or (v["short"] and not allow_shortfall) for v in quota.values())
    return {
        "rows": len(rows),
        "domains": dict(Counter(r.get("domain") for r in rows)),
        "hits": len(hits),
        "by_rule": dict(Counter(h["rule"] for h in hits)),
        "by_benchmark": dict(Counter(h["benchmark"] for h in hits if h["rule"] != "near_duplicate")),
        "near_copy_ambiguous": [{"eval_id": e, "training_id": t, "rule": rule} for e, t, rule in unclear],
        "hit_rows": hits,
        "template_ngram_hits": {
            "n": len(diagnostic),
            "by_benchmark": dict(Counter(h["benchmark"] for h in diagnostic)),
            "rows": diagnostic,
        },
        "quotas": quota,
        "quotas_ok": quota_ok,
        "pass": not hits and quota_ok,
    }


def identity_problems(prep: dict, current: dict) -> list[str]:
    """Why the index of this check is not the one the complete prep run ``prep`` (its ``decontam_report.json``) built:
    the prep run is missing or incomplete, or an entry it indexed is now absent or has another digest."""
    if prep.get("complete") is not True:
        return ["the prep run in --out_dir is not complete (decontam_report.json complete != true)"]
    out = []
    for name, entry in prep.get("benchmarks", {}).items():
        if name == "s3_traces" or entry.get("status") not in ("indexed", "loaded"):  # s3: the prep's dedup input
            continue
        now = current.get(name, {})
        if now.get("status") != entry["status"] or now.get("digest") != entry.get("digest"):
            out.append(
                f"{name}: {now.get('status', 'absent')}, digest {now.get('digest')} != prep's {entry.get('digest')}"
            )
    return out


def _eval_script():
    import inkling2_elastic_eval as ev  # noqa: PLC0415 - beside this file; torch-free until a model loads

    return ev


def _refusal(fn):
    """``(fn(), None)``, or ``(None, its SystemExit message)``: a loader's refusal becomes a recorded problem."""
    try:
        return fn(), None
    except SystemExit as e:
        return None, str(e)


def corpus_check(
    args, report: dict, mpath: Path, rows: list[dict]
) -> tuple[dict | None, dict, list[str], dict | None]:
    """``(verified quotas, corpus membership, problems, expansion)`` of a merged file against this prep run: its
    manifest must be complete and from the run of ``report`` (same ``created``); its prompt pool, the frozen Stage-3
    file (sha256 in its ``.stats.json`` and the one the run deduplicated against), the ``--general_shards``
    (journal-backed general completions of the current pool prompts, rendered with ``--tokenizer_path``, by the
    production teacher of the ``--teacher_*`` arguments, ``ev.args_teacher_policy``) and, with
    ``--expansion_manifest``, the ``--expansion_shards`` of that authenticated mixed build (``ev.load_expansion_build``;
    each row replayed through the current grader, ``ev.verified_expansion_rows``, at its per-source and per-shard
    quotas, ``ev.expansion_quota_problems``) define the intended rows (``ev.corpus_membership``); with that build (the
    Stage-4+ freeze) ``--s3_traces`` and this prep run must be the inputs it was built against
    (``ev.bound_input_problems``) and the verified general rows must meet ``ev.GENERAL_FLOOR`` (250 / 15 per domain / 60 gen_if /
    10 per source, ``ev.general_floor_problems``) even with ``--allow_shortfall``; its authenticated training
    exclusion list snapshot applies (``ev.freeze_exclusions``: ``--training_exclusions``, when given, must be those
    bytes), every excluded id absent from the file and the shard rows, no row sharing an excluded row's content, and
    every other intended row present (``ev.corpus_membership``), the floor counted without them. ``expansion`` is
    ``{"build", "quotas"}`` (``None`` without ``--expansion_manifest``)."""
    import inkling2_elastic_eval as ev  # noqa: PLC0415 - beside this file; torch-free until a model loads

    # the manifest, prompt pool and Stage-3 file are read ONCE: every check below and the membership sets are of
    # those bytes, so a file replaced after its digest is checked is never what the check validates
    inputs = ev.read_stage4_inputs(str(args.s3_traces), str(mpath))
    manifest = inputs["manifest"]
    problems = []
    if manifest.get("complete") is not True:
        problems.append(f"{mpath}: the prep manifest is not complete")
    if manifest.get("created") != report.get("created"):
        problems.append(
            f"{mpath}: created {manifest.get('created')} is not the decontam report's {report.get('created')}"
        )
    loaded, why = _refusal(lambda: ev.load_prompt_pool(str(mpath), inputs))
    pool, quotas = loaded or ({}, None)
    s3_rows, why_s3 = _refusal(lambda: ev.load_frozen_s3(str(args.s3_traces), inputs))
    problems += [w for w in (why, why_s3) if w]
    s3_prep = (report.get("benchmarks", {}).get("s3_traces") or {}).get("sha256")
    if s3_rows is not None and s3_prep != inputs["digests"]["s3_traces"]:
        problems.append(f"{args.s3_traces}: not the Stage-3 file this prep run deduplicated against ({s3_prep})")
    shards = [x.strip() for x in (args.general_shards or "").split(",") if x.strip()]
    policy, why_policy = _refusal(lambda: ev.args_teacher_policy(args))
    render, why_render = _refusal(lambda: ev.prompt_renderer(args.tokenizer_path))
    problems += [w for w in (why_policy, why_render) if w]
    verified: dict = {}
    if policy is not None and render is not None:
        verified, shard_problems = ev.verified_general_rows(
            shards, pool, max_length=args.max_length, policy=policy, render=render
        )
        problems += shard_problems
    expansion, expansion_rows, build, exclusions = None, None, None, None
    if args.expansion_manifest is None and args.training_exclusions is not None:
        none, why_none = _refusal(lambda: ev.training_exclusions_path(args.training_exclusions) is None)
        if not none:
            problems.append(why_none or "--training_exclusions binds to a mixed build (--expansion_manifest)")
    if args.expansion_manifest:
        build, why_build = _refusal(lambda: ev.load_expansion_build(args.expansion_manifest))
        judge, why_judge = _refusal(lambda: ev.attempt_judge(args.tokenizer_path))
        problems += [w for w in (why_build, why_judge) if w]
        expansion, expansion_rows = {"build": build, "quotas": None}, {}
        if build is not None and judge is not None and policy is not None:
            exp_shards = [x.strip() for x in args.expansion_shards.split(",") if x.strip()]
            expansion_rows, shard_of, exp_problems = ev.verified_expansion_rows(
                exp_shards, build, max_length=args.max_length, policy=policy, judge_attempt=judge
            )
            checked, why_quota = _refusal(
                lambda: ev.expansion_quota_problems(expansion_rows, shard_of, build, args.allow_shortfall)
            )
            expansion["quotas"], quota_problems = checked or (None, [why_quota])
            problems += exp_problems + quota_problems
        if build is not None:  # the Stage-4+ freeze: the reviewed build's inputs, and the general floor
            problems += ev.bound_input_problems(build, args.s3_traces, mpath, inputs)
            # its authenticated training exclusion list snapshot (decision C; an explicit --training_exclusions must
            # be those bytes): its excluded rows out of the corpus
            exclusions, why_excl = _refusal(lambda: ev.freeze_exclusions(build, args.training_exclusions))
            problems += [why_excl] if why_excl else []
            dropped = ev.excluded_ids(exclusions, "general_pool")
            kept = [r for rid, r in verified.items() if rid not in dropped]
            problems += ev.general_floor_problems(kept, (quotas or {}).get("by_source") or {})
    # every verified general row: the membership drops the excluded ones itself, after checking their ids
    corpus = ev.corpus_membership(rows, s3_rows or [], verified, expansion_rows, exclusions=exclusions)
    problems += corpus["problems"]
    return quotas, corpus, problems, expansion


def near_copy_screen(eval_rows: list[dict]) -> Callable[[list[dict]], tuple[list, list]]:
    """The mixed builder's near-copy screen (``prepare_mixed_workload_data.training_near_copies``: task stems with the
    instruction and math boilerplate masked, the matched task span's numbers, intact short expressions) against
    ``eval_rows``, for :func:`check_merged`: the freeze repeats the build's training audit on its own."""
    import prepare_mixed_workload_data as mixed  # noqa: PLC0415 - beside this file, and it imports this module

    index = mixed.eval_near_copy_index(eval_rows)
    return lambda rows: mixed.training_near_copies(rows, index)


def run_check_merged(args, out: Path, index, bench_report: dict, missing: list[str], pools) -> dict:
    """The post-merge check of ``--check_merged`` (:func:`check_merged` and :func:`corpus_check`), written into this
    prep run's ``decontam_report.json`` under ``post_merge``. With ``--expansion_manifest`` the authenticated mixed
    build's sealed splits join the index (:func:`index_mixed_rows`) and the eval ids, and its proc_easy prompts the
    procedural train pool (:func:`expansion_proc_members`); every row is screened for near copies
    (:func:`near_copy_screen`) of the Elastic-Loop eval splits, the ``general_eval_*`` sets and those sealed splits;
    with ``--check_p1`` the p1 file must be exactly the p1 subset of the merged file (``ev.p1_subset_problems``). Exit
    1 on any hit or problem."""
    merged = Path(os.path.expanduser(args.check_merged))
    eval_rows = [r for f in elastic_eval_files(Path(os.path.expanduser(args.elastic_dir))) for r in read_jsonl(f)]
    eval_ids = {r["id"] for r in eval_rows}
    eval_rows += [r for p in sorted(out.glob("general_eval_*.jsonl")) for r in read_jsonl(p)]
    path, mpath = out / "decontam_report.json", out / "manifest_general.json"
    report = json.loads(path.read_text()) if path.exists() else {}
    merged_blob = merged.read_bytes()  # ONE read: the rows checked are the bytes whose sha256 the report records
    rows = _eval_script()._jsonl_rows(merged_blob)
    problems = [f"required benchmarks not indexed: {missing}"] if missing else []
    problems += identity_problems(report, bench_report)
    quotas, corpus, corpus_problems, expansion = corpus_check(args, report, mpath, rows)
    problems += corpus_problems
    build = (expansion or {}).get("build")
    if build is not None:
        for name, split_rows in build["eval_rows"].items():
            index_mixed_rows(index, name, split_rows)
            eval_ids |= {r["id"] for r in split_rows}
            eval_rows += split_rows
        pools = {**pools, "proc": {**pools.get("proc", {}), **expansion_proc_members(build["pool"])}}
    quotas = (quotas or {}).get("by_source")
    if quotas is None:
        problems.append(f"{mpath}: no verified_quotas of a complete prep run")
    p1 = None
    if args.check_p1:
        ev = _eval_script()
        p1_path = Path(os.path.expanduser(args.check_p1))
        count, why = _refusal(lambda: ev.row_token_counter(args.tokenizer_path))
        p1_blob = p1_path.read_bytes()
        p1_rows = ev._jsonl_rows(p1_blob)
        problems += [why] if why else ev.p1_subset_problems(rows, p1_rows, count, args.p1_max_tokens)
        p1 = {
            "file": str(p1_path),
            "sha256": hashlib.sha256(p1_blob).hexdigest(),
            "rows": len(p1_rows),
            "max_tokens": args.p1_max_tokens,
        }
    result = check_merged(
        rows, index, eval_ids, pools, quotas=quotas, allow_shortfall=args.allow_shortfall,
        near_copies=near_copy_screen(eval_rows),
    )  # fmt: skip
    result.update(
        file=str(merged), sha256=hashlib.sha256(merged_blob).hexdigest(), benchmarks=bench_report, corpus=corpus,
        problems=problems,
    )  # fmt: skip
    # the freeze evidence (NEON-real-build-exclusions.md Decision 2.4), of the authenticated raw Stage-3 file
    if "excluded" in corpus:
        result["training_exclusions"] = {
            k: corpus["excluded"][k] for k in ("sha256", "excluded_s3_ids", "raw_s3_rows", "retained_s3_rows")
        }
    if expansion is not None:
        result["expansion"] = {"build_id": build and build["build_id"], "quotas": expansion["quotas"]}
    if p1 is not None:
        result["p1"] = p1
    result["pass"] = result["pass"] and not problems
    report["post_merge"] = result
    replace_atomically(path, lambda t: t.write_text(json.dumps(report, indent=1)))
    log(
        "post-merge check", {k: result[k] for k in ("rows", "domains", "hits", "by_rule", "by_benchmark", "quotas_ok")}
    )
    log("corpus", {k: corpus[k] for k in ("stage3", "general", "expansion", "pass") if k in corpus})
    if result["template_ngram_hits"]["n"]:
        log("procedural op-template n-gram hits (reported):", result["template_ngram_hits"]["by_benchmark"])
    if result["near_copy_ambiguous"]:
        log(f"{len(result['near_copy_ambiguous'])} ambiguous near-copy matches (for review, ids in {path})")
    if not result["pass"]:
        log(f"POST-MERGE CHECK FAILED: {result['hits']} hits, problems {problems} (row ids in {path})")
        raise SystemExit(1)
    return result


# =====================================================================================================================


def load_count_tokens(args) -> tuple[Callable[[str], int], str]:
    import inkling2_elastic_eval as ev  # noqa: PLC0415 - beside this file; torch-free until a model loads
    from transformers import AutoTokenizer  # noqa: PLC0415

    path = args.tokenizer_path or ev.mini_path()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    sp = ev.special_ids(tok)
    effort = None if args.effort.lower() == "omit" else args.effort
    return (lambda user: len(ev.prompt_ids(tok, user, effort, sp))), path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(HALO / "data" / "elastic_loop" / "general"))
    p.add_argument("--elastic_dir", default=str(HALO / "data" / "elastic_loop"), help="Elastic-Loop eval splits")
    p.add_argument("--crux", default=str(HALO / "data" / "cruxeval" / "cruxeval_o.jsonl"))
    p.add_argument("--s3_traces", default=str(HALO / "data" / "elastic_loop" / "traces" / "verified_traces_s3.jsonl"))
    p.add_argument("--parquet_glob", default=None, help="local Tülu 3 parquet files instead of the hub cache")
    p.add_argument("--revision", default=None, help=f"{DATASET} commit (default: the cached main)")
    p.add_argument("--tokenizer_path", default=None, help="Mini tokenizer directory (default: the cached snapshot)")
    p.add_argument("--effort", default="high", help="reasoning_effort the prompt token cap is measured at")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--num_shards", type=int, default=2, help="generate_traces shards (i %% N): each one's prefixes keep the mix"
    )
    p.add_argument("--allow_download", action="store_true", help="let the hub / datasets loaders use the network")
    p.add_argument(
        "--allow_missing",
        default="",
        help=f"comma list of OPTIONAL benchmarks ({','.join(OPTIONAL_BENCHMARKS)}) that may be absent; every other "
        "benchmark is required",
    )
    p.add_argument("--check_merged", default=None, help="re-check a merged training file instead of building")
    p.add_argument(
        "--allow_shortfall", action="store_true", help="--check_merged: accept general rows short of their quotas"
    )
    p.add_argument(
        "--general_shards",
        default=None,
        help="--check_merged: comma list of the general generate_traces shard files (verified_traces_<tag>.jsonl, "
        "their attempts_ / config_ files beside them) whose verified rows the merged file must hold exactly",
    )
    p.add_argument("--max_length", type=int, default=2048, help="--check_merged: the trainer's max_length")
    p.add_argument(
        "--check_p1", default=None, help="--check_merged: the p1 file, which must be the merged file's p1 subset"
    )
    _eval_script().add_teacher_policy_args(p, "--check_merged")
    _eval_script().add_expansion_args(p, "--check_merged")
    args = p.parse_args(argv)
    allowed = {n.strip() for n in args.allow_missing.split(",") if n.strip()}
    if allowed - set(OPTIONAL_BENCHMARKS):
        raise SystemExit(
            f"--allow_missing names optional benchmarks only ({list(OPTIONAL_BENCHMARKS)}), not {sorted(allowed)}"
        )
    if (
        args.allow_shortfall or args.general_shards or args.expansion_manifest or args.expansion_shards
        or args.check_p1 or args.training_exclusions
    ) and not args.check_merged:  # fmt: skip
        raise SystemExit(
            "--allow_shortfall / --general_shards / --expansion_manifest / --expansion_shards / --check_p1 / "
            "--training_exclusions apply to --check_merged only"
        )
    if bool(args.expansion_manifest) != bool(args.expansion_shards):
        raise SystemExit("--expansion_manifest and --expansion_shards go together")
    if args.check_merged and not args.general_shards:
        raise SystemExit("--check_merged needs --general_shards (the general generation shard files)")
    if not args.allow_download:  # explicit: an inherited HF_HUB_OFFLINE=0 must not enable the network
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    out = Path(os.path.expanduser(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    args.s3_traces = Path(os.path.expanduser(args.s3_traces))
    seed = f"elastic-loop-general-{args.seed}"

    index, bench_report, loaded, pools = build_index(args)
    missing = missing_required(bench_report, allowed)
    if args.check_merged:
        return run_check_merged(args, out, index, bench_report, missing, pools)

    dedup, s3_info = s3_dedup_index(args.s3_traces)
    bench_report["s3_traces"].update(s3_info)
    sha, files = tulu_files(args.parquet_glob, args.revision)
    log(f"{DATASET} @ {sha}: {len(files)} parquet files")
    rows, present, names = read_tulu(files)
    count_tokens, tok_path = load_count_tokens(args)
    mix, source_reports = build_pool(
        rows, names, count_tokens=count_tokens, decontam=index, dedup=dedup, seed=seed, num_shards=args.num_shards
    )

    files_out = {f"train_general_prompts_{len(mix)}.jsonl": mix}
    eval_status = {}
    for fname, bench, build in EVAL_SETS:
        if bench not in loaded:
            eval_status[fname] = {"status": "skipped", "reason": f"benchmark {bench} not cached"}
            log(f"eval set {fname}: SKIPPED (benchmark {bench} not cached)")
            continue
        eval_rows = build(loaded[bench], seed + "|" + bench)
        bad = eval_set_problems(eval_rows)
        if bad:  # e.g. BFCL answer files not cached: never publish a set the eval would refuse or misgrade
            eval_status[fname] = {"status": "invalid", "n": len(eval_rows), "invalid_rows": len(bad), "e.g.": bad[:3]}
            log(f"eval set {fname}: INVALID ({len(bad)} rows not scorable, e.g. {bad[:3]})")
            continue
        files_out[fname] = eval_rows
        eval_status[fname] = {"status": "written", "n": len(eval_rows)}
    missing_evals = [k for k, v in eval_status.items() if v["status"] != "written"]  # skipped or invalid
    complete = not missing and not missing_evals
    created = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest = {
        "complete": complete,
        "missing": {"benchmarks": missing, "eval_sets": missing_evals},
        "allow_missing": sorted(allowed),
        "created": created,
        "seed": args.seed,
        "dataset": DATASET,
        "dataset_revision": sha,
        "parquet_files": [os.path.basename(f) for f in files],
        "sources": {
            s.key: {
                "source": names[s.key],
                "domain": s.domain,
                "target_verified": s.target_verified,
                "pool": s.pool,
                "rows_in_mixture": present[names[s.key]],
            }
            for s in SOURCES
        },  # fmt: skip
        "verified_quotas": verified_quotas(names, args.num_shards),
        "filters": {
            "prompt_tokens": [MIN_PROMPT_TOKENS, MAX_PROMPT_TOKENS],
            "effort": args.effort,
            "ref_words": [15, MAX_REF_WORDS],
            "ref_words_min_coconot": 5,
            "ref_chars_max": MAX_REF_CHARS,
            "injection": INJECTION.pattern,
            "flan_translation": FLAN_TRANSLATION.pattern,
            "flan_arithmetic": FLAN_ARITHMETIC.pattern,
        },
        "tokenizer": tok_path,
        "num_shards": args.num_shards,
        "mix_order_head": [r["domain"] for r in mix[:20]],
        "shard_counts": [
            dict(Counter(r["domain"] for r in mix[k :: args.num_shards])) for k in range(args.num_shards)
        ],
        "eval_sets": eval_status,
        "files": {},
    }
    report = {
        "complete": complete,
        "missing": manifest["missing"],
        "created": created,
        "rules": {
            "exact": "norm_text(P) == norm_text(Q)",
            "substring": f"norm_text(Q) in norm_text(P) or vice versa, the inner one >= {E.DECONTAM_MIN_SUBSTRING} chars",
            "ngram13": f"a shared {E.DECONTAM_NGRAM}-gram of decontam_words",
            "ngram8": f"items of {E.DECONTAM_SHORT_NGRAM}..{E.DECONTAM_NGRAM - 1} words: a shared "
            f"{E.DECONTAM_SHORT_NGRAM}-gram and >= {E.DECONTAM_SHORT_OVERLAP:.0%} of Q's words in P",
            "code": "norm_code of a fenced code block of P equals an indexed function's",
            "near_duplicate": f"norm_text equal to, or a shared 13-gram with Jaccard >= {E.NEAR_DUP_JACCARD}, a Stage-3 "
            "or earlier general prompt",
        },
        "benchmarks": bench_report,
        "skipped_required": missing,
        "sources": source_reports,
        "selected": len(mix),
    }
    mpath, rpath = out / "manifest_general.json", out / "decontam_report.json"
    if not complete:  # diagnostics only: no pool or eval set a job or merge could take for a complete one
        for path, doc in ((mpath, manifest), (rpath, report)):
            replace_atomically(path, lambda t, doc=doc: t.write_text(json.dumps(doc, indent=1)))
        raise SystemExit(
            f"INCOMPLETE: not cached: benchmarks {missing}, eval sets {missing_evals} (skipped or invalid); no prompt "
            "pool written "
            f"(diagnostics in {rpath}). Cache them and re-run; only optional {list(OPTIONAL_BENCHMARKS)} may be "
            "named in --allow_missing"
        )
    # invalidate the old manifest first, so a crash between the replacements below never pairs old and new files
    replace_atomically(mpath, lambda t: t.write_text(json.dumps({**manifest, "complete": False}, indent=1)))
    for name, frows in files_out.items():
        path = out / name
        replace_atomically(path, lambda t, frows=frows: write_jsonl(t, frows))
        manifest["files"][name] = {
            "n": len(frows),
            "sha256": file_sha(path),
            "domains": dict(Counter(r["domain"] for r in frows)),
        }
    replace_atomically(rpath, lambda t: t.write_text(json.dumps(report, indent=1)))
    replace_atomically(mpath, lambda t: t.write_text(json.dumps(manifest, indent=1)))
    log("wrote", out, json.dumps({k: v["n"] for k, v in manifest["files"].items()}))
    return report


if __name__ == "__main__":
    main()
