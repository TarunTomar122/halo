#!/usr/bin/env python
"""Elastic-Loop Mini mixed workload and expansion training prompts, per research/elastic_loop/NEON-adaptive-router-plan.md
Sections 1 and 3. CPU only (login node), offline (the hub caches the general prep already read), deterministic for a
given ``--seed`` (default ``elastic-loop-v2-mixed``).

Three eval splits over 9 families (``family`` / ``stratum`` / ``difficulty`` / ``ladder`` / ``grader`` on every row;
``domain`` stays the grader's dispatch key):

  family      source                                           cal_mixed_360  dev_mixed_160  test_mixed_680
  gsm8k       openai/gsm8k test (fresh), by solution steps                60             24              96
  proc_easy   procedural 2-3 ops, set B (fresh)                           40             16              64
  math        MATH-500 L1-5: cal_math_64 / dev_math_32 / 112 of test_math_404 (by level x subject)
                                                                          64             32             112
  crux        CRUXEval-O: cal_crux_64 / dev_crux_32 / 80 of test_crux_256 64             32              80
  proc_med    procedural 4-6 ops, set B: fresh / 12 of dev_proc_32 / 32 of test_proc_128
                                                                          20             12              32
  proc_hard   procedural 8-10 ops, set B (fresh; never trained on)        20              8              32
  ifeval      google/IFEval: 441 rows unused by the test set / general_eval_ifeval_100
                                                                          36             14             100
  mmlu_pro    TIGER-Lab/MMLU-Pro test: unused rows / general_eval_mmlu_pro_100
                                                                          36             14             100
  bfcl        BFCL v3 simple + multiple: unused rows (half each) / general_eval_bfcl_v3_64
                                                                          20              8              64

Reuse of earlier splits (the plan's Section 1.2, and nothing else): cal takes cal_math_64 + cal_crux_64 (cal_128,
already used for calibration); dev takes all of dev_math_32 + dev_crux_32 (= dev_64; its rows 0..9 were inspected in the
Stage-2 pilot and carry ``pilot_inspected``) and 12 of dev_proc_32; test takes 112 of test_math_404, 80 of
test_crux_256, 32 of test_proc_128 and all 264 general_eval_* capability rows. No test_* / general_eval_* item enters
cal or dev, no dev_* item enters cal or test, and every fresh item is in no earlier eval file (``reuse_violations``).
Fresh items are dealt by keyed sha256 (``E.stratified_split`` / ``E.keyed_order``); within a split the families are
interleaved by smooth weighted round robin, so any row range is a balanced shard.

Expansion prompts (Section 3.1, +570 verified wanted): ``train_expansion_prompts_700.jsonl`` with per-source verified
quotas (``manifest_expansion.json``, read by ``inkling2_elastic_eval.py --mode generate_traces --quota_manifest``):

  source             from                                                     verified quota   prompts
  gsm8k_train        train_math_pool GSM8K train rows                                    200       230
  math_train_l1_3    train_math_pool MATH train, Level 1-3                               160       200
  math_train_l4_5    train_math_pool MATH train, Level 4-5                                60       110
  proc_easy_train    procedural 2-3 ops, composition set A                               150       160

Every training prompt must carry no text other than its ``prompt`` (the text ``generate_traces`` renders and trains
on: ``inkling2_elastic_eval.prompt_field_problems``); the math pool, the general pool and the procedural programs are
refused whole otherwise, and every screen below reads ``prompt`` and the user message. A prompt is kept only if no
earlier teacher mix attempted it (``train_teacher_prompts_*.jsonl``, by id and text: greedy decoding would repeat the
attempt), it is no Stage-3 trace, and it hits no rule of the decontamination index (``E.DecontamIndex``: every
benchmark of ``prepare_general_traces_data.BENCHMARKS``, every Elastic-Loop eval split and the three mixed splits) and
is no near duplicate (``E.NearDupIndex``) of a Stage-3 trace, a general prompt or an earlier expansion prompt.
Procedural rows share op templates with the procedural eval programs, so their 13- / 8-word template runs against
procedural eval rows are reported, not dropped (as in ``check_merged``); an exact, substring or code hit drops them.
Rows are interleaved per generation shard (``--num_shards``) so every shard prefix keeps the mix.

Fail closed: the Stage-1 splits, train pools and original teacher mixes must be the files its ``manifest.json``
records; the general prep run must be complete, built from the same benchmark cache (digests equal its
``decontam_report.json``) and deduplicated against this ``--s3_traces``; every hard overlap check (ids, normalized
text, normalized code, procedural family sets) between cal / dev / test and against all training data (the frozen
Stage-3 traces, the general prompt pool, the expansion prompts, the Stage-3 train pools and teacher mixes) must be 0;
every training row the Stage-4+ corpus will hold (the frozen Stage-3 traces' trained messages, the general pool and
the expansion prompts) must pass ``prepare_general_traces_data.check_merged`` against every benchmark, earlier split
and mixed split (``training_audit``: its CRUX train-pool and procedural template exemptions only); every row must load
through ``inkling2_elastic_eval.load_items``. Logs carry counts and ids only; no eval text is printed.

Near copies (a task copied under a new id, title or instruction shares no id or normalized text): every text is read
by ``near_copy_text`` / ``near_copy_tokens`` (LaTeX ``\\cdot`` / ``\\times`` / ``\\div`` / ``\\frac{a}{b}`` as
operators with their grouping, Markdown emphasis dropped, identifiable numbered titles such as ``Question 1.`` /
``Exercise 9:`` / ``Q4)`` stripped wherever they stand, ``3 x`` as ``3x``, spelled-out numbers but "one" as digits),
and every text row's task stem (``task_stem``: the problem / question / user turns with every standard IFEval
instruction sentence masked, the ``lm-eval[ifeval]`` registry's templates with their arguments wildcarded, plus the
row's own instruction sentences built from its ``instruction_id_list`` / ``kwargs``) is compared by
``NearCopyIndex``: the same residual stem, or (both of >= 10 residual words) >= 50 % of the shorter stem's 5-word
shingles in the other. Python rows keep their AST identity (``content_key``). Policy: a FRESH candidate nearly
copying an earlier eval item or an earlier kept candidate is replaced (dropped before dealing, so the next candidate
in keyed order takes its place) and logged by id pair (``decontam_report_v2.json`` ``near_copy.fresh_replaced``,
``fresh_eval_drops``); the plan fixes the reused rows, so a near copy left between cal / dev / test
(``near_copy:{a}&{b}``) or between a mixed row and an earlier eval file it may not draw from
(``near_copy:{split}<-{file}``) fails the build with the pairs named. Stems under 10 residual words are matched
exactly, or by their complete expressions when one identifies them (``span``: ``task_span``, every maximal
expression with its mathematical boundaries; one of >= 4 tokens; each a complete expression of the other text, e.g.
``Quiz: Solve 3x + 5 = 26.`` and ``For homework: Solve 3x + 5 = 26. Show working.``; not ``... = 29``, nor
``... = 26 - x``, nor ``2 + 3`` in ``2 + 3 + 7``), and listed for review (``near_copy.short_stems_for_review``). Math
answer-format boilerplate (``MATH_BOILERPLATE``) is masked like the IFEval instructions, and a shingle match is a
near COPY only when the ordered quantities and operators of the matched task (from the first shared shingle through
the end of the sentence holding the last one, so ``... times 2?`` / ``... times 4?`` differ) agree, one a run of the
other's, and the operators beside digits are contained one in the other's; when the task holds none, the whole items'
residual numbers and operators are compared. Otherwise it is AMBIGUOUS (``Compute ... : 2 + 3`` vs ``... : 9 / 3``):
listed for review (``near_copy.ambiguous_for_review``), never vetoing a build. The same screen runs on the training
side: every expansion candidate against every sealed split and earlier eval file BEFORE selection (a copy or ambiguous
match is dropped and logged, ``near_copy.expansion_dropped``), and every training row the corpus will hold (Stage-3
traces, general pool, expansion prompts) in the final audit (``near_copy:training<-eval`` must be 0; ambiguous
matches are listed for review), which ``prepare_general_traces_data.py --check_merged`` repeats at the freeze. A
procedural row takes the op-template exemption only when its CODE is a proc_easy set-A program
(``E.proc_band_problems``; labels are never trusted). The Stage-1 procedural train pool (every row of the file,
whatever its domain label) and the proc_med eval rows are verified from their code too
(``proc_pool_composition_failures``: medium set A / medium set B; a disagreement fails closed, nothing is dropped).
The screening revision (``ev.MIXED_SCREENING_POLICY``) and the zero counts of its checks (``ev.MIXED_ZERO_CHECKS``)
are recorded in the plan and bound into the build id; generation and freeze refuse a build of another revision.

Training exclusions (NEON-mixed-decontam-decisions.md C, NEON-real-build-exclusions.md Decisions 1-2): when the audit
fails closed and a human confirms genuine copies, the remediation is strictly training-side. Only an explicit
``--training_exclusions <path>`` applies a list (omitted: no list, so a collision still fails closed with its
diagnostic; the reviewed list is ``research/elastic_loop/training_exclusions.json``). The list is text-free (schema:
``inkling2_elastic_eval.training_exclusion_problems``): ``{"version": 1, "reviewed_by", "decision", "rows": [{"id",
"source_set" (s3_traces | general_pool | train_math_pool), "rules", "matched", "justification"}]}``, read ONCE and
validated strictly (``ev.read_training_exclusions``). On the raw rows, before anything is dropped
(:func:`apply_training_exclusions`), every listed id must be exactly one row of its set, and a ``train_math_pool``
exclusion must be pool-only: neither its id nor any of its task identities (``ev.task_keys``: every prompt text and
task field, normalized with the math instruction removed however it is spaced) in the raw Stage-3 traces or any teacher
mix. The excluded rows leave the overlap checks, the training audit and the corpus near-copy screen, and excluded pool
rows the expansion candidates; every excluded row's id, content key and task identities are banned from expansion
selection, and any active corpus row (kept Stage-3 trace, general prompt, expansion prompt) sharing a task identity
with an excluded row is refused for adjudication (``ev.exclusion_twins``); every other check and screen is unchanged
(the sealed splits and, without a list, the expansion are dealt by ``content_key`` as before), so the sealed splits are
the ones a build without the list deals. The bytes read are published inside the build (``training_exclusions.json``),
their sha256 in ``input_digests["training_exclusions"]``, and the pin (``ev.EXCLUSION_PIN_KEYS``: file, sha256, ids,
counts, task digests; :func:`exclusion_pin`) in both manifests and the report, bound into the build id; the report also
records the rows text-free. Generation and freeze verify that snapshot (``ev.exclusion_snapshot_problems``) and the
freeze applies it (``ev.freeze_exclusions``). Without a list the manifests carry no pin and the build id derives
exactly as before.

VarLoop cohort: ``manifest_mixed.json["varloop_cohort"]`` = ``{"split": "test_mixed_680.jsonl", "n": 280, "ids",
"by_family", "seed", "file": "test_mixed_varloop_280.jsonl", "sha256"}``, the pre-registered subset of
NEON-eval-budget.md Section 5.1 (``VARLOOP_COUNTS`` per family, keyed stratified sha256 within each family:
``competition.elastic_router.varloop_cohort_ids``), with the subset file a Step-7b VarLoop shard runs (the cohort's
test rows in split order, by the builder's JSONL writer) and its sha256. The whole pin is bound into the build id and
checked by ``ev.mixed_build_problems`` (ids recomputed from the test split and seed, the subset's bytes derived from
the test file); ``research/elastic_loop/router_gates.py --varloop_cohort manifest`` recomputes it from ``--data``
before it seals, and accepts VarLoop shards whose data digest is the full test file's or the subset file's.

Publication: the files are staged in a directory of this writer's own, verified as one build (its ``build_id`` derives
from the four data files' sha256s, the seed, the shard count, the quota plan, the input digests (``input_digests``:
Stage-1 files, the general run's manifest, pool and capability sets, the Stage-3 traces) and the VarLoop cohort pin;
both manifests and the report carry it, the expansion manifest records the three splits' sha256s), then published
under an exclusive lock on ``.publish.lock``: a build whose data differs from the published one is refused without
``--overwrite``; the same build is left untouched; a new one first takes a complete snapshot of the published build
(hard links, fsynced, a completion marker written last, then renamed to ``.previous-build`` in one step) before any
live file changes, removes the published report and manifests, replaces the data and writes the report and manifests
last, so a reader (``generate_traces``, the job, merge) of an interrupted publication finds no manifest bound to the
files and refuses; a failed publication restores the snapshot at once, a killed one on the next publication
(restartable: the snapshot stays whole until the restoration is complete; one unmarked, or contradicting its
marker's exact name set, sha256s and absences, is never used), and the overwrite guard then applies again.
Readers hold the same lock shared while they read a whole build (``ev.read_mixed_build``) and use only the bytes they
verified, so a reader gets one complete build or a refusal, never one build's id with another's rows.

Outputs in ``--out_dir`` (default ``~/halo-inkling/data/elastic_loop/mixed``, apart from the Stage-3 splits so the
general prep's ``--check_merged`` index is unchanged): cal_mixed_360.jsonl, dev_mixed_160.jsonl, test_mixed_680.jsonl,
test_mixed_varloop_280.jsonl, train_expansion_prompts_700.jsonl, manifest_mixed.json, manifest_expansion.json,
decontam_report_v2.json.

  python scripts/benchmarks/prepare_mixed_workload_data.py --allow_missing gpqa
  python scripts/benchmarks/prepare_mixed_workload_data.py --allow_missing gpqa \\
      --training_exclusions research/elastic_loop/training_exclusions.json
"""

from __future__ import annotations

import argparse
import ast
import functools
import hashlib
import inspect
import json
import os
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _path in (ROOT, HERE):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import inkling2_elastic_eval as ev  # noqa: E402 - torch-free until a model loads
import prepare_general_traces_data as prep  # noqa: E402
from prepare_elastic_loop_data import math_row  # noqa: E402 - the Stage-1 builder's MATH row

from competition import capability_eval as CE  # noqa: E402
from competition import elastic_loop as E  # noqa: E402
from competition import elastic_router as ER  # noqa: E402 - the shared VarLoop cohort selection
from competition import silent_pyexec as PX  # noqa: E402

HALO = Path(os.path.expanduser("~/halo-inkling"))
SEED = "elastic-loop-v2-mixed"
SPLITS = ("cal", "dev", "test")
SPLIT_FILES = {"cal": "cal_mixed_360.jsonl", "dev": "dev_mixed_160.jsonl", "test": "test_mixed_680.jsonl"}
# family -> (cal, dev, test), the plan's Section 1.1 table; families are interleaved in this order
COUNTS = {
    "gsm8k": (60, 24, 96),
    "proc_easy": (40, 16, 64),
    "math": (64, 32, 112),
    "crux": (64, 32, 80),
    "proc_med": (20, 12, 32),
    "proc_hard": (20, 8, 32),
    "ifeval": (36, 14, 100),
    "mmlu_pro": (36, 14, 100),
    "bfcl": (20, 8, 64),
}
FAMILIES = tuple(COUNTS)
PROC_BAND = {"proc_easy": "easy", "proc_med": "med", "proc_hard": "hard"}
# the Stage-1 splits the mixed splits draw from (prepare_elastic_loop_data.py), and the capability test sets
EXISTING = (
    "cal_math_64.jsonl", "cal_crux_64.jsonl", "dev_math_32.jsonl", "dev_crux_32.jsonl", "dev_proc_32.jsonl",
    "test_math_404.jsonl", "test_crux_256.jsonl", "test_proc_128.jsonl", "dev_64.jsonl",
)  # fmt: skip
CAPABILITY_TEST = {
    "ifeval": "general_eval_ifeval_100.jsonl",
    "mmlu_pro": "general_eval_mmlu_pro_100.jsonl",
    "bfcl": "general_eval_bfcl_v3_64.jsonl",
}
PILOT_INSPECTED_ROWS = 10  # dev_64 rows 0..9 (Stage-2 pilot)
MMLU_PRO_STEM = frozenset({"math", "physics", "chemistry", "engineering", "computer science"})
EXPANSION_FILE = "train_expansion_prompts_700.jsonl"
EXPANSION_MANIFEST = ev.EXPANSION_MANIFEST  # "manifest_expansion.json": generation knows the name
STAGE1_MANIFEST = "manifest.json"  # prepare_elastic_loop_data.py's record of the files it wrote
STAGE1_TRAIN = ("train_math_pool.jsonl", "train_crux_pool.jsonl", "train_proc_pool.jsonl")
PUBLISH_LOCK = ev.PUBLISH_LOCK
REUSE_POLICY = (
    "cal: cal_math_64 + cal_crux_64 (all); dev: dev_math_32 + dev_crux_32 (all, = dev_64; rows 0..9 pilot-inspected) "
    "+ 12 of dev_proc_32; test: 112 of test_math_404 + 80 of test_crux_256 + 32 of test_proc_128 + all 264 "
    "general_eval_* rows; fresh items (GSM8K test, procedural set B, unused IFEval / MMLU-Pro / BFCL rows) are in no "
    "earlier eval file; no test_* / general_eval_* item in cal or dev, no dev_* item in cal or test"
)


@dataclass(frozen=True)
class Slice:
    key: str
    source: str  # the quota key (``source`` of the prompt rows and of their verified traces)
    domain: str
    target_verified: int
    pool: int


EXPANSION = (
    Slice("gsm8k", "gsm8k_train", "gsm8k", 200, 230),
    Slice("math_l1_3", "math_train_l1_3", "math", 160, 200),
    Slice("math_l4_5", "math_train_l4_5", "math", 60, 110),
    Slice("proc_easy", "proc_easy_train", "proc", 150, 160),
)
# the plan's Step-3 acceptance floor: the least a merge with --allow_shortfall accepts (>= 500 verified in all); the
# EXPANSION quotas and pools must be inkling2_elastic_eval.EXPANSION_PLAN, which generation and merge check them against
SHORTFALL_FLOOR = ev.EXPANSION_SHORTFALL_FLOOR
# the pre-registered VarLoop cohort (research/elastic_loop/NEON-eval-budget.md Section 5.1, NEON-adaptive-router-plan.md
# Step 7): 280 of test_mixed_680, per family, stratified within the family; router_gates.py reads it from
# manifest_mixed.json (``--varloop_cohort manifest``)
VARLOOP_KEY = "varloop_cohort"
VARLOOP_COUNTS = ER.VARLOOP_COUNTS  # the selection is ER.varloop_cohort_ids, which router_gates recomputes
VARLOOP_FILE = "test_mixed_varloop_280.jsonl"  # the cohort's test rows, in split order (ER.varloop_subset_bytes)


def log(*a) -> None:
    sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a) + "\n")
    sys.stdout.flush()


read_jsonl, write_jsonl, file_sha = prep.read_jsonl, prep.write_jsonl, prep.file_sha


# =====================================================================================================================
# row content


user_text = ev.user_text  # the prompted text
content_key = ev.content_key  # the task identity the splits and the expansion are dealt by
task_keys = ev.task_keys  # every task identity of a row: the exclusion checks, shared with the freeze


def validate_prompt_rows(name: str, rows: list[dict]) -> None:
    """Refuse ``rows`` (training prompts) when any carries a model-facing text other than its ``prompt``
    (``ev.prompt_field_problems``): the teacher renders ``prompt`` and the trace trains on it, so screening the
    prompt must screen everything the model reads, whatever another field holds."""
    bad = {r.get("id"): why for r in rows if (why := ev.prompt_field_problems(r))}
    if bad:
        raise SystemExit(f"{name}: {len(bad)} rows whose prompt is not their problem / messages / program, e.g. "
                         f"{list(bad.items())[:3]}")  # fmt: skip


def keys_of(rows) -> set[tuple[str, str]]:
    return {content_key(r) for r in rows}


# --- near copies: task stems with the instruction boilerplate masked -------------------------------------------------
NEAR_COPY_SHINGLE = 5  # words per shingle of a residual stem
NEAR_COPY_MIN_WORDS = 10  # a stem with fewer residual words is matched exactly only (reported for review)
NEAR_COPY_COVERAGE = 0.5  # share of the shorter stem's shingles found in the other's: a near copy
_MASK = "|"  # stands for masked text in a stem (never a word: stems are E.decontam_words); no shingle spans it
_PLACEHOLDER = "qqplaceholderqq"
_WILDCARD = r"[a-z0-9]+(?: [a-z0-9]+){0,11}?"  # a template argument: 1-12 words, as few as the template allows


# --- the near-copy reading of a text ---------------------------------------------------------------------------------
# spelled-out numbers read as digits, so "three triangles" is "3 triangles" ("one" is left out: it is mostly a pronoun)
NUMBER_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero - two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
        "seventeen eighteen nineteen twenty".split()
    )
    if w != "-"
}
NUMBER_WORDS |= {w: str(10 * i) for i, w in enumerate("thirty forty fifty sixty seventy eighty ninety".split(), 3)}
NUMBER_WORDS["hundred"] = "100"
QUANTITY_WORDS = frozenset("thousand million billion dozen".split())  # quantities of a task, kept as words
OPERATOR_WORDS = {"plus": "+", "minus": "-", "times": "*", "multiplied": "*", "divided": "/"}  # in a task's sequence
_LATEX = (
    (re.compile(r"\\(?:cdot|times|ast)(?![a-z])"), " * "),
    (re.compile(r"\\div(?![a-z])"), " / "),
    (re.compile(r"\\(?:left|right)(?![a-z])"), " "),
)
_FRAC = re.compile(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")  # innermost first: nested fractions keep grouping
# Markdown emphasis (bold, italics): a star that opens and closes a run of text, never one between two operands
_EMPHASIS = re.compile(r"(?<![\w*])(\*\*\*|\*\*|__|\*)(?=[^\s*_])([^\n]+?)(?<=[^\s*_])\1(?![\w*])")
# an identifiable numbered title (``Question 1.``, ``Exercise 9:``, ``Q4)``), anywhere (after a shared preamble too)
_TITLE = re.compile(
    r"(?<![a-z0-9])(?:question|exercise|problem|example|task|prob|ex|q)\s*(?:no\.?\s*|#\s*)?\d+[a-z]?\s*"
    r"(?:[.:)\]]|$)(?!\d)",
    re.M,
)
_COEFFICIENT = re.compile(r"(?<![a-z0-9.])(\d+)[^\S\n]+([a-z])(?![a-z0-9])")  # "3 x" / "3\tx" -> "3x"
_SENTENCE_END = re.compile(r"[.?!;]+(?=\s|$)|\n[^\S\n]*\n")  # a lone line break is a soft wrap, not an end
_EOS = "qqsentenceendqq"


def near_copy_text(text: str) -> str:
    """``text`` as the near-copy screen reads it (before ``E.decontam_tokens``): NFKC, lowercase, the LaTeX
    operators ``\\cdot`` / ``\\times`` as ``*`` and ``\\div`` as ``/``, ``\\frac{a}{b}`` as ``(a)/(b)`` (grouping
    kept), ``\\left`` / ``\\right`` dropped, Markdown emphasis markers dropped (never read as multiplication),
    identifiable numbered titles (:data:`_TITLE`) cut out as a paragraph break, and a number followed by a one-letter
    variable after any horizontal whitespace joined (``3 x`` and ``3<tab>x`` are ``3x``). Structural equivalence (renamed variables, commuted terms) is not attempted."""
    t = unicodedata.normalize("NFKC", text or "").lower()
    for rx, sub in _LATEX:
        t = rx.sub(sub, t)
    while (new := _FRAC.sub(r" (\1)/(\2) ", t)) != t:
        t = new
    while (new := _EMPHASIS.sub(r"\2", t)) != t:
        t = new
    return _COEFFICIENT.sub(r"\1\2", _TITLE.sub("\n\n", t))  # a cut title ends a sentence (a paragraph break)


def near_copy_tokens(text: str) -> tuple[list[str], list[bool]]:
    """``(tokens, sentence ends)`` of :func:`near_copy_text`: ``E.decontam_tokens`` (words, math operators,
    parentheses) with the :data:`NUMBER_WORDS` as digits, and per token whether a sentence ends after it (``.`` ``?``
    ``!`` ``;`` before a space, or a blank line; a lone line break is a soft wrap). ``one`` next to a math operator
    reads as ``1`` (elsewhere it is mostly a pronoun)."""
    tokens, ends = [], []
    for t in E.decontam_tokens(_SENTENCE_END.sub(f" {_EOS} ", near_copy_text(text))):
        if t == _EOS:
            if ends:
                ends[-1] = True
        else:
            tokens.append(NUMBER_WORDS.get(t, t))
            ends.append(False)
    ops = E.MATH_OPERATORS
    for i, t in enumerate(tokens):  # "one" next to a math operator is an operand: ``3x + one = 22`` is ``3x + 1 = 22``
        if t == "one" and ((i > 0 and tokens[i - 1] in ops) or (i + 1 < len(tokens) and tokens[i + 1] in ops)):
            tokens[i] = "1"
    return tokens, ends


def _near_copy_words(text: str) -> list[str]:
    return [t for t in near_copy_tokens(text)[0] if t[0].isalnum()]


def _phrase_regex(text: str) -> re.Pattern:
    """The words of ``text`` (as a stem reads them: :func:`near_copy_tokens`) as a regex over a stem, each
    ``{argument}`` a wildcard."""
    words = _near_copy_words(re.sub(r"\{[a-z_]+\}", f" {_PLACEHOLDER} ", text))
    body = " ".join(_WILDCARD if w == _PLACEHOLDER else re.escape(w) for w in words)
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


def _ifeval_registry() -> dict:
    try:
        from lm_eval.tasks.ifeval import instructions_registry  # noqa: PLC0415 - the IFEval scorer's package
    except ImportError as e:
        raise SystemExit("near-copy masking needs lm-eval[ifeval] (the IFEval instruction templates)") from e
    return instructions_registry.INSTRUCTION_DICT


def _description(instruction_id: str, kwargs: dict | None = None) -> tuple[str | None, str | None]:
    """``(description, template)`` of IFEval instruction ``instruction_id`` built with ``kwargs`` (``None``
    arguments dropped, as the scorer does): the sentence IFEval appends to a prompt and its ``{argument}`` template.
    The global ``random`` state (the instruction classes draw missing arguments from it) is left as it was."""
    cls = _ifeval_registry().get(instruction_id)
    if cls is None:
        return None, None
    inst = cls(instruction_id)
    args = {k: v for k, v in (kwargs or {}).items() if v is not None}
    if not args and "prompt_to_repeat" in inspect.signature(inst.build_description).parameters:
        args = {"prompt_to_repeat": "x"}
    state = random.getstate()
    try:
        text = inst.build_description(**args)
    except (TypeError, ValueError, KeyError, AttributeError):
        text = None
    finally:
        random.setstate(state)
    return text, getattr(inst, "_description_pattern", None)


@functools.cache
def instruction_templates() -> tuple[re.Pattern, ...]:
    """The standard IFEval instruction sentences (every instruction of the scorer's registry, ``lm-eval[ifeval]``)
    as stem regexes with their arguments wildcarded: the boilerplate IFEval prompts share."""
    out = []
    for iid in sorted(_ifeval_registry()):
        _, template = _description(iid)
        if template:
            out.append(_phrase_regex(template))
    return tuple(sorted(out, key=lambda rx: -len(rx.pattern)))


def stem_text(row: dict) -> str | None:
    """The task text of an eval row, or ``None`` for a Python row (identified by its program, ``content_key``): a
    MATH / GSM8K ``problem``, an MMLU-Pro ``question`` (without the options block and answer instruction), a BFCL
    row's user turns, else the prompt the model reads without ``E.MATH_SUFFIX``."""
    domain = row.get("domain")
    if domain in E.PY_DOMAINS:
        return None
    if domain in E.MATH_DOMAINS and isinstance(row.get("problem"), str):
        return row["problem"]
    if domain == "mmlu_pro" and isinstance(row.get("question"), str):
        return row["question"]
    if domain in E.TOOL_DOMAINS and row.get("question"):
        return prep._bfcl_text(row)
    return user_text(row).removesuffix(E.MATH_SUFFIX)


# answer-format and instruction boilerplate of math problems (MATH / GSM8K): distinct tasks share these sentences, so
# they are masked like the IFEval instructions and only the task itself (its expression, numbers, objects) is compared
MATH_BOILERPLATE = (
    "Compute the exact value of the following expression in simplest form",
    "Compute the value of the following expression",
    "Simplify the following expression",
    "Evaluate the following expression",
    "Express your answer as a common fraction",
    "Express your answer as a mixed number",
    "Express your answer in simplest radical form",
    "Express your answer in simplest form",
    "Express your answer in interval notation",
    "Express your answer in terms of {var}",
    "Express your answer as a decimal to the nearest {place}",
    "Express your answer as a decimal",
    "Express your answer in base {base}",
    "Round your answer to the nearest {place}",
    "Give your answer in simplest form",
    "Enter all the solutions separated by commas",
    "Enter your answer as an ordered pair",
)


@functools.cache
def boilerplate_templates() -> tuple[re.Pattern, ...]:
    """:data:`MATH_BOILERPLATE` as stem regexes (arguments wildcarded), longest first."""
    return tuple(sorted((_phrase_regex(t) for t in MATH_BOILERPLATE), key=lambda rx: -len(rx.pattern)))


def _mask_words(match: re.Match) -> str:
    return " ".join(_MASK for _ in match.group().split())  # one mask per word: positions stay aligned


def _masked_tokens(row: dict) -> tuple[list[str], list[bool], list[bool]] | None:
    """``(tokens, masked, sentence ends)`` of :func:`stem_text` read as :func:`near_copy_tokens` does, ``masked``
    marking the words of known boilerplate (``None``: a Python row)."""
    text = stem_text(row)
    if text is None:
        return None
    tokens, ends = near_copy_tokens(text)
    words = [t for t in tokens if t[0].isalnum()]
    s = " ".join(words)
    ids = row.get("instruction_id_list") or []
    kwargs = row.get("kwargs") if isinstance(row.get("kwargs"), list) else [{}] * len(ids)
    own = [_description(iid, kw)[0] for iid, kw in zip(ids, kwargs, strict=False)]
    for desc in sorted({d for d in own if d}, key=len, reverse=True):
        s = _phrase_regex(desc.replace("{", "(").replace("}", ")")).sub(_mask_words, s)
    for rx in (*instruction_templates(), *boilerplate_templates()):
        s = rx.sub(_mask_words, s)
    it = iter([w == _MASK for w in s.split(" ")] if words else [])
    return tokens, [next(it) if t[0].isalnum() else False for t in tokens], ends


def _runs(tokens, masked) -> list[tuple[str, ...]]:
    """The runs of ``tokens`` between masked ones."""
    out, cur = [], []
    for t, m in zip(tokens, masked, strict=True):
        if not m:
            cur.append(t)
        elif cur:
            out.append(tuple(cur))
            cur = []
    if cur:
        out.append(tuple(cur))
    return out


def _stem_of(tokens: list[str], masked: list[bool]) -> list[tuple[str, ...]]:
    words = [(t, m) for t, m in zip(tokens, masked, strict=True) if t[0].isalnum()]
    return _runs([t for t, _ in words], [m for _, m in words])


def task_stem(row: dict) -> list[tuple[str, ...]] | None:
    """The residual task stem of an eval row (``None``: a Python row): its :func:`stem_text` as words
    (:func:`near_copy_tokens`), with known boilerplate masked, as the word runs between masks. Masked: the row's own
    IFEval instruction sentences (built from its ``instruction_id_list`` and ``kwargs``), every standard IFEval
    instruction sentence in any row (:func:`instruction_templates`) and the math answer-format boilerplate
    (:data:`MATH_BOILERPLATE`), so two unrelated tasks sharing a formatting instruction share no stem text, while a
    task copied under a new title and instruction keeps its whole stem."""
    m = _masked_tokens(row)
    return None if m is None else _stem_of(*m[:2])


def _operand(token: str) -> bool:
    """A number, a token with a digit (``3x``) or a one-letter variable."""
    return any(c.isdigit() for c in token) or (len(token) == 1 and token.isalpha())


_RELATIONS = frozenset("=<>")


def _matched_parens(t: list[str]) -> tuple[dict[int, int], set[int]]:
    """``({open index: close index}, unmatched indexes)`` of the parentheses of ``t``."""
    pairs, stack, unmatched = {}, [], set()
    for i, x in enumerate(t):
        if x == "(":
            stack.append(i)
        elif x == ")":
            if stack:
                pairs[stack.pop()] = i
            else:
                unmatched.add(i)
    return pairs, unmatched | set(stack)


_PREC = {"=": 0, "<": 0, ">": 0, "+": 1, "-": 1, "*": 2, "/": 2, "^": 3}
_UNARY = 2.5  # a unary minus binds tighter than * and / but looser than ^: -2 ^ 2 is -(2 ^ 2)
_ATOM = 4  # the precedence of a group with no top-level operator


def _inner_precedence(t: list[str], o: int, c: int, pairs: dict, unary: float | None = _UNARY) -> float:
    """The lowest precedence of the top-level operators of the group ``t[o + 1 : c]`` (nested groups skipped, two
    operands or an operand and a group in a row an implicit ``*``). A leading or post-operator minus sign is unary:
    at precedence ``unary`` (:data:`_UNARY`: what the group shows to an operator on its RIGHT, so ``(-2) ^ 2`` keeps
    its group and ``(-2) * 3`` is ``-2 * 3``), or not counted (``unary=None``: what it shows to an operator on its
    LEFT, which a unary minus after it never splits, so ``2 ^ (-3)`` is ``2 ^ -3``)."""
    low, i, prev = _ATOM, o + 1, None  # prev: "op" after an operator / at the start, "val" after an operand / group
    while i < c:
        x = t[i]
        if x in _PREC:
            if not (x == "-" and prev in (None, "op")):
                low = min(low, _PREC[x])
            elif unary is not None:
                low = min(low, unary)
            prev = "op"
            i += 1
            continue
        if prev == "val":
            low = min(low, _PREC["*"])
        prev = "val"
        i = pairs[i] + 1 if x == "(" and i in pairs else i + 1
    return low


def _precedence_redundant(t: list[str], o: int, c: int, pairs: dict) -> bool:
    """Whether the group ``t[o] .. t[c]`` keeps its value without its parentheses by operator precedence:
    ``(3 * x) + 5`` is ``3 * x + 5``, while ``3 * (x + 5)``, ``a - (b + c)``, ``a / (b * c)`` and ``(a ^ b) ^ c``
    keep theirs (no term is reordered). An operand or group next to a parenthesis is an implicit ``*``; a minus
    sign that opens the expression or follows an operator is unary and keeps any group with an operator."""
    inner_left, inner_right = _inner_precedence(t, o, c, pairs, None), _inner_precedence(t, o, c, pairs)
    left = t[o - 1] if o > 0 else None
    if left is None or left in _RELATIONS or left == "(":
        lp, left_op = -1, None
    elif left in _PREC:
        unary = left == "-" and (o < 2 or t[o - 2] in _PREC or t[o - 2] == "(")
        lp, left_op = (_PREC["*"], "-") if unary else (_PREC[left], left)
    else:
        lp, left_op = _PREC["*"], "*"  # implicit multiplication: 2(x + 1)
    right = t[c + 1] if c + 1 < len(t) else None
    if right is None or right in _RELATIONS or right == ")":
        rp, right_op = -1, None
    elif right in _PREC:
        rp, right_op = _PREC[right], right
    else:
        rp, right_op = _PREC["*"], "*"  # implicit multiplication: (x + 1)2, (x + 1)(x - 1)
    left_ok = inner_left > lp or (inner_left == lp and left_op in ("+", "*"))
    right_ok = inner_right > rp or (inner_right == rp and right_op != "^")
    return left_ok and right_ok


def _expression(tokens: list[str]) -> tuple[str, ...] | None:
    """A complete expression of math tokens, normalized: unmatched parentheses and dangling operators at its ends
    dropped (a leading minus sign stays), then redundant parentheses (around one token, around another pair, around
    a whole side of ``=`` ``<`` ``>``, the whole expression, or any group operator precedence makes redundant:
    :func:`_precedence_redundant`) removed, so ``(3x + 5) = 26`` is ``3x + 5 = 26``, ``(3 * x) + 5`` is ``3 * x + 5``
    and ``(x)/(3)`` is ``x / 3`` while ``(x + 1) / 3`` and ``3 * (x + 5)`` keep their grouping. ``None`` without an operator next to an
    operand."""
    t, ops = list(tokens), E.MATH_OPERATORS
    while True:
        n = len(t)
        drop = _matched_parens(t)[1]
        t = [x for i, x in enumerate(t) if i not in drop]
        while t and t[-1] in ops:
            t.pop()
        while t and t[0] in ops and not (t[0] == "-" and len(t) > 1 and t[1] not in ops):
            t.pop(0)
        if len(t) == n:
            break
    while True:
        pairs = _matched_parens(t)[0]
        redundant = next(
            (
                (o, c) for o, c in pairs.items()
                if c - o <= 2 or pairs.get(o + 1) == c - 1
                or ((o == 0 or t[o - 1] in _RELATIONS) and (c == len(t) - 1 or t[c + 1] in _RELATIONS))
                or _precedence_redundant(t, o, c, pairs)
            ),
            None,
        )  # fmt: skip
        if redundant is None:
            break
        t = [x for i, x in enumerate(t) if i not in redundant]
    near = any(
        x in ops and ((i > 0 and _operand(t[i - 1])) or (i + 1 < len(t) and _operand(t[i + 1])))
        for i, x in enumerate(t)
    )  # fmt: skip
    return tuple(t) if near else None


def _expressions(run: tuple[str, ...]) -> list[tuple[str, ...]]:
    """The complete expressions of a token run (:func:`_expression`): maximal sequences of operands, operators and
    parentheses, two operands in a row starting a new one; a word ends one, so ``2 + 3`` is not ``2 + 3 + 7`` and
    ``= 26`` not ``= 26 - x`` (the mathematical boundaries of the expression)."""
    out, cur = [], []
    for t in (*run, ""):
        math = t in E.MATH_OPERATORS or t in ("(", ")") or (t != "" and _operand(t))
        if not math or (_operand(t) and cur and _operand(cur[-1])):
            if cur and (e := _expression(cur)):
                out.append(e)
            cur = [t] if math else []
        else:
            cur.append(t)
    return out


def _span_of(tokens: list[str], masked: list[bool]) -> list[tuple[str, ...]]:
    return [e for run in _runs(tokens, masked) for e in _expressions(run)]


def task_span(row: dict) -> list[tuple[str, ...]] | None:
    """The complete expressions (:func:`_expressions`, operators and grouping kept) of the residual task of an eval
    row (:func:`task_stem`'s runs, ``None``: a Python row), so ``3x + 5 = 26`` is not ``3x - 5 = 26`` and a title,
    verb or instruction around an expression is not part of it."""
    m = _masked_tokens(row)
    return None if m is None else _span_of(*m[:2])


def _near_digit(tokens: list[str], i: int) -> bool:
    return any(any(c.isdigit() for c in tokens[j]) for j in (i - 1, i + 1) if 0 <= j < len(tokens))


def _distinctive_of(stem: list[tuple[str, ...]], tokens: list[str]) -> Counter:
    """The numbers of ``stem`` and the operators of ``tokens`` next to a token with a digit (so prose hyphens and
    slashes do not count)."""
    nums = Counter(w for seg in stem for w in seg if w.isdigit())
    return nums + Counter(t for i, t in enumerate(tokens) if t in E.MATH_OPERATORS and _near_digit(tokens, i))


def distinctive(row: dict, stem: list[tuple[str, ...]]) -> Counter:
    """The distinctive content of a task, which a near copy must carry: the numbers of its residual ``stem`` (the
    instruction and boilerplate sentences masked, so their arguments do not count) and the operators next to a digit
    in its :func:`stem_text` (:func:`near_copy_tokens`). Two stems that share boilerplate-like text but differ here
    (``2 + 3`` and ``9 / 3``) are two tasks."""
    return _distinctive_of(stem, near_copy_tokens(stem_text(row) or "")[0])


def _layout(tokens: list[str], masked: list[bool], ends: list[bool]) -> list[tuple[tuple[str, ...], bool]]:
    """Per word of the stem (:func:`_stem_of`, in order): ``(its quantities and operators, a sentence ends after
    it)``: the word itself when it has a digit, is a :data:`QUANTITY_WORDS` word or an :data:`OPERATOR_WORDS` word
    (as its operator), then the operators after it next to a digit. :func:`_task_sequence` reads a task's ordered
    quantities and operators from it."""
    out: list[list] = []
    for i, t in enumerate(tokens):
        if t[0].isalnum() and not masked[i]:
            quantity = any(c.isdigit() for c in t) or t in QUANTITY_WORDS or t in OPERATOR_WORDS
            out.append([(OPERATOR_WORDS.get(t, t),) if quantity else (), False])
        elif out and t in E.MATH_OPERATORS and _near_digit(tokens, i):
            out[-1][0] += (t,)
        if out and ends[i]:
            out[-1][1] = True
    return [(tuple(s), e) for s, e in out]


def near_copy_key(row: dict) -> tuple | None:
    """``(task stem, distinctive content, task span, layout)`` of a text row (:func:`task_stem`, :func:`distinctive`,
    :func:`task_span`, :func:`_layout`), ``None`` for a Python row."""
    m = _masked_tokens(row)
    if m is None:
        return None
    stem = _stem_of(*m[:2])
    return stem, _distinctive_of(stem, m[0]), _span_of(*m[:2]), _layout(*m)


def text_near_copy_keys(row: dict) -> list[tuple]:
    """:func:`near_copy_key` of every prompt text a training row carries (``ev.row_prompts``: its ``prompt`` and its
    trained user message), each read as the row's domain reads it; none for a Python row."""
    return [k for text in ev.row_prompts(row) if (k := near_copy_key({"domain": row.get("domain"), "prompt": text}))]


# --- short task spans: an intact expression copied inside a wrapper ---------------------------------------------------
SPAN_MIN_TOKENS = 4  # an identifying expression has at least this many tokens (operators count, parentheses not) ...
SPAN_MIN_OPERANDS = 2  # ... and at least this many operands


def identifying_span(span: list[tuple[str, ...]]) -> bool:
    """Whether a short task's expressions (:func:`task_span`) identify it when found in another text: one has at
    least ``SPAN_MIN_TOKENS`` tokens and ``SPAN_MIN_OPERANDS`` operands (``3x + 5 = 26``; not ``2 + 3``)."""
    return any(
        sum(x not in ("(", ")") for x in e) >= SPAN_MIN_TOKENS and sum(map(_operand, e)) >= SPAN_MIN_OPERANDS
        for e in span
    )


def _op_grams(span: list[tuple[str, ...]]) -> set[tuple[str, str]]:
    """The token pairs of ``span`` that hold a math operator (what an identifying span always has)."""
    return {run[i : i + 2] for run in span for i in range(len(run) - 1) if set(run[i : i + 2]) & E.MATH_OPERATORS}


# --- the shared task of a shingle match ---------------------------------------------------------------------------
def _task_sequence(stem: list[tuple[str, ...]], layout: list | None, shared: set) -> tuple[str, ...]:
    """The ordered quantities and operators (:func:`_layout`) of the matched task of ``stem``: from the first word a
    ``shared`` shingle covers through the end of the sentence holding the last one (a title or instruction before
    the match is not in it; the rest of the matched question is, ``... times 2?``). Without a ``layout`` (a bare
    stem), its digit and :data:`QUANTITY_WORDS` words with no sentence ends."""
    n, flat, first, last = NEAR_COPY_SHINGLE, 0, None, None
    for run in stem:
        for i in range(len(run) - n + 1):
            if run[i : i + n] in shared:
                first = flat + i if first is None else first
                last = flat + i + n
        flat += len(run)
    if first is None:
        return ()
    if layout is None:
        layout = [((w,) if w.isdigit() or w in QUANTITY_WORDS else (), False) for run in stem for w in run]
    while last < len(layout) and not layout[last - 1][1]:
        last += 1
    return tuple(s for symbols, _ in layout[first:last] for s in symbols)


def _nested(a: Counter, b: Counter) -> bool:
    return not a - b or not b - a


def _ordered_nested(a: tuple, b: tuple) -> bool:
    """Whether one of two sequences is a contiguous run of the other."""
    short, long = sorted((a, b), key=len)
    return any(long[i : i + len(short)] == short for i in range(len(long) - len(short) + 1))


def _same_task(stem: list, layout, distinct: Counter, other_stem: list, other_layout, other: Counter,
               shared: set) -> bool:  # fmt: skip
    """Whether two stems that match (``shared``: their common shingles) carry the same task. When the matched task
    (:func:`_task_sequence`, through the end of its sentence) holds quantities or operators on either side, one
    side's must be a contiguous run of the other's, in the same order (numbers spelled out read as digits: a copied
    excerpt is a copy), and the operators next to digits (:func:`distinctive`) contained one in the other: numbers
    in a title or instruction outside it do not count, a changed operand inside it (``times 2?`` / ``times 4?``)
    makes two tasks. When it holds none, the whole distinctive contents are compared."""
    ours, theirs = _task_sequence(stem, layout, shared), _task_sequence(other_stem, other_layout, shared)
    if ours or theirs:
        ops = [Counter({k: v for k, v in d.items() if not k.isdigit()}) for d in (distinct, other)]
        return _ordered_nested(ours, theirs) and _nested(*ops)
    return _nested(distinct, other)


class NearCopyIndex:
    """Task stems (:func:`task_stem`) a stem must not nearly copy. :meth:`matches` names every indexed item whose
    residual stem is the same (``exact``, any length) or, when both stems have at least ``NEAR_COPY_MIN_WORDS``
    residual words, shares at least ``NEAR_COPY_COVERAGE`` of the shorter one's ``NEAR_COPY_SHINGLE``-word shingles
    (``shingles``: a stem copied inside another, under a new title or instruction, or lightly edited); or, for a
    short stem (under ``NEAR_COPY_MIN_WORDS`` words) whose expressions identify it (:func:`identifying_span`), whose
    complete expressions (:func:`task_span`) are all complete expressions of the other text (``span``: ``Quiz: Solve
    3x + 5 = 26.`` and ``For homework: Solve 3x + 5 = 26. Show working.``), either way round. :meth:`screen` splits
    those matches: a ``span`` match is a near COPY (the task is there intact, operators and numbers included); an
    ``exact`` / ``shingles`` match is a COPY when the matched task's quantities and operators agree
    (:func:`_same_task`), else AMBIGUOUS (shared wording, different expressions or numbers: two tasks, logged for
    review). Every text is read by :func:`near_copy_tokens` (notation normalized, numbered titles stripped, number
    words as digits)."""

    def __init__(self):
        self._exact: dict[str, list[int]] = {}
        self._grams: dict[tuple[str, ...], list[int]] = {}
        # (key, residual words, distinct shingles, stem, span, layout)
        self._items: list[tuple[object, int, int, list, list, list | None]] = []
        self._distinct: dict = {}  # key -> distinctive content (None: unknown, every match a copy)
        self._short_spans: dict[tuple[str, str], list[int]] = {}  # an operator pair -> short identifying items
        self._span_grams: dict[tuple[str, str], list[int]] = {}  # an operator pair -> every item holding it

    @staticmethod
    def _shingles(stem: list[tuple[str, ...]]) -> set[tuple[str, ...]]:
        n = NEAR_COPY_SHINGLE
        return {seg[i : i + n] for seg in stem for i in range(len(seg) - n + 1)}

    def add(self, key, stem: list[tuple[str, ...]], distinct: Counter | None = None, span=None, layout=None) -> None:
        self._distinct[key] = distinct
        text = " ".join(w for seg in stem for w in seg)
        idx = len(self._items)
        if text:
            self._exact.setdefault(text, []).append(idx)
        grams = self._shingles(stem)
        words = sum(map(len, stem))
        self._items.append((key, words, len(grams), stem, span or [], layout))
        for g in grams:
            self._grams.setdefault(g, []).append(idx)
        ops = _op_grams(span or [])
        for g in ops:
            self._span_grams.setdefault(g, []).append(idx)
        if ops and words < NEAR_COPY_MIN_WORDS and identifying_span(span):
            self._short_spans.setdefault(min(ops), []).append(idx)

    def _found(self, stem: list[tuple[str, ...]], span=None) -> dict:
        """``{key: (rule, item index)}`` of :meth:`matches`."""
        text = " ".join(w for seg in stem for w in seg)
        out: dict = {}
        for idx in self._exact.get(text, ()) if text else ():
            out.setdefault(self._items[idx][0], ("exact", idx))
        grams = self._shingles(stem)
        words = sum(map(len, stem))
        if words >= NEAR_COPY_MIN_WORDS and grams:
            shared = Counter(idx for g in grams for idx in self._grams.get(g, ()))
            for idx, k in shared.items():
                key, n_words, n = self._items[idx][:3]
                if key not in out and n_words >= NEAR_COPY_MIN_WORDS and k / min(len(grams), n) >= NEAR_COPY_COVERAGE:
                    out[key] = ("shingles", idx)
        ops = _op_grams(span or [])
        cands = [(idx, True) for g in ops for idx in self._short_spans.get(g, ())]  # a short item in this text
        if ops and words < NEAR_COPY_MIN_WORDS and identifying_span(span):  # this short text in an item
            rare = min(ops, key=lambda g: len(self._span_grams.get(g, ())))
            cands += [(idx, False) for idx in self._span_grams.get(rare, ())]
        for idx, inside in cands:
            key, other = self._items[idx][0], self._items[idx][4]
            needle, hay = (other, span) if inside else (span, other)
            if key not in out and set(needle) <= set(hay):
                out[key] = ("span", idx)
        return out

    def matches(self, stem: list[tuple[str, ...]], span=None) -> list[tuple[object, str]]:
        return [(key, rule) for key, (rule, _) in self._found(stem, span).items()]

    def screen(
        self, stem: list[tuple[str, ...]], distinct: Counter | None, span=None, layout=None
    ) -> tuple[list, list]:
        """``(copies, ambiguous)``: :meth:`matches` of ``stem`` (its :func:`task_span` ``span`` and :func:`_layout`
        ``layout``: a :func:`near_copy_key`) that carry the indexed item's task (a ``span`` match, or
        :func:`_same_task`; any match when either distinctive content is unknown), and the other matches."""
        copies, ambiguous = [], []
        grams = self._shingles(stem)
        for key, (rule, idx) in self._found(stem, span).items():
            other = self._distinct.get(key)
            _, _, _, other_stem, _, other_layout = self._items[idx]
            same = (
                rule == "span" or distinct is None or other is None
                or _same_task(stem, layout, distinct, other_stem, other_layout, other,
                              grams & self._shingles(other_stem))
            )  # fmt: skip
            (copies if same else ambiguous).append((key, rule))
        return copies, ambiguous


def near_copy_checks(splits: dict, existing_evals: dict) -> tuple[dict, dict, dict]:
    """``(overlaps, reuse_violations, detail)`` of near copies (:class:`NearCopyIndex`): ``near_copy:{a}&{b}`` between
    every two mixed splits, and ``near_copy:{split}<-{file}`` for a mixed row nearly copying a row of an earlier eval
    file it may not draw from (another split's file, or any file for a fresh row; its own source row excepted). Every
    count must be 0. Only a near COPY (:meth:`NearCopyIndex.screen`: the distinctive content matches) counts; an
    AMBIGUOUS match (shared wording, other numbers or expression) is listed for review and never vetoes the build.
    ``detail``: the pairs by id and rule, the ambiguous pairs, and per split the ids whose residual stem is shorter
    than ``NEAR_COPY_MIN_WORDS`` words (matched exactly only: reported for review)."""
    keys = {s: [(r, key) for r in splits[s] if (key := near_copy_key(r)) is not None] for s in SPLITS}
    overlaps, violations = {}, {}
    detail: dict = {"pairs": {}, "ambiguous": {}, "short_stems": {}}
    for i, a in enumerate(SPLITS):
        index = NearCopyIndex()
        for r, key in keys[a]:
            index.add(r["id"], *key)
        for b in SPLITS[i + 1 :]:
            pairs, unclear = [], []
            for r, key in keys[b]:
                copies, ambiguous = index.screen(*key)
                pairs += [(str(other), r["id"], rule) for other, rule in copies]
                unclear += [(str(other), r["id"], rule) for other, rule in ambiguous]
            overlaps[f"near_copy:{a}&{b}"] = len(pairs)
            if pairs:
                detail["pairs"][f"{a}&{b}"] = pairs
            if unclear:
                detail["ambiguous"][f"{a}&{b}"] = unclear
        detail["short_stems"][a] = [
            r["id"] for r, (stem, *_) in keys[a] if sum(map(len, stem)) < NEAR_COPY_MIN_WORDS
        ]  # fmt: skip
    earlier = NearCopyIndex()
    for name, rows in existing_evals.items():
        for r in rows:
            key = near_copy_key(r)
            if key is not None:
                earlier.add((name, r["id"]), *key)
    for split in SPLITS:
        for r, near in keys[split]:
            copies, ambiguous = earlier.screen(*near)
            for found, (name, oid), rule in [(True, *c) for c in copies] + [(False, *c) for c in ambiguous]:
                prefix = "test" if name.startswith("general_eval_") else name.split("_")[0]
                if oid != r["id"] and (split != prefix or r["origin"].startswith("fresh")):
                    key = f"near_copy:{split}<-{name}"
                    if found:
                        violations[key] = violations.get(key, 0) + 1
                    detail["pairs" if found else "ambiguous"].setdefault(key, []).append((oid, r["id"], rule))
    return overlaps, violations, detail


def eval_near_copy_index(eval_rows: list[dict]) -> NearCopyIndex:
    """Every eval item's task stem (:func:`near_copy_key`), keyed by its id: what no training row may nearly copy."""
    index = NearCopyIndex()
    for r in eval_rows:
        key = near_copy_key(r)
        if key is not None:
            index.add(r["id"], *key)
    return index


def training_near_copies(rows: list[dict], index: NearCopyIndex) -> tuple[list, list]:
    """``(copies, ambiguous)``: ``[(eval id, training row id, rule)]`` of the training rows (every prompt text each
    carries: :func:`text_near_copy_keys`) nearly copying an eval item of ``index`` (:func:`eval_near_copy_index`).
    A copy vetoes the build; an ambiguous match (other numbers or expression) is listed for review."""
    copies, ambiguous = {}, {}
    for r in rows:
        for key in text_near_copy_keys(r):
            found, unclear = index.screen(*key)
            for other, rule in found:
                copies.setdefault((str(other), r["id"]), rule)
            for other, rule in unclear:
                ambiguous.setdefault((str(other), r["id"]), rule)
    ambiguous = {k: v for k, v in ambiguous.items() if k not in copies}
    return [(*k, v) for k, v in copies.items()], [(*k, v) for k, v in ambiguous.items()]


def ids_of(rows) -> set[str]:
    return {r["id"] for r in rows}


def gsm8k_steps(answer: str) -> int:
    """Solution steps of a GSM8K answer: its non-empty lines before ``####``."""
    return sum(1 for line in answer.split("####")[0].splitlines() if line.strip())


def math_level(row: dict) -> int | None:
    m = re.search(r"([1-5])", str(row.get("level", "")))
    return int(m.group(1)) if m else None


def annotate(row: dict, family: str, split: str, origin: str, inspected: frozenset[str] = frozenset()) -> dict:
    """``row`` plus its labels (reporting only: a router never reads them): ``family``, ``stratum``, ``difficulty``
    (the within-family measure: MATH level, GSM8K steps, procedural statements, IFEval instructions), ``ladder`` /
    ``ladder_rank`` (the identical-format ladders of gate G6), ``grader``, ``origin`` (the file it was taken from, or
    ``fresh``), ``mixed_split`` and ``pilot_inspected``."""
    out = dict(row)
    stratum, difficulty, ladder, rank = family, None, None, None
    if family == "gsm8k":
        difficulty, ladder, rank = row["steps"], "math", 0
    elif family == "math":
        difficulty = int(row["level"])
        stratum, ladder, rank = f"math_L{difficulty}", "math", {1: 1, 2: 1, 3: 2, 4: 2, 5: 3}[difficulty]
    elif family in PROC_BAND:
        difficulty, ladder, rank = len(row["composition"]), "proc", list(PROC_BAND).index(family)
    elif family == "ifeval":
        difficulty = len(row["instruction_id_list"])
        stratum = f"ifeval_{min(difficulty, 3)}c" + ("+" if difficulty >= 3 else "")
    elif family == "mmlu_pro":
        stratum = "mmlu_pro_stem" if row["category"] in MMLU_PRO_STEM else "mmlu_pro_other"
    elif family == "bfcl":
        stratum = row["domain"]
    out.update(
        family=family,
        stratum=stratum,
        difficulty=difficulty,
        ladder=ladder,
        ladder_rank=rank,
        grader=CE.CAPABILITY_GRADER_VERSION if row["domain"] in E.CAPABILITY_DOMAINS else E.GRADER_VERSION,
        origin=origin,
        mixed_split=split,
        pilot_inspected=row["id"] in inspected,
    )
    return out


# =====================================================================================================================
# inputs


class Captured:
    """Every input file the build reads, read ONCE: the rows it parses, the sha256 it records and the decontamination
    index it builds (``prep.build_index(read=...)``) all come from the same captured bytes, so a file replaced while
    the build runs is either never seen or, when the replacement is seen first, what was screened AND recorded. The
    frozen Stage-3 file (with its ``.stats.json``) and the general prep run's manifest and prompt pool are one
    ``ev.read_stage4_inputs`` capture (``stage4``), the reader merge and the freeze check use."""

    def __init__(self, s3_traces: Path, general_manifest: Path):
        self.blobs: dict[Path, bytes] = {}
        self.stage4 = ev.read_stage4_inputs(str(s3_traces), str(general_manifest))

    def blob(self, path) -> bytes:
        path = Path(path)
        if path not in self.blobs:
            if not path.is_file():
                raise SystemExit(f"{path}: required")
            self.blobs[path] = path.read_bytes()
        return self.blobs[path]

    def rows(self, path) -> list[dict]:
        return ev._jsonl_rows(self.blob(path))

    def sha(self, path) -> str:
        return hashlib.sha256(self.blob(path)).hexdigest()


def sized(path: Path, captured: Captured) -> list[dict]:
    """The rows of ``path`` (as captured); a name ending in ``_<N>.jsonl`` must hold N rows with distinct ids."""
    rows = captured.rows(path)
    m = re.search(r"_(\d+)\.jsonl$", path.name)
    if m and len(rows) != int(m.group(1)):
        raise SystemExit(f"{path}: {len(rows)} rows, its name says {m.group(1)}")
    if len(ids_of(rows)) != len(rows):
        raise SystemExit(f"{path}: repeated id")
    return rows


def load_general(general_dir: Path, captured: Captured) -> tuple[dict[str, list[dict]], dict[str, dict], dict, dict]:
    """``(capability test sets by family, general prompt pool, general decontam report, input sha256s)`` of a
    COMPLETE general prep run; each capability file must be the one its manifest records. The manifest, the pool and
    their digests are ``captured.stage4`` (one read): the pool screened is the pool recorded."""
    mpath = general_dir / "manifest_general.json"
    stage4 = captured.stage4
    pool, _ = ev.load_prompt_pool(str(mpath), stage4)  # refuses an incomplete run or a pool with other bytes
    manifest = stage4["manifest"]
    report = json.loads((general_dir / "decontam_report.json").read_text())
    if report.get("complete") is not True or report.get("created") != manifest.get("created"):
        raise SystemExit(f"{general_dir}: decontam_report.json is not the complete report of the manifest's run")
    tests, shas = {}, {str(mpath): stage4["digests"]["general_manifest"]}
    for fam, name in CAPABILITY_TEST.items():
        path = general_dir / name
        rows = sized(path, captured)
        sha = captured.sha(path)
        if (manifest.get("files", {}).get(name) or {}).get("sha256") != sha:
            raise SystemExit(f"{path}: not the capability set {mpath} records")
        problems = prep.eval_set_problems(rows)
        if problems:
            raise SystemExit(f"{path}: {len(problems)} rows not scorable, e.g. {problems[:2]}")
        tests[fam], shas[str(path)] = rows, sha
    return tests, pool, report, shas


def stage1_mixes(elastic_dir: Path, captured: Captured) -> list[str]:
    """The teacher prompt mixes the Stage-1 build (``prepare_elastic_loop_data.py``) recorded in its
    ``manifest.json``, after checking that every Stage-1 file this builder reads (the ``EXISTING`` splits, the
    ``STAGE1_TRAIN`` pools and those mixes) is present with the sha256 the manifest records (of the bytes captured):
    a truncated, regenerated or missing pool or original mix is refused."""
    mpath = elastic_dir / STAGE1_MANIFEST
    if not mpath.exists():
        raise SystemExit(f"{mpath}: the Stage-1 manifest is required (it authenticates the splits, pools and mixes)")
    files = {k: (v or {}).get("sha256") for k, v in json.loads(mpath.read_text()).get("files", {}).items()}
    mixes = sorted(n for n in files if n.startswith("train_teacher_prompts_"))
    if not mixes:
        raise SystemExit(f"{mpath}: records no train_teacher_prompts_*.jsonl (the prompts earlier teachers attempted)")
    bad = [
        n for n in (*EXISTING, *STAGE1_TRAIN, *mixes)
        if files.get(n) is None or not (elastic_dir / n).is_file() or captured.sha(elastic_dir / n) != files[n]
    ]  # fmt: skip
    if bad:
        raise SystemExit(f"{elastic_dir}: {bad} are absent or not the files {STAGE1_MANIFEST} records")
    return mixes


def training_universe(
    elastic_dir: Path, s3_traces: Path, pool: dict[str, dict], general_report: dict, captured: Captured
) -> tuple[dict[str, list[dict]], dict]:
    """``({name: rows}, sha256s)`` of all training-side data: the frozen Stage-3 traces (the file the general prep
    run deduplicated against), the general prompt pool, the Stage-1 train pools and every teacher prompt mix (the
    Stage-1 ones authenticated by :func:`stage1_mixes`, plus any later ``train_teacher_prompts_*.jsonl``); rows and
    digests of the captured bytes."""
    out = {"s3_traces": ev.load_frozen_s3(str(s3_traces), captured.stage4), "general_pool": list(pool.values())}
    shas = {str(s3_traces): captured.stage4["digests"]["s3_traces"]}
    pinned = (general_report.get("benchmarks", {}).get("s3_traces") or {}).get("sha256")
    if pinned != shas[str(s3_traces)]:
        raise SystemExit(f"{s3_traces}: not the Stage-3 file the general prep run deduplicated against ({pinned})")
    names = [*STAGE1_TRAIN, *stage1_mixes(elastic_dir, captured)]
    names += sorted({p.name for p in elastic_dir.glob("train_teacher_prompts_*.jsonl")} - set(names))
    for name in names:
        path = elastic_dir / name
        out[name], shas[str(path)] = captured.rows(path), captured.sha(path)
    return out, shas


def apply_training_exclusions(training: dict[str, list[dict]], exclusions: dict | None) -> dict[str, list[dict]]:
    """The training sets the build CHECKS and selects from (NEON-mixed-decontam-decisions.md C): ``training``
    (:func:`training_universe`) without the rows the human-reviewed exclusion list (``ev.read_training_exclusions``)
    names in their source set (``ev.EXCLUSION_SOURCE_SETS``): left out of the overlap checks, the training audit and
    the near-copy screen of the corpus rows, and (``train_math_pool``) out of the expansion candidates. Refused,
    on the RAW rows before anything is dropped (NEON-real-build-exclusions.md Decision 1): a listed id that is not
    exactly one row of its set (absent: a stale list; repeated: one entry would drop several rows), and a
    ``train_math_pool`` exclusion that is not pool-only, i.e. whose id is, or any of whose task identities
    (:func:`task_keys`) is one of, a raw Stage-3 trace or a row of any teacher mix (a trained or teacher-attempted row
    is never hidden as an untrained pool row, whatever task field or instruction spacing it carries). The Stage-3 file
    is not touched, and the screens of fresh eval candidates and of expansion candidates still read every training row,
    so the sealed splits are the ones a build without the list deals. ``training`` itself without a list."""
    if exclusions is None:
        return training
    out, unresolved = dict(training), {}
    for source_set, name in ev.EXCLUSION_SOURCE_SETS.items():
        ids = ev.excluded_ids(exclusions, source_set)
        n = Counter(r["id"] for r in training[name] if r["id"] in ids)
        bad = {i: n[i] for i in sorted(ids) if n[i] != 1}
        if bad:
            unresolved[source_set] = bad
        out[name] = [r for r in training[name] if r["id"] not in ids]
    if unresolved:
        raise SystemExit(
            f"{exclusions['path']}: excluded ids that are not exactly one row of their source set ({{id: rows}}; 0: a "
            f"stale list): {unresolved}"
        )
    pool_ids = ev.excluded_ids(exclusions, "train_math_pool")
    pooled = [r for r in training["train_math_pool.jsonl"] if r["id"] in pool_ids]
    trained = {"s3_traces": training["s3_traces"]}
    trained.update({n: rows for n, rows in training.items() if n.startswith("train_teacher_prompts_")})
    found: dict[str, list[str]] = {}
    for name, rows in trained.items():
        ids, keys = ids_of(rows), {k for row in rows for k in task_keys(row)}
        for r in pooled:
            if r["id"] in ids or not keys.isdisjoint(task_keys(r)):
                found.setdefault(r["id"], []).append(name)
    if found:
        raise SystemExit(
            f"{exclusions['path']}: train_math_pool exclusions that are not pool-only (by id or a task identity in "
            f"the raw Stage-3 traces or a teacher mix; list them under their trained set): {found}"
        )
    return out


def excluded_rows(training: dict[str, list[dict]], exclusions: dict | None) -> dict[str, list[dict]]:
    """``{source_set: the raw rows the list excludes}`` (each id resolves to one row: :func:`apply_training_exclusions`)."""
    return {
        s: [r for r in training[n] if r["id"] in ev.excluded_ids(exclusions, s)]
        for s, n in ev.EXCLUSION_SOURCE_SETS.items()
    }


def exclusion_pin(exclusions: dict | None, training: dict, checked: dict) -> dict | None:
    """What a build binds of an applied exclusion list (``ev.EXCLUSION_PIN_KEYS``): its snapshot file in the build
    (``ev.EXCLUSIONS_FILE``), sha256 and ids by source set, per source set the raw rows, excluded and kept counts, and
    each excluded row's task digests (``ev.task_key_digests``: text-free, what the freeze refuses a twin of).
    ``None`` without a list."""
    if exclusions is None:
        return None
    return {
        "file": ev.EXCLUSIONS_FILE,
        "sha256": exclusions["sha256"],
        "ids": exclusions["ids"],
        "counts": {
            s: {"rows": len(training[n]), "excluded": len(training[n]) - len(checked[n]), "kept": len(checked[n])}
            for s, n in ev.EXCLUSION_SOURCE_SETS.items()
        },
        "key_digests": {
            s: {r["id"]: ev.task_key_digests(r) for r in rows}
            for s, rows in excluded_rows(training, exclusions).items()
        },
    }


def exclusion_record(exclusions: dict | None, pin: dict | None) -> dict | None:
    """What the decontam report and the failure diagnostic record of the applied exclusion list: its pin
    (:func:`exclusion_pin`), the path it was read from, reviewer and decision, and its rows (ids, rules, matched eval
    ids / benchmarks; text-free: ``ev.exclusion_report_rows``). ``None`` without a list."""
    if exclusions is None:
        return None
    doc = exclusions["doc"]
    return {**pin, "path": str(exclusions["path"]), "reviewed_by": doc["reviewed_by"], "decision": doc["decision"],
            "rows": ev.exclusion_report_rows(doc)}  # fmt: skip


def existing_eval_files(elastic_dir: Path, general_dir: Path, captured: Captured) -> dict[str, list[dict]]:
    """Every earlier eval file: the Elastic-Loop dev_* / cal_* / test_* splits and the general_eval_* sets (as
    captured: the rows the near-copy screen reads are the bytes the build records)."""
    out = {p.name: captured.rows(p) for p in prep.elastic_eval_files(elastic_dir)}
    out.update({p.name: captured.rows(p) for p in sorted(general_dir.glob("general_eval_*.jsonl"))})
    return out


# =====================================================================================================================
# the mixed splits


class Fresh:
    """Screens fresh eval candidates: never an id or content of training data or of an earlier eval file, never a
    near copy (:meth:`NearCopyIndex.screen` of :func:`near_copy_key`) of an earlier eval item, a training row or an
    earlier kept candidate, never a decontamination hit on a training prompt (``screen``: Stage-3 traces and general
    prompts), one item per content. A dropped candidate is replaced by the next one in keyed order; near copies are
    logged by id pair (``near_copies``) and counted per family (``drops``); ambiguous matches (shared wording, other
    numbers or expression) keep the candidate and are logged for review (``ambiguous``)."""

    def __init__(self, banned_ids: set[str], banned_keys: set, screen: E.DecontamIndex, copies: NearCopyIndex):
        self.banned_ids, self.banned_keys, self.screen, self.copies = banned_ids, set(banned_keys), screen, copies
        self.drops: dict[str, Counter] = {}
        self.near_copies: list[dict] = []
        self.ambiguous: list[dict] = []

    def keep(self, family: str, item_id: str, key, text: str | None, near=None) -> bool:
        """``near``: the candidate's :func:`near_copy_key` (``None`` for a Python row)."""
        why = "id" if item_id in self.banned_ids else "content" if key in self.banned_keys else None
        copies, unclear = self.copies.screen(*near) if near is not None and not why else ([], [])
        if copies:
            why = "near_copy"
            self.near_copies.append({"family": family, "id": item_id, "copy_of": str(copies[0][0]),
                                     "rule": copies[0][1]})  # fmt: skip
        elif not why and text is not None:
            hit = self.screen.hits(text, first_only=True)
            why = f"decontam_{hit[0][0]}" if hit else None
        if why:
            self.drops.setdefault(family, Counter())[why] += 1
            return False
        self.ambiguous += [{"family": family, "id": item_id, "like": str(k), "rule": rule} for k, rule in unclear]
        self.banned_keys.add(key)  # one item per content among the fresh candidates
        if near is not None:
            self.copies.add(item_id, *near)
        return True


def deal(items: list[dict], stratum_of: Callable, sizes: dict[str, int], seed: str) -> dict[str, list[dict]]:
    """``E.stratified_split`` of ``items`` into ``sizes`` plus the unused ``rest``."""
    need = sum(sizes.values())
    if len(items) < need:
        raise SystemExit(f"{seed}: {len(items)} candidates < {need}")
    return E.stratified_split(items, stratum_of, {**sizes, "rest": len(items) - need}, seed)


def counts_of(family: str) -> dict[str, int]:
    return dict(zip(SPLITS, COUNTS[family], strict=True))


def build_gsm8k(raw: list[dict], fresh: Fresh, seed: str) -> dict[str, list[dict]]:
    cands = []
    for i, r in enumerate(raw):
        row = math_row(
            f"gsm8k-test-{i:04d}",
            "gsm8k",
            "openai/gsm8k",
            r["question"],
            E.gsm8k_gold(r["answer"]),
            split="test",
            steps=gsm8k_steps(r["answer"]),
        )
        if fresh.keep("gsm8k", row["id"], content_key(row), row["problem"], near_copy_key(row)):
            cands.append(row)
    return deal(cands, lambda r: min(r["steps"], 6), counts_of("gsm8k"), f"{seed}|gsm8k")


def build_proc(executor, fresh: Fresh, avoid: set[str], seed: str) -> dict[str, dict[str, list[dict]]]:
    """Fresh set-B programs: all of proc_easy and proc_hard (one pool per band, dealt by statement count) and the
    proc_med cal slice. ``avoid`` (normalized code keys) grows with every program drawn."""
    out = {}
    for family, split in (("proc_easy", "eval_easy"), ("proc_hard", "eval_hard"), ("proc_med", "eval_med")):
        sizes = counts_of(family) if family != "proc_med" else {"cal": COUNTS["proc_med"][0]}
        rows = E.generate_proc(split, sum(sizes.values()), seed, executor, avoid_codes=avoid, band=PROC_BAND[family])
        avoid |= {E.norm_code(r["code"]) for r in rows}
        bad = [r["id"] for r in rows if not fresh.keep(family, r["id"], content_key(r), None)]
        if bad:
            raise SystemExit(f"{family}: generated programs {bad[:3]} collide with existing data")
        out[family] = deal(rows, lambda r: len(r["composition"]), sizes, f"{seed}|{family}")
    return out


def build_capability(family: str, parts: dict, test: list[dict], fresh: Fresh, seed: str) -> dict[str, list[dict]]:
    """cal / dev of a capability family from the benchmark rows its test set does not use (the general prep's own
    row builders, so prompts are formatted exactly as the test rows)."""
    n_cal, n_dev, _ = COUNTS[family]
    test_ids = ids_of(test)
    if family == "ifeval":

        def ok_ifeval(r: dict) -> bool:
            rid, keys = f"ifeval-{r['key']}", ("instruction_id_list", "kwargs")
            near = near_copy_key({"domain": "ifeval", "prompt": r["prompt"], **{k: r[k] for k in keys}})
            return rid not in test_ids and fresh.keep(
                family, rid, ("text", E.norm_text(r["prompt"])), r["prompt"], near
            )

        rows = [r for r in parts["train"] if ok_ifeval(r)]
        cal = prep.ifeval_set(rows, n_cal, f"{seed}|ifeval|cal")
        used = ids_of(cal)
        dev = prep.ifeval_set([r for r in rows if f"ifeval-{r['key']}" not in used], n_dev, f"{seed}|ifeval|dev")
    elif family == "mmlu_pro":

        def ok_mmlu_pro(r: dict) -> bool:
            rid, q = f"mmlupro-{r['question_id']}", r["question"]
            near = near_copy_key({"domain": "mmlu_pro", "question": q})
            return rid not in test_ids and fresh.keep(family, rid, ("text", E.norm_text(q)), q, near)

        rows = [r for r in parts["test"] if ok_mmlu_pro(r)]
        n_cat = len({r["category"] for r in rows})
        cal = prep.mmlu_pro_set(rows, n_cal // n_cat, n_cal, f"{seed}|mmlu_pro|cal")
        used = ids_of(cal)
        rest = [r for r in rows if f"mmlupro-{r['question_id']}" not in used]
        dev = prep.mmlu_pro_set(rest, n_dev // n_cat, n_dev, f"{seed}|mmlu_pro|dev")
    else:

        def ok(r: dict) -> bool:
            text = prep._bfcl_text(r)
            rid = f"bfcl-{r['id']}"
            near = near_copy_key({"domain": "bfcl_simple", "prompt": text})
            return rid not in test_ids and fresh.keep(family, rid, ("text", E.norm_text(text)), text, near)

        avail = {k: [r for r in parts[k] if ok(r)] for k in ("simple", "multiple")}
        cal = prep.bfcl_set({**parts, **avail}, n_cal // 2, f"{seed}|bfcl|cal")  # half simple, half multiple
        used = ids_of(cal)
        avail = {k: [r for r in v if f"bfcl-{r['id']}" not in used] for k, v in avail.items()}
        dev = prep.bfcl_set({**parts, **avail}, n_dev // 2, f"{seed}|bfcl|dev")
    for split, rows in (("cal", cal), ("dev", dev)):
        bad = prep.eval_set_problems(rows)
        if bad:
            raise SystemExit(f"{family} {split}: {len(bad)} rows not scorable, e.g. {bad[:2]}")
    return {"cal": cal, "dev": dev, "test": list(test)}


def take(rows: list[dict], n: int, stratum_of: Callable, seed: str) -> list[dict]:
    """``n`` of ``rows`` by keyed stratified dealing (``E.stratified_split``)."""
    return E.stratified_split(rows, stratum_of, {"take": n, "rest": len(rows) - n}, seed)["take"]


def build_splits(existing, loaded, cap_tests, fresh: Fresh, executor, avoid: set[str], seed: str) -> dict:
    """``{split: rows}`` of the three mixed splits (annotated, families interleaved) and the per-family pieces."""
    inspected = frozenset(r["id"] for r in existing["dev_64.jsonl"][:PILOT_INSPECTED_ROWS])
    parts: dict[str, dict[str, list[tuple[dict, str]]]] = {s: {} for s in SPLITS}

    def put(family, split, rows, origin):
        parts[split].setdefault(family, []).extend((r, origin) for r in rows)

    for split, rows in build_gsm8k(loaded["gsm8k_test"]["test"], fresh, seed).items():
        if split in SPLITS:
            put("gsm8k", split, rows, "fresh:openai/gsm8k:test")
    for family, by_split in build_proc(executor, fresh, avoid, seed).items():
        for split, rows in by_split.items():
            if split in SPLITS:
                put(family, split, rows, "fresh:procedural_set_B")

    def ops(r):
        return len(r["composition"])

    def level_subject(r):
        return r["level"], r["subject"]

    # (family, split, earlier file, rows taken or None for all of it, stratum of the keyed deal)
    for family, split, name, n, stratum_of in (
        ("math", "cal", "cal_math_64.jsonl", None, None),
        ("math", "dev", "dev_math_32.jsonl", None, None),
        ("math", "test", "test_math_404.jsonl", COUNTS["math"][2], level_subject),
        ("crux", "cal", "cal_crux_64.jsonl", None, None),
        ("crux", "dev", "dev_crux_32.jsonl", None, None),
        ("crux", "test", "test_crux_256.jsonl", COUNTS["crux"][2], lambda r: 0),
        ("proc_med", "dev", "dev_proc_32.jsonl", COUNTS["proc_med"][1], ops),
        ("proc_med", "test", "test_proc_128.jsonl", COUNTS["proc_med"][2], ops),
    ):
        rows = existing[name] if n is None else take(existing[name], n, stratum_of, f"{seed}|{family}|{split}")
        put(family, split, rows, name)
    bench = {"ifeval": "ifeval", "mmlu_pro": "mmlu_pro", "bfcl": "bfcl_v3"}
    for family in ("ifeval", "mmlu_pro", "bfcl"):
        for split, rows in build_capability(family, loaded[bench[family]], cap_tests[family], fresh, seed).items():
            put(family, split, rows, CAPABILITY_TEST[family] if split == "test" else f"fresh:{bench[family]}")
    splits = {}
    for i, split in enumerate(SPLITS):
        pools = {}
        for family in FAMILIES:
            got = parts[split].get(family, [])
            if len(got) != COUNTS[family][i]:
                raise SystemExit(f"{split} {family}: {len(got)} rows, the plan says {COUNTS[family][i]}")
            rows = [annotate(r, family, split, origin, inspected) for r, origin in got]
            pools[family] = E.keyed_order(rows, f"{seed}|order|{split}|{family}")
        splits[split] = E.interleave_weighted(pools, {f: len(v) for f, v in pools.items()})
    return splits


# =====================================================================================================================
# expansion prompts


def template_exempt(row: dict, rule: str, bench: str) -> bool:
    """A procedural train row may share op-template word runs with procedural eval rows only (as in
    ``prep.check_merged``), and only when its CODE is a proc_easy program of composition set A
    (``E.proc_band_problems``: signature, family set and band recomputed from the statements, labels never trusted)."""
    return (
        row.get("domain") == "proc" and rule in prep.TEMPLATE_RULES and prep.is_proc_eval(bench)
        and not E.proc_band_problems(row, "easy", "A")
    )  # fmt: skip


def train_hits(index: E.DecontamIndex, row: dict) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """``(hits, exempt template hits)`` of a training prompt against the index: every text it carries
    (``ev.row_prompts``: the ``prompt`` the teacher renders and the user message), each screened."""
    hits, exempt = [], []
    for rule, bench in dict.fromkeys(h for text in ev.row_prompts(row) for h in index.hits(text)):
        (exempt if template_exempt(row, rule, bench) else hits).append((rule, bench))
    return hits, exempt


def build_expansion(
    math_pool: list[dict],
    proc_rows: list[dict],
    *,
    index: E.DecontamIndex,
    dedup: E.NearDupIndex,
    banned_ids: set[str],
    banned_keys: set,
    copies: NearCopyIndex,
    seed: str,
    num_shards: int,
    excluded_keys: frozenset[str] = frozenset(),
) -> tuple[list[dict], dict]:
    """``(prompt rows interleaved per shard, report)``: per slice the first ``pool`` candidates, in keyed order, that
    pass every filter (see the module docstring), including the near-copy screen against every sealed split and
    earlier eval file (``copies``, :func:`eval_near_copy_index`; each prompt text a candidate carries): a near copy
    or an ambiguous match is dropped (the next candidate takes the slot) and logged by id pair. A candidate sharing a
    task identity (:func:`task_keys`) with an excluded training row (``excluded_keys``; empty without a list, so the
    selection is the one dealt before lists existed) is dropped as ``excluded_content``. A short slice fails loud."""
    cands = {
        "gsm8k": [r for r in math_pool if r["domain"] == "gsm8k"],
        "math_l1_3": [r for r in math_pool if r["domain"] == "math" and math_level(r) in (1, 2, 3)],
        "math_l4_5": [r for r in math_pool if r["domain"] == "math" and math_level(r) in (4, 5)],
        "proc_easy": proc_rows,  # already in generation order (deterministic)
    }
    pools, report = {}, {}
    for s in EXPANSION:
        rows = cands[s.key] if s.key == "proc_easy" else E.keyed_order(cands[s.key], f"{seed}|expansion|{s.key}")
        drops: Counter = Counter()
        hit_by: dict[str, Counter] = {}
        exempt_n, picked, near = 0, [], []
        for r in rows:
            if len(picked) >= s.pool:
                break
            why, key = None, content_key(r)
            if r["id"] in banned_ids or key in banned_keys:
                why = "attempted_or_eval"
            elif excluded_keys and not excluded_keys.isdisjoint(task_keys(r)):
                why = "excluded_content"
            else:
                hits, exempt = train_hits(index, r)
                if hits:
                    why = f"decontam_{hits[0][0]}"
                    hit_by.setdefault(hits[0][0], Counter())[hits[0][1]] += 1
                elif r["domain"] != "proc" and dedup.match(r["prompt"]) is not None:
                    why = "near_duplicate"
                else:
                    found, unclear = training_near_copies([r], copies)
                    if found or unclear:
                        why = "near_copy_eval" if found else "near_copy_eval_ambiguous"
                        near += [{"id": r["id"], "copy_of": o, "rule": rule, "copy": bool(found)}
                                 for o, _, rule in found or unclear]  # fmt: skip
            if why:
                drops[why] += 1
                continue
            exempt_n += bool(exempt)
            if r["domain"] != "proc":
                dedup.add(r["id"], r["prompt"])
            banned_keys.add(key)
            banned_ids.add(r["id"])
            picked.append({**r, "source": s.source, "dataset": r.get("source"), "expansion_slice": s.key})
        report[s.key] = {
            "source": s.source,
            "candidates": len(rows),
            "selected": len(picked),
            "pool": s.pool,
            "target_verified": s.target_verified,
            "drops": dict(sorted(drops.items())),
            "decontam_hits": {k: dict(v) for k, v in sorted(hit_by.items())},
            "near_copies_dropped": near,
            "template_ngram_rows": exempt_n,
        }
        log(f"expansion {s.key}: {len(picked)}/{s.pool} from {len(rows)} candidates", dict(drops))
        if len(picked) < s.pool:
            raise SystemExit(f"expansion {s.key}: only {len(picked)}/{s.pool} prompts pass; report {report[s.key]}")
        pools[s.source] = picked
    mix = prep.shard_interleave(pools, {s.source: s.pool for s in EXPANSION}, num_shards)
    return mix, report


def expansion_quotas(num_shards: int) -> dict:
    by_source = {s.source: s.target_verified for s in EXPANSION}
    return {"by_source": by_source, "per_shard": prep.per_shard_counts(by_source, num_shards)}


# =====================================================================================================================
# checks


def overlap_checks(splits: dict, expansion: list[dict], training: dict, existing_evals: dict) -> tuple[dict, dict]:
    """``(overlaps, reuse_violations)``: every count must be 0."""
    ov: dict[str, int] = {}
    for i, a in enumerate(SPLITS):
        for b in SPLITS[i + 1 :]:
            ov[f"ids:{a}&{b}"] = len(ids_of(splits[a]) & ids_of(splits[b]))
            ov[f"content:{a}&{b}"] = len(keys_of(splits[a]) & keys_of(splits[b]))
    train_sets = {**training, "expansion": expansion}
    for split in SPLITS:
        ids, keys = ids_of(splits[split]), keys_of(splits[split])
        for name, rows in train_sets.items():
            ov[f"ids:{split}&{name}"] = len(ids & ids_of(rows))
            ov[f"content:{split}&{name}"] = len(keys & keys_of(rows))
        ov[f"repeated_ids:{split}"] = len(splits[split]) - len(ids)
    ov["repeated_ids:expansion"] = len(expansion) - len(ids_of(expansion))
    train_sigs = {
        tuple(r["signature"]) for name in ("train_proc_pool.jsonl", "expansion") for r in train_sets[name]
        if r.get("domain") == "proc"
    }  # fmt: skip
    eval_proc = [r for s in SPLITS for r in splits[s] if r["domain"] == "proc"]
    ov["proc_signature:eval&train"] = len({tuple(r["signature"]) for r in eval_proc} & train_sigs)
    ov["proc_eval_not_set_B"] = sum(r["composition_set"] != "B" for r in eval_proc)
    # from the code, not the labels: every procedural expansion program is a proc_easy set-A program
    ov["proc_train_not_set_A"] = sum(
        bool(E.proc_band_problems(r, "easy", "A")) for r in expansion if r["domain"] == "proc"
    )
    ov["capability_test_rows_missing"] = sum(
        len(ids_of(existing_evals[f]) - ids_of(splits["test"])) for f in CAPABILITY_TEST.values()
    )
    violations: dict[str, int] = {}
    for name, rows in existing_evals.items():
        prefix = "test" if name.startswith("general_eval_") else name.split("_")[0]
        ids, keys = ids_of(rows), keys_of(rows)
        for split in SPLITS:
            bad = [
                r["id"]
                for r in splits[split]
                if (r["id"] in ids or content_key(r) in keys) and (split != prefix or r["origin"].startswith("fresh"))
            ]
            if bad:
                violations[f"{split}<-{name}"] = len(bad)
    return ov, violations


def proc_pool_composition_failures(train_pool: list[dict], splits: dict) -> dict[str, list[str]]:
    """``{check: [ids]}`` of procedural programs whose CODE is not the composition their role requires. This VERIFIES,
    and does not replace, NEON-mixed-decontam-decisions.md B (the Stage-1 procedural train pool, which the Stage-3
    procedural traces trained on, stays authenticated by the sha256s of the Stage-1 manifest): membership proves the
    bytes, not that each program is the medium set-A program its labels say. ``E.proc_band_problems`` reads the op
    families back from the statements, recomputes band and composition set and checks the labels against them:
    every row of ``train_pool`` (``train_proc_pool.jsonl``) is judged by its ROLE, the file it is in, never by its own
    ``domain`` label (freeze membership, ``prep.load_train_pools``, takes every id and prompt of the file as
    procedural): it must be labelled ``proc`` and be a medium set-A program (``proc_train_pool_not_med_A``: a missing
    or other domain counts too); and every proc_med row of the mixed splits (the reused dev_proc_32 / test_proc_128
    rows and the fresh ones) a medium set-B program (``proc_med_eval_not_med_B``). Verification only: no row is
    dropped; any id fails the build closed (decision C), the ids recorded in ``decontam_failure_v2.json``."""
    return {
        "proc_train_pool_not_med_A": [
            r.get("id") for r in train_pool if r.get("domain") != "proc" or E.proc_band_problems(r, "med", "A")
        ],
        "proc_med_eval_not_med_B": [
            r["id"] for s in SPLITS for r in splits[s]
            if r.get("family") == "proc_med" and E.proc_band_problems(r, "med", "B")
        ],
    }  # fmt: skip


def varloop_cohort(test: list[dict], seed: str) -> dict:
    """The pre-registered 280-item VarLoop cohort of the sealed test split ``test`` (annotated rows): per family the
    :data:`VARLOOP_COUNTS` items dealt by keyed stratified sha256 (``E.stratified_split`` over ``(stratum,
    difficulty)``, seed ``<seed>|varloop|<family>``), so every stratum and difficulty is spread in proportion;
    deterministic for a given split and seed (``ER.varloop_cohort_ids``, which ``router_gates`` recomputes from the
    authenticated test rows). ``{"split", "n", "ids" (in split order), "by_family" (the actual counts), "seed"}``;
    :func:`main` adds the subset file it writes (``file``: :data:`VARLOOP_FILE`, ``sha256``), and the whole pin is
    bound into the build id (``ev.mixed_build_id``)."""
    try:
        ids = ER.varloop_cohort_ids(test, seed)  # shared with router_gates, which recomputes it before sealing
    except ValueError as e:
        raise SystemExit(str(e)) from None
    chosen = set(ids)
    got = Counter(r["family"] for r in test if r["id"] in chosen)
    return {"split": SPLIT_FILES["test"], "n": len(ids), "ids": ids, "by_family": {f: got[f] for f in VARLOOP_COUNTS},
            "seed": f"{seed}|varloop"}  # fmt: skip


def build_input_digests(inputs: dict[str, str], elastic_dir: Path, general_dir: Path, s3_traces, stage4: dict) -> dict:
    """``{role: sha256}`` of the build's inputs (``inputs``: ``{path: sha256}``), by role and file name so a build of
    the same bytes elsewhere has the same digests: ``s3_traces`` (the frozen Stage-3 file), ``general_manifest`` and
    ``general_pool`` (the general prep run's manifest and the prompt pool it records: ``stage4``'s digests, of the
    bytes the pool rows were parsed from), ``general:<name>`` (its capability sets) and ``stage1:<name>`` (the Stage-1
    splits, train pools and teacher mixes). The build id binds them, and merge checks the Stage-3 and general ones
    (``ev.bound_input_problems``)."""
    mpath = general_dir / "manifest_general.json"
    out = {}
    for path, sha in inputs.items():
        p = Path(path)
        if path == str(s3_traces):
            out["s3_traces"] = sha
        elif p == mpath:
            out["general_manifest"] = sha
        else:
            out[f"{'general' if p.parent == general_dir else 'stage1'}:{p.name}"] = sha
    pool = stage4["digests"]["general_pool"]
    if pool is None or out.get("s3_traces") is None or out.get("general_manifest") is None:
        raise SystemExit(f"{general_dir}: the build's Stage-3 and general inputs are not all identified")
    out["general_pool"] = pool
    return dict(sorted(out.items()))


def composition(rows: list[dict]) -> dict:
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        out.setdefault(r["family"], Counter())[r["stratum"]] += 1
    return {f: dict(sorted(c.items())) for f, c in out.items()}


# =====================================================================================================================


PREVIOUS_BUILD = ".previous-build"  # the complete, marked snapshot of the published build while publish replaces it
SNAPSHOT_PARTIAL = PREVIOUS_BUILD + ".partial"  # a snapshot being taken (no live file has changed yet)
SNAPSHOT_DISCARD = PREVIOUS_BUILD + ".discard"  # a snapshot no longer needed, being removed
SNAPSHOT_MARKER = ".complete"  # written last into a snapshot: {"names": {name: sha256, or None when absent}}
RESTORE_TMP = ".restore-"  # a snapshot file linked beside its live name, then moved over it


def _fsync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _link_or_copy(src: Path, dst: Path) -> None:
    """``dst`` a hard link of ``src`` (same bytes, and the publisher only ever replaces directory entries, never
    writes a published file in place), or a copy where the filesystem has no hard links; durable either way."""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    _fsync(dst)


def _snapshot(out: Path, names: list[str]) -> None:
    """Snapshot the published files ``names`` of ``out`` before any of them changes: each linked (or copied) into
    ``out/.previous-build.partial``, fsynced, then a marker recording every name's sha256 (``None``: absent from the
    build) written last and fsynced, and the directory renamed to ``out/.previous-build`` in one step. A snapshot
    killed before the rename never counts (:func:`_recover` drops it; no live file changed yet)."""
    partial = out / SNAPSHOT_PARTIAL
    partial.mkdir()
    shas: dict[str, str | None] = {}
    for name in names:
        if (out / name).is_file():
            _link_or_copy(out / name, partial / name)
            shas[name] = file_sha(partial / name)
        else:
            shas[name] = None
    with open(partial / SNAPSHOT_MARKER, "x") as f:
        f.write(json.dumps({"names": shas}))
        f.flush()
        os.fsync(f.fileno())
    _fsync(partial)
    os.rename(partial, out / PREVIOUS_BUILD)
    _fsync(out)


def _snapshot_names(out: Path) -> dict[str, str | None] | None:
    """The marker of ``out/.previous-build`` (``{name: sha256 or None}``), or ``None`` when it has no valid one."""
    try:
        doc = json.loads((out / PREVIOUS_BUILD / SNAPSHOT_MARKER).read_text())
    except (OSError, ValueError):
        return None
    names = doc.get("names") if isinstance(doc, dict) else None
    ok = isinstance(names, dict) and all(isinstance(v, str | None) for v in names.values())
    return names if ok and all(Path(n).name == n and not n.startswith(".") for n in names) else None


def _discard_snapshot(out: Path) -> None:
    """Drop ``out/.previous-build``: renamed away whole first, so an interrupted removal never leaves a partial
    snapshot under the trusted name."""
    os.rename(out / PREVIOUS_BUILD, out / SNAPSHOT_DISCARD)
    _fsync(out)
    shutil.rmtree(out / SNAPSHOT_DISCARD)


def _verified_snapshot(out: Path, expected: list[str]) -> dict[str, str | None]:
    """The marker of ``out/.previous-build`` (``{name: sha256 or None}``), checked against the snapshot itself BEFORE
    any restoration or clean-up changes a file: it must name exactly the published files ``expected``, a sha256 must
    name a snapshot file holding those bytes, ``None`` a file the snapshot does not hold, and the snapshot must hold
    nothing else. An unmarked snapshot (an older publisher's) or any contradiction (a marker edited or a snapshot
    file changed after the seal) is refused with nothing changed: it is never used to delete or replace a live file."""
    backup = out / PREVIOUS_BUILD
    names = _snapshot_names(out)
    if names is None:
        raise SystemExit(
            f"{out}: {PREVIOUS_BUILD} holds no complete snapshot (an older publisher's interrupted run): nothing was "
            "changed; inspect it and restore the build by hand"
        )
    held = {x.name for x in backup.iterdir()} - {SNAPSHOT_MARKER}
    problems = []
    if set(names) != set(expected):
        problems.append(f"names {sorted(set(names) ^ set(expected))} are not the published files'")
    problems += [f"{n} recorded absent but held" for n, sha in names.items() if sha is None and n in held]
    problems += [
        f"{n} not the snapshot's bytes"
        for n, sha in names.items()
        if sha is not None and (not (backup / n).is_file() or file_sha(backup / n) != sha)
    ]
    problems += [f"{n} held but not recorded" for n in sorted(held - set(names))]
    if problems:
        raise SystemExit(
            f"{out}: {PREVIOUS_BUILD} contradicts its completion marker ({problems}): nothing was changed; inspect it "
            "and restore the build by hand"
        )
    return names


def _restore_previous(out: Path, expected: list[str]) -> bool:
    """Put the build of the marked snapshot ``out/.previous-build`` back, then drop the snapshot; ``False`` when there
    is none. The snapshot must agree with its marker over the published names ``expected`` (:func:`_verified_snapshot`;
    else refused, nothing changed). Each file is linked beside its live name and moved over it (the snapshot keeps its
    copy), and a name the snapshot records as absent is removed, so an interrupted restoration leaves the snapshot
    whole and a rerun converges to the same build."""
    backup = out / PREVIOUS_BUILD
    if not backup.is_dir():
        return False
    names = _verified_snapshot(out, expected)
    for name, sha in names.items():
        live = out / name
        if sha is None:
            if live.exists():
                live.unlink()
        elif not live.is_file() or file_sha(live) != sha:
            tmp = out / f"{RESTORE_TMP}{name}"
            tmp.unlink(missing_ok=True)
            _link_or_copy(backup / name, tmp)
            os.rename(tmp, live)  # POSIX: replaces ``live`` atomically
    _fsync(out)
    _discard_snapshot(out)
    return True


def _recover(out: Path, complete, expected: list[str]) -> None:
    """Before a publication: finish what an interrupted one left. A snapshot still being taken or being dropped
    (``.previous-build.partial`` / ``.discard``) and restoration temporaries are removed (no live file depends on
    them); a marked ``.previous-build`` that agrees with its marker over the published names ``expected``
    (:func:`_verified_snapshot`, else refused with nothing changed) is dropped when ``out`` holds a complete build
    (``complete()``: the publication or restoration had finished), else restored (:func:`_restore_previous`)."""
    for name in (SNAPSHOT_PARTIAL, SNAPSHOT_DISCARD):
        if (out / name).exists():
            shutil.rmtree(out / name)
    for tmp in out.glob(f"{RESTORE_TMP}*"):
        tmp.unlink()
    if not (out / PREVIOUS_BUILD).is_dir():
        return
    _verified_snapshot(out, expected)
    if complete():
        _discard_snapshot(out)  # the new build was complete (or already restored); only the clean-up was lost
    else:
        _restore_previous(out, expected)
        log(f"{out}: restored the build an interrupted publication had snapshotted")


def publish(out: Path, staging: Path, data: list[str], docs: list[str], overwrite: bool) -> str:
    """Publish a build staged in this writer's own ``staging`` directory (inside ``out``) under an exclusive lock on
    ``out/.publish.lock``. Any interrupted earlier publication is first finished or undone (:func:`_recover`), so the
    checks below see the build it left. Refused, with nothing replaced, when an existing data file holds other bytes
    and ``overwrite`` is not set (another build's sealed splits); ``"unchanged"`` when ``out`` already holds this
    complete build (same build id, bound: ``ev.mixed_build_problems``), which is left as it is. Otherwise a complete
    snapshot of the published files is taken and sealed (``out/.previous-build``, :func:`_snapshot`) BEFORE any live
    file changes; then the published report and manifests are removed, the new data files and, last, the ``docs``
    (report and manifests) move in (``os.replace``), so a reader of an interrupted publication finds no manifest bound
    to the files and refuses (``ev.load_quota_manifest``). A publication that fails restores the snapshot at once; one
    killed outright leaves it sealed, and the next publication restores it before anything else (restartable and
    idempotent: :func:`_restore_previous`), so an unchanged rerun still refuses to replace it without ``--overwrite``.
    The snapshot is dropped once the new build is in place. Readers of a whole build (``ev.read_mixed_build``:
    generation, the job, merge) hold the same lock shared, so none reads while a publication replaces files. The
    training exclusion snapshot (``ev.EXCLUSIONS_FILE``) is always one of the published names: installed when staged,
    removed when this build has no list, so a build never sits beside another build's list. Returns
    ``"published"`` / ``"unchanged"``."""
    names = [*data, ev.EXCLUSIONS_FILE, *docs]
    with ev.publication_lock(out, exclusive=True):
        exp = out / EXPANSION_MANIFEST

        def bound() -> dict | None:
            blobs = ev.read_mixed_build(str(exp), lock=False)  # this writer holds the lock exclusively
            current = json.loads(blobs[EXPANSION_MANIFEST]) if blobs.get(EXPANSION_MANIFEST) else {}
            ok = current.get("complete") is True and not ev.mixed_build_problems(str(exp), current, blobs)
            return current if ok else None

        _recover(out, lambda: bound() is not None, names)
        changed = [n for n in data if (out / n).exists() and file_sha(out / n) != file_sha(staging / n)]
        if changed and not overwrite:
            raise SystemExit(f"{out}: {changed} exist with other bytes; pass --overwrite to replace sealed splits")
        staged = json.loads((staging / EXPANSION_MANIFEST).read_text())
        current = bound()
        if current is not None and current.get("build_id") == staged["build_id"]:
            return "unchanged"
        try:
            _snapshot(out, names)
            for name in docs:  # the manifests first: from here no reader accepts the directory
                if (out / name).exists():
                    (out / name).unlink()
            for name in names:
                if name == ev.EXCLUSIONS_FILE and not (staging / name).exists():
                    (out / name).unlink(missing_ok=True)  # a build without a list
                else:
                    os.replace(staging / name, out / name)
            _fsync(out)
        except BaseException:
            try:
                if (out / PREVIOUS_BUILD).is_dir():
                    _restore_previous(out, names)
                elif (out / SNAPSHOT_PARTIAL).exists():
                    shutil.rmtree(out / SNAPSHOT_PARTIAL)
            except Exception as e:  # the sealed snapshot stays; the next publication restores it first
                log(
                    f"{out}: the prior build stays sealed in {PREVIOUS_BUILD} ({e!r}); the next publication restores it"
                )
            raise
        _discard_snapshot(out)
    return "published"


DECONTAM_FAILURE = "decontam_failure_v2.json"


def write_decontam_failure(
    out: Path,
    *,
    seed,
    input_digests: dict,
    bad: dict,
    audit: dict,
    train_copies: list,
    train_ambiguous: list,
    near_detail: dict,
    fresh_ambiguous,
    source_sets: dict,
    proc_composition: dict | None = None,
    exclusions: dict | None = None,
) -> Path:
    """NEON-mixed-decontam-decisions.md C: before the overlap check fails the build, the complete evidence for a human
    decision, written to ``out / DECONTAM_FAILURE`` (never the report or a published build file). Untruncated and
    TEXT-FREE: ids, ``source_set`` (``s3_traces`` | ``general_pool`` | ``expansion``), domains, rules and
    benchmark / eval-file names only; no prompt or eval text. ``exclusions``: the applied training exclusion list
    (:func:`exclusion_record`; its rows are out of ``source_sets`` and of every count here)."""  # fmt: skip
    where: dict[str, list[str]] = {}
    for name, rows in source_sets.items():
        for r in rows:
            where.setdefault(str(r["id"]), []).append(name)

    def source_set(i) -> str:
        return "|".join(where.get(str(i), ["unknown"]))

    doc = {
        "complete": False,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seed": seed,
        "input_digests": input_digests,
        "failed_checks": bad,
        "training_decontam_hits": [
            {"id": h["id"], "domain": h["domain"], "source_set": source_set(h["id"]), "rule": h["rule"],
             "benchmark": h["benchmark"]} for h in audit["hit_rows"]
        ],
        "training_near_copies": [
            {"eval_id": e, "training_id": t, "source_set": source_set(t), "rule": rule} for e, t, rule in train_copies
        ],
        "split_near_copies": near_detail["pairs"],
        "ambiguous_for_review": {
            "fresh": fresh_ambiguous,
            "splits": near_detail["ambiguous"],
            "training": [
                {"eval_id": e, "training_id": t, "source_set": source_set(t), "rule": rule}
                for e, t, rule in train_ambiguous
            ],
        },
        "short_stems_for_review": near_detail["short_stems"],
        "procedural_composition": proc_composition or {},
        ev.EXCLUSIONS_KEY: exclusions,
    }  # fmt: skip
    path = out / DECONTAM_FAILURE
    tmp = out / f".{DECONTAM_FAILURE}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    os.replace(tmp, path)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out_dir", default=str(HALO / "data" / "elastic_loop" / "mixed"))
    p.add_argument("--elastic_dir", default=str(HALO / "data" / "elastic_loop"), help="Stage-1 splits and pools")
    p.add_argument("--general_dir", default=str(HALO / "data" / "elastic_loop" / "general"), help="general prep run")
    p.add_argument("--crux", default=str(HALO / "data" / "cruxeval" / "cruxeval_o.jsonl"))
    p.add_argument("--s3_traces", default=str(HALO / "data" / "elastic_loop" / "traces" / "verified_traces_s3.jsonl"))
    p.add_argument("--seed", default=SEED)
    p.add_argument("--num_shards", type=int, default=2, help="expansion generate_traces shards (i %% N)")
    p.add_argument("--allow_missing", default="", help="optional benchmarks that may be absent (gpqa)")
    p.add_argument("--allow_download", action="store_true", help="let the hub / datasets loaders use the network")
    p.add_argument("--overwrite", action="store_true", help="replace existing outputs whose bytes differ")
    p.add_argument(
        "--training_exclusions",
        default=None,
        help="the human-reviewed training exclusion list to apply (NEON-mixed-decontam-decisions.md C), e.g. "
        "research/elastic_loop/training_exclusions.json; omitted: no list, never a default",
    )
    args = p.parse_args(argv)
    allowed = {n.strip() for n in args.allow_missing.split(",") if n.strip()}
    if allowed - set(prep.OPTIONAL_BENCHMARKS):
        raise SystemExit(f"--allow_missing names optional benchmarks only ({list(prep.OPTIONAL_BENCHMARKS)})")
    if not args.allow_download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"
    out = Path(os.path.expanduser(args.out_dir))
    out.mkdir(parents=True, exist_ok=True)
    elastic_dir = Path(os.path.expanduser(args.elastic_dir))
    general_dir = Path(os.path.expanduser(args.general_dir))
    args.s3_traces = Path(os.path.expanduser(args.s3_traces))
    seed = args.seed

    # ---- inputs, fail closed ----------------------------------------------------------------------------------------
    if {s.source: (s.target_verified, s.pool) for s in EXPANSION} != {
        s: (v["target_verified"], v["pool"]) for s, v in ev.EXPANSION_PLAN.items()
    }:  # fmt: skip
        raise SystemExit("EXPANSION is not inkling2_elastic_eval.EXPANSION_PLAN (generation would refuse the build)")
    # every input is read ONCE (Captured): the rows screened, the digests recorded and the index built are of the
    # same bytes, so a file replaced meanwhile is never certified unscreened
    captured = Captured(args.s3_traces, general_dir / "manifest_general.json")
    exclusions = ev.read_training_exclusions(args.training_exclusions)  # one read: the bytes pinned are the ids used
    existing = {name: sized(elastic_dir / name, captured) for name in EXISTING}
    inputs = {str(elastic_dir / n): captured.sha(elastic_dir / n) for n in EXISTING}
    cap_tests, pool, general_report, shas = load_general(general_dir, captured)
    inputs.update(shas)
    training, shas = training_universe(elastic_dir, args.s3_traces, pool, general_report, captured)
    inputs.update(shas)
    checked = apply_training_exclusions(training, exclusions)  # what the checks and the expansion read
    pin = exclusion_pin(exclusions, training, checked)
    input_digests = build_input_digests(inputs, elastic_dir, general_dir, args.s3_traces, captured.stage4)
    if exclusions is not None:  # the list's bytes are a build input: their sha256 joins the digests (and the build id)
        log(f"training exclusions {exclusions['path']} ({exclusions['sha256'][:12]}):",
            {s: len(v) for s, v in exclusions["ids"].items()})  # fmt: skip
        input_digests = dict(sorted({**input_digests, ev.EXCLUSIONS_KEY: exclusions["sha256"]}.items()))
    validate_prompt_rows("train_math_pool.jsonl", training["train_math_pool.jsonl"])
    validate_prompt_rows("the general prompt pool", training["general_pool"])
    existing_evals = existing_eval_files(elastic_dir, general_dir, captured)
    index, bench_report, loaded, train_pools = prep.build_index(args, read=captured.blob)
    missing = prep.missing_required(bench_report, allowed)
    if missing:
        raise SystemExit(f"required benchmarks not cached: {missing}")
    drift = prep.identity_problems(general_report, bench_report)
    if drift:
        raise SystemExit(f"the benchmark cache is not the general prep run's: {drift[:3]}")

    # ---- the mixed splits -------------------------------------------------------------------------------------------
    screen = E.DecontamIndex()
    for r in training["s3_traces"]:
        if r.get("domain") not in E.PY_DOMAINS:  # Python traces: by code key (Fresh.banned_keys), not template runs
            for text in ev.row_prompts(r):
                screen.add("train:s3_traces", text)
    for r in training["general_pool"]:
        for text in ev.row_prompts(r):
            screen.add("train:general_pool", text)
    eval_rows = [r for rows in existing_evals.values() for r in rows]
    train_rows = [r for rows in training.values() for r in rows]
    # every earlier eval item's and every corpus training row's task stem: a fresh candidate nearly copying one is
    # replaced (training rows keyed "train:<id>", so the final training audit never meets a fresh near copy)
    copies = eval_near_copy_index(eval_rows)
    for r in training["s3_traces"] + training["general_pool"]:
        for key in text_near_copy_keys(r):
            copies.add(f"train:{r['id']}", *key)
    fresh = Fresh(ids_of(train_rows) | ids_of(eval_rows), keys_of(train_rows) | keys_of(eval_rows), screen, copies)
    avoid = {
        E.norm_code(r["code"]) for r in train_rows + eval_rows if r.get("domain") in E.PY_DOMAINS and r.get("code")
    }
    with PX.SafeExecutor(mode="strict", timeout_s=2.0) as ex:
        splits = build_splits(existing, loaded, cap_tests, fresh, ex, avoid, seed)
        n_proc = EXPANSION[-1].pool
        proc_train = E.generate_proc("train_easy", 2 * n_proc, seed, ex, avoid_codes=avoid, band="easy")
        regold = [
            r["id"]
            for r in proc_train + [r for s in SPLITS for r in splits[s] if r["domain"] == "proc"]
            if not PX.strict_equal(ex.run(r["code"], r["call"]).value, ast.literal_eval(r["answer"]))
        ]
    if regold:
        raise SystemExit(f"procedural gold re-execution mismatches: {regold[:5]}")
    validate_prompt_rows("the procedural set-A programs", proc_train)
    log(
        "mixed splits",
        {s: len(v) for s, v in splits.items()},
        "fresh drops",
        {k: dict(v) for k, v in fresh.drops.items()},
    )

    # ---- expansion prompts ------------------------------------------------------------------------------------------
    for split in SPLITS:
        prep.index_mixed_rows(index, SPLIT_FILES[split], splits[split])
    dedup = E.NearDupIndex()
    for r in training["s3_traces"] + training["general_pool"]:
        if r.get("domain") not in E.PY_DOMAINS:
            for text in ev.row_prompts(r):
                dedup.add(r["id"], text)
    attempted = [r for name, rows in training.items() if name.startswith("train_teacher_prompts_") for r in rows]
    all_eval = eval_rows + [r for s in SPLITS for r in splits[s]]
    banned_ids = (
        ids_of(all_eval) | ids_of(attempted) | ids_of(training["s3_traces"]) | ids_of(training["general_pool"])
    )
    banned_keys = keys_of(all_eval) | keys_of(attempted) | keys_of(training["s3_traces"])
    banned_keys |= keys_of(training["general_pool"])
    # every excluded row (pool, Stage-3, general) by id, content key and every task identity: no twin of one is
    # selected as an expansion prompt
    excluded_all = [r for rows in excluded_rows(training, exclusions).values() for r in rows] if exclusions else []
    banned_ids |= ids_of(excluded_all)
    banned_keys |= keys_of(excluded_all)
    excluded_keys = frozenset(k for r in excluded_all for k in task_keys(r))
    expansion, exp_report = build_expansion(
        checked["train_math_pool.jsonl"],
        proc_train,
        index=index,
        dedup=dedup,
        banned_ids=banned_ids,
        banned_keys=banned_keys,
        copies=eval_near_copy_index(all_eval),  # every sealed split and earlier eval file
        seed=seed,
        num_shards=args.num_shards,
        excluded_keys=excluded_keys,
    )

    # ---- checks -----------------------------------------------------------------------------------------------------
    # no ACTIVE corpus row (kept Stage-3 trace, general prompt, expansion prompt) shares a task identity (ev.task_keys)
    # with a reviewed exclusion: a twin is reported for a human to adjudicate, never silently added to the list
    twins = (
        ev.exclusion_twins(pin["key_digests"], checked["s3_traces"] + checked["general_pool"] + expansion)
        if pin
        else []
    )
    if twins:
        raise SystemExit(
            f"{exclusions['path']}: {len(twins)} training rows share a reviewed exclusion's normalized content under "
            f"another id (adjudicate them; the list is never extended silently): {twins}"
        )
    # first the procedural programs' composition from their code (decision B verified), so the split separation below
    # (op signatures, set labels) is recorded over verified programs
    proc_failures = proc_pool_composition_failures(training["train_proc_pool.jsonl"], splits)
    overlaps, violations = overlap_checks(splits, expansion, checked, existing_evals)
    overlaps.update({k: len(v) for k, v in proc_failures.items()})
    # near copies between cal / dev / test and against earlier eval files, on task stems with the IFEval instruction
    # sentences masked; fresh candidates were already replaced (Fresh), so any left is reused sealed data: it fails
    near_ov, near_violations, near_detail = near_copy_checks(splits, existing_evals)
    overlaps.update(near_ov)
    violations.update(near_violations)
    # forward decontamination of EVERY training-side row the corpus will hold (the frozen Stage-3 traces' trained
    # messages, the general prompt pool, the expansion prompts) against every benchmark, earlier eval split and mixed
    # split, with check_merged's exemptions only (Stage-3 CRUX train-pool members vs their own CRUXEval items;
    # procedural train-pool and set-A expansion programs vs procedural eval template runs)
    pools = {
        **train_pools,
        "proc": {**train_pools["proc"], **prep.expansion_proc_members({r["id"]: r for r in expansion})},
    }
    audit = prep.check_merged(
        checked["s3_traces"] + checked["general_pool"] + expansion, index, ids_of(all_eval), pools
    )
    overlaps["training_decontam_hits"] = audit["hits"]
    # near copies of eval items among the same training rows (task stems with instruction and math boilerplate
    # masked): a copy (its distinctive numbers / expression match) fails the build, an ambiguous match is listed
    train_copies, train_ambiguous = training_near_copies(
        checked["s3_traces"] + checked["general_pool"] + expansion, eval_near_copy_index(all_eval)
    )
    overlaps["near_copy:training<-eval"] = len(train_copies)
    bad = {k: v for k, v in {**overlaps, **violations}.items() if v}
    if bad:
        hits = {k: audit[k] for k in ("by_rule", "by_benchmark")}
        diag = write_decontam_failure(
            out,
            seed=seed,
            input_digests=input_digests,
            bad=bad,
            audit=audit,
            train_copies=train_copies,
            train_ambiguous=train_ambiguous,
            near_detail=near_detail,
            fresh_ambiguous=fresh.ambiguous,
            source_sets={"s3_traces": checked["s3_traces"], "general_pool": checked["general_pool"],
                         "expansion": expansion},
            proc_composition=proc_failures,
            exclusions=exclusion_record(exclusions, pin),
        )  # fmt: skip
        raise SystemExit(
            f"OVERLAP CHECK FAILED (full text-free diagnostic: {diag}): {bad}; training-row hits {hits}, e.g. "
            f"{audit['hit_rows'][:5]}; near copies (copied id, copy id, rule) {near_detail['pairs']}; training near "
            f"copies (eval id, training id, rule) "
            f"{train_copies[:10]}; procedural programs not of their composition "
            f"{ {k: v for k, v in proc_failures.items() if v} }"
        )
    cohort = varloop_cohort(splits["test"], seed)

    # ---- write: this writer's staging directory, load_items, manifests, then publish under the lock -----------------
    files = {SPLIT_FILES[s]: splits[s] for s in SPLITS}
    files[EXPANSION_FILE] = expansion
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=out))
    try:
        for name, rows in files.items():
            write_jsonl(staging / name, rows)
            ev.load_items(str(staging / name), None)  # the eval's own loader: ids, prompts, domains, answers, fields
        if exclusions is not None:  # the list's bytes as read (one read), published with the build they bind
            (staging / ev.EXCLUSIONS_FILE).write_bytes(exclusions["blob"])
        file_info = {
            name: {"n": len(rows), "sha256": file_sha(staging / name),
                   "domains": dict(Counter(r["domain"] for r in rows))}
            for name, rows in files.items()
        }  # fmt: skip
        # the VarLoop subset a Step-7b shard runs: the cohort's test rows in split order, by this writer, which must be
        # exactly the cohort's records of the test file (ER.varloop_subset_bytes), so router_gates can derive its
        # digest from the authenticated test split
        test_by_id = {r["id"]: r for r in splits["test"]}
        write_jsonl(staging / VARLOOP_FILE, [test_by_id[i] for i in cohort["ids"]])
        subset = (staging / VARLOOP_FILE).read_bytes()
        if subset != ER.varloop_subset_bytes((staging / SPLIT_FILES["test"]).read_bytes(), cohort["ids"]):
            raise SystemExit(f"{VARLOOP_FILE} is not the cohort's records of {SPLIT_FILES['test']}")
        ev.load_items(str(staging / VARLOOP_FILE), None)
        cohort = {**cohort, "file": VARLOOP_FILE, "sha256": file_sha(staging / VARLOOP_FILE)}
        created = time.strftime("%Y-%m-%d %H:%M:%S")
        plan = {
            "num_shards": args.num_shards,
            "verified_quotas": expansion_quotas(args.num_shards),
            "shard_counts": [
                dict(Counter(r["source"] for r in expansion[k :: args.num_shards])) for k in range(args.num_shards)
            ],
            "shortfall_floor": SHORTFALL_FLOOR,
            "general_floor": ev.GENERAL_FLOOR,
            # the screening revision this build ran and its checks' counts (all 0 here): generation and freeze refuse
            # a build of another revision (ev.screening_problems)
            "screening": {
                "policy": ev.MIXED_SCREENING_POLICY,
                "zero_checks": {k: overlaps[k] for k in ev.MIXED_ZERO_CHECKS},
            },
        }
        build_id = ev.mixed_build_id(
            {n: v["sha256"] for n, v in file_info.items()}, seed, args.num_shards, plan, input_digests, cohort=cohort,
            exclusions=pin,
        )  # fmt: skip
        excluded = {ev.EXCLUSIONS_KEY: pin} if pin is not None else {}  # no list: the manifests of a build without one
        decontam = {
            "complete": True,
            "build_id": build_id,
            "created": created,
            "screening": plan["screening"],
            "benchmarks": bench_report,
            "fresh_eval_drops": {k: dict(v) for k, v in fresh.drops.items()},
            "near_copy": {
                "rule": {
                    "shingle_words": NEAR_COPY_SHINGLE,
                    "min_words": NEAR_COPY_MIN_WORDS,
                    "coverage": NEAR_COPY_COVERAGE,
                    "masked": "IFEval instruction sentences (lm-eval[ifeval]) and MATH_BOILERPLATE",
                    "read": "near_copy_text: LaTeX operators and fractions, Markdown emphasis, numbered titles, "
                    "'3 x' and spelled-out numbers normalized",
                    "copy": "the ordered quantities and operators of the matched task through the end of its "
                    "sentence (else the numbers of the whole items) one a run of the other, and the operators "
                    "contained one in the other; else ambiguous",
                    "span": f"a short stem's complete expressions (one identifying: >= {SPAN_MIN_TOKENS} tokens) all "
                    "complete expressions of the other text: a copy",
                },
                "fresh_replaced": fresh.near_copies,
                "expansion_dropped": {k: v["near_copies_dropped"] for k, v in exp_report.items()},
                "ambiguous_for_review": {
                    "fresh": fresh.ambiguous,
                    "splits": near_detail["ambiguous"],
                    "training": train_ambiguous,
                },
                "short_stems_for_review": near_detail["short_stems"],
            },  # fmt: skip
            "expansion": exp_report,
            "training_audit": {
                k: audit[k] for k in ("rows", "domains", "hits", "by_rule", "by_benchmark", "template_ngram_hits")
            },
        }
        if exclusions is not None:
            decontam[ev.EXCLUSIONS_KEY] = exclusion_record(exclusions, pin)
        manifest_mixed = {
            "complete": True,
            "build_id": build_id,
            "created": created,
            "seed": seed,
            "plan": "research/elastic_loop/NEON-adaptive-router-plan.md",
            "grader_versions": {"math_python": E.GRADER_VERSION, "capability": CE.CAPABILITY_GRADER_VERSION},
            "counts": {f: dict(zip(SPLITS, c, strict=True)) for f, c in COUNTS.items()},
            "composition": {s: composition(splits[s]) for s in SPLITS},
            "origins": {s: dict(Counter(r["origin"] for r in splits[s])) for s in SPLITS},
            "pilot_inspected": {s: sum(r["pilot_inspected"] for r in splits[s]) for s in SPLITS},
            "reuse_policy": REUSE_POLICY,
            "reuse_violations": violations,
            "overlaps": overlaps,
            "all_overlaps_zero": True,
            "order_head": {s: [r["family"] for r in splits[s][:12]] for s in SPLITS},
            "inputs": inputs,
            "input_digests": input_digests,
            **excluded,
            "expansion": plan,
            "files": file_info,
            VARLOOP_KEY: cohort,
        }
        manifest_exp = {  # the shape inkling2_elastic_eval.load_quota_manifest / load_expansion_build read
            "complete": True,
            "kind": "mixed_expansion",
            "build_id": build_id,
            "created": created,
            "seed": seed,
            **plan,
            "teacher_policy": {"arms": "mini:3", "effort": "high", "max_new_tokens": 1536, "decoding": "greedy"},
            "slices": {
                s.key: {"source": s.source, "domain": s.domain, "target_verified": s.target_verified, "pool": s.pool}
                for s in EXPANSION
            },  # fmt: skip
            "eval_splits": {SPLIT_FILES[s]: file_info[SPLIT_FILES[s]]["sha256"] for s in SPLITS},
            "files": {EXPANSION_FILE: file_info[EXPANSION_FILE]},
            "input_digests": input_digests,
            **excluded,
        }
        docs = {ev.MIXED_REPORT: decontam, ev.MIXED_MANIFEST: manifest_mixed, EXPANSION_MANIFEST: manifest_exp}
        for name, doc in docs.items():
            (staging / name).write_text(json.dumps(doc, indent=1))
        problems = ev.mixed_build_problems(str(staging / EXPANSION_MANIFEST), manifest_exp)
        if problems:
            raise SystemExit(f"the staged build does not verify: {problems[:3]}")
        status = publish(out, staging, [*files, VARLOOP_FILE], list(docs), args.overwrite)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    (out / DECONTAM_FAILURE).unlink(
        missing_ok=True
    )  # this build passed the overlap checks: an earlier failure is stale
    ev.load_quota_manifest(str(out / EXPANSION_MANIFEST), str(out / EXPANSION_FILE), args.num_shards)
    manifest_mixed = json.loads((out / ev.MIXED_MANIFEST).read_text())
    log(status, out, f"build {build_id}", json.dumps({k: v["n"] for k, v in file_info.items()}))
    log(f"overlap checks: {len(overlaps)} checks, all 0; reuse violations 0; training rows screened {audit['rows']}")
    return {
        "splits": splits,
        "expansion": expansion,
        "manifest": manifest_mixed,
        "manifest_expansion": json.loads((out / EXPANSION_MANIFEST).read_text()),
        "status": status,
    }


if __name__ == "__main__":
    main()
