"""Elastic-Loop Mini: graders, a fresh procedural straight-line Python generator, and the data helpers its builder
(``scripts/benchmarks/prepare_elastic_loop_data.py``) and eval (``scripts/benchmarks/inkling2_elastic_eval.py``) share.

Graders
  * MATH / GSM8K: :func:`grade_math` takes the last ``\\boxed{...}`` (or ``\\fbox``) of the final answer, else its last
    non-empty line, normalizes the LaTeX and compares by exact normalized string, then numeric value (fractions,
    percents, thousands separators), then ``sympy`` equivalence (``simplify(a - b) == 0`` under a time limit), and
    element-wise for tuples / intervals / lists. ``parse_ok`` records whether any answer could be extracted.
  * CRUXEval-O and procedural Python: :func:`grade_python` is ``competition.silent_pyexec.grade_pyexec`` (exact
    typed-literal equality, ``True != 1``), reported in the same shape.
  * General-capability eval rows (IFEval, MMLU-Pro, BFCL v3 simple / multiple): ``competition.capability_eval``,
    reported in the same shape plus per-benchmark detail fields.

Procedural generator
  Straight-line functions ``def f(a, b, d):`` (no loops, no branches) over two int lists and a ``str -> int`` dict,
  composed of 4-6 statements drawn from :data:`OPS` (aliasing, copying, slicing, slice assignment, in-place mutation vs
  rebinding, tuple unpacking / swaps, dict aliasing of lists); :data:`PROC_BANDS` adds the same template at 2-3
  statements (``easy``, no nested / dict aliasing) and at 8-10 (``hard``). A *composition* is the ordered op-family tuple; its
  *signature* is the set of families. Signatures are split by a keyed hash into set A (train) and set B (dev / test),
  so no dev or test program shares its family set, let alone its template sequence, with any train program. Gold is
  the value ``SafeExecutor`` (restricted builtins, separate process, timeout) returns; programs that raise, time out,
  or return a literal longer than ``MAX_ANSWER_CHARS`` are redrawn.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import json
import math
import random
import re
import select
import subprocess
import sys
import threading
import unicodedata
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from competition import capability_eval as CE
from competition import silent_pyexec as PX

MATH_SUFFIX = "\n\nPut your final answer within \\boxed{}."
MATH_DOMAINS = ("math", "gsm8k")
PY_DOMAINS = ("crux", "proc")
# Open-ended Tülu 3 prompts (research/elastic_loop/NEON-general-traces-r1.md): no gold answer, graded by deterministic
# trace filters (:func:`grade_general`).
GENERAL_DOMAINS = ("gen_if", "gen_knowledge", "gen_chat", "gen_structured", "gen_safety")
DOMAINS = MATH_DOMAINS + PY_DOMAINS + GENERAL_DOMAINS
# General-capability (anti-forgetting) eval rows (NEON-general-traces-r1.md Section 4; ``competition.capability_eval``):
# eval only, never training domains.
CAPABILITY_DOMAINS = CE.CAPABILITY_DOMAINS
TOOL_DOMAINS = CE.TOOL_DOMAINS


# =====================================================================================================================
# MATH answer extraction and equivalence


def _balanced(text: str, start: int) -> tuple[str, int] | None:
    """The brace group opening at ``text[start] == '{'``: ``(inner, end_index_after)``."""
    if start >= len(text) or text[start] != "{":
        return None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1 : i], i + 1
    return None


def last_boxed(text: str) -> str | None:
    """Inner text of the last ``\\boxed{...}`` / ``\\fbox{...}`` (or ``\\boxed 5``) in ``text``."""
    best = None
    for match in re.finditer(r"\\(?:boxed|fbox)\s*", text or ""):
        end = match.end()
        group = _balanced(text, end)
        if group is not None:
            best = group[0]
        else:
            tail = re.match(r"([^\s$]+)", text[end:])
            if tail:
                best = tail.group(1)
    return best


def extract_math_answer(text: str) -> tuple[bool, str]:
    """``(parse_ok, answer)``: the last boxed answer, else the text after a final ``answer is`` / ``####``, else the
    last non-empty line."""
    text = (text or "").strip()
    if not text:
        return False, ""
    boxed = last_boxed(text)
    if boxed is not None and boxed.strip():
        return True, boxed.strip()
    m = re.search(r"(?:####|final answer(?: is)?|answer is)\s*:?\s*(.+)$", text, re.I | re.S)
    if m:
        tail = m.group(1).strip().splitlines()[0].strip()
        if tail:
            return True, tail
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return (True, lines[-1]) if lines else (False, "")


_TEXT_CMD = re.compile(r"\\(?:text|textbf|mathrm|mbox|mathbf|operatorname)\s*\{([^{}]*)\}")
_UNITS = re.compile(
    r"\s*(?:units?|degrees?|cm|centimeters?|meters?|m|km|inches|inch|feet|ft|miles?|hours?|minutes?|seconds?|"
    r"dollars?|cents?|euros?|square|sq|cubic|mph|years?|days?|ways?|people|students?|points?|grade)\b\.?",
    re.I,
)


# v1 braced ``\\frac`` digits before removing whitespace, so ``\\frac 34`` became ``\\frac34`` and never matched
# ``\\frac{3}{4}`` (MATH ``algebra_518``, Stage 2 pilot). v2: TeX argument parsing in :func:`brace_tex_args`.
# v3 (review of 2026-12-02): symbolic comparison through :func:`safe_sympy` (an allowlisted parser, no ``eval`` of
# model text) in a memory-capped worker process; conflicting physical units are unequal (:func:`physical_units`);
# column vectors in ``pmatrix`` grade element-wise; matrix row spacing, ordinal suffixes (``12^{th}``) and
# ``euros`` / ``grade`` are normalized (cal_128 false negatives); answers are length-bounded. Percent signs are dropped
# on both sides (the MATH convention).
# v4 (second re-review): no "last number of an unboxed line" fallback at all (it never decided a saved record and could
# credit "at most 5 solutions" for gold 5); the symbolic worker fails loud when it cannot start or cap its memory.
# v5 (third re-review): whitespace between digits never merges them ("2 3" != 23); non-finite numbers are not numbers
# ("1e500" vs "2e500"); a worker death (EOF) is retried once and told apart from a deadline.
# v6 (fifth re-review): the numeric fallback after simplify refuses non-finite values ("1" vs 10^500).
GRADER_VERSION = "v6"
_TEX_ARG_CMD = re.compile(r"\\(frac|sqrt)(?![a-zA-Z])")


def _tex_arg(s: str, i: int) -> tuple[str, int] | None:
    """The TeX macro argument at ``s[i:]`` (leading whitespace skipped): a brace group's inner text, a control
    sequence (``\\pi``), or one character. ``(arg, index_after)``; ``None`` at the end or a closing brace."""
    while i < len(s) and s[i].isspace():
        i += 1
    if i >= len(s) or s[i] in "}]":
        return None
    if s[i] == "{":
        group = _balanced(s, i)
        return None if group is None else (group[0], group[1])
    if s[i] == "\\":
        m = re.match(r"\\(?:[a-zA-Z]+|.)", s[i:])
        return (m.group(0), i + m.end()) if m else None
    return s[i], i + 1


def brace_tex_args(s: str) -> str:
    """Every ``\\frac`` (2 arguments) and ``\\sqrt`` (``[n]`` option + 1 argument) rewritten with braced arguments, the
    way TeX reads them: ``\\frac 34`` = ``\\frac34`` = ``\\frac 3 4`` = ``\\frac{3}{4}``, ``\\frac12x`` =
    ``\\frac{1}{2}x``, ``\\frac\\pi2`` = ``\\frac{\\pi}{2}``, ``\\sqrt 2`` = ``\\sqrt{2}``, ``\\sqrt23`` = ``\\sqrt{2}3``.
    Arguments are rewritten recursively; a command whose arguments are missing is left as written."""
    out, i = [], 0
    while True:
        m = _TEX_ARG_CMD.search(s, i)
        if m is None:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i : m.start()])
        j, opt = m.end(), ""
        if m.group(1) == "sqrt":
            k = j
            while k < len(s) and s[k].isspace():
                k += 1
            if k < len(s) and s[k] == "[":
                close = s.find("]", k)
                if close > k:
                    opt, j = "[" + brace_tex_args(s[k + 1 : close]).strip() + "]", close + 1
        args = []
        for _ in range(2 if m.group(1) == "frac" else 1):
            arg = _tex_arg(s, j)
            if arg is None:
                break
            args.append(brace_tex_args(arg[0]).strip())
            j = arg[1]
        if len(args) < (2 if m.group(1) == "frac" else 1):
            out.append(s[m.start() : j])
        else:
            out.append(f"\\{m.group(1)}{opt}" + "".join("{" + a + "}" for a in args))
        i = j


_MATRIX = re.compile(r"\\begin\{[pbv]?matrix\}(.*?)\\end\{[pbv]?matrix\}", re.S)


def _matrix_to_tuple(s: str) -> str:
    """v3: a COLUMN vector ``\\begin{pmatrix} a \\\\[2pt] b \\end{pmatrix}`` -> ``(a,b)`` so it grades element-wise
    (row spacing ``\\\\[..]`` is dropped inside the matrix only). Row vectors and matrices with several columns keep
    their shape as written, so a row vector never equals its transpose."""

    def one(m: re.Match) -> str:
        body = re.sub(r"\\\\\[[0-9.]{0,6}(?:pt|em|ex|mm)?\]", r"\\\\", m.group(1))
        rows = [r.strip() for r in re.split(r"\\\\", body) if r.strip()]
        cells = [[c.strip() for c in r.split("&")] for r in rows]
        if len(rows) > 1 and all(len(c) == 1 for c in cells):
            return "(" + ",".join(c[0] for c in cells) + ")"
        return m.group(0)

    return _MATRIX.sub(one, s)


MAX_ANSWER_LEN = 400  # v3: answers longer than this are not graded beyond exact string equality


def normalize_math(ans: str) -> str:
    """Canonical string for a MATH-style answer: no ``$``, ``\\left``/``\\right``, spacing commands, ``\\dfrac`` ->
    ``\\frac``, no ``^\\circ`` / ``\\%`` / trailing period, ``\\text{}`` unwrapped, units words dropped, a leading
    ``x =`` dropped, every ``\\frac`` / ``\\sqrt`` argument braced the way TeX reads it (:func:`brace_tex_args`:
    ``\\frac 34``, ``\\frac34``, ``\\frac3 4`` -> ``\\frac{3}{4}``; ``\\sqrt 2`` -> ``\\sqrt{2}``), thousands separators
    removed from plain numbers, all whitespace removed (only after the arguments are braced)."""
    s = (ans or "").strip()
    if len(s) > MAX_ANSWER_LEN:
        return s  # never normalized (math_equal refuses it): bounds the regex work on model text
    s = _matrix_to_tuple(s)  # v3: before any "\\ " handling eats the row separator
    s = s.replace("\n", " ").replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\ ", " ").replace("\\$", "").replace("$", "")
    s = re.sub(r"\\left|\\right|\\big|\\Big|\\bigl|\\bigr", "", s)
    s = re.sub(r"\\[dtc]frac(?![a-zA-Z])", r"\\frac", s)
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "").replace("°", "")
    s = s.replace("\\%", "").replace("%", "")
    s = re.sub(r"\\displaystyle", "", s)
    for _ in range(3):
        s = _TEXT_CMD.sub(r"\1", s)
    s = re.sub(r"(\d)\s*\^?\{?\s*(?:st|nd|rd|th)\s*\}?(?![a-zA-Z])", r"\1", s)  # v3: ordinals 12^{th}, 3rd
    s = _UNITS.sub("", s) if re.search(r"\d", s) else s
    s = re.sub(r"^[a-zA-Z]\s*=\s*", "", s.strip())
    s = brace_tex_args(s)
    s = s.strip().rstrip(".").strip()
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    s = re.sub(r"(?<=\d)\s+(?=\d)", "#", s)  # v4: "2 3" is two numbers, never 23 ("#" matches no gold)
    s = re.sub(r"\s+", "", s)
    if re.fullmatch(r"-?\d+\.\d*?0+", s):
        s = s.rstrip("0").rstrip(".")
    return s


def _to_number(s: str) -> float | None:
    """The value of a plain number, ``\\frac{p}{q}`` or ``p/q``; ``None`` otherwise or when it overflows a float."""
    try:
        v = _to_number_unchecked(s.strip())
    except (OverflowError, ValueError):
        return None
    return v if v is None or math.isfinite(v) else None  # "1e500" is no number: inf == inf proves nothing


def _to_number_unchecked(s: str) -> float | None:
    m = re.fullmatch(r"(-?)\\frac\{(-?\d+)\}\{(-?\d+)\}", s)
    if m:
        try:
            v = Fraction(int(m.group(2)), int(m.group(3)))
            return float(-v if m.group(1) else v)
        except ZeroDivisionError:
            return None
    m = re.fullmatch(r"(-?\d+)/(-?\d+)", s)
    if m:
        try:
            return float(Fraction(int(m.group(1)), int(m.group(2))))
        except ZeroDivisionError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def latex_to_sympy_text(s: str) -> str:
    """A best-effort LaTeX -> sympy-parsable string for the common MATH answer shapes."""
    t = s
    for _ in range(4):
        t = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
        t = re.sub(r"\\sqrt\[([^{}\]]*)\]\{([^{}]*)\}", r"((\2)**(1/(\1)))", t)
        t = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("\\infty", "oo")
    t = t.replace("^", "**").replace("{", "(").replace("}", ")")
    t = re.sub(r"\\(sin|cos|tan|log|ln|exp)", r"\1", t)
    t = t.replace("\\", "")
    return t


class UnsupportedMath(ValueError):
    """The answer text is outside :func:`safe_sympy`'s grammar: it is not graded symbolically."""


_SAFE_TOKEN = re.compile(r"\s*(?:(\d+(?:\.\d+)?|\.\d+)|([A-Za-z]+)|(\*\*|[-+*/()]))")
_SAFE_FUNCS = ("sqrt", "sin", "cos", "tan", "log", "ln", "exp")
_SAFE_CONSTS = ("pi", "oo")
_SAFE_MAX_TOKENS = 120
_SAFE_MAX_DIGITS = 40
_SAFE_MAX_EXPONENT = 1000
_SAFE_MAX_RESULT_BITS = 100_000
_SAFE_MAX_DEPTH = 30


def _safe_tokens(text: str) -> list[tuple[str, str]]:
    out, i = [], 0
    text = text.strip()
    while i < len(text):
        m = _SAFE_TOKEN.match(text, i)
        if m is None or m.end() == i:
            raise UnsupportedMath(f"character {text[i]!r}")
        i = m.end()
        if m.group(1) is not None:
            if len(m.group(1)) > _SAFE_MAX_DIGITS:
                raise UnsupportedMath("number too long")
            if out and out[-1][0] == "num":  # "2.3.4", "2 3": malformed, never an implicit product
                raise UnsupportedMath("adjacent numbers")
            out.append(("num", m.group(1)))
        elif m.group(2) is not None:
            out.append(("name", m.group(2)))
        elif m.group(3) is not None:
            out.append(("op", m.group(3)))
        if len(out) > _SAFE_MAX_TOKENS:
            raise UnsupportedMath("too many tokens")
    return out


def safe_sympy(text: str):
    """Parse the output of :func:`latex_to_sympy_text` into a sympy expression WITHOUT ``eval``: a recursive-descent
    parser over an allowlist (decimal numbers, single-letter symbols, ``pi``, ``oo``, ``sqrt/sin/cos/tan/log/ln/exp``,
    ``+ - * / **``, parentheses, implicit multiplication) that builds sympy nodes directly. Numeric powers are bounded
    (|exponent| <= 1000, a rational result under 100k bits) and inputs are capped in tokens and digits, so model-written text can neither execute code nor
    request an astronomically large number. Anything else raises :class:`UnsupportedMath`."""
    import sympy  # noqa: PLC0415

    toks = _safe_tokens(text)
    pos = 0

    def peek() -> tuple[str, str] | None:
        return toks[pos] if pos < len(toks) else None

    def take(kind: str | None = None, value: str | None = None) -> tuple[str, str]:
        nonlocal pos
        tok = peek()
        if tok is None or (kind and tok[0] != kind) or (value and tok[1] != value):
            raise UnsupportedMath(f"expected {value or kind}, got {tok}")
        pos += 1
        return tok

    def starts_atom(tok) -> bool:
        return tok is not None and (tok[0] in ("num", "name") or tok == ("op", "("))

    def expr(depth: int):
        if depth > _SAFE_MAX_DEPTH:
            raise UnsupportedMath("nested too deeply")
        node = term(depth)
        while peek() in (("op", "+"), ("op", "-")):
            op = take()[1]
            rhs = term(depth)
            node = node + rhs if op == "+" else node - rhs
        return node

    def term(depth: int):
        node = unary(depth)
        while True:
            tok = peek()
            if tok in (("op", "*"), ("op", "/")):
                take()
                rhs = unary(depth)
                node = node * rhs if tok[1] == "*" else node / rhs
            elif starts_atom(tok):  # implicit multiplication: 2x, 2(x+1), x sqrt(2)
                node = node * power(depth)
            else:
                return node

    def unary(depth: int):
        if peek() in (("op", "+"), ("op", "-")):
            op = take()[1]
            val = unary(depth + 1)
            return val if op == "+" else -val
        return power(depth)

    def power(depth: int):
        base = atom(depth)
        if peek() == ("op", "**"):
            take()
            exponent = unary(depth + 1)
            if exponent.is_number and exponent.is_finite:
                e = abs(float(exponent))
                if e > _SAFE_MAX_EXPONENT:
                    raise UnsupportedMath("exponent too large")
                if base.is_Rational and max(base.p.bit_length(), base.q.bit_length()) * e > _SAFE_MAX_RESULT_BITS:
                    raise UnsupportedMath("power too large")
            return sympy.Pow(base, exponent)
        return base

    def atom(depth: int):
        tok = take()
        if tok[0] == "num":
            return sympy.Rational(tok[1])
        if tok == ("op", "("):
            node = expr(depth + 1)
            take("op", ")")
            return node
        if tok[0] == "name":
            name = tok[1]
            if name in _SAFE_FUNCS:
                take("op", "(")
                arg = expr(depth + 1)
                take("op", ")")
                if name == "sqrt":
                    return sympy.sqrt(arg)
                if name in ("log", "ln"):
                    return sympy.log(arg)
                return getattr(sympy, name)(arg)
            if name == "pi":
                return sympy.pi
            if name == "oo":
                return sympy.oo
            if len(name) == 1:
                return sympy.Symbol(name)
        raise UnsupportedMath(f"unsupported token {tok}")

    node = expr(0)
    if pos != len(toks):
        raise UnsupportedMath(f"trailing tokens from {toks[pos]}")
    return node


SYMPY_MEMORY_BYTES = 2 << 30  # address-space cap of the symbolic worker
SYMPY_STARTUP_S = 120.0  # first import of sympy in the worker (cold network file systems)

# The worker is a separate interpreter that imports only sympy and this module (no ``__main__`` re-import, so no torch
# in it), caps its own address space, and answers one JSON line per request. A request past its wall-clock limit kills
# the worker; the next request starts a fresh one.
_SYMPY_WORKER_CODE = r"""
import json, resource, sys
try:
    resource.setrlimit(resource.RLIMIT_AS, (int(sys.argv[1]), int(sys.argv[1])))
except (ValueError, OSError):  # macOS cannot cap the address space; Linux must
    if sys.platform.startswith("linux"):
        sys.exit(3)
sys.path.insert(0, sys.argv[2])
import sympy  # noqa: F401
from competition.elastic_loop import _sympy_compare
sys.stdout.write("ready\n")
sys.stdout.flush()
for line in sys.stdin:
    a, b = json.loads(line)
    try:
        ok = bool(_sympy_compare(a, b))
    except BaseException:
        ok = False
    sys.stdout.write("1\n" if ok else "0\n")
    sys.stdout.flush()
"""


def _sympy_compare(a: str, b: str) -> bool:
    """The symbolic comparison itself; only ever run inside the worker process of :class:`_SympyWorker`."""
    import sympy  # noqa: PLC0415

    ea = safe_sympy(latex_to_sympy_text(a))
    eb = safe_sympy(latex_to_sympy_text(b))
    if sympy.simplify(ea - eb) == 0:
        return True
    try:
        va, vb = complex(sympy.N(ea)), complex(sympy.N(eb))
    except (OverflowError, TypeError, ValueError):
        return False
    if not all(math.isfinite(x) for x in (va.real, va.imag, vb.real, vb.imag)):
        return False  # "1" vs 10^500: inf - 1 <= 1e-6 * inf proves nothing
    return abs(va - vb) <= 1e-6 * max(1.0, abs(vb))


class SympyWorkerError(RuntimeError):
    """The symbolic worker could not start (or cap its memory): grading stops instead of scoring answers wrong."""


class _SympyWorker:
    """One persistent, memory-capped interpreter for symbolic comparisons; thread-safe; killed and restarted when a
    request overruns its wall-clock limit or the worker dies. A worker that cannot start raises
    :class:`SympyWorkerError` (fail loud): a symbolic verdict is never silently replaced by "unequal"."""

    def __init__(self) -> None:
        self.proc = None
        self.lock = threading.Lock()
        self.timeouts = 0  # comparisons past their deadline
        self.deaths = 0  # comparisons whose worker died twice

    def _readline(self, timeout_s: float) -> str | None:
        """A response line; ``None`` when the deadline passed; ``""`` when the worker died (EOF)."""
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout_s)
        if not ready:
            return None
        return self.proc.stdout.readline()

    def _kill(self) -> None:
        if self.proc is not None:
            with contextlib.suppress(Exception):
                self.proc.kill()
                self.proc.wait(5)
        self.proc = None

    def _start(self) -> bool:
        root = str(Path(__file__).resolve().parents[1])
        self.proc = subprocess.Popen(  # noqa: S603 - fixed code, our own interpreter
            [sys.executable, "-c", _SYMPY_WORKER_CODE, str(SYMPY_MEMORY_BYTES), root],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        if self._readline(SYMPY_STARTUP_S) != "ready\n":  # deadline, death or garbage
            code = self.proc.poll()
            self._kill()
            raise SympyWorkerError(f"symbolic grading worker did not start (exit {code}); see {sys.executable}")
        return True

    def _ask(self, a: str, b: str, timeout_s: float) -> str | None:
        if self.proc is None or self.proc.poll() is not None:
            self._start()
        try:
            self.proc.stdin.write(json.dumps([a, b]) + "\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            return ""  # broken pipe: the worker is gone
        return self._readline(timeout_s)

    def compare(self, a: str, b: str, timeout_s: float) -> bool:
        """``True`` / ``False`` from the worker. A comparison that overruns ``timeout_s`` is "not shown equal" (the
        configured budget). A worker that dies mid-request (EOF / broken pipe, e.g. the memory cap) is restarted and
        the comparison retried once; a second death is counted in ``deaths`` and is "not shown equal"."""
        with self.lock:
            for attempt in range(2):
                line = self._ask(a, b, timeout_s)
                if line is None:  # deadline: the configured limit, not a crash
                    self._kill()
                    self.timeouts += 1
                    return False
                if line:
                    return line.strip() == "1"
                self._kill()  # died: retry once on a fresh worker
                if attempt:
                    self.deaths += 1
            return False


_SYMPY_WORKER = _SympyWorker()


def sympy_equal(a: str, b: str, timeout_s: float = 3.0) -> bool:
    """Symbolic equality of two answers, decided in a separate memory-capped worker process with a wall-clock limit
    (the worker is killed past ``timeout_s``), so model text can exhaust neither the grader's memory nor its time,
    from the main thread or any other. A comparison the worker fails on or overruns is "not shown equal"; a worker
    that cannot start raises :class:`SympyWorkerError`."""
    return _SYMPY_WORKER.compare(a, b, timeout_s)


def _split_top(s: str) -> list[str] | None:
    """Top-level comma split of a bracketed tuple / interval / list: ``(1,2]`` -> ``['1', '2']``."""
    if len(s) < 2 or s[0] not in "([{" or s[-1] not in ")]}":
        return None
    inner, parts, depth, cur = s[1:-1], [], 0, ""
    for ch in inner:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    return parts if len(parts) > 1 else None


_UNIT_WORD = re.compile(
    r"(?<![A-Za-z])(cm|centimeters?|km|kilometers?|m|meters?|inches|inch|feet|foot|ft|miles?|mi|hours?|hrs?|"
    r"minutes?|mins?|seconds?|secs?|dollars?|cents?|euros?|mph|years?|days?|degrees?)(?![A-Za-z])",
    re.I,
)
_UNIT_CANON = {
    "cm": "cm", "centimeter": "cm", "km": "km", "kilometer": "km", "m": "m", "meter": "m", "inch": "in",
    "inche": "in", "in": "in", "feet": "ft", "foot": "ft", "ft": "ft", "mile": "mi", "mi": "mi", "hour": "h",
    "hr": "h", "minute": "min", "min": "min", "second": "s", "sec": "s", "dollar": "usd", "euro": "eur", "cent": "cent",
    "mph": "mph", "year": "year", "day": "day", "degree": "deg",
}  # fmt: skip


def physical_units(ans: str) -> frozenset[str]:
    """The physical units an answer states next to a number (``1 cm`` -> ``{'cm'}``), canonicalized; empty without a
    digit. Two answers that both state units and state different ones are never equal (v3: ``1 cm`` != ``1 m``)."""
    s = ans or ""
    for _ in range(3):
        s = _TEXT_CMD.sub(r"\1", s)
    if not re.search(r"\d", s):
        return frozenset()
    units = set()
    for m in _UNIT_WORD.finditer(s):
        word = m.group(1).lower()
        word = word[:-1] if word.endswith("s") and word not in ("s", "mph") else word
        units.add(_UNIT_CANON.get(word, word))
    return frozenset(units)


def math_equal(pred: str, gold: str, *, use_sympy: bool = True) -> tuple[bool, str]:
    """``(equal, method)``: exact normalized string, numeric (rel 1e-6), element-wise for tuples/intervals, sympy.
    Answers that both state physical units and state different ones are unequal (``units``)."""
    if len(pred) > MAX_ANSWER_LEN or len(gold) > MAX_ANSWER_LEN:
        return pred.strip() == gold.strip(), "too_long"
    ua, ub = physical_units(pred), physical_units(gold)
    if ua and ub and ua != ub:
        return False, "units"
    a, b = normalize_math(pred), normalize_math(gold)
    if not a:
        return False, "empty"
    if a == b:
        return True, "string"
    na, nb = _to_number(a), _to_number(b)
    if na is not None and nb is not None:
        return math.isclose(na, nb, rel_tol=1e-6, abs_tol=1e-9), "numeric"
    pa, pb = _split_top(a), _split_top(b)
    if pa is not None and pb is not None:
        if len(pa) != len(pb) or a[0] != b[0] or a[-1] != b[-1]:
            return False, "tuple"
        return all(math_equal(x, y, use_sympy=use_sympy)[0] for x, y in zip(pa, pb, strict=True)), "tuple"
    if pa is None and pb is None and "," in a and "," in b:
        sa, sb = sorted(x for x in a.split(",") if x), sorted(x for x in b.split(",") if x)
        if len(sa) == len(sb) and all(math_equal(x, y, use_sympy=False)[0] for x, y in zip(sa, sb, strict=True)):
            return True, "set"
        return False, "set"
    if use_sympy and len(a) < 200 and len(b) < 200 and sympy_equal(a, b):
        return True, "sympy"
    return False, "none"


def grade_math(text: str, gold: str, *, truncated: bool = False, use_sympy: bool = True) -> dict:
    parse_ok, pred = extract_math_answer(text)
    correct, method = math_equal(pred, gold, use_sympy=use_sympy) if parse_ok else (False, "unparsed")
    return {
        "parse_ok": parse_ok,
        "correct": bool(correct),
        "pred": pred[:200],
        "method": method,
        "truncated": bool(truncated),
        "grader_version": GRADER_VERSION,
    }


def gsm8k_gold(answer_field: str) -> str:
    """GSM8K's ``#### 1,234`` final line -> ``1234``."""
    m = re.search(r"####\s*(.+)\s*$", answer_field.strip())
    if not m:
        raise ValueError(f"no #### answer in {answer_field[-80:]!r}")
    return m.group(1).strip().replace(",", "").rstrip(".")


def grade_python(text: str, gold_repr: str, *, truncated: bool = False) -> dict:
    g = PX.grade_pyexec(text, gold_repr, truncated=truncated)
    return {
        "parse_ok": bool(g["parseable"]),
        "correct": bool(g["correct"]),
        "pred": g["pred_repr"],
        "method": g["status"],
        "truncated": bool(truncated),
        "grader_version": GRADER_VERSION,
    }


# =====================================================================================================================
# general-domain (open-ended) traces: deterministic filters, no gold answer


_EN_WORDS = frozenset(
    "the and to of is a in you that it for what how i can with are be this on do have my your not or if as from".split()
)
_OTHER_WORDS = frozenset(
    "de la que el los las por para una un es en del se con y le les des est pas une und der die das ist nicht ein "
    "eine ich zu il di che non per sono è o da um uma não com".split()
)
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_FENCED_CODE = re.compile(r"```.*?(?:```|\Z)", re.S)
LEAK_MARKERS = ("<|message_", "<|content_", "<|end_message|>", "<|endoftext|>", "�")
MIN_THINKING_TOKENS = 4
MIN_ANSWER_TOKENS = 2
MIN_ANSWER_CHARS = 2


def strip_fenced_code(text: str) -> str:
    """``text`` without its fenced code blocks (an unclosed fence runs to the end)."""
    return _FENCED_CODE.sub(" ", text or "")


def ascii_letter_ratio(text: str) -> float:
    """Share of ASCII among the alphabetic characters of ``text`` (1.0 when it has none)."""
    letters = [c for c in text if c.isalpha()]
    return sum(c.isascii() for c in letters) / len(letters) if letters else 1.0


def is_english(text: str) -> bool:
    """Neon check 8: fenced code blocks stripped, then with >= 15 alphabetic words an ASCII letter ratio >= 0.95, an
    English stopword rate >= 0.08 and a non-English (es/fr/de/it/pt) stopword rate < 0.04; with fewer words only an
    ASCII letter ratio >= 0.90 (a text with no letters at all passes). The stopword lists are
    ``scripts/before_training/prepare_pass_distill_data.py``'s."""
    t = strip_fenced_code(text)
    words = [w.lower() for w in _WORD.findall(t)]
    if len(words) < 15:
        return ascii_letter_ratio(t) >= 0.90
    if ascii_letter_ratio(t) < 0.95:
        return False
    en = sum(w in _EN_WORDS for w in words) / len(words)
    other = sum(w in _OTHER_WORDS for w in words) / len(words)
    return en >= 0.08 and other < 0.04


def repetition_loop(text: str) -> str | None:
    """Neon check 7, the first loop found in ``text``: ``"ngram12"`` (a contiguous 12-word n-gram occurs >= 4 times),
    ``"line_run"`` (a stripped line of >= 20 characters repeats >= 4 times in a row, blank lines skipped) or
    ``"low_diversity"`` (>= 80 words and distinct 4-grams / 4-grams < 0.35); ``None`` when there is none. Words are
    whitespace-separated tokens."""
    words = (text or "").split()
    if len(words) >= 12:
        grams = Counter(tuple(words[i : i + 12]) for i in range(len(words) - 11))
        if grams.most_common(1)[0][1] >= 4:
            return "ngram12"
    run, prev = 0, None
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        run = run + 1 if line == prev else 1
        prev = line
        if len(line) >= 20 and run >= 4:
            return "line_run"
    if len(words) >= 80:
        grams4 = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        if len(set(grams4)) / len(grams4) < 0.35:
            return "low_diversity"
    return None


def has_repetition_loop(text: str) -> bool:
    return repetition_loop(text) is not None


def has_leaked_special(text: str) -> bool:
    """Neon check 6: a chat-template marker or a U+FFFD replacement character inside a decoded body."""
    return any(m in (text or "") for m in LEAK_MARKERS)


def general_fail_reasons(
    final_text: str, reasoning_text: str = "", *, answer_tokens: int | None = None, thinking_tokens: int | None = None
) -> list[str]:
    """Neon checks 5-8 on one open-ended trace (truncation, transition, round trip and length are the generator's)."""
    final_text, reasoning_text = final_text or "", reasoning_text or ""
    why = []
    if not reasoning_text.strip():
        why.append("empty_thinking")
    elif thinking_tokens is not None and thinking_tokens < MIN_THINKING_TOKENS:
        why.append("short_thinking")
    if len(final_text.strip()) < MIN_ANSWER_CHARS:
        why.append("empty_answer")
    elif answer_tokens is not None and answer_tokens < MIN_ANSWER_TOKENS:
        why.append("short_answer")
    for part, text in (("reasoning", reasoning_text), ("content", final_text)):
        if has_leaked_special(text):
            why.append(f"leaked_special_{part}")
        loop = repetition_loop(text)
        if loop:
            why.append(f"repetition_{part}_{loop}")
    if final_text.strip() and not is_english(final_text):
        why.append("not_english")
    return why


def grade_general(
    final_text: str,
    reasoning_text: str = "",
    *,
    truncated: bool = False,
    answer_tokens: int | None = None,
    thinking_tokens: int | None = None,
) -> dict:
    """An open-ended (``GENERAL_DOMAINS``) trace has no gold: ``correct`` means it passes Neon checks 5-8
    (:func:`general_fail_reasons`; token counts are checked only when given). ``truncated`` is recorded, not graded,
    as for the other graders."""
    why = general_fail_reasons(
        final_text, reasoning_text, answer_tokens=answer_tokens, thinking_tokens=thinking_tokens
    )
    return {
        "parse_ok": bool((final_text or "").strip()),
        "correct": not why,
        "pred": (final_text or "")[:200],
        "method": "general_filters",
        "truncated": bool(truncated),
        "grader_version": GRADER_VERSION,
        "fail_reasons": why,
    }


def grade_item(
    item: dict,
    final_text: str,
    *,
    truncated: bool = False,
    reasoning_text: str = "",
    answer_tokens: int | None = None,
    thinking_tokens: int | None = None,
    tool_segments: list[dict] | None = None,
) -> dict:
    """Dispatch by ``item["domain"]``. ``reasoning_text`` and the token counts are read for ``GENERAL_DOMAINS`` only,
    ``tool_segments`` (the generation's tool-call messages) for ``TOOL_DOMAINS`` only; MATH / Python grading depends on
    the final answer alone. Capability domains (``competition.capability_eval``) add their own detail fields to the
    common ``parse_ok`` / ``correct`` / ``pred`` / ``method`` / ``truncated`` / ``grader_version``, and
    ``capability_grader_version`` (``CE.CAPABILITY_GRADER_VERSION``, which versions those scorers apart from the
    MATH / Python ``GRADER_VERSION``)."""
    domain = item["domain"]
    if domain in CAPABILITY_DOMAINS:
        if domain == "ifeval":
            g = CE.grade_ifeval(final_text, item)
        elif domain == "mmlu_pro":
            g = CE.grade_mmlu_pro(final_text, item)
        else:
            g = CE.grade_bfcl(item, tool_segments)
        core = {k: g.pop(k) for k in ("parse_ok", "correct", "pred", "method")}
        return {
            **core,
            "truncated": bool(truncated),
            "grader_version": GRADER_VERSION,
            "capability_grader_version": CE.CAPABILITY_GRADER_VERSION,
            **g,
        }
    if domain in MATH_DOMAINS:
        return grade_math(final_text, item["answer"], truncated=truncated)
    if domain in PY_DOMAINS:
        return grade_python(final_text, item["answer"], truncated=truncated)
    if domain in GENERAL_DOMAINS:
        return grade_general(
            final_text,
            reasoning_text,
            truncated=truncated,
            answer_tokens=answer_tokens,
            thinking_tokens=thinking_tokens,
        )
    raise ValueError(f"unknown domain {domain!r}")


# =====================================================================================================================
# text normalization for dedup


def norm_text(text: str) -> str:
    """Lowercase, LaTeX spacing and every non-alphanumeric removed: the dedup key of a problem statement."""
    t = (text or "").lower()
    t = re.sub(r"\\[,;:! ]", "", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    return re.sub(r"[^a-z0-9]+", "", t)


# =====================================================================================================================
# decontamination (research/elastic_loop/NEON-general-traces-r1.md, Section 3)

DECONTAM_NGRAM = 13
DECONTAM_SHORT_NGRAM = 8
DECONTAM_SHORT_OVERLAP = 0.50
DECONTAM_MIN_SUBSTRING = 30
NEAR_DUP_JACCARD = 0.60


def _decontam_norm(text: str) -> str:
    t = unicodedata.normalize("NFKC", text or "").lower()
    t = re.sub(r"\\[,;:!]", "", t)
    return t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")


def decontam_words(text: str) -> list[str]:
    """NFKC, lowercase, LaTeX spacing commands dropped, ``\\dfrac`` / ``\\tfrac`` -> ``\\frac``, every
    non-alphanumeric run a word break."""
    return re.sub(r"[^a-z0-9]+", " ", _decontam_norm(text)).split()


MATH_OPERATORS = frozenset("+-*/^=<>")
_TOKEN = re.compile(r"[a-z0-9]+|[-+*/^=<>()]")


def decontam_tokens(text: str) -> list[str]:
    """:func:`decontam_words` with the math operators (:data:`MATH_OPERATORS`, the Unicode minus, times and division
    signs read as ``-`` ``*`` ``/``) and parentheses kept as one-character tokens: ``3x + 5 = 26`` and ``3x - 5 = 26``
    differ. Its alphanumeric tokens are exactly :func:`decontam_words`, in order."""
    return _TOKEN.findall(_decontam_norm(text).translate({0x2212: "-", 0xD7: "*", 0xF7: "/"}))


def _ngrams(words: Sequence[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


class DecontamIndex:
    """Eval texts, by benchmark, that a training prompt must not overlap. :meth:`hits` applies the four Neon rules:

    1. ``exact``      ``norm_text(P) == norm_text(Q)``;
    2. ``substring``  ``norm_text(Q)`` (>= 30 chars) inside ``norm_text(P)``, or ``norm_text(P)`` (>= 30) inside Q's;
    3. ``ngram13``    a 13-word n-gram of ``decontam_words(P)`` among all indexed items' 13-grams;
    4. ``ngram8``     for items of 8..12 words, a shared 8-gram AND >= 50 % of Q's distinct words in P;

    plus ``code`` (the :func:`norm_code` key of a fenced code block of P equals an indexed function's, for
    ``add(..., code=...)``). Keys map to a bitmask of the benchmarks holding them, so ``skip`` drops exactly those
    benchmarks. Q-in-P runs through a 30-character prefix table, P-in-Q through one search of all Q keys joined by a
    separator no key contains, so a check costs O(len(P)) table lookups plus one string scan."""

    def __init__(self):
        self.benchmarks: list[str] = []
        self.counts: Counter = Counter()
        self._exact: dict[str, int] = {}
        self._prefix: dict[str, list[tuple[str, int]]] = {}
        self._joined_parts: list[str] = []
        self._joined_starts: list[int] = []
        self._joined_bits: list[int] = []
        self._joined: str | None = None
        self._grams: dict[tuple[str, ...], int] = {}
        self._short: dict[tuple[str, ...], list[int]] = {}
        self._short_items: list[tuple[int, frozenset[str]]] = []
        self._codes: dict[str, int] = {}
        self._pos = 0

    def _bit(self, benchmark: str) -> int:
        if benchmark not in self.counts:
            self.benchmarks.append(benchmark)
        return 1 << self.benchmarks.index(benchmark)

    def _name(self, mask: int) -> str:
        return self.benchmarks[(mask & -mask).bit_length() - 1]

    def add(self, benchmark: str, text: str, *, code: str | None = None) -> None:
        bit = self._bit(benchmark)
        self.counts[benchmark] += 1
        if code:
            k = norm_code(code)
            self._codes[k] = self._codes.get(k, 0) | bit
        key = norm_text(text)
        if not key:
            return
        self._exact[key] = self._exact.get(key, 0) | bit
        if len(key) >= DECONTAM_MIN_SUBSTRING:
            self._prefix.setdefault(key[:DECONTAM_MIN_SUBSTRING], []).append((key, bit))
        self._joined_parts.append(key)
        self._joined_starts.append(self._pos)
        self._joined_bits.append(bit)
        self._pos += len(key) + 1
        self._joined = None
        words = decontam_words(text)
        for g in _ngrams(words, DECONTAM_NGRAM):
            self._grams[g] = self._grams.get(g, 0) | bit
        if DECONTAM_SHORT_NGRAM <= len(words) < DECONTAM_NGRAM:
            idx = len(self._short_items)
            self._short_items.append((bit, frozenset(words)))
            for g in _ngrams(words, DECONTAM_SHORT_NGRAM):
                self._short.setdefault(g, []).append(idx)

    def _joined_text(self) -> str:
        if self._joined is None:
            self._joined = "|".join(self._joined_parts)
        return self._joined

    def _rule_masks(self, text: str, keep: int):
        """``(rule, mask)`` per rule that fires, lazily, cheapest rule first."""
        key = norm_text(text)
        if key and self._exact.get(key, 0) & keep:
            yield "exact", self._exact[key] & keep
        if key:
            mask = 0
            for i in range(len(key) - DECONTAM_MIN_SUBSTRING + 1):
                for q, b in self._prefix.get(key[i : i + DECONTAM_MIN_SUBSTRING], ()):
                    if b & keep and key.startswith(q, i):
                        mask |= b
            if len(key) >= DECONTAM_MIN_SUBSTRING:
                joined, start = self._joined_text(), 0
                while (at := joined.find(key, start)) >= 0:
                    mask |= self._joined_bits[bisect_right(self._joined_starts, at) - 1] & keep
                    start = at + 1
            if mask:
                yield "substring", mask
        words = decontam_words(text)
        mask = 0
        for g in _ngrams(words, DECONTAM_NGRAM):
            mask |= self._grams.get(g, 0) & keep
        if mask:
            yield "ngram13", mask
        if self._short:
            pw, mask = set(words), 0
            for g in _ngrams(words, DECONTAM_SHORT_NGRAM):
                for idx in self._short.get(g, ()):
                    b, qw = self._short_items[idx]
                    if b & keep and len(pw & qw) / len(qw) >= DECONTAM_SHORT_OVERLAP:
                        mask |= b
            if mask:
                yield "ngram8", mask
        if self._codes:
            mask = 0
            for block in re.findall(r"```(?:[a-zA-Z0-9_+-]*\n)?(.*?)```", text or "", re.S):
                mask |= self._codes.get(norm_code(block), 0) & keep
            if mask:
                yield "code", mask

    def hits(self, text: str, *, first_only: bool = False, skip: Iterable[str] = ()) -> list[tuple[str, str]]:
        """``[(rule, benchmark), ...]`` for prompt ``text``: every (rule, benchmark) pair that fires, or only the first
        pair of the cheapest firing rule with ``first_only``. Benchmarks in ``skip`` are ignored."""
        keep = (1 << len(self.benchmarks)) - 1
        for name in skip:
            if name in self.counts:
                keep &= ~(1 << self.benchmarks.index(name))
        out = []
        for rule, mask in self._rule_masks(text, keep):
            while mask:
                out.append((rule, self._name(mask)))
                if first_only:
                    return out
                mask &= mask - 1
        return out


class NearDupIndex:
    """Neon rule 5 (intra-corpus): a prompt duplicates an indexed one when its :func:`norm_text` is the same, or it
    shares a 13-word n-gram with one whose word-set Jaccard similarity is >= 0.60. :meth:`match` returns the id of
    the first duplicate, else ``None``."""

    def __init__(self):
        self._exact: dict[str, str] = {}
        self._grams: dict[tuple[str, ...], list[int]] = {}
        self._items: list[tuple[str, frozenset[str]]] = []

    def __len__(self) -> int:
        return len(self._items)

    def add(self, item_id: str, text: str) -> None:
        self._exact.setdefault(norm_text(text), item_id)
        words = decontam_words(text)
        idx = len(self._items)
        self._items.append((item_id, frozenset(words)))
        for g in _ngrams(words, DECONTAM_NGRAM):
            self._grams.setdefault(g, []).append(idx)

    def match(self, text: str) -> str | None:
        key = norm_text(text)
        if key in self._exact:
            return self._exact[key]
        words = decontam_words(text)
        pw, seen = frozenset(words), set()
        for g in _ngrams(words, DECONTAM_NGRAM):
            for idx in self._grams.get(g, ()):
                if idx in seen:
                    continue
                seen.add(idx)
                item_id, qw = self._items[idx]
                if len(pw & qw) / max(1, len(pw | qw)) >= NEAR_DUP_JACCARD:
                    return item_id
        return None


def norm_code(code: str) -> str:
    """Dedup key of a function body: ``ast.dump`` of the parsed code with every identifier renamed in order of first
    appearance and docstrings dropped (whitespace / comments / naming differences collapse)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return re.sub(r"\s+", "", code)
    names: dict[str, str] = {}

    class Rename(ast.NodeTransformer):
        def _n(self, name: str) -> str:
            return names.setdefault(name, f"v{len(names)}")

        def visit_Name(self, node):
            node.id = self._n(node.id)
            return node

        def visit_arg(self, node):
            node.arg = self._n(node.arg)
            return node

        def visit_FunctionDef(self, node):
            node.name = self._n(node.name)
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant):
                node.body = body[1:] or [ast.Pass()]
            self.generic_visit(node)
            return node

    return hashlib.sha256(ast.dump(Rename().visit(tree)).encode()).hexdigest()[:20]


# =====================================================================================================================
# procedural straight-line Python

MAX_ANSWER_CHARS = 90
LIST_NAMES = ("a", "b")
NEW_NAMES = ("c", "e", "g", "h", "p", "q", "r", "s")
INT_NAMES = ("x", "y", "z", "k")
DICT_KEYS = ("'u'", "'w'", "'m'", "'n'")


class _State:
    """Names the program has bound so far, by kind, for drawing operands."""

    def __init__(self, r: random.Random):
        self.r = r
        self.lists = list(LIST_NAMES)
        self.ints: list[str] = []
        self.fresh = list(NEW_NAMES)
        self.fresh_ints = list(INT_NAMES)
        self.dict_keys = ["'u'", "'w'"]

    def lst(self) -> str:
        return self.r.choice(self.lists)

    def new_list(self) -> str:
        name = self.fresh.pop(0)
        self.lists.append(name)
        return name

    def new_int(self) -> str:
        name = self.fresh_ints.pop(0) if self.fresh_ints else self.r.choice(self.ints)
        if name not in self.ints:
            self.ints.append(name)
        return name

    def val(self) -> str:
        if self.ints and self.r.random() < 0.3:
            return self.r.choice(self.ints)
        return str(self.r.randint(-9, 19))

    def idx(self) -> int:
        return self.r.choice([0, 1, 2, -1, -2])

    def key(self, new_ok: bool = True) -> str:
        if new_ok and self.r.random() < 0.4:
            k = self.r.choice(DICT_KEYS)
            if k not in self.dict_keys:
                self.dict_keys.append(k)
            return k
        return self.r.choice(self.dict_keys)


def _op_alias(st):
    src = st.lst()
    return [f"{st.new_list()} = {src}"]


def _op_copy_slice(st):
    src = st.lst()
    return [f"{st.new_list()} = {src}[:]"]


def _op_copy_list(st):
    src = st.lst()
    return [f"{st.new_list()} = list({src})"]


def _op_slice_read(st):
    src = st.lst()
    i, j = sorted(st.r.sample([0, 1, 2, 3, -1], 2))
    form = st.r.choice([f"{src}[{i}:{j}]", f"{src}[::2]", f"{src}[::-1]", f"{src}[1:]", f"{src}[:-1]"])
    return [f"{st.new_list()} = {form}"]


def _op_slice_assign(st):
    dst = st.lst()
    i = st.r.choice([0, 1, 2])
    j = i + st.r.choice([0, 1, 2])
    vals = ", ".join(st.val() for _ in range(st.r.choice([1, 2, 3])))
    return [f"{dst}[{i}:{j}] = [{vals}]"]


def _op_append(st):
    return [f"{st.lst()}.append({st.val()})"]


def _op_aug_extend(st):
    vals = ", ".join(st.val() for _ in range(st.r.choice([1, 2])))
    return [f"{st.lst()} += [{vals}]"]


def _op_rebind_add(st):
    name = st.lst()
    return [f"{name} = {name} + [{st.val()}]"]


def _op_insert(st):
    return [f"{st.lst()}.insert({st.r.choice([0, 1, 2, -1])}, {st.val()})"]


def _op_pop(st):
    src = st.lst()
    i = st.r.choice(["", "0", "1", "-2"])
    return [f"{st.new_int()} = {src}.pop({i})"]


def _op_del_item(st):
    return [f"del {st.lst()}[{st.idx()}]"]


def _op_reverse_sort(st):
    return [f"{st.lst()}.{st.r.choice(['reverse', 'sort'])}()"]


def _op_swap(st):
    name = st.lst()
    i, j = st.r.sample([0, 1, 2, -1], 2)
    return [f"{name}[{i}], {name}[{j}] = {name}[{j}], {name}[{i}]"]


def _op_unpack(st):
    src = st.lst()
    x, y = st.new_int(), st.new_int()
    form = st.r.choice([f"{src}[0], {src}[-1]", f"{src}[1], len({src})", f"len({src}), {src}[0]"])
    return [f"{x}, {y} = {form}"]


def _op_dict_store(st):
    key = st.key()
    src = st.lst()
    form = st.r.choice([f"{src}[{st.idx()}]", f"len({src})", st.val()])
    return [f"d[{key}] = {form}"]


def _op_dict_alias(st):
    key = st.key()
    src = st.lst()
    return [f"d[{key}] = {src}", f"{src}.append({st.val()})"]


def _op_dict_pop(st):
    return [f"{st.new_int()} = d.pop({st.key(new_ok=False)}, {st.val()})"]


def _op_index_assign(st):
    dst, src = st.lst(), st.lst()
    return [f"{dst}[{st.idx()}] = {src}[{st.idx()}] + {st.val()}"]


def _op_nested_alias(st):
    src = st.lst()
    grid = st.new_list()
    return [f"{grid} = [{src}] * 2", f"{grid}[0].append({st.val()})"]


OPS = {
    "alias": _op_alias,
    "copy_slice": _op_copy_slice,
    "copy_list": _op_copy_list,
    "slice_read": _op_slice_read,
    "slice_assign": _op_slice_assign,
    "append": _op_append,
    "aug_extend": _op_aug_extend,
    "rebind_add": _op_rebind_add,
    "insert": _op_insert,
    "pop": _op_pop,
    "del_item": _op_del_item,
    "reverse_sort": _op_reverse_sort,
    "swap": _op_swap,
    "unpack": _op_unpack,
    "dict_store": _op_dict_store,
    "dict_alias": _op_dict_alias,
    "dict_pop": _op_dict_pop,
    "index_assign": _op_index_assign,
    "nested_alias": _op_nested_alias,
}
OP_NAMES = tuple(sorted(OPS))
# Families that introduce aliasing / in-place mutation; every composition holds at least one, so each program tests
# reference semantics rather than plain arithmetic.
ALIASING = frozenset({"alias", "aug_extend", "dict_alias", "nested_alias", "slice_assign", "rebind_add"})
HOLDOUT_KEY = "elastic-loop-proc-v1"
HOLDOUT_SHARE_B = 0.3


def signature(composition: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(set(composition)))


def composition_set(composition: Sequence[str]) -> str:
    """``"A"`` (train) or ``"B"`` (dev / test) by a keyed hash of the composition's family *set*."""
    h = hashlib.sha256((HOLDOUT_KEY + "|" + ",".join(signature(composition))).encode()).digest()
    return "B" if int.from_bytes(h[:8], "big") / 2**64 < HOLDOUT_SHARE_B else "A"


@dataclass(frozen=True)
class ProcBand:
    """A difficulty band of the procedural generator: statement counts drawn uniformly from ``ops``, at least
    ``min_families`` distinct op families, at least one aliasing family, never an ``exclude`` family."""

    ops: tuple[int, ...]
    min_families: int
    exclude: frozenset[str] = frozenset()


# research/elastic_loop/NEON-adaptive-router-plan.md Section 1.1: one ``def f(a, b, d):`` template at three depths.
# ``med`` is the original generator (its random stream is unchanged); ``easy`` is short straight-line code without
# nested or dict aliasing; ``hard`` is long serial aliasing, never in any training set (out-of-distribution depth).
PROC_BANDS = {
    "easy": ProcBand(ops=(2, 3), min_families=2, exclude=frozenset({"nested_alias", "dict_alias"})),
    "med": ProcBand(ops=(4, 5, 5, 6), min_families=3),
    "hard": ProcBand(ops=(8, 9, 10), min_families=5),
}


def draw_composition(r: random.Random, want: str, band: str = "med") -> tuple[str, ...]:
    spec = PROC_BANDS[band]
    names = tuple(n for n in OP_NAMES if n not in spec.exclude)
    aliasing = ALIASING - spec.exclude
    for _ in range(10_000):
        n = r.choice(spec.ops)
        comp = tuple(r.choice(names) for _ in range(n))
        if not (set(comp) & aliasing) or len(set(comp)) < spec.min_families:
            continue
        if composition_set(comp) == want:
            return comp
    raise RuntimeError(f"no {band} composition in set {want}")


def _returns(st: _State, uses_dict: bool = False) -> str:
    r = st.r
    pool = list(dict.fromkeys(st.lists[2:] + list(LIST_NAMES)))
    picks = r.sample(pool, min(len(pool), r.choice([2, 2, 3])))
    extra = []
    if st.ints and r.random() < 0.5:
        extra.append(r.choice(st.ints))
    if r.random() < (0.85 if uses_dict else 0.3):
        extra.append("d")
    parts = picks + extra
    return f"return ({', '.join(parts)})" if r.random() < 0.8 else f"return [{', '.join(parts)}]"


def render_program(r: random.Random, composition: Sequence[str]) -> tuple[str, str]:
    """``(code, call)`` of one straight-line program for ``composition``."""
    st = _State(r)
    body = []
    for fam in composition:
        if fam in ("alias", "copy_slice", "copy_list", "slice_read", "nested_alias") and not st.fresh:
            fam = "append"
        body.extend(OPS[fam](st))
    body.append(_returns(st, uses_dict=any(fam.startswith("dict_") for fam in composition)))
    code = "def f(a, b, d):\n" + "\n".join("    " + line for line in body)
    a = [r.randint(-5, 15) for _ in range(r.choice([4, 5, 6]))]
    b = [r.randint(-5, 15) for _ in range(r.choice([3, 4]))]
    d = {"u": r.randint(0, 9), "w": r.randint(0, 9)}
    return code, f"f({a!r}, {b!r}, {d!r})"


def proc_item(index: int, split: str, code: str, call: str, value: Any, composition: Sequence[str]) -> dict:
    answer = repr(value)
    item_id = f"proc-{split}-{index:04d}-{hashlib.sha256((code + call).encode()).hexdigest()[:8]}"
    prompt = PX.prompt_for(code, call)
    return {
        "id": item_id,
        "domain": "proc",
        "source": "procedural",
        "family": "proc",
        "group": f"proc_{len(composition)}ops",
        "split": split,
        "code": code,
        "call": call,
        "answer": answer,
        "answer_type": type(value).__name__,
        "composition": list(composition),
        "signature": list(signature(composition)),
        "composition_set": composition_set(composition),
        "prompt": prompt,
        "messages": [{"role": "user", "content": prompt}],
    }


def generate_proc(
    split: str,
    n: int,
    seed: int | str,
    executor,
    *,
    avoid_codes: Iterable[str] = (),
    max_tries: int = 200_000,
    band: str = "med",
) -> list[dict]:
    """``n`` verified programs of ``split`` (a split named ``train*`` draws composition set A, any other set B) in
    difficulty ``band`` (:data:`PROC_BANDS`), unique by normalized code and by (code, call), none in ``avoid_codes``
    (normalized code keys). The ``med`` stream is the original generator's, so earlier splits regenerate exactly."""
    want = "A" if split.startswith("train") else "B"
    r = random.Random(f"{HOLDOUT_KEY}|{split}|{seed}")
    seen = set(avoid_codes)
    items, tries = [], 0
    while len(items) < n:
        tries += 1
        if tries > max_tries:
            raise RuntimeError(f"{split}: only {len(items)}/{n} programs after {max_tries} draws")
        comp = draw_composition(r, want, band)
        code, call = render_program(r, comp)
        key = norm_code(code)
        if key in seen:
            continue
        res = executor.run(code, call)
        if res.status != "ok":
            continue
        try:
            text = repr(res.value)
            back = ast.literal_eval(text)
        except (ValueError, SyntaxError, TypeError, RecursionError):
            continue
        if len(text) > MAX_ANSWER_CHARS or not PX.strict_equal(back, res.value):
            continue
        seen.add(key)
        items.append(proc_item(len(items), split, code, call, res.value, comp))
        if band != "med":  # med rows keep their original fields byte for byte
            items[-1]["band"] = band
    return items


# --- a procedural program's op families, read back from its code -----------------------------------------------------
_L = "(?:" + "|".join(LIST_NAMES + NEW_NAMES) + ")"  # a list name
_I = "(?:" + "|".join(INT_NAMES) + ")"  # an int name
_V = rf"(?:-?\d+|{_I})"  # a value: a literal or an int name
_K = "(?:" + "|".join(re.escape(k) for k in DICT_KEYS) + ")"
_N = r"-?\d+"
# one statement of each op template (the ``_op_*`` renderers), as the generator writes it; the two-statement templates
# (``dict_alias``, ``nested_alias``) by their first statement plus ``_OP_SECOND``
_OP_LINE = (
    ("copy_slice", rf"{_L} = {_L}\[:\]"),
    ("copy_list", rf"{_L} = list\({_L}\)"),
    ("slice_read", rf"{_L} = {_L}\[(?:{_N}:{_N}|::2|::-1|1:|:-1)\]"),
    ("rebind_add", rf"(?P<r>{_L}) = (?P=r) \+ \[{_V}\]"),
    ("nested_alias", rf"(?P<g>{_L}) = \[{_L}\] \* 2"),
    ("alias", rf"{_L} = {_L}"),
    ("slice_assign", rf"{_L}\[\d+:\d+\] = \[{_V}(?:, {_V}){{0,2}}\]"),
    ("append", rf"{_L}\.append\({_V}\)"),
    ("aug_extend", rf"{_L} \+= \[{_V}(?:, {_V})?\]"),
    ("insert", rf"{_L}\.insert\({_N}, {_V}\)"),
    ("pop", rf"{_I} = {_L}\.pop\((?:{_N})?\)"),
    ("del_item", rf"del {_L}\[{_N}\]"),
    ("reverse_sort", rf"{_L}\.(?:reverse|sort)\(\)"),
    ("swap", rf"(?P<s>{_L})\[(?P<i>{_N})\], (?P=s)\[(?P<j>{_N})\] = (?P=s)\[(?P=j)\], (?P=s)\[(?P=i)\]"),
    ("unpack", rf"{_I}, {_I} = (?:{_L}\[0\], {_L}\[-1\]|{_L}\[1\], len\({_L}\)|len\({_L}\), {_L}\[0\])"),
    ("dict_alias", rf"d\[{_K}\] = (?P<da>{_L})"),
    ("dict_store", rf"d\[{_K}\] = (?:{_L}\[{_N}\]|len\({_L}\)|{_V})"),
    ("dict_pop", rf"{_I} = d\.pop\({_K}, {_V}\)"),
    ("index_assign", rf"{_L}\[{_N}\] = {_L}\[{_N}\] \+ {_V}"),
)
_OP_RE = tuple((fam, re.compile(rx)) for fam, rx in _OP_LINE)
_OP_SECOND = {"dict_alias": ("da", r"{}\.append\({}\)"), "nested_alias": ("g", r"{}\[0\]\.append\({}\)")}
_RETURN = re.compile(rf"return [\(\[](?:{_L}|{_I}|d)(?:, (?:{_L}|{_I}|d))*[\)\]]")


def proc_composition(code: str) -> tuple[str, ...] | None:
    """The op families of a procedural program read back from its statements (the inverse of
    :func:`render_program` while no fresh list name runs out: every program of at most ``len(NEW_NAMES)`` ops, so
    every easy and medium one), or ``None`` when the code is not ``def f(a, b, d):`` with one op-template statement
    (or statement pair) per line and a ``return``. Nothing a row's labels say is read."""
    lines = (code or "").split("\n")
    if len(lines) < 3 or lines[0] != "def f(a, b, d):" or not all(x.startswith("    ") for x in lines[1:]):
        return None
    body = [x[4:] for x in lines[1:]]
    if not _RETURN.fullmatch(body[-1]):
        return None
    out, i = [], 0
    while i < len(body) - 1:
        found = next(((fam, m) for fam, rx in _OP_RE if (m := rx.fullmatch(body[i]))), None)
        if found is None:
            return None
        fam, m = found
        if fam in _OP_SECOND:
            group, pattern = _OP_SECOND[fam]
            second = re.compile(pattern.format(re.escape(m.group(group)), _V))
            if i + 1 >= len(body) - 1 or not second.fullmatch(body[i + 1]):
                return None
            i += 1
        out.append(fam)
        i += 1
    return tuple(out)


def proc_band_problems(row: dict, band: str = "easy", want_set: str = "A") -> list[str]:
    """Why procedural row ``row`` is not a program of difficulty ``band`` (:data:`PROC_BANDS`) in composition set
    ``want_set``, judged from its CODE alone (:func:`proc_composition`): its prompt must be the rendering of its code
    and call; the op families read back from the code must have the band's statement count, families and aliasing,
    and hash (:func:`composition_set`) to ``want_set``. A ``composition`` / ``signature`` / ``composition_set`` label
    that disagrees with the code is a problem too: labels are never trusted, only checked."""
    code, call = row.get("code"), row.get("call")
    if not isinstance(code, str) or not isinstance(call, str):
        return ["no code and call"]
    if row.get("prompt") != PX.prompt_for(code, call):
        return ["prompt is not the rendering of its code and call"]
    comp = proc_composition(code)
    if comp is None:
        return ["code is not a procedural op-template program"]
    spec, fams = PROC_BANDS[band], set(comp)
    out = []
    if len(comp) not in spec.ops:
        out.append(f"{len(comp)} ops, not the {band} band's {sorted(set(spec.ops))}")
    if fams & spec.exclude:
        out.append(f"op families {sorted(fams & spec.exclude)} excluded from the {band} band")
    if len(fams) < spec.min_families or not fams & (ALIASING - spec.exclude):
        out.append(f"op families {sorted(fams)} below the {band} band's variety or without aliasing")
    got = composition_set(comp)
    if got != want_set:
        out.append(f"its code's op set {list(signature(comp))} is composition set {got}, not {want_set}")
    labels = {"composition": list(comp), "signature": list(signature(comp)), "composition_set": got}
    out += [f"its {k} label is not its code's" for k, v in labels.items() if k in row and row[k] != v]
    return out


# =====================================================================================================================
# interleaving


def interleave_weighted(pools: dict[str, list], counts: dict[str, int]) -> list:
    """Take ``counts[k]`` items from each pool (in order) and interleave them by smooth weighted round robin, so every
    prefix holds each pool in proportion to its count."""
    for key, n in counts.items():
        if len(pools[key]) < n:
            raise ValueError(f"pool {key}: {len(pools[key])} items < {n}")
    total = sum(counts.values())
    credit = dict.fromkeys(counts, 0)
    taken = dict.fromkeys(counts, 0)
    out = []
    for _ in range(total):
        for key, n in counts.items():
            credit[key] += n
        key = max((k for k in counts if taken[k] < counts[k]), key=lambda k: (credit[k], -list(counts).index(k)))
        credit[key] -= total
        out.append(pools[key][taken[key]])
        taken[key] += 1
    return out


def stratified_split(items: list[dict], stratum_of, sizes: dict[str, int], seed: str) -> dict[str, list[dict]]:
    """Deterministic stratified split: items sorted by (stratum, keyed hash of id), then dealt to the splits by
    smooth weighted round robin, so each split spreads over every stratum in proportion."""
    if sum(sizes.values()) != len(items):
        raise ValueError(f"split sizes {sizes} do not sum to {len(items)}")

    def h(item):
        return hashlib.sha256(f"{seed}|{item['id']}".encode()).hexdigest()

    ordered = sorted(items, key=lambda it: (stratum_of(it), h(it)))
    total = len(items)
    credit = dict.fromkeys(sizes, 0)
    out: dict[str, list[dict]] = {k: [] for k in sizes}
    for item in ordered:
        for key, n in sizes.items():
            credit[key] += n
        key = max((k for k in sizes if len(out[k]) < sizes[k]), key=lambda k: credit[k])
        credit[key] -= total
        out[key].append(item)
    for key in out:  # within a split, a keyed shuffle so its order is not stratum-sorted
        out[key].sort(key=h)
    return out


def keyed_order(items: list[dict], seed: str) -> list[dict]:
    return sorted(items, key=lambda it: hashlib.sha256(f"{seed}|{it['id']}".encode()).hexdigest())
