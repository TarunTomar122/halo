"""Silent-Loop Mini (Play A): execution-verified output prediction for bounded, stateful Python functions.

Everything here is standard library only, so it runs on a laptop, a login node or inside a GPU job.

Pieces:

* **Blueprints.** 32 control-flow compositions, 8 per family, each a template of a 6-16 line function ``f`` (plus,
  in family D, a helper) whose answer takes several steps of real execution:

  - **A**, list aliasing and in-place mutation: two names for one list (or a ``[[]] * n`` grid), ``append`` / ``pop``
    / ``insert`` / ``remove`` / ``reverse`` / ``sort`` / ``+=`` / slice assignment inside loops.
  - **B**, dictionary and counter state machines: counts with defaults, conditional ``del`` / ``pop``, key/value
    inversion with collisions, ``setdefault`` buckets, two-state machines over tokens.
  - **C**, nested loops with ``break`` / ``continue``: ``for``-``else``, double breaks through a flag, index jumps in a
    ``while``, a reassigned ``for`` variable (no effect on the iteration), accumulator resets.
  - **D**, helpers that mutate caller-visible state: a mutable default argument, a helper popping from the caller's
    list, ``nonlocal`` counters behind short-circuit filters, ``any``/``all`` over generators with side effects,
    late-binding lambdas, a memo dict whose returned lists the caller mutates.

  Each template has structural knobs (operator, comparison, pop end, return projection...) and constants, and lists
  its **key mutations**: the same instance with one key operation changed (the alias replaced by a copy, ``break``
  dropped, ``+=`` turned into a rebinding, a generator turned into a list...). The template names are placeholders:
  ``$name`` is an identifier drawn from the split's naming pool, ``$SLOT`` a knob.

* **Verification.** An item is accepted only when its source passes a static check (no import, no dunder, no name
  outside a short builtin allowlist), runs in a separate worker process under a wall-clock timeout with a restricted
  ``__builtins__``, returns an int, a string or a flat list/tuple (at most 8 items) of ints/strings whose ``repr`` is
  at most 40 characters, is not trivial (empty, 0/1/-1, equal to an argument), is not constant in its arguments (two
  fresh argument draws with the same knobs must not both give the same answer), and **every** key mutation changes
  the result (a different value, an exception or a timeout).

* **Leakage-free splits.** Blueprints (per family: four to ``train``, one each to ``pilot_a``, ``pilot_b``, ``val``
  and ``sealed``; ``split_blueprints``), identifier pools, helper-name pools and string-token pools are partitioned between ``train``, ``pilot_a``, ``pilot_b``, ``val`` and
  ``sealed`` *before* any item is generated. ``overlap_report`` checks blueprints, identifiers, item hashes, prompts
  and an AST structure hash (names and constants erased) pairwise across splits.

* **Grader.** ``grade_pyexec(text, gold_repr)``: strips code fences, an ``Answer:``-style prefix, ``assert f(...) ==``
  and ``result =``; ``ast.literal_eval``; exact type-and-value equality, recursively (``True != 1``, ``1.0 != 1``,
  ``(1,) != [1]``). Reports ``parseable``, ``truncated`` and ``correct`` separately.
"""

from __future__ import annotations

import ast
import builtins as _builtins
import contextlib
import dataclasses
import hashlib
import json
import keyword
import math
import multiprocessing as mp
import random
import re
import resource
import string
import sys
import textwrap
from collections import Counter
from collections.abc import Callable
from typing import Any

SPLITS = ("train", "pilot_a", "pilot_b", "val", "sealed")
FAMILIES = ("A", "B", "C", "D")
FAMILY_NAMES = {
    "A": "list aliasing & in-place mutation",
    "B": "dict / counter state machines",
    "C": "nested loops with break/continue",
    "D": "helpers mutating caller-visible state",
}
MAX_REPR = 40
MAX_ITEMS = 8
PROMPT = (
    "What does this Python code return? Reply with only the exact Python literal of the return value (as `repr` "
    "would print it), and nothing else.\n\n```python\n{code}\n```\n\n`{call}` returns:"
)


def sha(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]


def rng_for(*parts: Any) -> random.Random:
    """A ``random.Random`` seeded from a string (sha512 of it, independent of PYTHONHASHSEED)."""
    return random.Random(":".join(str(p) for p in parts))


# =====================================================================================================================
# naming pools (partitioned between splits; none is a keyword or a builtin name)

IDENT_POOLS = {
    "train": [
        "xs",
        "ys",
        "zs",
        "acc",
        "buf",
        "seen",
        "tmp",
        "val",
        "idx",
        "cnt",
        "res",
        "cur",
        "nxt",
        "tot",
        "arr",
        "rows",
        "item",
        "key",
        "num",
        "part",
        "head",
        "tail",
        "pos",
        "step",
    ],
    "pilot_a": [
        "alpha",
        "beta",
        "gamma",
        "delta",
        "omega",
        "sigma",
        "kappa",
        "theta",
        "lam",
        "rho",
        "tau",
        "phi",
        "psi",
        "chi",
        "eta",
        "mu",
        "nu",
        "xi",
        "zeta",
        "iota",
        "eps",
        "ups",
        "omi",
        "nabla",
    ],
    "pilot_b": [
        "box",
        "bag",
        "jar",
        "cup",
        "pan",
        "pot",
        "tin",
        "tote",
        "urn",
        "vat",
        "tub",
        "can",
        "keg",
        "sack",
        "crate",
        "tray",
        "dish",
        "bowl",
        "mug",
        "pail",
        "crib",
        "pod",
        "hut",
        "den",
    ],
    "val": [
        "red",
        "blue",
        "green",
        "amber",
        "ivory",
        "coral",
        "olive",
        "plum",
        "rust",
        "sand",
        "teal",
        "navy",
        "jade",
        "ruby",
        "onyx",
        "pearl",
        "slate",
        "mint",
        "lilac",
        "peach",
        "cocoa",
        "maize",
        "khaki",
        "azure",
    ],
    "sealed": [
        "oak",
        "elm",
        "ash",
        "fir",
        "yew",
        "pine",
        "birch",
        "cedar",
        "maple",
        "larch",
        "alder",
        "aspen",
        "beech",
        "hazel",
        "holly",
        "rowan",
        "willow",
        "spruce",
        "poplar",
        "linden",
        "laurel",
        "myrtle",
        "sumac",
        "teak",
    ],
}
HELPER_POOLS = {
    "train": ["helper", "update", "apply", "push", "bump", "touch", "grab", "visit"],
    "pilot_a": ["morph", "shift", "twist", "warp", "bend", "fold", "spin", "flip"],
    "pilot_b": ["stash", "stow", "pack", "load", "fill", "tuck", "pile", "heap"],
    "val": ["paint", "tint", "dye", "shade", "glaze", "stain", "wash", "coat"],
    "sealed": ["prune", "graft", "trim", "sow", "reap", "hoe", "rake", "till"],
}
WORD_POOLS = {
    "train": [
        "cat",
        "dog",
        "sun",
        "map",
        "pen",
        "hat",
        "fig",
        "owl",
        "jam",
        "kit",
        "log",
        "net",
        "rag",
        "cab",
        "dot",
        "elf",
    ],
    "pilot_a": [
        "ant",
        "bee",
        "elk",
        "yak",
        "emu",
        "koi",
        "ram",
        "doe",
        "hen",
        "cod",
        "eel",
        "gnu",
        "asp",
        "bat",
        "cow",
        "pig",
    ],
    "pilot_b": [
        "tan",
        "jet",
        "dim",
        "raw",
        "shy",
        "odd",
        "wet",
        "icy",
        "dry",
        "hot",
        "new",
        "old",
        "big",
        "low",
        "far",
        "fun",
    ],
    "val": [
        "run",
        "hop",
        "dig",
        "fly",
        "sit",
        "row",
        "nap",
        "zip",
        "tap",
        "mix",
        "fix",
        "dip",
        "jog",
        "sew",
        "yell",
        "wade",
    ],
    "sealed": [
        "gold",
        "iron",
        "zinc",
        "lead",
        "neon",
        "salt",
        "clay",
        "silk",
        "wool",
        "lime",
        "coal",
        "opal",
        "wax",
        "gem",
        "ore",
        "ink",
    ],
}
FIXED_NAMES = {"f", "_"}


@dataclasses.dataclass(frozen=True)
class Pools:
    split: str
    idents: tuple[str, ...]
    helpers: tuple[str, ...]
    words: tuple[str, ...]


def pools_for(split: str) -> Pools:
    return Pools(split, tuple(IDENT_POOLS[split]), tuple(HELPER_POOLS[split]), tuple(WORD_POOLS[split]))


# =====================================================================================================================
# blueprints

LETTERS = "abcdefghijklmnopqrstuvwxyz"


def ints(r: random.Random, n: int, lo: int, hi: int) -> list[int]:
    return [r.randint(lo, hi) for _ in range(n)]


def letters_str(r: random.Random, n: int, k: int) -> str:
    alpha = r.sample(LETTERS, k)
    return "".join(r.choice(alpha) for _ in range(n))


@dataclasses.dataclass(frozen=True)
class Blueprint:
    """One control-flow composition. ``knobs(r, pools)`` draws the structural slots (strings substituted into
    ``template``), ``args(r, pools, knobs)`` the call's argument values, ``mutations(knobs)`` maps each key mutation's
    name to the slot overrides that make it. ``roles`` are the identifier placeholders (``$name``), ``helper`` the
    placeholder of a helper function's name, if any."""

    name: str
    family: str
    roles: tuple[str, ...]
    template: str
    knobs: Callable[[random.Random, Pools], dict]
    args: Callable[[random.Random, Pools, dict], list]
    mutations: Callable[[dict], dict[str, dict[str, str]]]
    helper: str | None = None
    doc: str = ""


def _fill(template: str, slots: dict[str, str], names: dict[str, str]) -> str:
    text = textwrap.dedent(template).strip("\n")
    for _ in range(4):  # slot values may themselves hold slots
        new = string.Template(text).safe_substitute(slots)
        if new == text:
            break
        text = new
    return string.Template(text).substitute(names)


def _drop_pass(code: str) -> str:
    """Remove every ``pass`` line whose removal still compiles (a no-op either way), so an unused slot leaves no
    trace of where a mutation would go; a ``pass`` that is its block's only statement stays."""
    lines = code.split("\n")
    i = 0
    while i < len(lines):
        if lines[i].strip() == "pass":
            trial = lines[:i] + lines[i + 1 :]
            try:
                compile("\n".join(trial), "<pass>", "exec")
            except SyntaxError:
                i += 1
                continue
            lines = trial
            continue
        i += 1
    return "\n".join(lines)


def render(bp: Blueprint, knobs: dict, names: dict[str, str], mutation: str | None = None) -> str:
    slots = dict(knobs)
    if mutation is not None:
        slots.update(bp.mutations(knobs)[mutation])
    return _drop_pass(_fill(bp.template, {k: str(v) for k, v in slots.items()}, names))


def call_text(args: list) -> str:
    return "f(" + ", ".join(repr(a) for a in args) + ")"


def _flip(value: str, a: str, b: str) -> str:
    return b if value == a else a


BLUEPRINTS: list[Blueprint] = []


def blueprint(**kw):
    BLUEPRINTS.append(Blueprint(**kw))


# --- family A: list aliasing & in-place mutation ---------------------------------------------------------------------

blueprint(
    name="A1_alias_append_pop",
    family="A",
    roles=("xs", "k", "ys", "v"),
    doc="an alias grows on one branch and shrinks on the other while the loop walks a slice copy",
    template="""
        def f($xs, $k):
            $ys = $ALIAS
            for $v in $xs[:$k]:
                if $v % $M == $R:
                    $ys.append($v $OP $C)
                else:
                    $ys.$POP
            return $xs$RET
    """,
    knobs=lambda r, p: {
        "ALIAS": "$xs",
        "M": (m := r.choice([2, 3])),
        "R": r.randrange(m),
        "OP": r.choice(["+", "*", "-"]),
        "C": r.randint(1, 5),
        "POP": r.choice(["pop(0)", "pop()"]),
        "RET": r.choice(["", "[-5:]", "[::2]", "[1:6]"]),
    },
    args=lambda r, p, k: [ints(r, (n := r.randint(4, 7)), 0, 15), r.randint(2, n)],
    mutations=lambda k: {
        "no_alias": {"ALIAS": "$xs[:]"},
        "pop_other_end": {"POP": _flip(k["POP"], "pop(0)", "pop()")},
    },
)

blueprint(
    name="A2_grid_row_alias",
    family="A",
    roles=("xs", "n", "grid", "i", "row", "r"),
    doc="a list of rows, two of them the same list object, updated through a row variable",
    template="""
        def f($xs, $n):
            $grid = $GRID
            for $i in range($n):
                $row = $grid[$IDX]
                $row[$i % len($row)] $AOP $i + $C
            return $RET
    """,
    knobs=lambda r, p: {
        "GRID": r.choice(["[$xs, $xs[:], $xs]", "[$xs] * 2 + [$xs[:]]", "[$xs[:], $xs, $xs]", "[$xs[:]] + [$xs] * 2"]),
        "IDX": "$i % 3",
        "AOP": r.choice(["+=", "-="]),
        "C": r.randint(0, 3),
        "RET": r.choice(["[sum($r) for $r in $grid]", "$grid[0] + $grid[2][:1]", "$grid[1] + [sum($xs)]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(3, 4), 0, 9), r.randint(3, 6)],
    mutations=lambda k: {"no_alias": {"GRID": "[$xs[:], $xs[:], $xs[:]]"}, "row_shift": {"IDX": "($i + 1) % 3"}},
)

blueprint(
    name="A3_remove_insert_alias",
    family="A",
    roles=("xs", "ys", "zs", "v"),
    doc="membership tested through one name, removal and insertion through the other, then a slice assignment",
    template="""
        def f($xs, $ys):
            $zs = $ALIAS
            for $v in $ys:
                if $v in $zs:
                    $xs.remove($v)
                else:
                    $zs.insert($POS, $v)
            $zs[$A:$B] = $FILL
            return $xs
    """,
    knobs=lambda r, p: {
        "ALIAS": "$xs",
        "POS": r.choice(["0", "1", "len($zs) // 2"]),
        "A": (a := r.randint(0, 2)),
        "B": a + r.randint(1, 2),
        "FILL": r.choice(["[$zs[-1]]", "[]", "$ys[:1]", "[$v]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(3, 5), 0, 9), ints(r, r.randint(3, 5), 0, 9)],
    mutations=lambda k: {"no_alias": {"ALIAS": "$xs[:]"}, "no_slice": {"FILL": "$zs[$A:$B]"}},
)

blueprint(
    name="A4_while_pop_index",
    family="A",
    roles=("xs", "out", "i", "v"),
    doc="a while loop that pops at the cursor (no advance) or rewrites in place (advance)",
    template="""
        def f($xs):
            $out = []
            $i = 0
            while $i < len($xs):
                $v = $xs[$i]
                if $v % $M == $R:
                    $out.append($xs.pop($PI))
                    $SKIP
                else:
                    $xs[$i] = $v $OP $C
                    $i += 1
            return $RET
    """,
    knobs=lambda r, p: {
        "M": (m := r.choice([2, 3])),
        "R": r.randrange(m),
        "PI": "$i",
        "SKIP": "pass",
        "OP": r.choice(["+", "-", "*"]),
        "C": r.randint(1, 4),
        "RET": r.choice(["$xs + [len($out)]", "$out[::-1] + $xs[-2:]", "$out + [sum($xs)]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(5, 7), 0, 12)],
    mutations=lambda k: {"skip_after_pop": {"SKIP": "$i += 1"}, "pop_last": {"PI": ""}},
)

blueprint(
    name="A5_replicated_rows",
    family="A",
    roles=("vals", "n", "rows", "j", "v", "r"),
    doc="rows built with [[]] * n are one list; appends through any row land in all of them",
    template="""
        def f($vals, $n):
            $rows = $ROWS
            for $j, $v in enumerate($vals):
                $rows[$j % $n].append($v)
                if len($rows[$j % $n]) $CMP $CAP:
                    $rows[$j % $n].pop(0)
            return $RET
    """,
    knobs=lambda r, p: {
        "ROWS": "[[]] * $n",
        "CMP": ">",
        "CAP": r.randint(2, 4),
        "RET": r.choice(["$rows[-1]", "$rows[0][::-1]", "[sum($r) for $r in $rows]", "$rows[0] + [len($rows)]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(5, 8), 0, 9), r.randint(2, 3)],
    mutations=lambda k: {"fresh_rows": {"ROWS": "[[] for _ in range($n)]"}, "cap_ge": {"CMP": ">="}},
)

blueprint(
    name="A6_plus_eq_alias",
    family="A",
    roles=("xs", "k", "head", "tail", "i"),
    doc="tuple swaps through an alias and a slice copy, then += (in place) on the alias",
    template="""
        def f($xs, $k):
            $head = $ALIAS
            $tail = $xs[$k:]
            for $i in range(len($tail)):
                $head[$i], $tail[$i] = $tail[$i], $head[$i] $OP $C
            $EXT
            return $xs$RET
    """,
    knobs=lambda r, p: {
        "ALIAS": "$xs",
        "OP": r.choice(["+", "-", "*"]),
        "C": r.randint(1, 3),
        "EXT": "$head += $tail[:$M]",
        "M": r.randint(1, 2),
        "RET": r.choice(["", "[-6:]", "[::2]"]),
    },
    args=lambda r, p, k: [ints(r, (n := r.randint(4, 6)), 0, 9), r.randint(1, n - 1)],
    mutations=lambda k: {"rebind": {"EXT": "$head = $head + $tail[:$M]"}, "no_alias": {"ALIAS": "$xs[:]"}},
)

blueprint(
    name="A7_rotate_alias",
    family="A",
    roles=("xs", "n", "view", "s", "x"),
    doc="pop through a view, re-insert through the view or append through the original name",
    template="""
        def f($xs, $n):
            $view = $ALIAS
            for $s in range($n):
                $x = $view.$POP
                if $x % 2 == $PAR:
                    $view.insert($INS, $x - $s)
                else:
                    $xs.append($x // 2 + $s)
            return $xs$RET
    """,
    knobs=lambda r, p: {
        "ALIAS": "$xs",
        "POP": r.choice(["pop()", "pop(0)"]),
        "PAR": r.randint(0, 1),
        "INS": r.choice([0, 1]),
        "RET": r.choice(["", "[:6]", "[::-1]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(3, 5), 0, 15), r.randint(3, 6)],
    mutations=lambda k: {
        "no_alias": {"ALIAS": "$xs[:]"},
        "pop_other_end": {"POP": _flip(k["POP"], "pop()", "pop(0)")},
    },
)

blueprint(
    name="A8_sort_alias_post",
    family="A",
    roles=("xs", "k", "ys", "zs", "i"),
    doc="in-place sort through an alias, a strided pass over a copy, then a second in-place change",
    template="""
        def f($xs, $k):
            $ys = $ALIAS
            $ys.sort(reverse=$REV)
            $zs = $xs[:]
            for $i in range(0, len($zs), $STEP):
                $zs[$i] $AOP $ys[-1 - $i % len($ys)]
            $ys.$POST
            return $zs[:$k] + $xs[:$T]
    """,
    knobs=lambda r, p: {
        "ALIAS": "$xs",
        "REV": r.choice(["True", "False"]),
        "STEP": r.choice([2, 3]),
        "AOP": r.choice(["+=", "-="]),
        "POST": r.choice(["reverse()", "pop(0)", "insert(0, $k)"]),
        "T": r.randint(2, 3),
    },
    args=lambda r, p, k: [ints(r, r.randint(4, 6), 0, 9), r.randint(2, 3)],
    mutations=lambda k: {"no_alias": {"ALIAS": "$xs[:]"}, "no_post": {"POST": "copy()"}},
)

# --- family B: dict / counter state machines -------------------------------------------------------------------------

blueprint(
    name="B1_counter_delete",
    family="B",
    roles=("s", "d", "ch", "k"),
    doc="per-character counts with a default, deleted when they reach a limit",
    template="""
        def f($s):
            $d = {}
            for $ch in $s:
                $d[$ch] = $d.get($ch, $D0) + 1
                if $d[$ch] == $LIM:
                    $DEL
            return $RET
    """,
    knobs=lambda r, p: {
        "D0": r.choice([0, 1]),
        "LIM": r.randint(2, 3),
        "DEL": "del $d[$ch]",
        "RET": r.choice(
            ["''.join(sorted($d))", "[$d[$k] for $k in sorted($d)]", "''.join($d) + str(len($s) - sum($d.values()))"]
        ),
    },
    args=lambda r, p, k: [letters_str(r, r.randint(7, 12), r.randint(3, 5))],
    mutations=lambda k: {"reset_not_delete": {"DEL": "$d[$ch] = 0"}, "other_default": {"D0": 1 - int(k["D0"])}},
)

blueprint(
    name="B2_two_state_machine",
    family="B",
    roles=("ws", "state", "tally", "w"),
    doc="a two-state machine over words; the elif keeps one transition per word",
    template="""
        def f($ws):
            $state = '$S0'
            $tally = {'$S0': 0, '$S1': 0}
            for $w in $ws:
                $PRE
                if $state == '$S0' and $w[-1] in '$ENDS':
                    $state = '$S1'
                $ELIF $state == '$S1' and $w[0] in '$CHARS':
                    $state = '$S0'
                $POSTINC
            return $RET
    """,
    knobs=lambda r, p: {
        "S0": (s := r.sample(p.words, 2))[0],
        "S1": s[1],
        "ENDS": "".join(sorted({w[-1] for w in r.sample(p.words, 4)})),
        "ELIF": "elif",
        "CHARS": "".join(sorted({w[0] for w in r.sample(p.words, 6)})),
        "INC": r.choice(["len($w)", "1", "$w.count('$CH')"]),
        "CH": r.choice("aeiou"),
        "PRE": "pass",
        "POSTINC": "$tally[$state] += $INC",
        "RET": r.choice(["($tally['$S0'], $tally['$S1'])", "[$tally['$S1'], $state]", "$state + str($tally['$S0'])"]),
    },
    args=lambda r, p, k: [[r.choice(p.words + ("a", "an", "go", "into", "over")) for _ in range(r.randint(5, 8))]],
    mutations=lambda k: {
        "elif_to_if": {"ELIF": "if"},
        "count_before_move": {"PRE": "$tally[$state] += $INC", "POSTINC": "pass"},
    },
)

blueprint(
    name="B3_invert_collide",
    family="B",
    roles=("d", "inv", "k", "v", "x"),
    doc="inverting a dict whose values collide, combining the colliding keys",
    template="""
        def f($d):
            $inv = {}
            for $k, $v in $d.items():
                if $v in $inv:
                    $inv[$v] = $COMB
                else:
                    $inv[$v] = $k
            return $RET
    """,
    knobs=lambda r, p: {
        "COMB": r.choice(["$inv[$v] + $k", "$k + $inv[$v]", "min($inv[$v], $k) + $k"]),
        "RET": r.choice(["sorted($inv.values())", "[$inv[$x] for $x in sorted($inv)]", "''.join($inv.values())"]),
    },
    args=lambda r, p, k: [{c: r.randint(1, 3) for c in r.sample(LETTERS, r.randint(4, 6))}],
    mutations=lambda k: {"overwrite": {"COMB": "$k"}, "first_wins": {"COMB": "$inv[$v]"}},
)

blueprint(
    name="B4_pop_neighbor",
    family="B",
    roles=("d", "t", "keys", "i", "k", "nb", "x"),
    doc="walking a key snapshot while absorbing (popping) the next key into the current one",
    template="""
        def f($d, $t):
            $keys = list($d)
            for $i, $k in enumerate($keys):
                if $k not in $d:
                    continue
                $nb = $keys[($i + 1) % len($keys)]
                if $d[$k] $CMP $t and $nb in $d:
                    $d[$k] += $TAKE
            return [$d[$x] for $x in $keys if $x in $d]
    """,
    knobs=lambda r, p: {"CMP": r.choice(["<", ">"]), "TAKE": "$d.pop($nb)"},
    args=lambda r, p, k: [
        d := {c: r.randint(1, 9) for c in r.sample(LETTERS, r.randint(4, 6))},
        r.choice(sorted(d.values())),
    ],
    mutations=lambda k: {
        "read_not_pop": {"TAKE": "$d[$nb]"},
        "cmp_inclusive": {"CMP": {"<": "<=", ">": ">="}[k["CMP"]]},
    },
)

blueprint(
    name="B5_setdefault_bucket",
    family="B",
    roles=("pairs", "g", "k", "v", "bucket", "x"),
    doc="setdefault buckets (the returned list is the stored one) capped by popping",
    template="""
        def f($pairs):
            $g = {}
            for $k, $v in $pairs:
                $bucket = $GET
                $bucket.append($v)
                if len($bucket) > $CAP:
                    $bucket.pop($PI)
            return $RET
    """,
    knobs=lambda r, p: {
        "GET": "$g.setdefault($k, [])",
        "CAP": r.randint(1, 2),
        "PI": r.choice(["0", ""]),
        "RET": r.choice(
            ["[sum($g[$x]) for $x in sorted($g)]", "[$g[$x][-1] for $x in sorted($g)]", "[len($g)] + $g[min($g)]"]
        ),
    },
    args=lambda r, p, k: [
        [
            (c, r.randint(1, 9))
            for c in (lambda al: [r.choice(al) for _ in range(r.randint(5, 8))])(r.sample(LETTERS, 3))
        ]
    ],
    mutations=lambda k: {
        "get_not_insert": {"GET": "$g.get($k, [])"},
        "pop_other_end": {"PI": _flip(k["PI"], "0", "")},
    },
)

blueprint(
    name="B6_ledger_fallback",
    family="B",
    roles=("ops", "bal", "op", "who", "sign", "n", "cur", "x"),
    doc="a ledger whose missing accounts read a shared default entry, which failed debits also charge",
    template="""
        def f($ops):
            $bal = {'$DEF': $START}
            for $op in $ops:
                $who, $sign, $n = $op[0], $op[1], int($op[2:])
                $cur = $bal.get($who, $FALLBACK)
                if $sign == '+':
                    $bal[$who] = $cur + $n
                elif $cur >= $n:
                    $bal[$who] = $cur - $n
                else:
                    $bal['$DEF'] $FAIL
            return [$bal[$x] for $x in sorted($bal)]
    """,
    knobs=lambda r, p: {
        "DEF": r.choice("xyz"),
        "START": r.randint(2, 6),
        "FALLBACK": "$bal['$DEF']",
        "FAIL": r.choice(["-= 1", "+= $n", "-= $n"]),
    },
    args=lambda r, p, k: [[r.choice("abc") + r.choice("+-") + str(r.randint(1, 9)) for _ in range(r.randint(4, 7))]],
    mutations=lambda k: {"fallback_zero": {"FALLBACK": "0"}, "no_fail_charge": {"FAIL": "+= 0"}},
)

blueprint(
    name="B7_pair_counter_best",
    family="B",
    roles=("s", "seen", "best", "i", "pair"),
    doc="counting overlapping windows and tracking the most frequent one, strict vs non-strict ties",
    template="""
        def f($s):
            $seen = {}
            $best = ''
            for $i in range(len($s) - 1):
                $pair = $s[$i:$i + $W]
                $seen[$pair] = $seen.get($pair, 0) + 1
                if $seen[$pair] $CMP $seen.get($best, 0):
                    $best = $pair
            return $RET
    """,
    knobs=lambda r, p: {
        "W": 2,
        "CMP": ">",
        "RET": r.choice(["$best + str(len($seen))", "[$best, $seen[$best]]", "($best, len($seen))"]),
    },
    args=lambda r, p, k: [letters_str(r, r.randint(8, 12), r.randint(2, 3))],
    mutations=lambda k: {"ties_move": {"CMP": ">="}, "window3": {"W": 3}},
)


def _merge_args(r: random.Random) -> list[dict]:
    ks = r.sample(LETTERS[:8], r.randint(3, 4))
    rest = [x for x in LETTERS[:8] if x not in ks]
    return [{c: r.randint(1, 9) for c in ks}, {c: r.randint(1, 9) for c in r.sample(ks, 2) + r.sample(rest, 1)}]


blueprint(
    name="B8_merge_conflict",
    family="B",
    roles=("a", "b", "m", "k", "v", "x"),
    doc="merging two dicts with a delete-on-parity conflict rule",
    template="""
        def f($a, $b):
            $m = dict($a)
            for $k, $v in $b.items():
                if $k in $m and ($m[$k] + $v) % $P == 0:
                    $CONFLICT
                $ELIF $k in $m:
                    $m[$k] = $m[$k] $OP $v
                else:
                    $m[$k] = $v
            return $RET
    """,
    knobs=lambda r, p: {
        "P": r.choice([2, 3]),
        "CONFLICT": "del $m[$k]",
        "ELIF": "elif",
        "OP": r.choice(["*", "-", "+"]),
        "RET": r.choice(["[$m[$x] for $x in sorted($m)]", "''.join(sorted($m)) + str(sum($m.values()))"]),
    },
    args=lambda r, p, k: _merge_args(r),
    mutations=lambda k: {"zero_not_delete": {"CONFLICT": "$m[$k] = 0"}, "elif_to_if": {"ELIF": "if"}},
)

# --- family C: nested loops with break / continue --------------------------------------------------------------------

blueprint(
    name="C1_pair_search_break",
    family="C",
    roles=("xs", "acc", "i", "a", "b"),
    doc="an inner search that breaks at the first matching partner, with a per-miss penalty",
    template="""
        def f($xs):
            $acc = 0
            for $i, $a in enumerate($xs):
                for $b in $xs[$i + 1:]:
                    if ($a + $b) % $M == $R:
                        $acc += $GAIN
                        $BRK
                    $acc -= $LOSS
            return $RET
    """,
    knobs=lambda r, p: {
        "M": (m := r.randint(3, 5)),
        "R": r.randrange(m),
        "GAIN": r.choice(["$b - $i", "$a + $i", "$b"]),
        "BRK": "break",
        "LOSS": r.randint(1, 2),
        "RET": r.choice(["$acc", "[$acc, $a]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(4, 6), 0, 9)],
    mutations=lambda k: {"no_break": {"BRK": "pass"}, "continue_not_break": {"BRK": "continue"}},
)

blueprint(
    name="C2_hop_while",
    family="C",
    roles=("xs", "i", "total", "hops"),
    doc="a cursor that jumps by the value it lands on, with a hop budget and a continue",
    template="""
        def f($xs):
            $i, $total, $hops = 0, 0, 0
            while $i < len($xs) and $hops < $H:
                $hops += 1
                if $xs[$i] % 2 == $PAR:
                    $total += $xs[$i]
                    $i += $JUMP
                    $CONT
                $total -= $i
                $i += $J
            return $RET
    """,
    knobs=lambda r, p: {
        "H": r.randint(4, 7),
        "PAR": r.randint(0, 1),
        "JUMP": "$xs[$i] // 2 + 1",
        "CONT": "continue",
        "J": r.randint(1, 2),
        "RET": r.choice(["[$total, $i, $hops]", "($total, $i)", "[$total, $hops]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(6, 9), 0, 9)],
    mutations=lambda k: {"no_continue": {"CONT": "pass"}, "unit_jump": {"JUMP": "1"}},
)

blueprint(
    name="C3_for_else",
    family="C",
    roles=("nums", "lim", "out", "n", "d"),
    doc="smallest-divisor search with for-else and an outer early exit",
    template="""
        def f($nums, $lim):
            $out = []
            for $n in $nums:
                for $d in range(2, $n):
                    if $n % $d == 0:
                        $out.append($d$DOP)
                        break
                $ELSE
                    $out.append(-$n)
                if len($out) >= $lim:
                    $OUTER
            return $RET
    """,
    knobs=lambda r, p: {
        "DOP": r.choice(["", " + $n", " * 2"]),
        "ELSE": "else:",
        "OUTER": "break",
        "RET": r.choice(["$out", "$out[::-1]", "$out + [len($out)]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(5, 7), 2, 30), r.randint(3, 5)],
    mutations=lambda k: {"else_always": {"ELSE": "if True:"}, "no_outer_break": {"OUTER": "pass"}},
)

blueprint(
    name="C4_skip_dupes_cap",
    family="C",
    roles=("xs", "cap", "s", "kept", "j"),
    doc="continue on index parity or a repeat, break once the running sum passes a cap",
    template="""
        def f($xs, $cap):
            $s = 0
            $kept = []
            for $j in range(len($xs)):
                if $j % $P == $Q or $DUP:
                    continue
                $s += $xs[$j]
                $kept.append($xs[$j])
                if $s > $cap:
                    $BRK
            return $kept + [$s]
    """,
    knobs=lambda r, p: {"P": (q := r.randint(3, 4)), "Q": r.randrange(q), "DUP": "$xs[$j] in $kept", "BRK": "break"},
    args=lambda r, p, k: (lambda vals: [[r.choice(vals) for _ in range(r.randint(6, 9))], r.randint(8, 16)])(
        r.sample(range(1, 10), 4)
    ),
    mutations=lambda k: {"no_break": {"BRK": "pass"}, "no_dup_check": {"DUP": "False"}},
)

blueprint(
    name="C5_double_break_flag",
    family="C",
    roles=("w", "u", "found", "count", "i", "j"),
    doc="a nested scan whose inner break sets a flag the outer loop checks",
    template="""
        def f($w, $u):
            $found = -1
            $count = 0
            for $i in range(len($w)):
                for $j in range(len($u)):
                    if $w[$i] == $u[$j]:
                        $count += $j + 1
                        if $count > $T:
                            $found = $i
                            $IB
                if $found >= 0:
                    $OB
            return $RET
    """,
    knobs=lambda r, p: {
        "T": r.randint(3, 8),
        "IB": "break",
        "OB": "break",
        "RET": r.choice(["($found, $count)", "[$count, $found]", "$u[:$found] + str($count)"]),
    },
    args=lambda r, p, k: (
        lambda al: [
            "".join(r.choice(al) for _ in range(r.randint(4, 7))),
            "".join(r.choice(al) for _ in range(r.randint(4, 7))),
        ]
    )(r.sample(LETTERS, 3)),
    mutations=lambda k: {"no_inner_break": {"IB": "pass"}, "no_outer_break": {"OB": "pass"}},
)

blueprint(
    name="C6_for_var_reassign",
    family="C",
    roles=("xs", "res", "i"),
    doc="reassigning a for-loop variable changes this iteration's read but never the next iteration",
    template="""
        def f($xs):
            $res = []
            $LOOP
            return $RET
    """,
    knobs=lambda r, p: {
        "LOOP": "for $i in range(len($xs)):\n        if $xs[$i] % $M == 0:\n            $BUMP\n"
        "        $res.append($xs[$i % len($xs)])",
        "M": r.randint(3, 4),
        "BUMP": "$i += $SKIP",
        "SKIP": r.randint(1, 2),
        "RET": r.choice(["$res", "$res[::2]", "$res[-5:]", "$res[1::2] + [len($res)]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(5, 7), 0, 20)],
    mutations=lambda k: {
        "while_skips": {
            "LOOP": "$i = 0\n    while $i < len($xs):\n        if $xs[$i] % $M == 0:\n            $BUMP\n"
            "        $res.append($xs[$i % len($xs)])\n        $i += 1"
        },
        "no_reassign": {"BUMP": "pass"},
    },
)

blueprint(
    name="C7_triangle_reset",
    family="C",
    roles=("n", "m", "tot", "row", "a", "b"),
    doc="a triangular double loop whose row accumulator is reset per row, with continue and break",
    template="""
        def f($n, $m):
            $tot = 0
            $row = 0
            for $a in range(1, $n):
                $RESET
                for $b in range($a):
                    if ($a * $b) % $m == $R:
                        $CONT
                    $row += $b
                    if $row > $a + $X:
                        break
                $tot += $row
            return $RET
    """,
    knobs=lambda r, p: {
        "RESET": "$row = 0",
        "R": r.randint(0, 1),
        "CONT": "continue",
        "X": r.randint(0, 2),
        "RET": r.choice(["[$tot, $row]", "($tot, $a)", "$tot"]),
    },
    args=lambda r, p, k: [r.randint(4, 7), r.randint(2, 4)],
    mutations=lambda k: {"no_reset": {"RESET": "pass"}, "no_continue": {"CONT": "pass"}},
)

blueprint(
    name="C8_two_pointer",
    family="C",
    roles=("xs", "lo", "hi", "out"),
    doc="two pointers closing in, a continue on the high side and a parity-dependent advance on the low side",
    template="""
        def f($xs):
            $lo, $hi = 0, len($xs) - 1
            $out = ''
            while $lo < $hi:
                if $xs[$lo] + $xs[$hi] > $T:
                    $hi -= 1
                    $CONT
                $out += str(($xs[$lo] * $xs[$hi]) % 10)
                $lo += $ADV
            return $RET
    """,
    knobs=lambda r, p: {
        "T": r.randint(6, 12),
        "CONT": "continue",
        "ADV": "2 if $xs[$lo] % 2 else 1",
        "RET": r.choice(["$out", "$out + str($lo)", "$out[::-1] + str($hi)"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(5, 8), 0, 12)],
    mutations=lambda k: {"no_continue": {"CONT": "pass"}, "unit_advance": {"ADV": "1"}},
)

# --- family D: helpers mutating caller-visible state -----------------------------------------------------------------

blueprint(
    name="D1_default_list_acc",
    family="D",
    roles=("v", "acc", "r", "xs", "tot"),
    helper="h",
    doc="a mutable default argument shared by every call, read before or after the append",
    template="""
        def $h($v, $acc=$DEFAULT):
            $FRESH
            $A1
            $r = $HRET
            $A2
            return $r

        def f($xs):
            $tot = 0
            for $v in $xs:
                $tot += $h($v)
            return [$tot, $h($Q)]
    """,
    knobs=lambda r, p: {
        "DEFAULT": "[]",
        "FRESH": "pass",
        "A1": "$acc.append($v)",
        "A2": "pass",
        "HRET": r.choice(["len($acc) * $v", "sum($acc) - $v", "$v - len($acc)"]),
        "Q": r.randint(0, 3),
    },
    args=lambda r, p, k: [ints(r, r.randint(3, 5), 1, 9)],
    mutations=lambda k: {
        "fresh_default": {"DEFAULT": "None", "FRESH": "$acc = [] if $acc is None else $acc"},
        "append_after": {"A1": "pass", "A2": "$acc.append($v)"},
    },
)

blueprint(
    name="D2_helper_pops_caller_list",
    family="D",
    roles=("ys", "k", "xs", "r", "v"),
    helper="h",
    doc="a helper that appends to, rewrites and pops from the caller's list, whose return the caller keeps",
    template="""
        def $h($ys, $k):
            $ys.append($k $OP $C)
            $ys[0] $AOP $k
            return $ys.pop($PI) % $MOD

        def f($xs):
            $r = []
            for $v in $SRC:
                $r.append($h($ARG, $v))
            return $r + $xs[:$T]
    """,
    knobs=lambda r, p: {
        "OP": r.choice(["+", "*"]),
        "C": r.randint(1, 3),
        "AOP": r.choice(["+=", "-="]),
        "PI": r.choice(["0", "-2"]),
        "MOD": r.randint(5, 9),
        "SRC": "$xs[:]",
        "ARG": "$xs",
        "T": r.randint(2, 3),
    },
    args=lambda r, p, k: [ints(r, r.randint(3, 5), 1, 9)],
    mutations=lambda k: {"copy_arg": {"ARG": "$xs[:]"}, "live_iteration": {"SRC": "$xs"}},
)

blueprint(
    name="D3_nonlocal_filter",
    family="D",
    roles=("xs", "count", "v", "kept"),
    helper="h",
    doc="a nonlocal counter inside a filter predicate that short-circuit evaluation only sometimes reaches",
    template="""
        def f($xs):
            $count = 0

            def $h($v):
                nonlocal $count
                $count += $v % $M
                return $count > $T

            $kept = [$v for $v in $xs if $COND]
            return $kept + [$count]
    """,
    knobs=lambda r, p: {
        "M": r.randint(3, 5),
        "T": r.randint(4, 9),
        "G": r.randint(5, 9),
        "COND": "$v > $G or not $h($v)",
    },
    args=lambda r, p, k: [ints(r, r.randint(5, 8), 0, 12)],
    mutations=lambda k: {
        "eager_call": {"COND": "not $h($v) or $v > $G"},
        "and_not_or": {"COND": "$v > $G and not $h($v)"},
    },
)

blueprint(
    name="D4_any_all_side_effects",
    family="D",
    roles=("xs", "log", "v", "hit", "ok"),
    helper="h",
    doc="any() and all() over generators whose predicate logs every call; short-circuiting decides the log",
    template="""
        def f($xs):
            $log = []

            def $h($v):
                $log.append($v$LOP)
                return $v % $M == $R

            $hit = $ANY
            $ok = $ALL
            return $log[:$S] + [len($log)]
    """,
    knobs=lambda r, p: {
        "LOP": r.choice(["", " * 2", " + 1"]),
        "M": (m := r.randint(2, 4)),
        "R": r.randrange(m),
        "ANY": "any($h($v) for $v in $xs)",
        "ALL": "all($h($v) for $v in $xs[::-1])",
        "S": r.randint(4, 6),
    },
    args=lambda r, p, k: [ints(r, r.randint(4, 7), 0, 12)],
    mutations=lambda k: {
        "any_over_list": {"ANY": "any([$h($v) for $v in $xs])"},
        "all_over_list": {"ALL": "all([$h($v) for $v in $xs[::-1]])"},
    },
)

blueprint(
    name="D5_late_binding",
    family="D",
    roles=("xs", "k", "fs", "i", "v", "y", "g", "j"),
    doc="lambdas made in a loop read the enclosing variables when called, after the loop rebinds them",
    template="""
        def f($xs, $k):
            $fs = []
            for $i, $v in enumerate($xs):
                $fs.append(lambda $y$BIND: $y * $i + $v)
            $REBIND
            return $RET
    """,
    knobs=lambda r, p: {
        "BIND": "",
        "REBIND": "$v = $C",
        "C": r.randint(10, 20),
        "RET": r.choice(["[$g($j) for $j, $g in enumerate($fs)]", "[$g($k + $j) for $j, $g in enumerate($fs)]"]),
    },
    args=lambda r, p, k: [ints(r, r.randint(3, 5), 0, 9), r.randint(1, 4)],
    mutations=lambda k: {"early_bind": {"BIND": ", $i=$i, $v=$v"}, "no_rebind": {"REBIND": "pass"}},
)

blueprint(
    name="D6_helper_dict_tuple",
    family="D",
    roles=("hd", "key", "old", "ws", "d", "sc", "w", "a", "b"),
    helper="h",
    doc="a helper that updates the caller's dict and returns the old and new values as a tuple",
    template="""
        def $h($hd, $key):
            $old = $hd.get($key, $D0)
            $hd[$key] = $old + len($key)
            return $old, $hd[$key]

        def f($ws):
            $d = {}
            $sc = 0
            for $w in $ws:
                $UNPACK = $h($ARG, $w[:$P])
                $sc += $b - $MUL * $a
            return $RET
    """,
    knobs=lambda r, p: {
        "D0": r.randint(0, 2),
        "ARG": "$d",
        "UNPACK": "$a, $b",
        "P": r.randint(1, 2),
        "MUL": r.randint(1, 3),
        "RET": r.choice(["[$sc, len($d)]", "($sc, sum($d.values()))"]),
    },
    args=lambda r, p, k: [[r.choice(p.words) for _ in range(r.randint(4, 7))]],
    mutations=lambda k: {"copy_arg": {"ARG": "dict($d)"}, "swap_unpack": {"UNPACK": "$b, $a"}},
)

blueprint(
    name="D7_helper_slice_reverse",
    family="D",
    roles=("ys", "i", "xs", "start"),
    helper="h",
    doc="a helper reverses a window of the caller's list in place and returns the next cursor",
    template="""
        def $h($ys, $i):
            $ys[$i:$i + $W] = $REV
            return ($ys[$i] + $i) % len($ys)

        def f($xs, $start):
            $i = $start
            for _ in range($N):
                $i = $h($ARG, $i)
            return $xs + [$i]
    """,
    knobs=lambda r, p: {"W": r.randint(2, 3), "REV": "$ys[$i:$i + $W][::-1]", "N": r.randint(3, 5), "ARG": "$xs"},
    args=lambda r, p, k: [ints(r, (n := r.randint(4, 6)), 0, 9), r.randint(0, n - 1)],
    mutations=lambda k: {"copy_arg": {"ARG": "$xs[:]"}, "no_reverse": {"REV": "$ys[$i:$i + $W]"}},
)

blueprint(
    name="D8_memo_shared_lists",
    family="D",
    roles=("k", "cache", "xs", "v"),
    helper="h",
    doc="a memo dict held in a default argument hands out its stored lists, which the caller appends to",
    template="""
        def $h($k, $cache=$DEF):
            $FRESH
            if $k not in $cache:
                $cache[$k] = [$k]
            return $cache[$k]$COPY

        def f($xs):
            for $v in $xs:
                $h($v % $M).append($v)
            return $h($Q) + [len($h($Q2))]
    """,
    knobs=lambda r, p: {
        "DEF": "{}",
        "FRESH": "pass",
        "COPY": "",
        "M": (m := r.randint(2, 4)),
        "Q": (qs := r.sample(range(m), 2))[0],
        "Q2": qs[1],
    },
    args=lambda r, p, k: [ints(r, r.randint(4, 6), 0, 12)],
    mutations=lambda k: {
        "return_copy": {"COPY": "[:]"},
        "fresh_cache": {"DEF": "None", "FRESH": "$cache = {} if $cache is None else $cache"},
    },
)

BLUEPRINT_BY_NAME = {bp.name: bp for bp in BLUEPRINTS}
assert len(BLUEPRINT_BY_NAME) == len(BLUEPRINTS) == 32
assert Counter(bp.family for bp in BLUEPRINTS) == dict.fromkeys(FAMILIES, 8)

# Per family: four blueprints for train, one each for pilot_a, pilot_b, val and sealed, in this order of a seeded shuffle.
SPLIT_SHARES = (("train", 4), ("pilot_a", 1), ("pilot_b", 1), ("val", 1), ("sealed", 1))


def split_blueprints(seed: int = 0) -> dict[str, dict[str, list[str]]]:
    """``{split: {family: [blueprint names]}}``, disjoint, fixed before any item is generated."""
    out: dict[str, dict[str, list[str]]] = {s: {} for s in SPLITS}
    for fam in FAMILIES:
        names = sorted(bp.name for bp in BLUEPRINTS if bp.family == fam)
        rng_for("blueprint-split", seed, fam).shuffle(names)
        i = 0
        for split, n in SPLIT_SHARES:
            out[split][fam] = names[i : i + n]
            i += n
    return out


# =====================================================================================================================
# static check and bounded execution

SAFE_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "int",
    "len",
    "list",
    "max",
    "min",
    "range",
    "reversed",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "True",
    "False",
    "None",
    "isinstance",
    "ValueError",
    "IndexError",
    "KeyError",
    "Exception",
)
_FORBIDDEN_NAMES = {
    "eval",
    "exec",
    "compile",
    "open",
    "__import__",
    "globals",
    "locals",
    "vars",
    "getattr",
    "setattr",
    "delattr",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "memoryview",
    "object",
    "type",
    "super",
    "classmethod",
    "staticmethod",
    "property",
    "dir",
    "id",
    "hash",
    "print",
}


def check_source(src: str, *, allow_imports: bool = False) -> None:
    """Refuse imports (unless ``allow_imports``), dunder names or attributes, and the dangerous builtins."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not allow_imports:
            raise ValueError("import")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"private attribute {node.attr}")
        if isinstance(node, ast.Name) and (node.id in _FORBIDDEN_NAMES or node.id.startswith("__")):
            raise ValueError(f"forbidden name {node.id}")
        refused = (ast.Global, ast.ClassDef, ast.AsyncFunctionDef, ast.Await, ast.With, ast.Try)
        if isinstance(node, refused) and not allow_imports:
            raise ValueError(type(node).__name__)


_CRUX_ALLOWED_MODULES = {
    "math",
    "string",
    "re",
    "collections",
    "itertools",
    "functools",
    "operator",
    "copy",
    "heapq",
    "bisect",
    "textwrap",
    "unicodedata",
    "fractions",
    "decimal",
    "statistics",
}
_CRUX_BLOCKED_BUILTINS = {
    "open",
    "input",
    "breakpoint",
    "exit",
    "quit",
    "help",
    "compile",
    "exec",
    "eval",
    "memoryview",
    "globals",
    "locals",
    "vars",
}


def _builtins_for(mode: str) -> dict:
    if mode == "strict":
        return {n: getattr(_builtins, n) for n in SAFE_BUILTIN_NAMES}
    table = {n: getattr(_builtins, n) for n in dir(_builtins) if n not in _CRUX_BLOCKED_BUILTINS}

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name.split(".")[0] not in _CRUX_ALLOWED_MODULES:
            raise ImportError(f"import of {name} refused")
        return __import__(name, globals, locals, fromlist, level)

    table["__import__"] = guarded_import
    table["print"] = lambda *a, **k: None
    return table


def _exec_call(src: str, call: str, mode: str):
    ns = {"__builtins__": _builtins_for(mode), "__name__": "pyexec"}
    exec(compile(src, "<pyexec>", "exec"), ns)
    return eval(compile(call, "<call>", "eval"), ns)


def _worker_main(conn, mode: str, mem_mb: int) -> None:  # pragma: no cover - runs in the child process
    # macOS refuses RLIMIT_AS; the wall clock still bounds the run there
    with contextlib.suppress(Exception):
        limit = mem_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    sys.setrecursionlimit(400)
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg is None:
            return
        src, call = msg
        try:
            out = _exec_call(src, call, mode)
            try:
                conn.send(("ok", out, ""))
            except Exception as e:  # noqa: BLE001
                conn.send(("error", None, f"unpicklable result: {type(e).__name__}"))
        except BaseException as e:  # noqa: BLE001 - every failure of the program is a result
            conn.send(("error", None, f"{type(e).__name__}: {str(e)[:200]}"))


@dataclasses.dataclass
class ExecResult:
    status: str  # ok | error | timeout | rejected
    value: Any = None
    detail: str = ""

    def key(self) -> str:
        """What two runs are compared on: the value's typed repr, or the failure kind."""
        if self.status == "ok":
            return "ok:" + typed_repr(self.value)
        return self.status + ":" + self.detail.split(":")[0]


class SafeExecutor:
    """One long-lived worker process (``fork`` on Linux, ``spawn`` elsewhere) running each program with a restricted
    ``__builtins__``, a low recursion limit, an address-space cap where the OS allows one, and a wall-clock timeout per
    call (the worker is killed and replaced on a timeout).

    ``mode="strict"`` (generated items): only ``SAFE_BUILTIN_NAMES``, and ``check_source`` must pass first.
    ``mode="crux"`` (CRUXEval): all builtins except I/O / code-loading ones, imports limited to pure stdlib modules."""

    def __init__(self, mode: str = "strict", timeout_s: float = 2.0, mem_mb: int = 2048):
        self.mode, self.timeout_s, self.mem_mb = mode, timeout_s, mem_mb
        method = "fork" if sys.platform.startswith("linux") else "spawn"
        self.ctx = mp.get_context(method)
        self.proc = None
        self.conn = None
        self.calls = 0
        self.restarts = 0

    def _start(self) -> None:
        parent, child = self.ctx.Pipe()
        self.proc = self.ctx.Process(target=_worker_main, args=(child, self.mode, self.mem_mb), daemon=True)
        self.proc.start()
        child.close()
        self.conn = parent

    def _kill(self) -> None:
        if self.proc is not None:
            self.proc.kill()
            self.proc.join(5)
        self.proc, self.conn = None, None

    def run(self, src: str, call: str) -> ExecResult:
        if self.mode == "strict":
            try:
                check_source(src)
                check_source(call)
            except (ValueError, SyntaxError) as e:
                return ExecResult("rejected", None, f"static: {e}")
        if self.proc is None or not self.proc.is_alive():
            self._start()
        self.calls += 1
        try:
            self.conn.send((src, call))
            if not self.conn.poll(self.timeout_s):
                self._kill()
                self.restarts += 1
                return ExecResult("timeout", None, f"timeout: > {self.timeout_s}s")
            status, value, detail = self.conn.recv()
        except (EOFError, BrokenPipeError, ConnectionResetError, OSError) as e:
            self._kill()
            self.restarts += 1
            return ExecResult("error", None, f"WorkerDied: {type(e).__name__}")
        return ExecResult(status, value, detail)

    def close(self) -> None:
        if self.conn is not None:
            with contextlib.suppress(Exception):
                self.conn.send(None)
        if self.proc is not None:
            self.proc.join(2)
            if self.proc.is_alive():
                self.proc.kill()
        self.proc, self.conn = None, None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# =====================================================================================================================
# exact typed equality and the grader


def strict_equal(a: Any, b: Any) -> bool:
    """Equal values of identical types, recursively: ``True != 1``, ``1.0 != 1``, ``(1,) != [1]``; NaN equals NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(strict_equal(x, y) for x, y in zip(a, b, strict=False))
    if isinstance(a, (dict, set, frozenset)):
        # unordered: equal as multisets of typed reprs (members, or key/value pairs)
        members = (lambda d: d.items()) if isinstance(a, dict) else (lambda s: s)
        return len(a) == len(b) and sorted(map(typed_repr, members(a))) == sorted(map(typed_repr, members(b)))
    return a == b


def typed_repr(x: Any) -> str:
    """A repr that also separates ``1`` from ``True`` inside containers and is stable for sets."""
    if isinstance(x, (set, frozenset)):
        return f"{type(x).__name__}{{{', '.join(sorted(typed_repr(v) for v in x))}}}"
    if isinstance(x, (list, tuple)):
        inner = ", ".join(typed_repr(v) for v in x)
        return f"[{inner}]" if isinstance(x, list) else f"({inner}{',' if len(x) == 1 else ''})"
    if isinstance(x, dict):
        return "{" + ", ".join(f"{typed_repr(k)}: {typed_repr(v)}" for k, v in x.items()) + "}"
    if isinstance(x, bool) or x is None:
        return repr(x)
    return f"{type(x).__name__}:{x!r}"


_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n?(.*?)(?:```|$)", re.S)
_PREFIX = re.compile(
    r"^\s*(?:\*\*)?(?:the\s+)?(?:final\s+)?(?:answer|output|result|return(?:ed)?\s+value|returns?|value)(?:\*\*)?"
    r"\s*(?:is)?\s*[:=]?\s*(?:\*\*)?\s*",
    re.I,
)
_ASSIGN = re.compile(r"^\s*(?:result|out|output|ans|answer)\s*=\s*", re.I)
_ASSERT = re.compile(r"^\s*assert\s+.*?==\s*", re.S)
_CALL_EQ = re.compile(r"^\s*`?f\(.*?\)`?\s*(?:==|returns?|->|=>|:)\s*", re.S)


def _candidates(text: str) -> list[str]:
    t = text.strip()
    fence = _FENCE.search(t)
    if fence:
        t = fence.group(1).strip()
    outs = []
    for cand in (t, *[line.strip() for line in t.splitlines() if line.strip()][:1]):
        c = cand
        for pat in (_ASSERT, _CALL_EQ, _ASSIGN, _PREFIX):
            c = pat.sub("", c, count=1).strip()
        if len(c) >= 2 and c[0] == c[-1] == "`":
            c = c.strip("`").strip()
        outs.append(c)
        if c.endswith("."):
            outs.append(c[:-1].rstrip())
    seen, uniq = set(), []
    for c in outs:
        if c and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def parse_literal(text: str) -> tuple[bool, Any]:
    """``(parseable, value)`` from raw model output: the first candidate that ``ast.literal_eval`` accepts."""
    for cand in _candidates(text or ""):
        try:
            return True, ast.literal_eval(cand)
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            continue
    return False, None


def grade_pyexec(text: str, gold_repr: str, *, truncated: bool = False) -> dict:
    """Exact typed-literal grading. ``gold_repr`` is the gold value's Python literal (a ``repr``)."""
    gold = ast.literal_eval(gold_repr)
    ok, pred = parse_literal(text)
    correct = bool(ok and strict_equal(pred, gold))
    if not (text or "").strip():
        status = "empty"
    elif not ok:
        status = "unparseable"
    else:
        status = "correct" if correct else ("wrong_type" if type(pred) is not type(gold) else "wrong_value")
    return {
        "parseable": ok,
        "truncated": bool(truncated),
        "correct": correct,
        "status": status,
        "pred_repr": typed_repr(pred) if ok else None,
    }


# =====================================================================================================================
# items

ALLOWED_TOP = (int, str, list, tuple)


def answer_ok(value: Any, args: list) -> tuple[bool, str]:
    """Is ``value`` an acceptable answer: typed, short, flat, not trivial, not a copy of an argument."""
    if type(value) not in ALLOWED_TOP:
        return False, f"type:{type(value).__name__}"
    if isinstance(value, (list, tuple)):
        if not value:
            return False, "empty"
        if len(value) > MAX_ITEMS:
            return False, "too_many_items"
        if any(type(v) not in (int, str) for v in value):
            return False, "nested_or_bool"
    if isinstance(value, str) and not value:
        return False, "empty"
    if isinstance(value, int) and value in (-1, 0, 1):
        return False, "trivial_int"
    if len(repr(value)) > MAX_REPR:
        return False, "too_long"
    if any(strict_equal(value, a) for a in args):
        return False, "equals_argument"
    return True, ""


@dataclasses.dataclass
class Item:
    id: str
    split: str
    family: str
    blueprint: str
    code: str
    call: str
    answer: str  # repr of the gold value
    answer_type: str
    knobs: dict
    names: dict
    mutations: dict  # mutation name -> result key of the mutant
    item_hash: str
    structure_hash: str
    prompt: str

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


def prompt_for(code: str, call: str) -> str:
    return PROMPT.format(code=code.rstrip(), call=call)


def structure_hash(src: str) -> str:
    """sha of the AST with every identifier renamed by first occurrence and every constant replaced by its type: two
    functions share it only when they share the exact control-flow composition and operators."""
    tree = ast.parse(src)
    names: dict[str, str] = {}

    class Norm(ast.NodeTransformer):
        def _n(self, name: str) -> str:
            return names.setdefault(name, f"v{len(names)}")

        def visit_Name(self, node):
            if node.id in SAFE_BUILTIN_NAMES or node.id in FIXED_NAMES:
                return node
            return ast.copy_location(ast.Name(id=self._n(node.id), ctx=node.ctx), node)

        def visit_arg(self, node):
            node.arg = self._n(node.arg)
            return node

        def visit_FunctionDef(self, node):
            if node.name != "f":
                node.name = self._n(node.name)
            self.generic_visit(node)
            return node

        def visit_Nonlocal(self, node):
            node.names = [self._n(n) for n in node.names]
            return node

        def visit_Constant(self, node):
            return ast.copy_location(ast.Constant(value=type(node.value).__name__), node)

    return sha(ast.dump(Norm().visit(tree), annotate_fields=False))


def identifiers(src: str) -> set[str]:
    """Every identifier the program binds or reads, minus builtins and the fixed names (``f``, ``_``)."""
    out = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.arg):
            out.add(node.arg)
        elif isinstance(node, ast.FunctionDef):
            out.add(node.name)
        elif isinstance(node, ast.Nonlocal):
            out.update(node.names)
    return out - set(SAFE_BUILTIN_NAMES) - FIXED_NAMES


def draw_names(bp: Blueprint, r: random.Random, pools: Pools) -> dict[str, str]:
    picked = r.sample(pools.idents, len(bp.roles))
    names = dict(zip(bp.roles, picked, strict=False))
    if bp.helper:
        names[bp.helper] = r.choice(pools.helpers)
    return names


def try_instance(bp: Blueprint, r: random.Random, pools: Pools, ex: SafeExecutor, stats: Counter) -> Item | None:
    """One candidate item of ``bp``, or None (the reason is counted in ``stats``)."""
    knobs = bp.knobs(r, pools)
    args = bp.args(r, pools, knobs)
    names = draw_names(bp, r, pools)
    code = render(bp, knobs, names)
    call = call_text(args)
    if not 6 <= len(code.splitlines()) <= 16:
        stats["bug:line_count"] += 1
        return None
    res = ex.run(code, call)
    if res.status != "ok":
        stats[f"reject:{res.status}"] += 1
        return None
    ok, why = answer_ok(res.value, args)
    if not ok:
        stats[f"reject:{why}"] += 1
        return None
    # not constant in its arguments: two fresh argument draws must not both give the same answer
    same = 0
    for _ in range(2):
        alt = bp.args(r, pools, knobs)
        alt_res = ex.run(code, call_text(alt))
        same += alt_res.status == "ok" and strict_equal(alt_res.value, res.value)
    if same == 2:
        stats["reject:constant"] += 1
        return None
    # every key mutation must change the result
    mut_keys = {}
    for mut in bp.mutations(knobs):
        mcode = render(bp, knobs, names, mut)
        if mcode == code:
            stats["bug:mutation_noop_render"] += 1
            return None
        mres = ex.run(mcode, call)
        if mres.status == "rejected":
            stats["bug:mutant_rejected"] += 1
            return None
        if mres.key() == res.key():
            stats[f"reject:mutation_insensitive:{mut}"] += 1
            return None
        mut_keys[mut] = mres.key()
    answer = repr(res.value)
    if ast.literal_eval(answer) != res.value:
        stats["bug:repr_roundtrip"] += 1
        return None
    return Item(
        id="",
        split=pools.split,
        family=bp.family,
        blueprint=bp.name,
        code=code,
        call=call,
        answer=answer,
        answer_type=type(res.value).__name__,
        knobs={k: str(v) for k, v in knobs.items()},
        names=names,
        mutations=mut_keys,
        item_hash=sha(code + "\n" + call),
        structure_hash=structure_hash(code),
        prompt=prompt_for(code, call),
    )


def generate_split(
    split: str,
    per_family: int,
    seed: int,
    ex: SafeExecutor,
    plan: dict | None = None,
    stats: dict | None = None,
    max_attempts_per_item: int = 400,
) -> list[Item]:
    """``per_family`` items of each family, balanced over the family's blueprints for this split (round robin)."""
    plan = plan or split_blueprints(seed)
    pools = pools_for(split)
    items: list[Item] = []
    seen: set[str] = set()
    for fam in FAMILIES:
        bps = [BLUEPRINT_BY_NAME[n] for n in plan[split][fam]]
        for j in range(per_family):
            bp = bps[j % len(bps)]
            st = (stats if stats is not None else {}).setdefault(bp.name, Counter())
            for attempt in range(max_attempts_per_item):
                r = rng_for("item", seed, split, bp.name, j, attempt)
                it = try_instance(bp, r, pools, ex, st)
                if it is None:
                    continue
                if it.item_hash in seen:
                    st["reject:duplicate"] += 1
                    continue
                seen.add(it.item_hash)
                it.id = f"pyexec-{split}-{fam}-{j:04d}-{it.item_hash[:8]}"
                st["accepted"] += 1
                items.append(it)
                break
            else:
                raise RuntimeError(f"{bp.name}: no item after {max_attempts_per_item} attempts ({dict(st)})")
    return items


def reverify(item: Item | dict, ex: SafeExecutor) -> dict:
    """Re-run the gold program, the mutants and the grader on a stored item; every value in the result must be True."""
    d = item.to_json() if isinstance(item, Item) else item
    bp = BLUEPRINT_BY_NAME[d["blueprint"]]
    out = {}
    code = render(bp, d["knobs"], d["names"])
    out["render_matches"] = code == d["code"]
    out["prompt_matches"] = prompt_for(code, d["call"]) == d["prompt"]
    res = ex.run(d["code"], d["call"])
    out["gold_executes"] = res.status == "ok"
    out["gold_matches"] = res.status == "ok" and strict_equal(res.value, ast.literal_eval(d["answer"]))
    out["grader_accepts_gold"] = grade_pyexec(d["answer"], d["answer"])["correct"]
    out["mutations_change"] = all(
        ex.run(render(bp, d["knobs"], d["names"], m), d["call"]).key() != res.key() for m in bp.mutations(d["knobs"])
    )
    out["hash_matches"] = sha(d["code"] + "\n" + d["call"]) == d["item_hash"]
    return out


def overlap_report(splits: dict[str, list]) -> dict[str, int]:
    """Pairwise overlaps between splits of blueprints, identifiers, item hashes, structure hashes, code and prompts."""

    def field(x, f):
        return x[f] if isinstance(x, dict) else getattr(x, f)

    def values(items, f):
        if f == "identifiers":
            return set().union(*(identifiers(field(x, "code")) for x in items)) if items else set()
        return {field(x, f) for x in items}

    fields = ["blueprint", "item_hash", "structure_hash", "code", "prompt", "identifiers"]
    names = list(splits)
    out = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            for f in fields:
                out[f"{a}|{b}|{f}"] = len(values(splits[a], f) & values(splits[b], f))
    return out


def to_train_row(item: Item) -> dict:
    """Halo SFT row: the prompt and the bare answer literal, no reasoning."""
    return {
        "id": item.id,
        "messages": [{"role": "user", "content": item.prompt}, {"role": "assistant", "content": item.answer}],
        "reasoning_effort": "none",
        "family": item.family,
        "blueprint": item.blueprint,
        "answer": item.answer,
    }


def to_eval_row(item: Item) -> dict:
    d = item.to_json()
    d["messages"] = [{"role": "user", "content": item.prompt}]
    return d


def item_from_json(d: dict) -> Item:
    return Item(**{f.name: d[f.name] for f in dataclasses.fields(Item)})


def check_pools() -> None:
    """Every pool is disjoint across splits and holds no keyword or builtin name."""
    for pools in (IDENT_POOLS, HELPER_POOLS, WORD_POOLS):
        seen: dict[str, str] = {}
        for split, words in pools.items():
            assert len(set(words)) == len(words), split
            for w in words:
                assert w not in seen, f"{w} in {seen.get(w)} and {split}"
                seen[w] = split
    for split in SPLITS:
        for w in IDENT_POOLS[split] + HELPER_POOLS[split]:
            assert w.isidentifier() and not keyword.iskeyword(w) and not keyword.issoftkeyword(w), w
            assert not hasattr(_builtins, w), w
    roles = max(len(bp.roles) for bp in BLUEPRINTS)
    assert all(len(IDENT_POOLS[s]) >= roles for s in SPLITS)


def summary_counts(items: list) -> dict:
    def field(x, f):
        return x[f] if isinstance(x, dict) else getattr(x, f)

    return {
        "n": len(items),
        "per_family": dict(sorted(Counter(field(x, "family") for x in items).items())),
        "per_blueprint": dict(sorted(Counter(field(x, "blueprint") for x in items).items())),
        "answer_types": dict(sorted(Counter(field(x, "answer_type") for x in items).items())),
    }


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)
