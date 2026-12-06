"""Greedy self-speculative decoding core for the Elastic-Loop harness (router v2, option A): a cheap draft (Inkling-2-Mini
with the 1-loop LoRA merged, 1 pass) proposes up to K tokens; stock 3-loop Mini (pristine weights) verifies them in ONE
forward of width K + 1 and keeps the longest matching prefix plus its own next token. Every emitted token is the
verifier's argmax at its position, so the output is stock Mini's serial greedy output, except where block and serial
bf16 numerics break a near-tie.

The decode loop (:func:`spec_decode`) is model-free: it drives a backend (``SpecBackend`` below; the harness's
``RunnerSpecBackend`` on the GPU, a toy model in tests/cpu/test_specdec.py) that holds the two KV caches and the
weight bank. Per round:

1. switch the bank to the draft (one switch);
2. the draft ingests its pending tokens (prompt + first token on the first round: the draft prefill) and proposes
   d_1..d_k by argmax, k <= K (``tau``: stop after the first proposal whose top1 - top2 logit margin is < tau; that
   proposal is kept). The draft cache gains pending + d_1..d_{k-1};
3. switch back to the verifier (one switch: pristine weights, 3 passes);
4. the verifier runs one forward over [last emitted token, d_1..d_k] and takes the argmax t_0..t_k at every position;
   a = the matched prefix length (d_i == t_{i-1}); emitted = d_1..d_a + t_a (the correction, or the bonus token when
   a == k);
5. rollback: the verifier crops k - a (it keeps the last emitted token's predecessor inputs, never the last emitted
   token itself); the draft crops k - 1 - a when a < k (pending = [t_a]) and nothing on full acceptance (pending =
   [d_k, bonus]: it never ingested its own last proposal). Both caches are cropped after EVERY round, also by 0: a
   cache that records its past for rollback (sliding-window and short-conv layers) shrinks back to its working size
   only in ``crop``;
6. emit token by token, applying the item's stop rule and the max_new cap after each one (an accepted block is cut at
   the first stop / at the cap).

Prompt-lookup rounds (``spec<DRAFT>:K[:tau]:look<MIN_N>x<L>``, :class:`Lookup`): at a round start where the last n
tokens of prompt + output (n = 4 .. MIN_N, largest first) occurred earlier, the round skips steps 1-3: it verifies the
up to L tokens that followed the most recent earlier occurrence (zero draft cost) and the draft cache stays put; the
next draft round's first forward catches the draft up on every committed token it has not seen (step 2's pending
tokens, chunked once its cache exists). Same verify, accept and emit rule, so the output is still the verifier's.

k never exceeds ``max_new - len(tokens) - 1``, so a round never emits past the cap (a round with k = 0 is a plain
verifier step). The bank is put back to the verifier (pristine, 3 passes) when decoding ends, also on an exception.

Timing is fair to the serial arm by construction: one sync and the clock start before the verifier switch and the
prefill, one sync and the clock stop after the last token's stop check (``greedy_one``'s boundaries), with nothing
else synchronized or scanned in between unless ``diagnostics=True`` (untimed passes: per-phase splits and non-finite
counts).
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

# bump when the decode loop, its stats or its timing spans change meaning (v2: outer timer only, diagnostics opt-in;
# v3: optional prompt-lookup rounds and a per-arm token cap; a plain spec<DRAFT>:K[:tau] arm decodes exactly as in v2)
SPEC_PROTOCOL = "specdec-v3"
SPEC_ARM_RE = re.compile(
    r"^spec([A-Za-z0-9_.-]+):(\d+)"  # DRAFT, K
    r"(?::([0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))?"  # :tau
    r"(?::look(\d+)(?:-(\d+))?x(\d+))?"  # :look<MIN_N>[-<MAX_N>]x<L>
    r"(?:@(\d+))?$"  # @CAP
)
MAX_K = 32
LOOKUP_MAX_N = 4  # the largest n-gram a lookup tries (the offline simulation's rule: n = 4, 3, 2)
MAX_LOOKUP_N = 8
MAX_ARM_CAP = 32768
# the draft's catch-up after lookup rounds: once its cache has started, the committed tokens it has not ingested go in
# forwards of at most this many tokens (well inside the 1,024 sliding window); the draft's very first forward (no
# past, no past recording yet: the prompt prefill's regime) takes all of them at once
CATCHUP_CHUNK = 256


@dataclass(frozen=True)
class Lookup:
    """Prompt-lookup (n-gram) drafting: at each round start, over prompt + committed output, for n = max_n .. min_n
    (largest first) find the MOST RECENT earlier occurrence of the last n tokens (ending strictly before the current
    end); a hit proposes the up to ``L`` tokens that followed it (never past the current end)."""

    min_n: int = 2
    L: int = 15
    max_n: int = LOOKUP_MAX_N

    @property
    def tag(self) -> str:
        return f"look{self.min_n}" + ("" if self.max_n == LOOKUP_MAX_N else f"-{self.max_n}") + f"x{self.L}"


@dataclass(frozen=True)
class SpecArm:
    """``spec<DRAFT>:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP]``: DRAFT is a ``--models`` adapter name drafted at
    ``draft_passes`` (1) passes over the pristine 3-pass verifier. ``look...``: a round whose context has an n-gram
    match is a lookup round (zero-cost proposals, see :class:`Lookup`; MAX_N defaults to 4), every other round a draft
    round. ``@CAP``: this arm's max_new_tokens (overrides the run's cap for this arm only)."""

    draft: str
    k: int
    tau: float | None = None
    draft_passes: int = 1
    verify_passes: int = 3
    lookup: Lookup | None = None
    max_new: int | None = None

    @property
    def arm(self) -> str:
        return (f"spec{self.draft}:{self.k}" + ("" if self.tau is None else f":{self.tau:g}")
                + ("" if self.lookup is None else f":{self.lookup.tag}")
                + ("" if self.max_new is None else f"@{self.max_new}"))  # fmt: skip

    @property
    def model(self) -> str:
        return f"spec{self.draft}"

    def cap(self, default: int) -> int:
        """The arm's max_new_tokens: its ``@CAP`` when given, else the run's ``default``."""
        return default if self.max_new is None else self.max_new


def parse_spec_arm(part: str) -> SpecArm | None:
    """A ``spec<DRAFT>:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP]`` arm, or ``None`` when ``part`` is not one (a static
    ``MODEL:PASSES`` arm)."""
    part = part.strip()
    if not part.startswith("spec"):
        return None
    m = SPEC_ARM_RE.match(part)
    if m is None:
        raise ValueError(f"bad speculative arm {part!r} (spec<DRAFT>:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP])")
    k = int(m.group(2))
    if not 1 <= k <= MAX_K:
        raise ValueError(f"{part}: K must be in 1..{MAX_K}")
    tau = None if m.group(3) is None else float(m.group(3))
    if tau is not None and not (math.isfinite(tau) and tau >= 0):
        raise ValueError(f"{part}: tau must be a finite number >= 0")
    lookup = None
    if m.group(4) is not None:
        lo = int(m.group(4))
        hi = LOOKUP_MAX_N if m.group(5) is None else int(m.group(5))
        L = int(m.group(6))
        if not 1 <= lo <= hi <= MAX_LOOKUP_N:
            raise ValueError(f"{part}: lookup n-grams need 1 <= MIN_N <= MAX_N <= {MAX_LOOKUP_N}")
        if not 1 <= L <= MAX_K:
            raise ValueError(f"{part}: lookup L must be in 1..{MAX_K}")
        lookup = Lookup(lo, L, hi)
    cap = None if m.group(7) is None else int(m.group(7))
    if cap is not None and not 1 <= cap <= MAX_ARM_CAP:
        raise ValueError(f"{part}: @CAP must be in 1..{MAX_ARM_CAP}")
    return SpecArm(m.group(1), k, tau, lookup=lookup, max_new=cap)


def split_arms(spec: str) -> tuple[str, list[SpecArm]]:
    """``--arms`` -> (the static arms' comma list, unchanged, in order; the speculative arms)."""
    static, spec_arms = [], []
    for part in spec.split(","):
        if not part.strip():
            continue
        sa = parse_spec_arm(part)
        if sa is None:
            static.append(part)
        else:
            if any(x.arm == sa.arm for x in spec_arms):
                raise ValueError(f"speculative arm {sa.arm} given twice")
            spec_arms.append(sa)
    return ",".join(static), spec_arms


class NgramIndex:
    """The lookup rule of :class:`Lookup` with an incremental index: per n, a dict n-gram -> the exclusive end of its
    most recent occurrence. Each :meth:`propose` first indexes the n-grams ending at the positions added since the
    last call (those ending strictly before the current end), so the total work is O(len(context) * n-gram sizes)."""

    def __init__(self, lookup: Lookup, context=()):
        self.lk = lookup
        self.ns = list(range(lookup.max_n, lookup.min_n - 1, -1))
        self.maps: dict[int, dict[tuple, int]] = {n: {} for n in self.ns}
        self.ctx: list[int] = list(context)
        self.upto = 0  # n-grams with exclusive end e in 1..upto are indexed

    def extend(self, toks) -> None:
        self.ctx.extend(toks)

    def propose(self) -> tuple[list[int], int]:
        """``(proposals, n)`` of the rule at the current end (``([], 0)``: no match)."""
        ctx, c = self.ctx, len(self.ctx)
        for e in range(self.upto + 1, c):
            for n in self.ns:
                if e >= n:
                    self.maps[n][tuple(ctx[e - n : e])] = e
        self.upto = max(self.upto, c - 1)
        for n in self.ns:
            if c >= n:
                e = self.maps[n].get(tuple(ctx[c - n : c]))
                if e is not None:
                    return ctx[e : e + min(self.lk.L, c - e)], n
        return [], 0


def lookup_reference(ctx: list[int], lookup: Lookup) -> tuple[list[int], int]:
    """Brute force of :meth:`NgramIndex.propose` (tests)."""
    c = len(ctx)
    for n in range(lookup.max_n, lookup.min_n - 1, -1):
        if c < n:
            continue
        for e in range(c - 1, n - 1, -1):
            if ctx[e - n : e] == ctx[c - n : c]:
                return ctx[e : e + min(lookup.L, c - e)], n
    return [], 0


class SpecBackend(Protocol):
    """What :func:`spec_decode` needs. Logits are torch tensors; ``draft_forward`` / ``verify_forward`` append their
    tokens to the draft / verifier cache. The first ``draft_forward`` of an item starts the draft cache."""

    def use_draft(self) -> None: ...
    def use_verifier(self) -> None: ...
    def verifier_prefill(self, ids: list[int]): ...  # -> logits [V] of the last prompt position
    def draft_forward(self, tokens: list[int]): ...  # -> logits [V] of the last input position
    def verify_forward(self, tokens: list[int]): ...  # -> logits [len(tokens), V]
    def crop_draft(self, n: int) -> None: ...
    def crop_verifier(self, n: int) -> None: ...
    def sync(self) -> None: ...
    def reset(self) -> None: ...


def _top1_margin(logits) -> tuple[int, float]:
    import torch  # noqa: PLC0415

    top = torch.topk(logits.float(), 2)
    return int(top.indices[0]), float(top.values[0] - top.values[1])


def spec_decode(
    be: SpecBackend,
    prompt: list[int],
    *,
    k: int,
    max_new: int,
    done: Callable[[list[int]], bool],
    tau: float | None = None,
    override: Callable[[int, int, int, int], int] | None = None,
    hook: Callable[[dict], None] | None = None,
    plan: list[list[int]] | None = None,
    on_verify: Callable[[int, int, list[int], object], None] | None = None,
    diagnostics: bool = False,
    clock: Callable[[], float] = time.perf_counter,
    lookup: Lookup | None = None,
    plan_kinds: str | None = None,
    catchup_chunk: int | None = CATCHUP_CHUNK,
) -> dict:
    """Greedy speculative decoding of ``prompt``: ``{"tokens", "prefill_s", "total_s", "stats", "plan"}``.

    Timing (the same outer boundaries as ``greedy_one``): ONE ``be.sync()`` before the clock starts, before the verifier
    switch and the cache construction / prefill, and ONE after the last token and its stop check. Everything in between
    is timed: both prefills, every real bank switch, the draft and verify forwards and the rollbacks. ``prefill_s`` is
    read at the first token (its argmax is a host readback, so the prefill is complete; no extra sync). The final
    explicit verifier restore and cache release run after the clock stops (a no-op switch on a normal exit: every round
    ends on the verifier).

    ``diagnostics=False`` (the timed mode, the default): no per-phase sync, no non-finite scan; the stats hold only
    counters (rounds, accepted per round and its histogram, draft steps, verify widths, switches) and ``time_s =
    {"total"}``; ``nonfinite_logits`` is ``None`` (not measured). ``diagnostics=True`` (untimed passes only): a
    ``be.sync()`` at every phase boundary and a non-finite count of every draft / verifier logit block, so
    ``time_s`` splits into verify_prefill, draft_prefill, draft, verify, switch, rollback and host. The emitted tokens
    are the same in both modes.

    ``res["plan"]``: per round, the draft proposals the verifier saw (``[]`` for a plain verifier step). ``plan=``
    replays such a plan: round r proposes exactly ``plan[r]`` (the draft forwards still run, so every forward, switch
    and rollback has the original shape), which with the same ``max_new`` reproduces the original round boundaries.
    ``on_verify(round, before, proposals, logits)`` sees each verify forward's logits ``[len(proposals) + 1, V]``
    (row i decides token ``before + i``) before the rollback, and the prefill as round -1 (``[1, V]``, token 0); the
    divergence diagnostic captures the decision there.
    ``override(round, j, position, draft_token)`` may replace a draft proposal (forced accept / reject tests);
    ``hook(state)`` runs after every round's rollback with ``{"round", "tokens", "draft_pending", "accepted", "k",
    "before", "finished"}`` (``before``: tokens before the round).

    ``lookup`` (prompt-lookup drafting, :class:`Lookup`; ``None``: every round is a draft round, exactly as v2): at a
    round start with ``kmax > 0`` the rule runs over prompt + committed tokens; on a hit the round is a LOOKUP round:
    no bank switch (every round ends on the verifier), no draft forward, the hit's continuation (at most ``L`` tokens,
    whatever K, and never more than ``max_new - len(tokens) - 1``) is verified in one forward of width k + 1 exactly as draft proposals are, the verifier crops k - a, and
    the draft cache stays where it is: everything the round emits joins the draft's pending tokens. The next draft
    round ingests all pending tokens first (the catch-up): in ONE forward while the draft cache has not started (no
    past: the prefill regime), else in forwards of at most ``catchup_chunk`` tokens (``None``: one forward), the last
    of which yields d_1. ``res["kinds"]``: per round ``L`` (lookup), ``D`` (draft round) or ``V`` (a plain verifier
    step, k = 0); a replay (``plan=``) needs ``plan_kinds`` (that string) with ``lookup`` so the rounds keep their
    kinds. ``override`` also applies to lookup proposals. ``stats["lookup"]`` (lookup arms only): lookup rounds,
    proposed / accepted lookup tokens and their histogram, hits by n, draft rounds, catch-up rounds / tokens /
    forwards."""
    import torch  # noqa: PLC0415

    if k < 1 or max_new < 1:
        raise ValueError(f"k={k}, max_new={max_new}")
    if catchup_chunk is not None and catchup_chunk < 1:
        raise ValueError(f"catchup_chunk={catchup_chunk}")
    if plan is not None and lookup is not None and plan_kinds is None:
        raise ValueError("a lookup replay needs plan_kinds")
    T = dict.fromkeys(("verify_prefill", "draft_prefill", "draft", "verify", "switch", "rollback"), 0.0)

    def span(key, t_start):  # diagnostics only: a sync per phase boundary
        if not diagnostics:
            return t_start
        be.sync()
        now = clock()
        T[key] += now - t_start
        return now

    def tick():
        return clock() if diagnostics else 0.0

    bad: list = []

    def scan(x):
        if diagnostics:
            bad.append((~torch.isfinite(x)).sum())

    accepted, widths, draft_steps, switches, rounds_plan = [], [], 0, 0, []
    kinds: list[str] = []
    LS = {"rounds": 0, "proposed": 0, "accepted": 0, "accept_hist": [0] * (MAX_K + 1), "hits_by_n": {},
          "draft_rounds": 0, "plain_rounds": 0, "catchup_rounds": 0, "catchup_tokens": 0, "catchup_forwards": 0,
          "catchup_max": 0}  # fmt: skip
    be.sync()
    t0 = clock()
    try:
        t = tick()
        be.use_verifier()  # pristine weights at 3 passes (a no-op when resident)
        switches += 1
        t = span("switch", t)
        logits = be.verifier_prefill(list(prompt))
        scan(logits)
        toks = [int(logits.argmax())]  # a host readback: the prefill is complete here
        if on_verify is not None:  # "round -1": the prefill's last row decides token 0
            on_verify(-1, 0, [], logits.unsqueeze(0))
        t = span("verify_prefill", t)
        prefill_s = clock() - t0  # time to the first token, as greedy_one's prefill
        pending = list(prompt) + [toks[0]]  # draft inputs not in the draft cache yet
        draft_started = False
        index = None if lookup is None else NgramIndex(lookup, pending)
        lookup_pending = 0  # pending tokens committed by lookup / plain rounds since the last draft round
        rnd = 0
        while len(toks) < max_new and not done(toks):
            room = max_new - len(toks) - 1  # proposals the cap can still use
            kmax = min(k, room)
            is_look, hit = False, []
            if plan is None:
                n_draft = kmax
                if index is not None and room > 0:
                    hit, hit_n = index.propose()
                    if hit:  # a lookup block is bounded by L and the cap, not by K
                        is_look, n_draft = True, min(len(hit), room)
                        LS["hits_by_n"][hit_n] = LS["hits_by_n"].get(hit_n, 0) + 1
            else:
                if rnd >= len(plan):
                    raise RuntimeError(f"replay plan exhausted at round {rnd}")
                n_draft = len(plan[rnd])
                if lookup is not None:
                    is_look = plan_kinds[rnd] == "L"
                    hit = list(plan[rnd])
                lim = room if is_look else kmax
                if n_draft > lim or (n_draft == 0) != (lim == 0):
                    raise RuntimeError(f"replay plan round {rnd}: {n_draft} proposals, the cap allows {lim}")
            props: list[int] = []
            if is_look:  # on the verifier already (every round ends there): no switch, no draft forward
                for j in range(n_draft):
                    d = int(hit[j])
                    if override is not None:
                        d = int(override(rnd, j, len(toks) + j, d))
                    props.append(d)
            elif n_draft > 0:
                t = tick()
                be.use_draft()
                switches += 1
                t = span("switch", t)
                inp = pending
                if lookup is not None:  # the catch-up: pending beyond one forward's worth goes first, in chunks
                    if draft_started and catchup_chunk is not None and len(pending) > catchup_chunk:
                        chunks = [pending[i : i + catchup_chunk] for i in range(0, len(pending), catchup_chunk)]
                    else:
                        chunks = [pending]
                    for c_ in chunks[:-1]:
                        scan(be.draft_forward(c_))
                    inp = chunks[-1]
                    if lookup_pending:
                        LS["catchup_rounds"] += 1
                        LS["catchup_tokens"] += lookup_pending
                        LS["catchup_forwards"] += len(chunks)
                        LS["catchup_max"] = max(LS["catchup_max"], lookup_pending)
                    LS["draft_rounds"] += 1
                    lookup_pending = 0
                for j in range(n_draft):
                    dl = be.draft_forward(inp)
                    scan(dl)
                    margin = math.inf
                    if plan is not None:
                        d = int(plan[rnd][j])
                    elif tau is None:
                        d = int(dl.argmax())
                    else:
                        d, margin = _top1_margin(dl)
                    if override is not None:
                        d = int(override(rnd, j, len(toks) + j, d))
                    props.append(d)
                    if not draft_started:  # the first draft forward of the item: prompt + first token
                        draft_started = True
                        t = span("draft_prefill", t)
                    inp = [d]
                    if plan is None and tau is not None and margin < tau:
                        break
                draft_steps += len(props)
                t = span("draft", t)
                be.use_verifier()
                switches += 1
                t = span("switch", t)
            kk = len(props)
            t = tick()
            vl = be.verify_forward([toks[-1]] + props)
            scan(vl)
            target = vl.argmax(-1).tolist()
            if len(target) != kk + 1:
                raise RuntimeError(f"verify of width {kk + 1} returned {len(target)} positions")
            if on_verify is not None:
                on_verify(rnd, len(toks), list(props), vl)
            t = span("verify", t)
            a = 0
            while a < kk and props[a] == target[a]:
                a += 1
            emitted = props[:a] + [target[a]]
            be.crop_verifier(kk - a)
            if kk > 0 and not is_look:
                be.crop_draft(kk - 1 - a if a < kk else 0)
                pending = [target[a]] if a < kk else [props[-1], target[a]]
            else:  # a lookup round or a plain verifier step: the draft cache did not move
                pending = pending + emitted
                lookup_pending += len(emitted)
            span("rollback", t)
            accepted.append(a)
            widths.append(kk + 1)
            rounds_plan.append(props)
            kinds.append("L" if is_look else ("D" if kk > 0 else "V"))
            if is_look:
                LS["rounds"] += 1
                LS["proposed"] += kk
                LS["accepted"] += a
                LS["accept_hist"][a] += 1
            elif kk == 0:
                LS["plain_rounds"] += 1
            before = len(toks)
            for tok in emitted:
                toks.append(tok)
                if index is not None:
                    index.extend([tok])
                if done(toks) or len(toks) >= max_new:
                    break
            if hook is not None:  # finished: the caches are past the cut (decoding ends; they are never used again)
                hook({"round": rnd, "tokens": list(toks), "draft_pending": list(pending), "accepted": a, "k": kk,
                      "before": before, "finished": done(toks) or len(toks) >= max_new})  # fmt: skip
            rnd += 1
        be.sync()
        total_s = clock() - t0
    finally:
        be.use_verifier()  # explicit restore: pristine weights, 3 passes (outside the timer)
        be.reset()
    kmax_seen = max([k] + widths) if widths else k
    hist = [0] * (kmax_seen + 1)
    for a in accepted:
        hist[a] += 1
    whist = [0] * (kmax_seen + 2)
    for w in widths:
        whist[w] += 1
    if diagnostics:
        nonfinite = int(torch.stack([x.to(bad[0].device) for x in bad]).sum()) if bad else 0
        time_s = {**T, "host": max(0.0, total_s - sum(T.values())), "total": total_s}
    else:
        nonfinite, time_s = None, {"total": total_s}
    stats = {
        "protocol": SPEC_PROTOCOL,
        "diagnostics": diagnostics,
        "k": k,
        "tau": tau,
        "rounds": len(accepted),
        "accepted": accepted,  # per round: matched draft tokens (the round emitted accepted + 1, unless cut)
        "accept_hist": hist,  # rounds by accepted count 0..K
        "width_hist": whist,  # verify forwards by width (k + 1)
        "draft_steps": draft_steps,
        "verify_tokens": sum(widths),
        "mean_accepted": sum(accepted) / len(accepted) if accepted else 0.0,
        "tokens_per_round": (len(toks) - 1) / len(accepted) if accepted else 0.0,
        "verify_calls_per_token": (1 + len(accepted)) / len(toks),  # incl. the prefill forward
        "switches": switches,
        "nonfinite_logits": nonfinite,  # None in the timed mode (not measured)
        "time_s": time_s,
    }
    if lookup is not None:
        last = max((i for i, x in enumerate(LS["accept_hist"]) if x), default=0)
        LS["accept_hist"] = LS["accept_hist"][: last + 1]
        LS["hits_by_n"] = {str(n): c for n, c in sorted(LS["hits_by_n"].items(), reverse=True)}
        stats["lookup"] = {"min_n": lookup.min_n, "max_n": lookup.max_n, "L": lookup.L, "catchup_chunk": catchup_chunk,
                           **LS, "max_new": max_new}  # fmt: skip
    return {"tokens": toks, "prefill_s": prefill_s, "total_s": total_s, "stats": stats, "plan": rounds_plan,
            "kinds": "".join(kinds)}  # fmt: skip


def serial_greedy(forward_new, forward_step, prompt: list[int], max_new: int, done: Callable[[list[int]], bool]):
    """Reference serial greedy (``greedy_one``'s loop): ``forward_new(prompt)`` -> last logits; ``forward_step(tok)``
    -> next logits."""
    toks = [int(forward_new(list(prompt)).argmax())]
    while len(toks) < max_new and not done(toks):
        toks.append(int(forward_step(toks[-1]).argmax()))
    return toks


def first_divergence(ref: list[int], got: list[int]) -> int | None:
    """The first index where the two sequences differ (a length difference counts at the shorter length)."""
    n = min(len(ref), len(got))
    i = next((j for j in range(n) if ref[j] != got[j]), None)
    if i is None and len(ref) != len(got):
        i = n
    return i
