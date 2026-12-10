"""Drafter v4, lossy: confidence-gated skip + p1-verified prompt lookup + spec-bonus escalation (``skip_pld_bonus``,
the drafter-v4 plan's sections 2.1 / 2.2; the same policy as the research branch's offline replay ``hybrid_sim``) for
Inkling-2-Mini.

Two caches over one resident Mini (the GPU bank of ``inkling2_specdec``): the DRAFT (the p1 merged adapter at 1 pass,
24 cache layers) and the VERIFIER (pristine weights at 3 passes, 48 cache layers). Unlike the lossless v3 decoder
(``inkling2_specdec.spec_decode``), a token the draft is confident about is emitted WITHOUT the verifier; the verifier
runs only when the draft is unsure, and then also writes its deep KV for every token it has not seen yet.

Token zero: stock's prefill over the prompt (recording on, ``crop(0)``) emits y_0; then vcur = P, dcur = 0. Per
decision after that (S = prompt + emitted tokens, N = len(S), remaining = max_new - generated >= 1; margin m = top-1
minus top-2 logit of a draft row in float32, strict ``m < T`` is "unsure", as loopthink's TRUST arms):

1. PROMPT LOOKUP FIRST (``look<MIN_N>[-<MAX_N>]x<L>``, :class:`inkling2_specdec.Lookup`; only when remaining >= 2):
   proposals p_0..p_{L-1} with L <= remaining - 1 (the gated row's token always fits). ONE draft forward over
   [draft-owed tokens..., p_0..p_{L-1}] returns every row; row j predicts position N + j. a = the longest prefix with
   argmax(row_j) == p_j AND m(row_j) >= T. Emit p_0..p_{a-1} (a stop inside them at the e-th: crop L - e + 1, end).
   The draft crops L - a. Row a is gated AT ONCE (also when a == L): m >= T emits its argmax unverified (a confident
   mismatch with p_a, or the token after the last proposal); m < T escalates with d = argmax(row a). Variant B
   (``:retry``, the replay's B): at a low-margin row after a partial prefix (0 < a < L) it first re-runs the lookup
   and pays one draft forward over the new proposals, which the stale row (m < T) rejects from the first, then
   escalates.
2. NO HIT: one serial draft step over the owed tokens. m >= T: emit d_t unverified. Else escalate.
3. ESCALATION: one verifier forward over [every token the verifier owes..., d_t] (chunks of <= ``chunk``; no d_t when
   one token remains), its final rows: emit v_t; when d_t == v_t and v_t did not stop, also the bonus v_{t+1} (the
   verifier keeps d_t); else crop d_t's slot.

Cache invariant. Each cache has an absolute consumed-token cursor (``dcur`` / ``vcur``: it holds exactly S[:cur]).
Every forward's input is S[cur:] (the owed committed tokens) followed by the tentative tokens, each exactly once; the
last emitted token is never in either cache at a branch end, except right after a lookup handoff (the draft has caught
up before the escalation). Cursors after each branch (``hook`` state ``branch``; N0 = len(S) at the branch start, N =
len(S) after):

* ``prefill``: N = P + 1, vcur = P, dcur = 0 (the draft not started);
* ``skip`` (serial): dcur = N - 1 (owes d_t), vcur unchanged;
* ``pld_row`` (a accepted, the row emitted): N = N0 + a + 1, dcur = N - 1, vcur unchanged;
* ``pld_stop`` (a stop at the e-th accepted proposal): N = N0 + e, dcur = N - 1, vcur unchanged;
* ``pld_handoff`` / ``serial_handoff`` (row / step below T): N = N0 + a / N0, dcur = N, vcur unchanged; then
* ``esc_match`` (bonus emitted): N = N_esc + 2, vcur = N - 1 (owes the bonus), dcur = N_esc (owes v_t, the bonus);
* ``esc_mismatch`` / ``esc_stop`` (v_t stops: its tentative slot is cropped too) / ``esc_last`` (no tentative):
  N = N_esc + 1, vcur = N - 1, dcur = N_esc.

A full bonus on the cap or an EOS bonus ends after ``esc_match`` with those cursors. Every cursor change is asserted
against the backend's own cache length when it reports one (``seq_len``). A cache's FIRST forward ingests committed
tokens only (one forward, the prefill regime: no past recording yet; the backend switches recording on after it);
tentatives go into a second forward. Every later forward is followed by a crop (also by 0: v3's contract, sliding-window
and short-conv layers that record their past shrink back to their working size only in ``crop``), and a multi-chunk
catch-up crops by 0 after every intermediate chunk made only of committed tokens.

Stopping: ``stop(toks)`` after every appended token (the harness's stop rule, plus loopthink's 7.5 runaway rule in the
pilot: ``loopthink_arms.step_stop`` with ``detect_token_loop`` and the cap min(3072, 2 L_stock + 256)); the decoder
also stops at ``max_new``.

Timing: one ``be.sync()`` and the clock start before the first bank switch and the prefill, one sync and the clock
stop after the last token's stop check (``greedy_one``'s and ``spec_decode``'s boundaries). The decision readbacks
(argmax, margin) are host syncs as in every greedy loop. The timed default scans nothing (``nonfinite_logits`` None:
not checked); ``scan_nonfinite=True`` (untimed diagnostics) counts non-finite values of every returned row and
splits ``time_s`` into prefill / draft / verify / switch / host with a sync at every forward boundary.

Model-free: :func:`skip_pld_decode` drives a backend (:class:`RunnerSkipBackend` on the resident Mini; the tiny real
Inkling2Loop in tests/cpu/test_skippld_tiny.py and tests/cpu/test_skippld_bridge_tiny.py).
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import inkling2_specdec as SD

SKIP_PROTOCOL = "skippld-v2"  # v2: token zero from stock's prefill, row a gated at once (hybrid_sim's policy)
SKIP_ARM_RE = re.compile(
    r"^skippld([A-Za-z0-9_.-]*):"  # DRAFT (default p1)
    r"([-+]?(?:inf|[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))"  # T
    r"(?::look(\d+)(?:-(\d+))?x(\d+))?"  # :look<MIN_N>[-<MAX_N>]x<L>
    r"(:retry)?"  # variant B
    r"(?:@(\d+))?$"  # @CAP
)
DEFAULT_DRAFT = "p1"
CHUNK = 256  # the verifier's (and draft's) later forwards: at most this many tokens each (well inside the 1,024 window)


@dataclass(frozen=True)
class SkipArm:
    """``skippld[<DRAFT>]:<T>[:look<MIN_N>[-<MAX_N>]x<L>][:retry][@CAP]``: DRAFT a ``--models`` adapter (default p1) at
    ``draft_passes`` (1) passes, the verifier pristine at ``verify_passes`` (3). ``T``: the margin gate (strict
    ``m < T`` escalates; ``inf`` / ``-inf`` allowed: every token escalated / none). ``look``: p1-verified prompt
    lookup. ``:retry``: variant B. ``@CAP``: this arm's max_new_tokens."""

    T: float
    draft: str = DEFAULT_DRAFT
    lookup: SD.Lookup | None = None
    retry: bool = False
    max_new: int | None = None
    draft_passes: int = 1
    verify_passes: int = 3

    @property
    def arm(self) -> str:
        d = "" if self.draft == DEFAULT_DRAFT else self.draft
        return (f"skippld{d}:{self.T:g}" + ("" if self.lookup is None else f":{self.lookup.tag}")
                + (":retry" if self.retry else "") + ("" if self.max_new is None else f"@{self.max_new}"))  # fmt: skip

    @property
    def model(self) -> str:
        return f"skippld{self.draft}"

    def cap(self, default: int) -> int:
        return default if self.max_new is None else self.max_new


def parse_skip_arm(part: str) -> SkipArm | None:
    """A ``skippld...`` arm, or ``None`` when ``part`` is not one."""
    part = part.strip()
    if not part.startswith("skippld"):
        return None
    m = SKIP_ARM_RE.match(part)
    if m is None:
        raise ValueError(f"bad skip arm {part!r} (skippld[<DRAFT>]:<T>[:look<MIN_N>[-<MAX_N>]x<L>][:retry][@CAP])")
    T = float(m.group(2))
    if math.isnan(T):
        raise ValueError(f"{part}: T must be a number")
    lookup = None
    if m.group(5) is not None:
        lo = int(m.group(3))
        hi = SD.LOOKUP_MAX_N if m.group(4) is None else int(m.group(4))
        L = int(m.group(5))
        if not 1 <= lo <= hi <= SD.MAX_LOOKUP_N:
            raise ValueError(f"{part}: lookup n-grams need 1 <= MIN_N <= MAX_N <= {SD.MAX_LOOKUP_N}")
        if not 1 <= L <= SD.MAX_K:
            raise ValueError(f"{part}: lookup L must be in 1..{SD.MAX_K}")
        lookup = SD.Lookup(lo, L, hi)
    retry = m.group(6) is not None
    if retry and lookup is None:
        raise ValueError(f"{part}: :retry (variant B) needs a lookup")
    cap = None if m.group(7) is None else int(m.group(7))
    if cap is not None and not 1 <= cap <= SD.MAX_ARM_CAP:
        raise ValueError(f"{part}: @CAP must be in 1..{SD.MAX_ARM_CAP}")
    return SkipArm(T, m.group(1) or DEFAULT_DRAFT, lookup, retry, cap)


def _top2(row) -> tuple[int, float]:
    """(argmax, top-1 minus top-2 in float32): token identity from argmax, the margin from topk only (topk's order
    may differ from argmax's on an exact tie; loopthink's rule)."""
    import torch  # noqa: PLC0415

    vals = torch.topk(row.float(), 2).values
    return int(row.argmax()), float(vals[0] - vals[1])


class CursorError(AssertionError):
    pass


def skip_pld_decode(
    be,
    prompt: list[int],
    *,
    T: float,
    max_new: int,
    stop: Callable[[list[int]], tuple[str, dict | None] | None] | None = None,
    done: Callable[[list[int]], bool] | None = None,
    lookup: SD.Lookup | None = None,
    retry: bool = False,
    chunk: int | None = CHUNK,
    hook: Callable[[dict], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    scan_nonfinite: bool = False,
) -> dict:
    """Decode ``prompt`` under the skip + p1-PLD + spec-bonus policy (module docstring): ``{"tokens", "prefill_s",
    "total_s", "stats", "src"}``. ``src``: per emitted token ``0`` (stock's prefill), ``p`` (an accepted lookup
    proposal), ``r`` (the gated row after a lookup), ``s`` (a serial draft skip), ``v`` (an escalation's verifier
    token), ``b`` (the free bonus).

    Backend: ``use_draft()`` / ``use_verifier()`` (bank switches; called only on a change), ``forward(which, tokens,
    last)`` (``which`` "d" / "v"; appends ``tokens`` to that cache, the first call starts it and switches its past
    recording on afterwards; returns the logits of the last ``last`` input positions, ``[last, V]``), ``crop(which,
    n)``, optional ``seq_len(which)`` (the cache's consumed length, or None), ``sync()``, ``reset()``.

    ``stop(toks)`` -> (stop_reason, info) or None after each appended token (default: ``done`` -> "eos", then the cap
    -> "max_new_tokens"); the decoder also stops at ``max_new``. ``chunk``: the longest forward on a started cache
    (None: one forward). ``scan_nonfinite``: count non-finite logits of every returned row (a device-side sum per
    forward; untimed diagnostics only, the timed default leaves ``nonfinite_logits`` None = not checked)."""
    import torch  # noqa: PLC0415

    if max_new < 1:
        raise ValueError(f"max_new={max_new}")
    if chunk is not None and chunk < 2:
        raise ValueError(f"chunk={chunk} (>= 2: an escalation's final chunk returns two rows)")
    if retry and lookup is None:
        raise ValueError("variant B (retry) needs a lookup")
    if not prompt:
        raise ValueError("empty prompt")
    if stop is None:
        def stop(toks):  # noqa: E306
            if done is not None and done(toks):
                return "eos", None
            return ("max_new_tokens", None) if len(toks) >= max_new else None

    S: list[int] = list(prompt)
    toks: list[int] = []
    src: list[str] = []
    cur = {"d": 0, "v": 0}
    started = {"d": False, "v": False}
    live = [None]
    bad = [None]  # scan_nonfinite only: a device-side running count (read once, after the clock stops)
    phase = {"prefill": 0.0, "draft": 0.0, "verify": 0.0, "switch": 0.0}  # scan_nonfinite only: synced phase split
    st = {"skip_serial": 0, "skip_row": 0, "pld_accepted": 0, "verified": 0, "bonus": 0, "escalations": 0,
          "esc_match": 0, "esc_mismatch": 0, "esc_stop_at_v": 0, "esc_last_token": 0,
          "esc_reason": {"low_margin": 0, "pld_low_margin": 0}, "pld_rounds": 0, "pld_proposed": 0,
          "pld_accept_hist": [0] * (SD.MAX_K + 1), "pld_full": 0, "pld_retries": 0, "pld_retry_proposed": 0,
          "pld_hits_by_n": {}, "prefill_forwards": 0, "draft_forwards": 0, "draft_tokens": 0, "verify_forwards": 0,
          "verify_tokens": 0, "intermediate_crops": 0, "esc_width_hist": {}, "switches": 0}  # fmt: skip
    stop_info: dict = {"reason": None, "info": None}
    index = None  # the lookup index over the prompt: built inside the timer (as v3's spec_decode builds its own)

    def use(which):
        if live[0] != which:
            (be.use_draft if which == "d" else be.use_verifier)()
            live[0] = which
            st["switches"] += 1

    def check(which):
        sl = getattr(be, "seq_len", None)
        if sl is not None and started[which]:
            got = sl(which)
            if got is not None and got != cur[which]:
                raise CursorError(f"{which} cache holds {got} tokens, cursor says {cur[which]}")

    def fwd(which, tokens, last, key=None):
        key = key or ("draft" if which == "d" else "verify")
        if scan_nonfinite:  # untimed diagnostics: a sync at each boundary splits switch / forward time
            be.sync()
            t = clock()
        use(which)
        if scan_nonfinite:
            be.sync()
            now = clock()
            phase["switch"] += now - t
            t = now
        rows = be.forward(which, list(tokens), last)
        if scan_nonfinite:
            be.sync()
            phase[key] += clock() - t
            nf = (~torch.isfinite(rows)).sum()
            bad[0] = nf if bad[0] is None else bad[0] + nf
        st[f"{key}_forwards"] += 1
        if key != "prefill":
            st[f"{key}_tokens"] += len(tokens)
        cur[which] += len(tokens)
        started[which] = True
        return rows

    def crop(which, n):
        be.crop(which, n)
        cur[which] -= n
        check(which)

    def ingest(which, tent):
        """Feed the owed committed tokens S[cur:] then ``tent`` into cache ``which``, each exactly once; the
        ``len(tent) + 1`` rows predicting positions len(S) + j (j = 0..len(tent)). The caller crops the tentatives
        (also by 0); every intermediate chunk made only of committed tokens is cropped by 0 here."""
        owed = S[cur[which] :]
        k = len(tent) + 1
        if not owed:
            raise CursorError(f"{which}: no owed tokens (the last emitted token is never ingested)")
        if not started[which]:  # the prefill regime: committed tokens only, one forward, no past recording yet
            rows = fwd(which, owed, 1)  # predicts tent[0] (or the next token)
            if tent:  # then the tentatives, recording on: row i predicts the token after tent[i]
                rows = torch.cat([rows, fwd(which, tent, len(tent))])
            else:
                crop(which, 0)
            return rows
        seq = owed + tent
        parts = [seq] if chunk is None else [seq[i : i + chunk] for i in range(0, len(seq), chunk)]
        rows, done_n = None, 0
        for i, part in enumerate(parts):
            r = fwd(which, part, min(k, len(part)))
            rows = r if rows is None else torch.cat([rows, r])[-k:]
            done_n += len(part)
            if i < len(parts) - 1 and done_n <= len(owed):  # wholly committed: release the recorded history
                crop(which, 0)
                st["intermediate_crops"] += 1
        return rows

    def emit(tok, kind) -> bool:
        toks.append(int(tok))
        S.append(int(tok))
        src.append(kind)
        if index is not None:
            index.extend([int(tok)])
        if len(toks) == 1:
            first[0] = clock() - t0
        hit = stop(toks)
        if hit is None and len(toks) >= max_new:
            hit = ("max_new_tokens", None)
        if hit is not None:
            stop_info.update(reason=hit[0], info=hit[1])
            return True
        return False

    def report(branch, n0, finished, **extra):
        check("d")
        check("v")
        if hook is not None:
            hook({"branch": branch, "n0": n0, "n": len(S), "tokens": list(toks), "dcur": cur["d"], "vcur": cur["v"],
                  "d_started": started["d"], "v_started": started["v"], "finished": finished, **extra})  # fmt: skip

    def margins(rows):  # two host readbacks per block, whatever its height
        am = rows.argmax(-1).tolist()
        top = torch.topk(rows.float(), 2, dim=-1).values
        return am, (top[:, 0] - top[:, 1]).tolist()

    def confident(m):
        return m >= T  # NaN: False (escalates)

    def escalate(d, reason) -> bool:
        """Verifier over [owed..., d] (no tentative when one token remains): emit v_t, and the bonus when d == v_t
        and v_t did not stop. Cursors after: vcur = len(S) - 1; the draft unchanged."""
        n0 = len(S)
        st["escalations"] += 1
        st["esc_reason"][reason] += 1
        tent = [d] if max_new - len(toks) >= 2 else []
        width = len(S) - cur["v"] + len(tent)
        st["esc_width_hist"][width] = st["esc_width_hist"].get(width, 0) + 1
        rows = ingest("v", tent)
        v = int(rows[0].argmax())
        st["verified"] += 1
        fin = emit(v, "v")
        if not tent:
            crop("v", 0)
            st["esc_last_token"] += 1
            report("esc_last", n0, fin, d=d, v=v)
            return fin
        if fin or v != d:
            crop("v", 1)
            st["esc_stop_at_v" if fin else "esc_mismatch"] += 1
            report("esc_stop" if fin else "esc_mismatch", n0, fin, d=d, v=v)
            return fin
        crop("v", 0)
        st["esc_match"] += 1
        b = int(rows[1].argmax())
        st["bonus"] += 1
        fin = emit(b, "b")
        report("esc_match", n0, fin, d=d, v=v, b=b)
        return fin

    first = [None]
    be.sync()
    t0 = clock()
    try:
        if lookup is not None:
            index = SD.NgramIndex(lookup, S)
        # token zero: stock's prefill (pristine, 3 passes), then the draft loop with vcur = P, dcur = 0
        r0 = fwd("v", S, 1, key="prefill")
        crop("v", 0)
        finished = emit(int(r0[-1].argmax()), "0")
        report("prefill", len(prompt), finished)
        while not finished:
            n0 = len(S)
            remaining = max_new - len(toks)  # >= 1
            props: list[int] = []
            if index is not None and remaining >= 2:
                props, hn = index.propose()
                props = [int(x) for x in props[: remaining - 1]]  # the gated row's token always fits the cap
                if props:
                    st["pld_hits_by_n"][hn] = st["pld_hits_by_n"].get(hn, 0) + 1
            if props:
                L = len(props)
                rows = ingest("d", props)  # L + 1 rows: row j predicts position n0 + j
                am, ms = margins(rows)
                a = 0
                while a < L and am[a] == props[a] and confident(ms[a]):
                    a += 1
                st["pld_rounds"] += 1
                st["pld_proposed"] += L
                e = 0
                while e < a:
                    e += 1
                    if emit(props[e - 1], "p"):
                        finished = True
                        break
                st["pld_accepted"] += e  # the acceptance telemetry counts what was EMITTED (e <= a: a stop cuts it)
                st["pld_accept_hist"][e] += 1
                st["pld_full"] += e == L
                if finished:  # stopped inside the accepted prefix: the draft keeps S[:-1]
                    crop("d", L - e + 1)
                    report("pld_stop", n0, True, a=a, e=e, L=L)
                    break
                crop("d", L - a)  # dcur = len(S): the draft holds every accepted proposal
                d, m = am[a], ms[a]  # row a: p1's own token for the next position, already paid for
                if confident(m):  # the gated row: emit p1's argmax (a confident mismatch or past the last proposal)
                    st["skip_row"] += 1
                    finished = emit(d, "r")
                    report("pld_row", n0, finished, a=a, L=L, d=d, m=m)
                    continue
                if retry and 0 < a < L and len(toks) < max_new - 1:  # variant B: the replay's retry
                    p2, hn2 = index.propose()
                    p2 = [int(x) for x in p2[: max_new - len(toks) - 1]]
                    if p2:  # the stale row (margin < T) decides p2[0]: it rejects it, hence every proposal
                        fwd("d", p2, len(p2))
                        crop("d", len(p2))
                        st["pld_retries"] += 1
                        st["pld_retry_proposed"] += len(p2)
                report("pld_handoff", n0, False, a=a, L=L, d=d, m=m)
                finished = escalate(d, "pld_low_margin")
                continue
            row = ingest("d", [])[-1]  # no lookup: one serial draft step over the owed tokens
            crop("d", 0)
            d, m = _top2(row)
            if confident(m):  # emit unverified: the draft and the verifier owe d_t
                st["skip_serial"] += 1
                finished = emit(d, "s")
                report("skip", n0, finished, d=d, m=m)
                continue
            report("serial_handoff", n0, False, d=d, m=m)
            finished = escalate(d, "low_margin")
        be.sync()
        total_s = clock() - t0
    finally:
        be.use_verifier()  # explicit restore: pristine weights, 3 passes (outside the timer)
        be.reset()
    nonfinite = (0 if bad[0] is None else int(bad[0])) if scan_nonfinite else None
    n = len(toks)
    hist = st.pop("pld_accept_hist")
    last = max((i for i, x in enumerate(hist) if x), default=0)
    unverified = st["skip_serial"] + st["skip_row"] + st["pld_accepted"]
    stats = {
        "protocol": SKIP_PROTOCOL,
        "T": T,
        "lookup": None if lookup is None else {"min_n": lookup.min_n, "max_n": lookup.max_n, "L": lookup.L},
        "variant": "B" if retry else "A",
        "chunk": chunk,
        **st,
        "skip": st["skip_serial"] + st["skip_row"],
        "pld_accept_hist": hist[: last + 1],
        "pld_hits_by_n": {str(k): v for k, v in sorted(st["pld_hits_by_n"].items(), reverse=True)},
        "esc_width_hist": {str(k): v for k, v in sorted(st["esc_width_hist"].items())},
        "total_tokens": n,
        "unverified_tokens": unverified,
        "unverified_share": unverified / n if n else 0.0,
        "verifier_forwards_incl_prefill": st["verify_forwards"] + st["prefill_forwards"],
        "verifier_forwards_incl_prefill_per_token": (st["verify_forwards"] + st["prefill_forwards"]) / n if n else 0.0,
        "stop_reason": stop_info["reason"],
        "loop_stop_info": stop_info["info"],
        "nonfinite_checked": bool(scan_nonfinite),
        "nonfinite_logits": nonfinite,
        "time_s": ({**phase, "host": max(0.0, total_s - sum(phase.values())), "total": total_s} if scan_nonfinite
                   else {"total": total_s}),
    }
    return {"tokens": toks, "prefill_s": first[0] if first[0] is not None else total_s, "total_s": total_s,
            "stats": stats, "src": "".join(src)}  # fmt: skip


# ======================================================================================== the GPU backend (harness)
class RunnerSkipBackend:
    """The :func:`skip_pld_decode` backend on the resident Mini (``--gpu_bank``), mirroring
    ``inkling2_elastic_eval.RunnerSpecBackend``: the draft is bank set ``draft`` at ``draft_passes``, the verifier the
    pristine set at ``verify_passes``; one ``DynamicCache`` each through ``Runner.stock_forward``; past recording on
    after each cache's first forward; ``crop`` = ``crop_layers`` over every cache layer. A forward under the wrong
    bank state raises. ``record_past`` False (the forward-only :func:`finite_scan`): recording stays off, so the
    layers keep only their bounded window / conv state (nothing is ever rolled back)."""

    record_past = True

    def __init__(self, models, draft: str, draft_passes: int = 1, verify_passes: int = 3):
        import inkling2_elastic_eval as EV  # noqa: PLC0415

        self.EV = EV
        if models.info.get("banked") != "gpu":
            raise ValueError("skip arms need --gpu_bank (the draft and the verifier share one resident Mini)")
        self.R, self.bank = models.R, models.gpu_bank
        if draft not in self.bank.sets or draft == EV.GpuDepthWeightBank.PRISTINE:
            raise ValueError(f"draft {draft!r} is not a merged adapter in the GPU bank ({sorted(self.bank.sets)})")
        self.draft, self.dp, self.vp = draft, draft_passes, verify_passes
        self.spec = EV._spec()
        self.caches = {"d": None, "v": None}
        self.live: str | None = None

    def _set(self, name: str, passes: int, live: str) -> None:
        self.bank.use(name)
        self.EV._set_loop_passes(self.bank._configs, passes)
        if self.R.passes != passes:
            raise RuntimeError(f"bank switch left loop_num_passes={self.R.passes}, wanted {passes}")
        self.live = live

    def use_draft(self) -> None:
        self._set(self.draft, self.dp, "d")

    def use_verifier(self) -> None:
        self._set(self.EV.GpuDepthWeightBank.PRISTINE, self.vp, "v")

    def forward(self, which: str, tokens: list[int], last: int):
        import torch  # noqa: PLC0415
        from transformers import DynamicCache  # noqa: PLC0415

        if self.live != which:
            raise RuntimeError(f"{which} forward with the bank in state {self.live!r}")
        first = self.caches[which] is None
        if first:
            self.caches[which] = DynamicCache(config=self.R.cfg)
        cache = self.caches[which]
        out = self.R.stock_forward(torch.tensor([list(tokens)], device=self.R.embed_device), cache, last=last)
        if first:
            want = self.R.L + ((self.dp if which == "d" else self.vp) - 1) * self.R.nloop
            if len(cache.layers) != want:
                raise RuntimeError(f"{which} cache has {len(cache.layers)} layers, expected {want}")
            if self.record_past:
                self.spec.activate_recording(cache.layers)
        return out

    def crop(self, which: str, n: int) -> None:
        self.spec.crop_layers(self.caches[which].layers, n)

    def seq_len(self, which: str) -> int | None:
        """The consumed length of the attention layers (full and sliding: equal by construction; a disagreement
        raises); None when no layer reports one."""
        from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer  # noqa: PLC0415

        cache = self.caches[which]
        if cache is None:
            return None
        seen = set()
        for layer in cache.layers:  # Mini's LinearAttentionAnd{SlidingWindow,Full}AttentionLayer subclass these
            if isinstance(layer, DynamicSlidingWindowLayer):
                seen.add(int(layer.cumulative_length))
            elif isinstance(layer, DynamicLayer) and getattr(layer, "is_initialized", False):
                seen.add(int(layer.keys.shape[-2]))
        if len(seen) > 1:
            raise CursorError(f"{which} cache layers disagree on their length: {sorted(seen)}")
        return seen.pop() if seen else None

    def sync(self) -> None:
        if getattr(self.R, "manual", False):
            self.spec.sync_all()
        else:
            self.EV._cuda_sync()

    def reset(self) -> None:
        self.caches = {"d": None, "v": None}


def skippld_one(models, sa: SkipArm, ids: list[int], max_new: int, stop, **kw) -> dict:
    """One skip-PLD-bonus generation on the resident Mini; leaves the bank pristine at ``sa.verify_passes`` (also
    after an exception), as ``inkling2_elastic_eval.spec_one``."""
    import torch  # noqa: PLC0415

    EV = __import__("inkling2_elastic_eval")
    be = RunnerSkipBackend(models, sa.draft, sa.draft_passes, sa.verify_passes)
    bank = models.gpu_bank
    try:
        with torch.inference_mode():
            res = skip_pld_decode(be, ids, T=sa.T, max_new=max_new, stop=stop, lookup=sa.lookup, retry=sa.retry, **kw)
    finally:
        if bank.dirty or bank.current != EV.GpuDepthWeightBank.PRISTINE:
            bank.force_pristine()
        EV._set_loop_passes(bank._configs, sa.verify_passes)
        models.bank.current = "mini"
    if models.gpu_bank.current != EV.GpuDepthWeightBank.PRISTINE or models.R.passes != sa.verify_passes:
        raise RuntimeError("skip decode did not restore the pristine verifier")
    return res


def skippld_record(tok, sp, item, sa: SkipArm, p_ids, res: dict, rule, effort, max_new: int) -> dict:
    """``make_record`` for a skip generation (every field a static arm's record has; ``passes`` is the verifier's)
    plus ``skippld`` (the decoder's stats) and the arm's settings."""
    EV = __import__("inkling2_elastic_eval")
    r = EV.make_record(tok, sp, item, sa.model, sa.verify_passes, p_ids, res["tokens"], rule, res["prefill_s"],
                       res["total_s"], effort, 1, res["total_s"])  # fmt: skip
    r.update(arm=sa.arm, route_sec=0.0, switch_sec=None, spec_draft=sa.draft, skip_T=sa.T, skip_variant=
             "B" if sa.retry else "A", skippld=res["stats"], skippld_src=res["src"], max_new_tokens=int(max_new))  # fmt: skip
    return r


FINITE_SCAN_METHOD = ("teacher_forced/v2: the COMMITTED sequence only (prompt + an arm's emitted tokens; rejected "
                      "speculative branches are not re-scanned), every row, verifier (pristine, 3 passes) and draft "
                      "(1 pass), no past recording")  # fmt: skip


def scan_rows(be, seq: list[int], chunk: int = CHUNK) -> dict:
    """Teacher-forced forwards of ``seq`` through backend ``be`` (verifier, then draft) in chunks of ``chunk`` with
    every row's logits -> {"v": rows with a non-finite logit, "d": ...}. Forward-only: the caller turns past recording
    off (``be.record_past = False``), so no rollback history accumulates."""
    import torch  # noqa: PLC0415

    bad = {}
    for which, use in (("v", be.use_verifier), ("d", be.use_draft)):
        use()
        n = 0
        for i in range(0, len(seq), chunk):
            part = seq[i : i + chunk]
            rows = be.forward(which, part, len(part))
            n += int((~torch.isfinite(rows.float())).any(-1).sum())
        bad[which] = n
    return bad


def finite_scan(models, draft: str, seq: list[int], *, draft_passes: int = 1, verify_passes: int = 3,
                chunk: int = CHUNK) -> dict:  # fmt: skip
    """UNTIMED diagnostic, the same for every arm (run after the timed decodes, outside every timer): :func:`scan_rows`
    of ``seq`` (the prompt plus an arm's generated tokens) under the verifier and ``draft``, recording off. Leaves the
    bank pristine at ``verify_passes`` (also after an exception)."""
    import torch  # noqa: PLC0415

    EV = __import__("inkling2_elastic_eval")
    be = RunnerSkipBackend(models, draft, draft_passes, verify_passes)
    be.record_past = False
    bank = models.gpu_bank
    try:
        with torch.inference_mode():
            bad = scan_rows(be, seq, chunk)
    finally:
        be.reset()
        if bank.dirty or bank.current != EV.GpuDepthWeightBank.PRISTINE:
            bank.force_pristine()
        EV._set_loop_passes(bank._configs, verify_passes)
        models.bank.current = "mini"
    return {"method": FINITE_SCAN_METHOD, "covers": "committed sequence only", "rows": len(seq), "chunk": chunk,
            "nonfinite_rows_verifier": bad["v"], "nonfinite_rows_draft": bad["d"],
            "nonfinite_rows": bad["v"] + bad["d"]}  # fmt: skip
