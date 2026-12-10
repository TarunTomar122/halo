"""Loopthink Phase-1 arms (PLAN-loopthink.md section 1, as amended by Astra's review of 2026-12-07): model-free decode
loops over a backend, the calA_90 selector, the stateless RNG, per-item counters, the blind rate extractor's reader
and FP_KV's lag metrics (the arm itself: loopthink_fpkv.py).

Nothing here imports torch at module level: logits may be torch tensors (the GPU backend, ``loopthink_backend``) or
numpy arrays (the CPU toy backends in tests/cpu/test_loopthink.py). Token identity is always ``argmax``; the top-2
``topk`` gives the margin only (Astra #2: the teacher-forced npz has 597 zero margins, where topk's order is not
argmax's).

Arms (``parse_arm``; canonical names go into every record and the fingerprint):

* ``STOCK``                 serial greedy, pristine Mini at 3 passes (y_t = v_t).
* ``P1_FREE``               serial greedy, the p1 adapter at 1 pass (y_t = d_t), its own 24-layer cache; plus an
                            untimed stock3 teacher-forced pass over its trajectory (:func:`tf_diagnostic`).
* ``TRUST_90|75|50``        T = 1.960 / 1.192 / 0.615; ``TRUST=<T>`` any T (``inf`` / ``-inf`` for the W0 parity).
* ``RAND_TOK_<tag>=<r>``    escalate iff u(id, t, seed) < r (``@SEED`` overrides the primary seed 20261207);
  ``RAND_DIS_<tag>=<r>``    the same rule (RAND_TOK(r) == RAND_DIS(1 - r) as trajectories); the tag names the rate
                            it was matched to.
* ``KV_COPY_ALL``           stock readout; after each generated token's forward its pass-2/3 KV slot <- pass-1 KV.
* ``KV_COPY_PROMPT``        stock readout; after the prompt prefill every prompt slot's pass-2/3 KV <- pass-1 KV.
* ``KV_COPY_PROMPT_GEN``    both.
* ``KV_COPY_EASY``          copy y_s's slot iff the p1 margin that SELECTED y_s (p1's forward over y_<s) >= 1.960.
* ``KV_COPY_EASY_NEXT``     secondary: copy y_s's slot iff the p1 margin available WHILE processing y_s (p1's forward
                            over y_<=s, i.e. its margin for y_s+1) >= 1.960.
* ``KV_COPY_RAND=<p>``      copy y_s's slot iff u(id, s, seed) < p.
* ``KV_MASK_ALL``           stock readout; in passes 2 and 3 every past GENERATED key position is masked out (prompt,
                            self, pre-loop, pass 1 and post-loop attention untouched).
* ``KV_BRIDGE_ALL``         KV_COPY_ALL with the KV bridge's output written instead of the raw pass-1 copy (same slots,
                            same passes; ``halo.models.kv_bridge.write_last_slot``); the backend holds the bridge
                            (``loopthink_backend.set_kv_bridge``). A zero bridge writes exactly KV_COPY_ALL's values.

TRUST / RAND are serial (Astra #1): per generated step the verifier forwards the last emitted token (width 1) -> v_t,
the draft forwards the same token (width 1) -> d_t, m_t; the step emits d_t when the rule trusts the draft, else v_t.
Both caches ingest every emitted token, nothing is ever cropped, past recording is never switched on.

Positions: ``t`` is the 0-based index of a generated token (y_0 is decided by the prompt prefill and sits at absolute
position L_p); the RNG key, the escalation counters and the KV slot bookkeeping all use it.
"""

from __future__ import annotations

import hashlib
import math
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass

PROTOCOL = "loopthink-v1"
PRIMARY_SEED = 20261207
SECOND_SEED = 20261208
THRESHOLDS = {"90": 1.960, "75": 1.192, "50": 0.615}  # frozen from teacher_forced.npz (plan 1.1)
EASY_T = THRESHOLDS["90"]
DECISIVE_S3 = 2.0  # a disagreement is decisive when stock3's own margin >= 2
CALA90_SHA256 = "06dd25594f04c9a9bebb3434add48c385f3982a9e17b28bd7ea5feb94b7d9a1d"


# ---------------------------------------------------------------------------------------------------------- rng
def u_rand(iid: str, t: int, seed: int = PRIMARY_SEED) -> float:
    """u(id, t, seed) = int(sha256("{seed}:{id}:{t}")[:16], 16) / 2**64 in [0, 1): stateless, so a decision depends on
    (seed, id, t) only, never on sharding, resume or arm order."""
    h = hashlib.sha256(f"{seed}:{iid}:{t}".encode()).hexdigest()
    return int(h[:16], 16) / 2**64


# ------------------------------------------------------------------------------------------------------- logits
def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


def top1_margin(logits) -> tuple[int, float]:
    """(argmax token, top1 - top2 in float32) of one logit row. The token is ``argmax`` (first max index), never the
    topk order; the margin is topk's value gap (0.0 on a tie)."""
    if _is_torch(logits):
        import torch  # noqa: PLC0415

        x = logits.float()
        tok = int(x.argmax())
        v = torch.topk(x, 2).values
        return tok, float(v[0] - v[1])
    import numpy as np  # noqa: PLC0415

    x = np.asarray(logits, dtype=np.float32)
    tok = int(x.argmax())
    part = np.partition(x, -2)[-2:]
    return tok, float(np.float32(part[1]) - np.float32(part[0]))


def rows_top1_margin(logits) -> tuple[list[int], list[float]]:
    """Per row of ``logits`` [n, V]: argmax tokens and float32 top1 - top2 margins (one host readback for torch)."""
    if _is_torch(logits):
        import torch  # noqa: PLC0415

        x = logits.float()
        am = x.argmax(-1)
        v = torch.topk(x, 2, dim=-1).values
        mg = v[:, 0] - v[:, 1]
        return [int(a) for a in am.tolist()], [float(m) for m in mg.tolist()]
    import numpy as np  # noqa: PLC0415

    x = np.asarray(logits, dtype=np.float32)
    part = np.partition(x, -2, axis=-1)[:, -2:]
    return [int(a) for a in x.argmax(-1)], [float(m) for m in (part[:, 1] - part[:, 0]).astype(np.float32)]


class NonFinite:
    """Non-finite logit counter: torch counts stay on the device until :meth:`total` (one readback)."""

    def __init__(self):
        self.t: list = []
        self.n = 0

    def scan(self, x) -> None:
        if _is_torch(x):
            import torch  # noqa: PLC0415

            self.t.append((~torch.isfinite(x)).sum())
        else:
            import numpy as np  # noqa: PLC0415

            self.n += int((~np.isfinite(np.asarray(x))).sum())

    def total(self) -> int:
        if self.t:
            import torch  # noqa: PLC0415

            dev = self.t[0].device
            return self.n + int(torch.stack([x.to(dev) for x in self.t]).sum())
        return self.n


# --------------------------------------------------------------------------------------------------------- arms
ARM_RE = re.compile(
    r"^(?P<name>STOCK|P1_FREE|TRUST(?:_(?:90|75|50))?|RAND_(?:TOK|DIS)_[A-Za-z0-9]+|KV_COPY_ALL|KV_COPY_PROMPT_GEN"
    r"|KV_COPY_PROMPT|KV_COPY_EASY_NEXT|KV_COPY_EASY|KV_COPY_RAND|KV_COPY_NOOP|KV_MASK_ALL|KV_BRIDGE_ALL)"
    r"(?:=(?P<val>[-+]?(?:inf|[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)))?"
    r"(?:@(?P<seed>\d+))?$"
)


@dataclass(frozen=True)
class Arm:
    """One Phase-1 arm. ``kind``: stock / p1 / trust / rand / kv. ``T``: the trust threshold (trust arms, KV_COPY_EASY*);
    ``r``: the escalation rate (rand) or copy rate (KV_COPY_RAND); ``seed``: the RNG seed (rand, KV_COPY_RAND)."""

    name: str
    kind: str
    T: float | None = None
    r: float | None = None
    seed: int | None = None
    copy_prompt: bool = False
    copy_gen: str = "none"  # none / all / easy / easy_next / rand
    mask_gen: bool = False
    noop: bool = False  # W0 only: every "copy" writes the destination slot onto itself (the write path, no change)
    bridge: bool = False  # KV_BRIDGE_ALL: every "copy" writes the KV bridge's map of the pass-1 slot

    @property
    def arm(self) -> str:
        s = self.name
        if self.name == "TRUST" and self.T is not None:
            s += f"={self.T:g}"
        if self.r is not None:
            s += f"={self.r:g}"
        if self.seed is not None:
            s += f"@{self.seed}"
        return s

    @property
    def needs_p1(self) -> bool:
        return self.kind in ("p1", "trust", "rand") or self.copy_gen in ("easy", "easy_next")

    @property
    def readout(self) -> str:
        return "p1" if self.kind == "p1" else ("mixed" if self.kind in ("trust", "rand") else "stock3")

    def trusts(self, iid: str, t: int, margin: float) -> bool:
        """TRUST: the draft's token is emitted iff its margin >= T. RAND: iff u(id, t, seed) >= r (escalate iff u < r)."""
        if self.kind == "trust":
            return margin >= self.T
        if self.kind == "rand":
            return not (u_rand(iid, t, self.seed) < self.r)
        raise ValueError(f"{self.arm} has no trust rule")

    def copies(self, iid: str, t: int, m_sel: float | None, m_next: float | None) -> bool:
        """Whether generated token y_t's pass-2/3 KV slot is overwritten after its forward."""
        g = self.copy_gen
        if g == "none":
            return False
        if g == "all":
            return True
        if g == "rand":
            return u_rand(iid, t, self.seed) < self.r
        if g == "easy":
            return m_sel is not None and m_sel >= self.T
        if g == "easy_next":
            return m_next is not None and m_next >= self.T
        raise ValueError(g)


def parse_arm(spec: str, default_seed: int = PRIMARY_SEED) -> Arm:
    m = ARM_RE.match(spec.strip())
    if m is None:
        raise ValueError(f"bad arm {spec!r}")
    name, val, seed = m.group("name"), m.group("val"), m.group("seed")
    x = None if val is None else float(val)
    sd = None if seed is None else int(seed)

    def no_val():
        if x is not None or sd is not None:
            raise ValueError(f"{spec}: {name} takes no =value / @seed")

    if name == "STOCK":
        no_val()
        return Arm(name, "stock")
    if name == "P1_FREE":
        no_val()
        return Arm(name, "p1")
    if name.startswith("TRUST"):
        if sd is not None:
            raise ValueError(f"{spec}: TRUST takes no seed")
        if name == "TRUST":
            if x is None or math.isnan(x):
                raise ValueError(f"{spec}: TRUST=<T> needs a threshold")
            return Arm(name, "trust", T=x)
        if x is not None:
            raise ValueError(f"{spec}: {name} has its frozen T={THRESHOLDS[name[-2:]]}")
        return Arm(name, "trust", T=THRESHOLDS[name[-2:]])
    if name.startswith("RAND_"):
        if x is None or not 0.0 <= x <= 1.0:
            raise ValueError(f"{spec}: {name}=<r> needs a rate in [0, 1] (from the blind rate extractor)")
        return Arm(name, "rand", r=x, seed=default_seed if sd is None else sd)
    if name == "KV_COPY_RAND":
        if x is None or not 0.0 <= x <= 1.0:
            raise ValueError(f"{spec}: KV_COPY_RAND=<p> needs a copy rate in [0, 1]")
        return Arm(name, "kv", r=x, seed=default_seed if sd is None else sd, copy_gen="rand")
    no_val()
    table = {
        "KV_COPY_ALL": {"copy_gen": "all"},
        "KV_COPY_PROMPT": {"copy_prompt": True},
        "KV_COPY_PROMPT_GEN": {"copy_prompt": True, "copy_gen": "all"},
        "KV_COPY_EASY": {"copy_gen": "easy", "T": EASY_T},
        "KV_COPY_EASY_NEXT": {"copy_gen": "easy_next", "T": EASY_T},
        "KV_MASK_ALL": {"mask_gen": True},
        "KV_COPY_NOOP": {"copy_gen": "all", "noop": True},
        "KV_BRIDGE_ALL": {"copy_gen": "all", "bridge": True},
    }
    return Arm(name, "kv", **table[name])


def parse_arms(spec: str, default_seed: int = PRIMARY_SEED) -> list[Arm]:
    arms = [parse_arm(p, default_seed) for p in spec.split(",") if p.strip()]
    names = [a.arm for a in arms]
    dup = sorted(n for n, c in Counter(names).items() if c > 1)
    if dup or not arms:
        raise ValueError(f"arms {spec!r}: empty or duplicated {dup}")
    return arms


# ------------------------------------------------------------------------------------------------ the backend
class Backend:
    """What the decode loops need (``loopthink_backend.LTBackend`` on the GPU, toys in the CPU tests). Every forward
    appends its tokens to the named cache; nothing is ever cropped and past recording stays off.

    use_draft / use_verifier: bank switches (p1 at 1 pass / pristine at 3 passes).
    verifier_prefill(ids) -> logits [V] (a fresh verifier cache); verify_forward(tokens) -> logits [n, V].
    draft_forward(tokens) -> logits [V] (the first call of an item starts the draft cache).
    copy_deep(which): on the verifier cache, pass-2/3 KV <- pass-1 KV at the last slot ("last") or every held slot
        ("all"); short-conv states and layers 0-5, 6-17, 18-23 untouched. Returns the absolute positions written.
    bridge_deep(): copy_deep("last") with the KV bridge's map of the pass-1 slot written (KV_BRIDGE_ALL).
    verify_forward_masked(tokens, lo, hi) -> logits [n, V]: verify_forward with key positions lo <= j < hi (never the
        query's own position) masked out in passes 2..P only.
    teacher_forced(prompt, toks) -> iterable of logits blocks [n_i, V] whose rows decide toks[0], toks[1], ... in
        order (a fresh pristine 3-pass cache; untimed diagnostics).
    sync(), reset()."""


# ------------------------------------------------------------------------------- plan 7.5: the runaway-length rule
# Frozen 2026-12-07 before any Wave-1 outcome was read (PLAN-loopthink.md 7.5.1). Every non-STOCK free-running arm
# stops at the first of: EOS (the stop rule), a token-level repetition loop, or its per-item relative cap
# min(3072, 2 * L_stock + 256); STOCK and FP_KV keep 3072 and no detector. The rule only ADDS stopping conditions:
# it never changes a forward, a cache, a margin or an RNG draw of the steps before the stop.
RUNAWAY_RULE = {"cap_k": 2, "cap_c": 256, "global_max_new": 3072, "loop_max_period": 128, "loop_min_repeats": 4,
                "loop_min_span": 128, "ngram_n": 24, "ngram_window": 384, "ngram_min_count": 6, "div_n": 8,
                "div_window": 256, "div_max_ratio": 0.20}  # fmt: skip
RUNAWAY_EXEMPT = ("STOCK",)  # FP_KV is exempt too, but it never decodes through run_arm
STOP_REASONS = ("eos", "loop_stop", "length_cap", "max_new_tokens")
LOOP_KINDS = ("periodic", "ngram24", "low_div8")


def arm_name_base(arm_name: str) -> str:
    """``RAND_TOK_25=0.2500@20261207`` -> ``RAND_TOK_25``."""
    return str(arm_name).split("=", 1)[0].split("@", 1)[0]


def runaway_covered(arm_name: str) -> bool:
    """Plan 7.5.1: every arm except STOCK (FP_KV never runs here) is covered by the cap and the detector."""
    return arm_name_base(arm_name) not in RUNAWAY_EXEMPT


def arm_max_new(arm_name: str, stock_len: int | None, global_max_new: int = 3072, rule: dict = RUNAWAY_RULE) -> int:
    """cap_i = min(global, CAP_K * L_stock + CAP_C) for a covered arm; ``global_max_new`` for STOCK."""
    if not runaway_covered(arm_name):
        return int(global_max_new)
    if stock_len is None:
        raise ValueError(f"{arm_name}: the runaway cap needs the same item's STOCK length (STOCK first, or an anchor)")
    if isinstance(stock_len, bool) or int(stock_len) < 1:
        raise ValueError(f"{arm_name}: bad STOCK length {stock_len!r}")
    return int(min(int(global_max_new), rule["cap_k"] * int(stock_len) + rule["cap_c"]))


def detect_token_loop(toks: list[int], rule: dict = RUNAWAY_RULE) -> dict | None:
    """Plan 7.5.1's token-level repetition detector over the WHOLE emitted sequence ``toks`` (n = len(toks)); pure.
    The first matching condition, in this order:

    1. ``periodic``: the smallest period p in [1, LOOP_MAX_PERIOD] with r(p) = max(LOOP_MIN_REPEATS,
       ceil(LOOP_MIN_SPAN / p)), n >= r(p) * p and the trailing r(p) blocks of length p identical
       (toks[n - r p : n - p] == toks[n - (r - 1) p : n]);
    2. ``ngram24``: n >= NGRAM_WINDOW and some NGRAM_N-gram occurs >= NGRAM_MIN_COUNT times in toks[-NGRAM_WINDOW:];
    3. ``low_div8``: n >= DIV_WINDOW and (distinct DIV_N-grams of toks[-DIV_WINDOW:]) / (DIV_WINDOW - DIV_N + 1)
       < DIV_MAX_RATIO.

    Returns {"kind", "period", "repeats"} (period / repeats None for the n-gram kinds) or None. The caller checks the
    stop rule first (an EOS on the final token is never a loop stop)."""
    n = len(toks)
    for p in range(1, rule["loop_max_period"] + 1):
        r = max(rule["loop_min_repeats"], -(-rule["loop_min_span"] // p))
        if n >= r * p and toks[n - r * p : n - p] == toks[n - (r - 1) * p : n]:
            return {"kind": "periodic", "period": p, "repeats": r}
    w, k = rule["ngram_window"], rule["ngram_n"]
    if n >= w:
        tail = toks[n - w :]
        c = Counter(tuple(tail[i : i + k]) for i in range(w - k + 1))
        if c and max(c.values()) >= rule["ngram_min_count"]:
            return {"kind": "ngram24", "period": None, "repeats": None}
    w, k = rule["div_window"], rule["div_n"]
    if n >= w:
        tail = toks[n - w :]
        distinct = len({tuple(tail[i : i + k]) for i in range(w - k + 1)})
        if distinct / (w - k + 1) < rule["div_max_ratio"]:
            return {"kind": "low_div8", "period": None, "repeats": None}
    return None


def step_stop(toks: list[int], done, max_new: int, global_max_new: int | None = None,
              loop_detector=None) -> tuple[str, dict | None] | None:  # fmt: skip
    """THE stopping decision after a token was appended (shared by the online decode :func:`_emit` and the post-hoc
    :func:`first_stop`, so the two cannot drift): (stop_reason, loop info) or None to continue. Precedence (plan
    7.5.1): ``eos`` (``done(toks)``) > ``loop_stop`` (``loop_detector(toks)``, only when given) > ``length_cap`` (at
    ``max_new`` < ``global_max_new``) > ``max_new_tokens`` (at ``max_new`` = the global maximum)."""
    if done(toks):
        return "eos", None
    if loop_detector is not None:
        info = loop_detector(toks)
        if info:
            return "loop_stop", info
    if len(toks) >= max_new:
        g = max_new if global_max_new is None else global_max_new
        return ("length_cap" if max_new < g else "max_new_tokens"), None
    return None


def first_stop(toks: list[int], done, max_new: int, global_max_new: int = 3072, use_loop_detector: bool = True,
               loop_detector=detect_token_loop) -> tuple[int, str, dict | None]:  # fmt: skip
    """Post-hoc: the exact stopping length N* of :func:`step_stop` on the prefixes of a (longer, uncapped) greedy
    trajectory ``toks``, with its stop_reason and loop info. Under serial greedy decoding the stopping conditions never
    feed back into a forward, so an online decode under (max_new, detector) emits exactly ``toks[:N*]`` (plan 7.5.3).
    Raises when no prefix stops (``toks`` is not a complete trajectory under these settings)."""
    det = loop_detector if use_loop_detector else None
    for n in range(1, len(toks) + 1):
        hit = step_stop(toks[:n], done, max_new, global_max_new, det)
        if hit is not None:
            return n, hit[0], hit[1]
    raise ValueError(f"no stop within {len(toks)} tokens (max_new {max_new}): not a complete trajectory")


def _emit(toks: list[int], tok: int, done, max_new: int, force=None, decided: list[int] | None = None,
          loop_detector=None, global_max_new: int | None = None, stop: dict | None = None) -> bool:  # fmt: skip
    """Append the decided token (``force[t]`` instead when W0 forces a reference path: the decision is still made and
    its row reported, only the emitted token is the reference's; production passes None) and say whether to stop.
    ``decided`` receives the PRE-FORCE decision of every step (Astra review 3 #1: W0 compares decisions, never a
    decision reconstructed from the logged row). Production stops via :func:`step_stop` (plan 7.5); ``stop`` receives
    {"reason", "info"} when it fires."""
    if decided is not None:
        decided.append(int(tok))
    if force is not None:
        if loop_detector is not None:
            raise ValueError("a forced (W0 parity) decode runs without the loop detector")
        tok = force[len(toks)]
        toks.append(int(tok))
        fin = bool(done(toks)) or len(toks) >= min(max_new, len(force))
        if fin and stop is not None:
            stop.update(reason="eos" if done(toks) else "forced_end", info=None)
        return fin
    toks.append(int(tok))
    hit = step_stop(toks, done, max_new, global_max_new, loop_detector)
    if hit is not None and stop is not None:
        stop.update(reason=hit[0], info=hit[1])
    return hit is not None


def truncate_counters(lt: dict, arm_name: str, n_star: int, n_full: int, prompt_tokens: int | None = None) -> dict:
    """Plan 7.5.3: the per-token counters of an uncapped record (``lt`` = its ``loopthink`` block, ``n_full`` tokens)
    cut to its first ``n_star`` tokens, exactly as an online-capped decode of the same item would have counted them.
    Pure (returns a new dict). Exact: TRUST / RAND escalation and disagreement counters (from ``trace.escalated`` and
    ``disagreement_positions``), KV copy counters (from ``kv_copied_t``; written positions need ``prompt_tokens``),
    KV_MASK_ALL's masked counts. What cannot be sliced is set to None: the margin means, the decisive-kept count, the
    KV_COPY_EASY margin share, the bank-switch count; a P1_FREE teacher-forced block is dropped. Raises when an exact
    counter's source field is missing."""
    import copy as _copy  # noqa: PLC0415

    n, N = int(n_star), int(n_full)
    if not 1 <= n <= N:
        raise ValueError(f"bad truncation {n} of {N}")
    o = _copy.deepcopy(lt)
    if n == N:
        return o
    arm = parse_arm(arm_name)
    if "total_tokens" in o:
        o["total_tokens"] = n
    for k in ("bank_switches", "legacy_bank_switches_calls"):
        if k in o:
            o[k] = None
    if "tf" in o:
        o.pop("tf")
        o["tf_dropped_posthoc"] = True
    if arm.kind in ("trust", "rand"):
        tr = (o.get("trace") or {}).get("escalated")
        pos = o.get("disagreement_positions")
        if tr is None or pos is None or len(tr) != N:
            raise ValueError(f"{arm_name}: no full trace.escalated / disagreement_positions to truncate exactly")
        esc = tr[:n]
        dis = [int(t) for t in pos if t < n]
        over = sum(esc[t] == "E" for t in dis)
        o["trace"]["escalated"] = esc
        o.update(escalated_tokens=esc.count("E"), escalated_share=esc.count("E") / n, disagreements_total=len(dis),
                 disagreements_overridden=over, disagreements_override_rate=over / max(1, len(dis)),
                 disagreements_kept=len(dis) - over, disagreement_positions=dis,
                 first_uncorrected_disagreement_pos=next((t for t in dis if esc[t] == "T"), None),
                 decisive_disagreements_kept_s3ge2=None, p1_margin_mean=None, s3_margin_mean=None)  # fmt: skip
    elif arm.kind == "kv":
        elig = max(0, n - 1)
        o["kv_eligible_tokens"] = elig
        if arm.copy_gen != "none":
            if "kv_copied_t" not in o:
                raise ValueError(f"{arm_name}: no kv_copied_t to truncate exactly")
            ct = [int(t) for t in o["kv_copied_t"] if t < elig]
            o.update(kv_copied_t=ct, kv_overwritten_tokens=len(ct), kv_overwritten_share=len(ct) / max(1, elig))
        else:
            o.update(kv_overwritten_tokens=0, kv_overwritten_share=0.0)
        if "kv_written_positions" in o:
            o["kv_written_positions"] = (None if prompt_tokens is None else
                                         [p for p in o["kv_written_positions"] if p < int(prompt_tokens) + elig])  # fmt: skip
        if "p1_margin_sel_ge_T_share" in o:
            o["p1_margin_sel_ge_T_share"] = None
        masked = max(0, n - 2) if arm.mask_gen else 0
        if arm.mask_gen or "kv_masked_tokens" in o:
            o.update(kv_masked_tokens=masked, kv_masked_share=masked / max(1, elig))
        if "kv_masked_pairs" in o:
            o["kv_masked_pairs"] = (n - 1) * (n - 2) // 2 if arm.mask_gen else 0
    return o


def _stop_stats(stop: dict, max_new: int) -> dict:
    info = stop.get("info") or {}
    return {"stop_reason": stop.get("reason"), "loop_stop_info": stop.get("info"), "effective_max_new": int(max_new),
            "loop_stop_kind": info.get("kind"), "loop_period": info.get("period")}  # fmt: skip


class _Bank:
    """Counts ACTUAL bank transitions (Astra #13): every arm starts with the bank pristine (``guarded`` guarantees it)
    and ends pristine; ``to`` always calls the backend (idempotent there) but counts only a change of state."""

    def __init__(self, be):
        self.be, self.state, self.n = be, "verifier", 0

    def to(self, state: str) -> None:
        if state != self.state:
            self.n += 1
            self.state = state
        getattr(self.be, "use_" + state)()


def serial_stock(be, prompt: list[int], *, max_new: int, done, clock=time.perf_counter, sink=None,
                 force=None, loop_detector=None, global_max_new: int | None = None) -> dict:
    """STOCK: greedy_one's loop on the backend (prefill, then one width-1 verifier forward per token). ``sink(row)``
    (W0 parity only) receives the logit row that decided each emitted token."""
    nf = NonFinite()
    bk = _Bank(be)
    decided: list[int] = []
    stop: dict = {}
    be.sync()
    t0 = clock()
    try:
        bk.to("verifier")
        lg = be.verifier_prefill(list(prompt))
        nf.scan(lg)
        if sink:
            sink(lg)
        toks: list[int] = []
        tok, _ = top1_margin(lg)
        prefill_s = clock() - t0
        fin = _emit(toks, tok, done, max_new, force, decided, loop_detector, global_max_new, stop)
        while not fin:
            lg = be.verify_forward([toks[-1]])[-1]
            nf.scan(lg)
            if sink:
                sink(lg)
            fin = _emit(toks, int(lg.argmax()), done, max_new, force, decided, loop_detector, global_max_new, stop)
        be.sync()
        total_s = clock() - t0
    finally:
        bk.to("verifier")
        be.reset()
    return {"tokens": toks, "decided": decided, "prefill_s": prefill_s, "total_s": total_s,
            "stats": {"nonfinite_logits": nf.total(), "bank_switches": bk.n, **_stop_stats(stop, max_new)}}  # fmt: skip


def p1_free(be, prompt: list[int], *, max_new: int, done, clock=time.perf_counter, sink=None,
            force=None, loop_detector=None, global_max_new: int | None = None) -> dict:
    """P1_FREE: serial greedy of the draft alone (its 24-layer cache), its margin at every token kept."""
    nf = NonFinite()
    bk = _Bank(be)
    margins: list[float] = []
    decided: list[int] = []
    stop: dict = {}
    be.sync()
    t0 = clock()
    try:
        bk.to("draft")
        lg = be.draft_forward(list(prompt))
        nf.scan(lg)
        if sink:
            sink(lg)
        toks: list[int] = []
        tok, m = top1_margin(lg)
        prefill_s = clock() - t0
        margins.append(m)
        fin = _emit(toks, tok, done, max_new, force, decided, loop_detector, global_max_new, stop)
        while not fin:
            lg = be.draft_forward([toks[-1]])
            nf.scan(lg)
            if sink:
                sink(lg)
            tok, m = top1_margin(lg)
            margins.append(m)
            fin = _emit(toks, tok, done, max_new, force, decided, loop_detector, global_max_new, stop)
        be.sync()
        total_s = clock() - t0
    finally:
        bk.to("verifier")
        be.reset()
    return {"tokens": toks, "decided": decided, "prefill_s": prefill_s, "total_s": total_s, "p1_margins": margins,
            "stats": {"nonfinite_logits": nf.total(), "bank_switches": bk.n, **_stop_stats(stop, max_new)}}  # fmt: skip


def readout_decode(be, prompt: list[int], arm: Arm, iid: str, *, max_new: int, done, clock=time.perf_counter,
                   sink=None, force=None, loop_detector=None, global_max_new: int | None = None) -> dict:  # fmt: skip
    """TRUST(T) / RAND(r), serial: at t = 0 the verifier prefill gives v_0 and the draft prefill (d_0, m_0); at every
    t >= 1 the verifier forwards y_{t-1} (width 1) -> v_t and the draft forwards y_{t-1} (width 1) -> (d_t, m_t).
    y_t = d_t if ``arm.trusts(id, t, m_t)`` else v_t. Zero rollback, zero bonus token: both caches hold exactly the
    emitted tokens (the last one is never forwarded). ``sink`` gets the SELECTED path's row (dl if trusted, else vl)."""
    nf = NonFinite()
    bk = _Bank(be)
    esc: list[bool] = []
    d_seq: list[int] = []
    v_seq: list[int] = []
    m1_seq: list[float] = []
    m3_seq: list[float] = []
    decided: list[int] = []
    stop: dict = {}
    be.sync()
    t0 = clock()
    try:
        bk.to("verifier")
        vl = be.verifier_prefill(list(prompt))
        bk.to("draft")
        dl = be.draft_forward(list(prompt))
        toks: list[int] = []
        prefill_s = None
        while True:
            nf.scan(vl)
            nf.scan(dl)
            t = len(toks)
            v, m3 = top1_margin(vl)
            d, m1 = top1_margin(dl)
            if prefill_s is None:
                prefill_s = clock() - t0
            trust = arm.trusts(iid, t, m1)
            esc.append(not trust)
            d_seq.append(d)
            v_seq.append(v)
            m1_seq.append(m1)
            m3_seq.append(m3)
            if sink:
                sink(dl if trust else vl)
            if _emit(toks, d if trust else v, done, max_new, force, decided, loop_detector, global_max_new, stop):
                break
            bk.to("verifier")
            vl = be.verify_forward([toks[-1]])[-1]
            bk.to("draft")
            dl = be.draft_forward([toks[-1]])
        be.sync()
        total_s = clock() - t0
    finally:
        bk.to("verifier")
        be.reset()
    st = readout_stats(toks, esc, d_seq, v_seq, m1_seq, m3_seq)
    st.update(nonfinite_logits=nf.total(), bank_switches=bk.n, **_stop_stats(stop, max_new))
    return {"tokens": toks, "decided": decided, "prefill_s": prefill_s, "total_s": total_s, "stats": st,
            "trace": {"escalated": "".join("E" if e else "T" for e in esc)}}  # fmt: skip


def readout_stats(toks, esc, d_seq, v_seq, m1_seq, m3_seq) -> dict:
    """The Axis-1 counters (plan 1.3) of one TRUST / RAND trajectory; every token t has both d_t and v_t."""
    n = len(toks)
    dis = [d != v for d, v in zip(d_seq, v_seq, strict=True)]
    over = [x and e for x, e in zip(dis, esc, strict=True)]
    kept = [x and not e for x, e in zip(dis, esc, strict=True)]
    dec = [k and m3 >= DECISIVE_S3 for k, m3 in zip(kept, m3_seq, strict=True)]
    return {
        "total_tokens": n,
        "escalated_tokens": sum(esc),
        "escalated_share": sum(esc) / max(1, n),
        "disagreements_total": sum(dis),
        "disagreements_overridden": sum(over),
        "disagreements_override_rate": sum(over) / max(1, sum(dis)),
        "disagreements_kept": sum(kept),
        "decisive_disagreements_kept_s3ge2": sum(dec),
        "token0_agree": bool(d_seq[0] == v_seq[0]) if n else None,
        "mean_verify_width": 1.0,  # serial (Astra #1): every verifier forward has width 1
        "first_uncorrected_disagreement_pos": next((i for i, k in enumerate(kept) if k), None),
        "disagreement_positions": [i for i, x in enumerate(dis) if x],
        "p1_margin_mean": sum(m1_seq) / max(1, n),
        "s3_margin_mean": sum(m3_seq) / max(1, n),
    }


def kv_decode(be, prompt: list[int], arm: Arm, iid: str, *, max_new: int, done, clock=time.perf_counter,
              sink=None, force=None, loop_detector=None, global_max_new: int | None = None) -> dict:  # fmt: skip
    """Axis-2 arms: y_t = v_t (stock3 readout, width 1) for every t. Per generated token y_t (absolute position L_p + t)
    that gets forwarded: the verifier forward (``verify_forward_masked`` with past generated keys L_p .. L_p + t - 1
    masked in passes 2-3 for KV_MASK_ALL), then the copy decision (:meth:`Arm.copies`) for y_t's own slot.
    KV_COPY_EASY uses m_sel(y_t) (the p1 margin of the forward that predicted y_t: the draft prefill for y_0);
    KV_COPY_EASY_NEXT forwards y_t through the draft first and uses that margin (p1's margin for y_t+1).
    ``kv_masked_tokens`` (KV_MASK_ALL) counts the generated tokens whose pass-2/3 keys some later query had masked
    out (y_0 .. y_{n-3}: the last query forwards y_{n-2}); ``kv_masked_pairs`` the (query, masked key) pairs."""
    nf = NonFinite()
    bk = _Bank(be)
    lp = len(prompt)
    written: list[int] = []
    copied_t: list[int] = []
    m_sel_log: list[float] = []
    masked_keys: set[int] = set()
    masked_pairs = 0
    eligible = 0
    prompt_written = 0
    decided: list[int] = []
    stop: dict = {}
    be.sync()
    t0 = clock()
    try:
        bk.to("verifier")
        vl = be.verifier_prefill(list(prompt))
        if arm.copy_prompt:
            prompt_written = len(be.copy_deep("all"))
        m_sel = None
        if arm.copy_gen in ("easy", "easy_next"):
            bk.to("draft")
            dl = be.draft_forward(list(prompt))
            nf.scan(dl)
            m_sel = top1_margin(dl)[1]
            bk.to("verifier")
        toks: list[int] = []
        nf.scan(vl)
        if sink:
            sink(vl)
        tok, _ = top1_margin(vl)
        prefill_s = clock() - t0
        fin = _emit(toks, tok, done, max_new, force, decided, loop_detector, global_max_new, stop)
        while not fin:
            t = len(toks) - 1  # the token being forwarded: y_t at absolute position lp + t
            if arm.mask_gen:
                vl = be.verify_forward_masked([toks[-1]], lp, lp + t)[-1]
                masked_keys.update(range(t))
                masked_pairs += t
            else:
                vl = be.verify_forward([toks[-1]])[-1]
            nf.scan(vl)
            if sink:
                sink(vl)
            eligible += 1
            m_next = None
            if arm.copy_gen in ("easy", "easy_next"):
                bk.to("draft")
                dl = be.draft_forward([toks[-1]])
                nf.scan(dl)
                m_next = top1_margin(dl)[1]
                bk.to("verifier")
            if m_sel is not None:
                m_sel_log.append(m_sel)
            if arm.copies(iid, t, m_sel, m_next):
                written += be.bridge_deep() if arm.bridge else be.copy_deep("noop" if arm.noop else "last")
                copied_t.append(t)
            m_sel = m_next
            fin = _emit(toks, int(vl.argmax()), done, max_new, force, decided, loop_detector, global_max_new, stop)
        be.sync()
        total_s = clock() - t0
    finally:
        bk.to("verifier")
        be.reset()
    st = {
        "total_tokens": len(toks),
        "kv_eligible_tokens": eligible,
        "kv_overwritten_tokens": len(copied_t),
        "kv_overwritten_share": len(copied_t) / max(1, eligible),
        "kv_prompt_overwritten_slots": prompt_written,
        "kv_masked_tokens": len(masked_keys),
        "kv_masked_share": len(masked_keys) / max(1, eligible),
        "kv_masked_pairs": masked_pairs,
        "kv_copied_t": copied_t,
        "kv_written_positions": sorted(set(written)),
        "nonfinite_logits": nf.total(),
        "bank_switches": bk.n,
        **_stop_stats(stop, max_new),
    }
    if m_sel_log:
        st["p1_margin_sel_ge_T_share"] = sum(m >= EASY_T for m in m_sel_log) / len(m_sel_log)
    return {"tokens": toks, "decided": decided, "prefill_s": prefill_s, "total_s": total_s, "stats": st}


def run_arm(be, prompt, arm: Arm, iid: str, *, max_new: int, done, sink=None, force=None, loop_detector=None,
            global_max_new: int | None = None) -> dict:  # fmt: skip
    """``force`` (W0 parity only): emit these reference tokens instead of the decided ones (the rows are still
    reported to ``sink``), so two paths are compared on identical inputs past a near tie. ``loop_detector`` /
    ``global_max_new`` (plan 7.5): the production stop rule of a covered arm (``max_new`` = its cap_i); the defaults
    (no detector, cap = global) are the uncapped decode W0 and the warm-up use."""
    kw = {"max_new": max_new, "done": done, "sink": sink, "force": force, "loop_detector": loop_detector,
          "global_max_new": global_max_new}
    if arm.kind == "stock":
        return serial_stock(be, prompt, **kw)
    if arm.kind == "p1":
        return p1_free(be, prompt, **kw)
    if arm.kind in ("trust", "rand"):
        return readout_decode(be, prompt, arm, iid, **kw)
    return kv_decode(be, prompt, arm, iid, **kw)


# ------------------------------------------------------------------------------------------- KV slot copies
def _assign(dst, src) -> None:
    if _is_torch(dst):
        dst.copy_(src)
    else:
        dst[...] = src


def _clone(x):
    return x.clone() if _is_torch(x) else x.copy()


def deep_offsets(L: int, ls: int, le: int, passes: int) -> list[int]:
    """Cache-layer offsets of passes 2..P for looped layer i: i + offset (Runner.offset; 18 and 30 on Mini, so pass 2
    of layers 6-17 is cache layers 24-35 and pass 3 is 36-47)."""
    return [L + (p - 1) * (le - ls) - ls for p in range(1, passes)]


def copy_pass1_to_deep(layers, ls: int, le: int, offsets: list[int], which: str) -> int:
    """Overwrite pass-2..P keys and values of every looped layer i in [ls, le) with its pass-1 keys and values (cache
    layer i): at the last held slot (``last``: the token the last forward appended, on full and sliding layers alike)
    or at every held slot (``all``: a full layer holds every position, a sliding layer its window tail; source and
    destination always hold the same positions). Only ``.keys`` / ``.values`` of the destination layers are written:
    short-conv states, layers [0, le) and the post-loop layers stay as they are. Returns the number of slots written
    per full-attention destination layer (1 for ``last``)."""
    if which not in ("last", "all", "noop"):
        raise ValueError(which)
    n = 0
    for i in range(ls, le):
        for off in offsets:
            dst = layers[i + off]
            src = dst if which == "noop" else layers[i]
            if tuple(dst.keys.shape) != tuple(src.keys.shape) or tuple(dst.values.shape) != tuple(src.values.shape):
                raise RuntimeError(f"cache layer {i + off} holds {tuple(dst.keys.shape)}, its pass-1 layer {i} "
                                   f"{tuple(src.keys.shape)}: not the same positions")  # fmt: skip
            if which in ("last", "noop"):  # noop (W0): the last slot written onto itself
                _assign(dst.keys[:, :, -1:, :], _clone(src.keys[:, :, -1:, :]))
                _assign(dst.values[:, :, -1:, :], _clone(src.values[:, :, -1:, :]))
                n = 1
            else:
                _assign(dst.keys[...], src.keys)
                _assign(dst.values[...], src.values)
                n = max(n, int(src.keys.shape[-2]))
    return n


def _bit_eq(a, b) -> bool:
    if _is_torch(a):
        import torch  # noqa: PLC0415

        return tuple(a.shape) == tuple(b.shape) and a.dtype == b.dtype and bool(torch.equal(a, b.to(a.device)))
    import numpy as np  # noqa: PLC0415

    return a.shape == b.shape and bool(np.array_equal(a, b))


def audit_copy_last(base_layers, layers, ls: int, le: int, offsets: list[int]) -> dict:
    """W0's audit of ONE production ``fp_copy_last`` (Astra review 3 #2): ``layers`` is a clone of ``base_layers``
    after the copy. Every key / value / short-conv tensor of every cache layer must be bit-identical to the base's,
    except the pass-2..P keys and values of looped layer i at the LAST slot, which must equal layer i's pass-1 slot.
    ``slots_changed`` counts the destination slots that differed from pass 1 before the copy; zero would make the audit
    vacuous (a no-op copy could pass), so ``ok`` requires at least one."""
    deep = {i + off: i for i in range(ls, le) for off in offsets}
    why: list[str] = []
    changed = 0
    if len(layers) != len(base_layers):
        return {"ok": False, "why": [f"{len(layers)} cache layers vs {len(base_layers)}"], "slots_changed": 0}
    for j, (b, c) in enumerate(zip(base_layers, layers, strict=True)):
        for name in ("keys", "values"):
            x, y = getattr(b, name), getattr(c, name)
            if tuple(x.shape) != tuple(y.shape):
                why.append(f"layer {j} {name}: shape {tuple(y.shape)} != {tuple(x.shape)}")
                continue
            if j in deep:
                src = getattr(layers[deep[j]], name)
                if not _bit_eq(y[:, :, :-1, :], x[:, :, :-1, :]):
                    why.append(f"layer {j} {name}: a slot other than the last changed")
                if not _bit_eq(y[:, :, -1:, :], src[:, :, -1:, :]):
                    why.append(f"layer {j} {name}: the last slot is not pass-1's (layer {deep[j]})")
                changed += int(not _bit_eq(x[:, :, -1:, :], getattr(base_layers[deep[j]], name)[:, :, -1:, :]))
            elif not _bit_eq(y, x):
                why.append(f"layer {j} {name}: changed (not a pass-2..P destination)")
        bc, cc = getattr(b, "conv_states", None) or {}, getattr(c, "conv_states", None) or {}
        if set(bc) != set(cc):
            why.append(f"layer {j}: conv state keys differ")
        for k in set(bc) & set(cc):
            if (bc[k] is None) != (cc[k] is None) or (bc[k] is not None and not _bit_eq(cc[k], bc[k])):
                why.append(f"layer {j}: conv state {k} changed")
    if not changed:
        why.append("no destination slot differed from pass 1 before the copy (vacuous)")
    return {"ok": not why, "why": why[:8], "slots_changed": changed}


# ---------------------------------------------------------------------------- P1_FREE post-hoc stock3 diagnostic
def tf_diagnostic(be, prompt: list[int], toks: list[int], p1_margins: list[float]) -> dict:
    """UNTIMED: one pristine 3-pass teacher-forced pass over prompt + toks[:-1]; per token t the stock3 argmax v_t and
    margin vs p1's own token y_t = d_t and margin (from the free run). No effect on generation."""
    nf = NonFinite()
    v: list[int] = []
    m3: list[float] = []
    be.use_verifier()
    try:
        for block in be.teacher_forced(list(prompt), list(toks)):
            nf.scan(block)
            a, m = rows_top1_margin(block)
            v += a
            m3 += m
    finally:
        be.use_verifier()
        be.reset()
    if len(v) != len(toks):
        raise RuntimeError(f"teacher-forced pass gave {len(v)} rows for {len(toks)} tokens")
    dis = [y != s for y, s in zip(toks, v, strict=True)]
    nd = sum(dis)
    out = {
        "tokens": len(toks),
        "tf_agree": len(toks) - nd,
        "tf_agreement": (len(toks) - nd) / max(1, len(toks)),
        "tf_disagreements": nd,
        "tf_decisive_disagreements_s3ge2": sum(x and s >= DECISIVE_S3 for x, s in zip(dis, m3, strict=True)),
        "tf_first_disagreement_pos": next((i for i, x in enumerate(dis) if x), None),
        "tf_token0_agree": bool(not dis[0]) if dis else None,
        "nonfinite_logits": nf.total(),
    }
    for tag, T in THRESHOLDS.items():  # the online analogue of the npz calibration (query / override rates)
        q = [m < T for m in p1_margins]
        out[f"tf_query_rate_T{tag}"] = sum(q) / max(1, len(q))
        out[f"tf_override_rate_T{tag}"] = sum(x and qq for x, qq in zip(dis, q, strict=True)) / max(1, nd)
    return out


# ------------------------------------------------------------------------------------------- calA_90 selector
def sha_key(iid: str) -> str:
    return hashlib.sha256(str(iid).encode()).hexdigest()


def cala90_ids(rows: Iterable[dict], family: Callable[[str], str]) -> tuple[list[str], list[str]]:
    """Plan 2.1: per family (alphabetical), the cal-A ids ordered by ascending sha256(id), split into the first half
    (calA_90) and the second (calA_90_ext); every family count must be even. Returns (calA_90, calA_90_ext) in
    family-concatenated order."""
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by[family(str(r["domain"]))].append(str(r["id"]))
    if any(len(set(v)) != len(v) for v in by.values()):
        raise ValueError("duplicate ids in the pool")
    first, second = [], []
    for f in sorted(by):
        ids = sorted(by[f], key=sha_key)
        if len(ids) % 2:
            raise ValueError(f"family {f} has an odd count {len(ids)}: no exact half")
        first += ids[: len(ids) // 2]
        second += ids[len(ids) // 2 :]
    return first, second


def manifest_bytes(ids: list[str]) -> bytes:
    """The frozen manifest file: one id per line, trailing newline (sha256 of this = the plan's digest)."""
    return "".join(i + "\n" for i in ids).encode()


def read_manifest(raw: bytes) -> list[str]:
    ids = raw.decode().split("\n")
    if not raw.endswith(b"\n") or ids[-1] != "" or any(not x.strip() or x != x.strip() for x in ids[:-1]):
        raise ValueError("a manifest is one id per line, no blanks or padding, with a trailing newline")
    ids = ids[:-1]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate ids in the manifest")
    return ids


def shard(ids: list[str], i: int, n: int) -> list[str]:
    """Shard ``i`` of ``n``: ids[i::n] of the family-concatenated manifest (balances every family within +-1)."""
    if not (n >= 1 and 0 <= i < n):
        raise ValueError(f"bad shard {i}/{n}")
    return ids[i::n]


# --------------------------------------------------------------------------------------- blind rate extractor
# The counters-only journal (counters.jsonl, Astra #8): one row per (id, arm) with EXACTLY these keys; it never holds an
# outcome, a grade or text. ``rates`` reads only this file (and the fingerprint's manifest digest).
COUNTER_FIELDS = ("arm", "id", "total_tokens", "escalated_tokens", "disagreements_total", "disagreements_overridden",
                  "kv_overwritten_tokens", "kv_eligible_tokens")  # fmt: skip
RATE_SOURCES = {  # matched arm tag -> (source arm, metric) (plan 1.2: RAND_TOK_25 <- TRUST_90, ...)
    "RAND_TOK_25": ("TRUST_90", "p_tok"),
    "RAND_TOK_10": ("TRUST_50", "p_tok"),
    "RAND_DIS_50": ("TRUST_50", "r_dis"),
    "KV_COPY_RAND": ("KV_COPY_EASY", "p_copy"),
}
METRIC_FIELDS = {"p_tok": ("escalated_tokens", "total_tokens"), "r_dis": ("disagreements_overridden",
                 "disagreements_total"), "p_copy": ("kv_overwritten_tokens", "kv_eligible_tokens")}  # fmt: skip


def counter_row(arm: str, iid: str, stats: dict) -> dict:
    """The counters-only row of one (id, arm): ids and the integer counters the arm has (absent counters are null)."""
    row = {"arm": arm, "id": iid}
    for k in COUNTER_FIELDS[2:]:
        v = stats.get(k)
        row[k] = None if v is None else int(v)
    return row


def check_counter_row(row: dict) -> None:
    """Strict allowlist: exactly COUNTER_FIELDS, ids as strings, counters null or non-negative ints."""
    if set(row) != set(COUNTER_FIELDS):
        raise ValueError(f"counters row has keys {sorted(row)}; allowed exactly {list(COUNTER_FIELDS)}")
    if not isinstance(row["arm"], str) or not isinstance(row["id"], str):
        raise ValueError("counters row: arm / id must be strings")
    for k in COUNTER_FIELDS[2:]:
        v = row[k]
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
            raise ValueError(f"counters row {row['id']}/{row['arm']}: {k}={v!r}")


def blind_rate(rows: list[dict], source_arm: str, metric: str, ids: list[str], ndigits: int = 4) -> dict:
    """The frozen pooled rate of ``source_arm`` from counters rows: exactly one valid row per id of the frozen ``ids``
    (a duplicate, a missing id or an extra id is refused), metric = sum numerator / sum denominator, rounded."""
    num_k, den_k = METRIC_FIELDS[metric]
    mine = [r for r in rows if r["arm"] == source_arm]
    for r in mine:
        check_counter_row(r)
    seen = Counter(r["id"] for r in mine)
    dup = sorted(i for i, c in seen.items() if c > 1)
    if dup:
        raise ValueError(f"{len(dup)} duplicate {source_arm} rows (e.g. {dup[:3]})")
    want = set(ids)
    if len(want) != len(ids):
        raise ValueError("the frozen id list has duplicates")
    missing, extra = sorted(want - set(seen)), sorted(set(seen) - want)
    if missing or extra:
        raise ValueError(f"{source_arm}: coverage is not the frozen id set ({len(missing)} missing, {len(extra)} extra)")
    num = den = 0
    for r in mine:
        if r[num_k] is None or r[den_k] is None:
            raise ValueError(f"{r['id']}/{source_arm}: no {num_k}/{den_k}")
        if r[num_k] > r[den_k]:
            raise ValueError(f"{r['id']}/{source_arm}: {num_k} > {den_k}")
        num += r[num_k]
        den += r[den_k]
    if den <= 0:
        raise ValueError(f"{source_arm}: zero {den_k}")
    return {"source_arm": source_arm, "metric": metric, "rate": round(num / den, ndigits), "n_items": len(mine),
            num_k: num, den_k: den}  # fmt: skip


def matched_arm_spec(tag: str, rate: float) -> str:
    return f"{tag}={rate:.4f}"


# ------------------------------------------------------------------------------------------- calA_60 selector
CALA60_COUNTS = {"bfcl": 3, "crux": 11, "gsm8k": 10, "ifeval": 6, "math": 11, "mmlu_pro": 6, "proc": 13}  # plan 3.2
CALA60_SHA256 = "9f5d5c1b152e9220308fa8ce71660ebaa90104b0a1529f88346375b4fef769de"  # re-derived 2026-12-07
CAL_FAMILY_N = {"bfcl": 10, "crux": 32, "gsm8k": 30, "ifeval": 18, "math": 32, "mmlu_pro": 18, "proc": 40}


def cala60_ids(rows: Iterable[dict], family: Callable[[str], str]) -> list[str]:
    """Plan 3.2 (literal): alphabetical family order, per family the first n_f ids by ascending sha256(id), n_f from
    CALA60_COUNTS; a strict subset of calA_90 (whose per-family order is the same)."""
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by[family(str(r["domain"]))].append(str(r["id"]))
    if sorted(by) != sorted(CALA60_COUNTS):
        raise ValueError(f"families {sorted(by)} are not calA_60's {sorted(CALA60_COUNTS)}")
    out: list[str] = []
    for f in sorted(by):
        out += sorted(by[f], key=sha_key)[: CALA60_COUNTS[f]]
    return out


def post_strat_weights(ids: list[str], fam_of: dict[str, str]) -> dict[str, float] | None:
    """w_f = N_f / n_f over the cal-A family totals when the sample's family weights are not uniform (calA_60);
    None when they are (calA_90: exactly 2.0 for every family)."""
    n = Counter(fam_of[i] for i in ids)
    w = {f: CAL_FAMILY_N[f] / c for f, c in n.items()}
    return None if len({round(x, 12) for x in w.values()}) == 1 else w


# ------------------------------------------------------------------------------------- W0 path parity (near ties)
def bf16_ulp(x: float) -> float:
    """The bf16 spacing at |x| (8 significant bits: 2^(floor(log2|x|) - 7))."""
    ax = abs(float(x))
    if ax == 0.0 or not math.isfinite(ax):
        return 2.0**-133
    return 2.0 ** (math.floor(math.log2(ax)) - 7)


def _np32(x):
    import numpy as np  # noqa: PLC0415

    if _is_torch(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _row_stats(a, b) -> tuple[float, float, bool]:
    """(max |a - b|, max over elements of |a - b| / bf16_ulp(max(|a|, |b|)) (ELEMENTWISE: a large logit elsewhere in
    the row never widens the tolerance of the chosen tokens; Astra re-review #3), bitwise equal) in float32. An exactly
    zero pair has ulp 2^-133 (equality required); a non-finite element anywhere is an infinite distance."""
    import numpy as np  # noqa: PLC0415

    if _is_torch(a) or _is_torch(b):
        import torch  # noqa: PLC0415

        ta, tb = torch.as_tensor(a), torch.as_tensor(b)
        bitwise = ta.dtype == tb.dtype and bool(torch.equal(ta, tb.to(ta.device)))
    else:
        bitwise = bool(np.array_equal(np.asarray(a), np.asarray(b)))
    x, y = _np32(a), _np32(b)
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return math.inf, math.inf, False
    d = np.abs(x - y)
    m = np.maximum(np.abs(x), np.abs(y))
    with np.errstate(divide="ignore"):
        e = np.where(m > 0, np.floor(np.log2(np.where(m > 0, m, 1.0))) - 7.0, -133.0)
    ulp = np.exp2(e)
    return float(d.max()), float((d / ulp).max()), bitwise


def _argmax(row) -> int:
    return int(_np32(row).argmax())


def mutual_contenders(ref_row, row, i: int, j: int) -> bool:
    """A near tie between the two runs' chosen tokens i (reference) and j (candidate): in EACH row the other run's
    token is within one bf16 ulp of that row's top1 (r[i] - r[j] < ulp(r[i]) and c[j] - c[i] < ulp(c[j]))."""
    r, c = _np32(ref_row), _np32(row)
    return bool(r[i] - r[j] < bf16_ulp(r[i]) and c[j] - c[i] < bf16_ulp(c[j]))


PARITY_TOL_ULPS = 2.0  # W0's recorded logit tolerance (ELEMENTWISE bf16 ulps) on forced-identical inputs


def compare_paths(ref_toks: list[int], ref_rows: list, toks: list[int], rows: list,
                  tol_ulps: float = PARITY_TOL_ULPS, require_bitwise: bool = False,
                  ref_decided: list[int] | None = None, decided: list[int] | None = None) -> dict:  # fmt: skip
    """W0 parity of a candidate path against a reference (Astra re-review #3). The candidate runs FORCED along the
    reference tokens (``run_arm(force=...)``), so both see identical inputs at every step and the walk continues
    past a near tie instead of stopping there. At every step: (a) every logit within ``tol_ulps`` ELEMENTWISE bf16
    ulps; (b) the two runs' chosen tokens (each row's argmax, the token its path decides) compared; a different
    choice is accepted only as a MUTUAL near tie (:func:`mutual_contenders`). ``bitwise`` is reported separately and
    with ``require_bitwise`` (TRUST+-inf, KV_COPY_NOOP, STOCK repeat) anything less fails. Verdicts: ``bitwise`` /
    ``within_tol`` / ``near_tie`` (pass), ``FAIL_not_bitwise``, ``FAIL_logit_tol``, ``FAIL_divergence``,
    ``FAIL_length``, ``FAIL_forced_tokens`` (the candidate did not emit the reference tokens), ``FAIL_decision_row``
    (a run's recorded decision is not the argmax of the row it reported for that step).

    ``ref_decided`` / ``decided`` (Astra review 3 #1): each run's PRE-FORCE decisions (``run_arm(...)["decided"]``).
    When given, (b) compares the two runs' DECISIONS, and every decision must be its own row's argmax, so a path that
    reports one row and emits another token (e.g. TRUST logging the verifier row but emitting the draft token) fails
    even when the logged rows agree bitwise. W0 always passes them."""
    if len(ref_rows) != len(ref_toks) or len(rows) != len(toks):
        raise ValueError("one logit row per emitted token")
    if (ref_decided is None) != (decided is None):
        raise ValueError("give both runs' decisions or neither")
    if decided is not None and (len(ref_decided) != len(ref_toks) or len(decided) != len(toks)):
        raise ValueError("one decision per emitted token")
    out: dict = {"tol_ulps": tol_ulps, "steps_ref": len(ref_toks), "steps": len(toks), "first_divergence": None,
                 "near_ties": [], "require_bitwise": require_bitwise}  # fmt: skip
    if len(ref_toks) != len(toks):
        out.update(verdict="FAIL_length", ok=False, bitwise=False)
        return out
    if list(ref_toks) != list(toks):
        k = next(i for i, (x, y) in enumerate(zip(ref_toks, toks, strict=True)) if x != y)
        out.update(verdict="FAIL_forced_tokens", ok=False, bitwise=False, first_divergence=k)
        return out
    bitwise, max_abs, max_ulps = True, 0.0, 0.0
    fail = None
    out["decisions_compared"] = decided is not None
    for k in range(len(toks)):
        d, du, eq = _row_stats(ref_rows[k], rows[k])
        bitwise &= eq
        max_abs, max_ulps = max(max_abs, d), max(max_ulps, du)
        if du > tol_ulps and fail is None:
            fail = ("FAIL_logit_tol", k)
        if decided is not None:
            i, j = int(ref_decided[k]), int(decided[k])
            if (i != _argmax(ref_rows[k]) or j != _argmax(rows[k])) and fail is None:
                fail = ("FAIL_decision_row", k)
        else:
            i, j = _argmax(ref_rows[k]), _argmax(rows[k])
        if i != j:
            if out["first_divergence"] is None:
                out["first_divergence"] = k
            if mutual_contenders(ref_rows[k], rows[k], i, j):
                out["near_ties"].append(k)
            elif fail is None:
                fail = ("FAIL_divergence", k)
    out.update(max_abs=max_abs, max_ulps=max_ulps, bitwise=bitwise, n_near_ties=len(out["near_ties"]))
    if fail is not None:
        out.update(verdict=fail[0], ok=False, step=fail[1])
    elif bitwise:
        out.update(verdict="bitwise", ok=True)
    elif require_bitwise:
        out.update(verdict="FAIL_not_bitwise", ok=False)
    else:
        out.update(verdict="near_tie" if out["near_ties"] else "within_tol", ok=True)
    return out


def top1_gap(row) -> tuple[float, float]:
    """(top1 logit, top1 - top2) in float32."""
    if _is_torch(row):
        import torch  # noqa: PLC0415

        v = torch.topk(row.float(), 2).values
        return float(v[0]), float(v[0] - v[1])
    import numpy as np  # noqa: PLC0415

    part = np.partition(np.asarray(row, dtype=np.float32), -2)[-2:]
    return float(part[1]), float(part[1] - part[0])


# ------------------------------------------------------------- FP_KV lag metrics (the arm: loopthink_fpkv.py)
def _lag_metrics(base, intv, targets: list[int]) -> dict:
    """Per row (lag 1..n): delta logprob of the stock next token (intervened - base), KL(base || intervened), argmax
    flip; float32 math."""
    if _is_torch(base):
        import torch  # noqa: PLC0415

        lb = torch.log_softmax(base.float(), -1)
        li = torch.log_softmax(intv.float(), -1)
        tg = torch.as_tensor(targets, device=lb.device, dtype=torch.long)[:, None]
        dlp = (li.gather(-1, tg) - lb.gather(-1, tg))[:, 0]
        kl = (lb.exp() * (lb - li)).sum(-1)
        flip = lb.argmax(-1) != li.argmax(-1)
        return {"dlogprob": [float(x) for x in dlp.tolist()], "kl": [float(x) for x in kl.tolist()],
                "flip": [bool(x) for x in flip.tolist()]}  # fmt: skip
    import numpy as np  # noqa: PLC0415

    def lsm(x):
        x = np.asarray(x, dtype=np.float64)
        m = x.max(-1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))

    lb, li = lsm(base), lsm(intv)
    rows = np.arange(len(targets))
    tg = np.asarray(targets)
    return {"dlogprob": [float(x) for x in li[rows, tg] - lb[rows, tg]],
            "kl": [float(x) for x in (np.exp(lb) * (lb - li)).sum(-1)],
            "flip": [bool(x) for x in lb.argmax(-1) != li.argmax(-1)]}  # fmt: skip
