"""``skippld_bridge:<T>[:look...]``: the skip + p1-PLD + spec-bonus decoder (``inkling2_skippld.skip_pld_decode``,
unchanged: the same gate, lookup, escalation, bonus, cursors and timer) on a verifier backend whose catch-up writes the
KV bridge's pass-2/3 keys and values for the tokens it ingests without needing their rows.

Where the 3-loop KV of an unverified token comes from. ``skip_pld_decode`` emits confident draft tokens without the
verifier; the verifier owes them (``S[vcur:]``) and ingests them at the next escalation in ONE forward over
``[owed..., d_t]`` (``ingest``: chunks of <= 256), asking for the last ``last`` rows only (the row of the last emitted
token and the tentative's). In the frozen arm (``RunnerSkipBackend.forward`` -> ``Runner.stock_forward``) every
owed token runs all 48 layer slots: pre-loop 0-5, the loop 6-17 three times, post-loop 18-23.

:class:`BridgeSkipBackend` changes only that verifier catch-up (a started cache, ``len(tokens) > last``). With
``n_b = len(tokens) - last`` bridged tokens (every token whose row is not asked for) and the ``last`` row tokens:

1. pre-loop and pass 1 over all tokens (as stock: the pass-1 KV of 6-17 and the 0-5 KV are exact);
2. per looped layer ``i`` and pass ``p`` in 2..3: the bridged tokens' pass-``p`` keys / values <- the bridge's map of
   their pass-1 cache rows (``KVBridge``: pass-1 + low-rank residual), appended to cache layer ``i + offset(p)``
   through its own ``update``; its short-conv states get the same tokens' pass-1 pre-conv columns (the conv
   history the pass-``p`` projections would have left; a zero bridge makes the whole write a pass-1 copy);
3. passes 2..3 over the ``last`` row tokens only, attending to the bridged rows;
4. post-loop over all tokens: the bridged tokens enter it with their pass-1 hidden and block states (the 1-loop
   trajectory, exactly what a 1-pass forward feeds the post-loop layers), the row tokens with their pass-3 states;
5. the head over the ``last`` rows.

So the bridged tokens cost 24 layer slots (0-5, 6-17 once, 18-23) instead of 48, inside the same single forward; no
extra forward, bank switch or host sync. Every other verifier forward (the prefill, a catch-up with nothing to
bridge, e.g. consecutive escalations) is the frozen arm's ``stock_forward`` call, so at ``T = +inf`` the arm is the
frozen arm call for call. Cache lengths stay equal across all 48 layers (the decoder's ``seq_len`` cursor check
covers the bridged layers), past recording works as before (``crop`` after every forward).

Backend telemetry (``stats["bridge"]``): ``bridge_forwards`` / ``bridge_tokens`` (catch-ups that bridged, tokens
bridged = tokens whose 3-loop work was skipped), ``verify_tokens_3loop`` (verifier tokens that ran all 3 passes,
the prefill excluded), ``loop_slots_saved`` (bridged tokens x 24), and ``nonfinite``: None on a timed decode (no
check runs inside the timer); with ``check_nonfinite=True`` (an UNTIMED replay) the non-finite values in every
verifier row this backend returned plus every bridged key / value written (device-side sums, read once at the end).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import inkling2_skippld as SK

BRIDGE_PROTOCOL = "skippld-bridge-v1"
BRIDGE_ARM_RE = re.compile(r"^skippld_bridge(:.*)$")


@dataclass(frozen=True)
class BridgeArm(SK.SkipArm):
    """A :class:`inkling2_skippld.SkipArm` (p1 draft only) whose verifier catch-up bridges the row-less tokens."""

    @property
    def arm(self) -> str:
        return "skippld_bridge" + SK.SkipArm.arm.fget(self).removeprefix("skippld")

    @property
    def model(self) -> str:
        return f"skippld_bridge{self.draft}"


def parse_bridge_arm(part: str) -> BridgeArm | None:
    """``skippld_bridge:<T>[:look<MIN_N>[-<MAX_N>]x<L>][:retry]``, or None when ``part`` is not one."""
    m = BRIDGE_ARM_RE.match(part.strip())
    if m is None:
        return None
    sa = SK.parse_skip_arm("skippld" + m.group(1))
    if sa is None or sa.draft != SK.DEFAULT_DRAFT or sa.max_new is not None:
        raise ValueError(f"bad bridge arm {part!r} (skippld_bridge:<T>[:look...][:retry], p1 draft, no @CAP)")
    return BridgeArm(sa.T, sa.draft, sa.lookup, sa.retry, None)


def place_bridge(bridge, R):
    """Each looped layer's bridge maps on that layer's device (a split model needs no cross-GPU copy for a write)."""
    for name in list(bridge.down.keys()):
        layer = int(name[1:].split("_p")[0])
        dev = R.layer_dev[layer]
        bridge.down[name].to(dev)
        bridge.up[name].to(dev)
    return bridge


def check_bridge(bridge, R) -> None:
    if list(bridge.passes) != list(range(2, R.passes + 1)) or sorted(bridge.layer_dims) != list(range(R.ls, R.le)):
        raise RuntimeError(f"bridge layers/passes {sorted(bridge.layer_dims)}/{bridge.passes} vs the Runner's loop "
                           f"({R.ls}..{R.le - 1}, {R.passes} passes)")  # fmt: skip


def write_bridged(R, bridge, cache, n_new: int, n_bridge: int, nonfinite=None) -> int:
    """Step 2: the first ``n_bridge`` of the ``n_new`` tokens pass 1 just appended -> every pass-2..P copy of every
    looped layer (keys / values from the bridge, short-conv columns from pass 1). Returns the layers written."""
    from halo.models.kv_bridge import deep_offset  # noqa: PLC0415

    r = n_new - n_bridge
    if n_bridge < 1 or r < 1:
        raise ValueError(f"n_new={n_new}, n_bridge={n_bridge}")
    written = 0
    for i in range(R.ls, R.le):
        src = cache.layers[i]
        if not getattr(src, "record_past", False):
            raise RuntimeError(f"bridge write on cache layer {i} without past recording")
        if src.keys.shape[-2] < n_new:
            raise RuntimeError(f"cache layer {i} holds {src.keys.shape[-2]} rows, < the {n_new} just ingested")
        k1, v1 = src.keys[:, :, -n_new:-r, :], src.values[:, :, -n_new:-r, :]
        convs = {}
        for j in range(src.number_of_states):
            if src.is_conv_states_initialized[j]:
                cs = src.conv_states[j]
                if cs.shape[-1] < n_new:
                    raise RuntimeError(f"cache layer {i} conv state {j}: {cs.shape[-1]} columns < {n_new}")
                convs[j] = cs[..., -n_new:-r]
        for p in bridge.passes:
            dst_idx = i + deep_offset(R.L, R.ls, R.le, p)
            dst = cache.layers[dst_idx]
            k, v = bridge(i, p, k1, v1)
            if nonfinite is not None:
                nonfinite(k)
                nonfinite(v)
            cache.update(k.to(dst.keys.dtype), v.to(dst.values.dtype), dst_idx)
            for j, cols in convs.items():
                if not dst.is_conv_states_initialized[j]:
                    raise RuntimeError(f"cache layer {dst_idx} conv state {j} not started")
                cache.update_conv_state(cols.clone(), dst_idx, state_idx=j, conv_kernel_size=dst.conv_kernel_size[j])
            written += 1
    return written


def fused_forward(R, bridge, ids, cache, n_bridge: int, last: int, nonfinite=None):
    """``Runner.full_forward`` with the first ``n_bridge`` tokens bridged (module docstring, steps 1-5): logits of the
    last ``last`` positions (``last = len(ids) - n_bridge``), ``[last, V]``."""
    import torch  # noqa: PLC0415

    if not torch.is_tensor(ids):
        ids = torch.tensor([list(ids)], device=R.embed_device)
    n = ids.shape[1]
    if n_bridge < 1 or n - n_bridge != last:
        raise ValueError(f"fused forward: {n} tokens, n_bridge={n_bridge}, last={last}")
    passes = R.passes
    if len(cache.layers) != R.L + (passes - 1) * R.nloop:
        raise RuntimeError(f"bridged catch-up on a cache of {len(cache.layers)} layers at {passes} passes")
    cursor = cache.get_seq_length()
    emb = R.embed(ids)
    ctx = R.ctx(emb, cache, cursor)
    with R.adapter_off():
        h_pre, B_pre = R.run_pre(emb, ctx, cache)
        npre = B_pre.shape[-2]
        h1, B1 = R.run_pass1(h_pre, B_pre, ctx, cache)
        write_bridged(R, bridge, cache, n, n_bridge, nonfinite)
        view = R.mask_view([(i, cache.layers[i + R.offset(1)]) for i in range(R.ls, R.le)])
        ctx_t = R.ctx(emb[:, n_bridge:], view, cursor + n_bridge)
        h_pre_t, B_pre_t = h_pre[:, n_bridge:], B_pre[:, n_bridge:]
        h, B = h1[:, n_bridge:], B1[:, n_bridge:]
        for p in range(1, passes):
            h, B = R.run_pass(p, h_pre_t, B_pre_t, h, R.tail(B, npre), ctx_t, cache)
        h_post = torch.cat([h1[:, :n_bridge].to(h.device), h], dim=1)
        B_post = torch.cat([B1[:, :n_bridge].to(B.device), B], dim=1)
        return R.head(*R.run_post(h_post, B_post, ctx, cache), emb.dtype, last=last)[0]


class BridgeSkipBackend(SK.RunnerSkipBackend):
    """:class:`inkling2_skippld.RunnerSkipBackend` whose started-verifier forwards with row-less tokens go through
    :func:`fused_forward`; everything else is the parent's call."""

    def __init__(self, models, draft: str, bridge, draft_passes: int = 1, verify_passes: int = 3,
                 check_nonfinite: bool = False):  # fmt: skip
        super().__init__(models, draft, draft_passes, verify_passes)
        self._init_bridge(bridge, check_nonfinite)

    def _init_bridge(self, bridge, check_nonfinite: bool = False) -> None:
        check_bridge(bridge, self.R)
        self.bridge = bridge
        self.check_nonfinite = check_nonfinite
        self.bstats = {"bridge_forwards": 0, "bridge_tokens": 0, "verify_catchups": 0, "verify_tokens_3loop": 0}
        self._bad: dict = {}

    def _nonfinite(self, t) -> None:
        import torch  # noqa: PLC0415

        if not self.check_nonfinite:
            return
        nf = (~torch.isfinite(t)).sum()
        prev = self._bad.get(nf.device)
        self._bad[nf.device] = nf if prev is None else prev + nf

    def nonfinite_count(self) -> int | None:
        if not self.check_nonfinite:
            return None
        return int(sum(int(x) for x in self._bad.values()))

    def forward(self, which: str, tokens: list[int], last: int):
        if which != "v":
            return super().forward(which, tokens, last)
        if self.caches["v"] is None:  # the prefill: the parent's call
            out = super().forward(which, tokens, last)
            self._nonfinite(out)
            return out
        if self.live != "v":
            raise RuntimeError(f"v forward with the bank in state {self.live!r}")
        self.bstats["verify_catchups"] += 1
        n_bridge = len(tokens) - last
        if n_bridge < 1:
            out = super().forward(which, tokens, last)
            self.bstats["verify_tokens_3loop"] += len(tokens)
        else:
            import torch  # noqa: PLC0415

            ids = torch.tensor([list(tokens)], device=self.R.embed_device)
            out = fused_forward(self.R, self.bridge, ids, self.caches["v"], n_bridge, last,
                                self._nonfinite if self.check_nonfinite else None)  # fmt: skip
            self.bstats["bridge_forwards"] += 1
            self.bstats["bridge_tokens"] += n_bridge
            self.bstats["verify_tokens_3loop"] += last
        self._nonfinite(out)
        return out


def bridge_stats(be: BridgeSkipBackend, R) -> dict:
    loop_slots = (R.passes - 1) * R.nloop  # the slots a bridged token skips: passes 2..P of the looped layers
    s = dict(be.bstats)
    total = s["bridge_tokens"] + s["verify_tokens_3loop"]
    s.update(protocol=BRIDGE_PROTOCOL, loop_slots_per_bridged_token=loop_slots,
             loop_slots_saved=s["bridge_tokens"] * loop_slots,
             bridged_share_of_catchup_tokens=(s["bridge_tokens"] / total) if total else 0.0,
             nonfinite=be.nonfinite_count())  # fmt: skip
    return s


def skippld_bridge_one(models, ba: BridgeArm, ids: list[int], max_new: int, stop, bridge, *,
                       check_nonfinite: bool = False, **kw) -> dict:  # fmt: skip
    """:func:`inkling2_skippld.skippld_one` on a :class:`BridgeSkipBackend`; ``stats["bridge"]`` holds the backend's
    telemetry. ``check_nonfinite`` only on an untimed replay. Leaves the bank pristine at ``ba.verify_passes`` (also
    after an exception)."""
    import torch  # noqa: PLC0415

    EV = __import__("inkling2_elastic_eval")
    be = BridgeSkipBackend(models, ba.draft, bridge, ba.draft_passes, ba.verify_passes, check_nonfinite)
    bank = models.gpu_bank
    try:
        with torch.inference_mode():
            res = SK.skip_pld_decode(be, ids, T=ba.T, max_new=max_new, stop=stop, lookup=ba.lookup, retry=ba.retry,
                                     **kw)  # fmt: skip
            res["stats"]["bridge"] = bridge_stats(be, models.R)  # after the decode's clock stopped
    finally:
        if bank.dirty or bank.current != EV.GpuDepthWeightBank.PRISTINE:
            bank.force_pristine()
        EV._set_loop_passes(bank._configs, ba.verify_passes)
        models.bank.current = "mini"
    if models.gpu_bank.current != EV.GpuDepthWeightBank.PRISTINE or models.R.passes != ba.verify_passes:
        raise RuntimeError("skip-bridge decode did not restore the pristine verifier")
    return res


def skippld_bridge_record(tok, sp, item, ba: BridgeArm, p_ids, res: dict, rule, effort, max_new: int) -> dict:
    r = SK.skippld_record(tok, sp, item, ba, p_ids, res, rule, effort, max_new)
    r["skippld_bridge"] = res["stats"]["bridge"]
    return r
