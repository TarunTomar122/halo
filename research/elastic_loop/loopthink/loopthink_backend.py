"""The GPU backend of the loopthink arms (``loopthink_arms.Backend``) on the resident Mini of the elastic harness.

:class:`LTBackend` subclasses ``inkling2_elastic_eval.RunnerSpecBackend`` (same bank discipline: the draft is the
merged p1 set at 1 pass, the verifier the pristine set at 3 passes, a forward under the wrong bank state raises; the
same ``Runner.stock_forward`` calls) with ONE change: past recording is never switched on. No loopthink arm rolls a
cache back, and the recording path takes a different short-conv branch (``LinearAttentionLayer.update_conv_state``
keeps the full history and pads differently), so every cache here runs the exact regime of ``greedy_one``.

Additions: the pass-1 -> pass-2/3 KV slot copy (``loopthink_arms.copy_pass1_to_deep``), a forward with past generated
keys masked out of passes 2..P only (:func:`masked_forward`), the untimed teacher-forced pass of the P1_FREE
diagnostic, and the FP_KV primitives (extend / clone / copy / feed, p1 teacher-forced margins).

The multi-GPU loader, placement and ``Models`` code are untouched: this only drives ``Runner`` segments, which put each
segment's inputs on its own device; a pass-2/3 cache layer lives on the device of its looped layer, so every copy is
device-local.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (HERE, ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import loopthink_arms as LA  # noqa: E402

TF_CHUNK = 256


def deep_offsets_of(R) -> list[int]:
    return LA.deep_offsets(R.L, R.ls, R.le, R.passes)


def copy_deep(R, cache, which: str) -> list[int]:
    """:func:`loopthink_arms.copy_pass1_to_deep` on a Runner's 48-layer cache; the absolute positions written."""
    if len(cache.layers) != R.L + (R.passes - 1) * R.nloop:
        raise RuntimeError(f"KV copy on a cache of {len(cache.layers)} layers at {R.passes} passes")
    n = LA.copy_pass1_to_deep(cache.layers, R.ls, R.le, deep_offsets_of(R), which)
    seq = cache.get_seq_length()
    return list(range(seq - n, seq))


_KV_BRIDGE = None


def set_kv_bridge(bridge) -> None:
    """The ``halo.models.kv_bridge.KVBridge`` the KV_BRIDGE_ALL arm writes with (one per process; None clears)."""
    global _KV_BRIDGE  # noqa: PLW0603
    _KV_BRIDGE = bridge


def load_kv_bridge(path: str, device) -> object:
    """Load a bridge checkpoint dir (``kv_bridge.safetensors`` + config) onto ``device`` in eval mode and install it."""
    from halo.models.kv_bridge import KVBridge  # noqa: PLC0415

    bridge = KVBridge.load(path).to(device).eval()
    set_kv_bridge(bridge)
    return bridge


def bridge_deep(R, cache, bridge=None) -> list[int]:
    """KV_BRIDGE_ALL's write on a Runner's 48-layer cache: every pass-2..P copy of every looped layer gets, at its last
    slot, the bridge's map of that layer's pass-1 last slot. Returns the absolute position written."""
    from halo.models.kv_bridge import write_last_slot  # noqa: PLC0415

    bridge = _KV_BRIDGE if bridge is None else bridge
    if bridge is None:
        raise RuntimeError("KV_BRIDGE_ALL without a bridge: load one with --kv_bridge (set_kv_bridge)")
    if len(cache.layers) != R.L + (R.passes - 1) * R.nloop:
        raise RuntimeError(f"KV bridge write on a cache of {len(cache.layers)} layers at {R.passes} passes")
    if list(bridge.passes) != list(range(2, R.passes + 1)) or sorted(bridge.layer_dims) != list(range(R.ls, R.le)):
        raise RuntimeError(f"bridge layers/passes {sorted(bridge.layer_dims)}/{bridge.passes} vs the Runner's loop")
    write_last_slot(bridge, cache.layers, R.ls, R.le, R.L)
    seq = cache.get_seq_length()
    return [seq - 1]


def _drop_columns(mask, drop, dtype):
    """``mask`` (the eager mask of one attention type: additive float [B, 1, q, kv], a bool keep-mask, or None) with
    the [q, kv] ``drop`` columns removed."""
    import torch  # noqa: PLC0415

    q, kv = drop.shape
    if mask is None:
        mask = torch.zeros((1, 1, q, kv), dtype=dtype, device=drop.device)
    if mask.shape[-2:] != (q, kv):
        raise RuntimeError(f"attention mask {tuple(mask.shape)} vs relative distances {(q, kv)}")
    drop = drop.to(mask.device)
    if mask.dtype == torch.bool:
        return mask & ~drop
    return torch.where(drop, torch.finfo(mask.dtype).min, mask)


def masked_forward(R, ids, cache, kv_drop, last=None, probe=None):
    """``Runner.full_forward`` (``Inkling2LoopTextModel.forward`` segment by segment) at the config's pass count, with
    one change: passes 2..P use attention masks that also drop the key positions ``kv_drop(kv_pos) -> bool tensor``
    selects (never a query's own position). Pre-loop, pass 1 and post-loop layers use the unchanged masks. The key
    positions of each attention type are read off its relative distances (q_pos - kv_pos), so the sliding layers'
    window tail ([-kv_len:] of the cache, offset by the eviction) is indexed exactly as the model indexes it.
    ``kv_drop=None``: no position dropped (the same computation path, for parity baselines). ``probe(key, q_pos,
    kv_pos, before, after)`` (W0 / tests) sees each attention type's query and key positions and its pass-1 and
    pass-2..P masks."""
    import torch  # noqa: PLC0415

    passes = R.passes
    if len(cache.layers) == R.L:
        loop = cache.layers[R.ls : R.le]
        cache.layers += [copy.deepcopy(layer) for layer in loop * (passes - 1)]
    if not torch.is_tensor(ids):
        ids = torch.tensor([list(ids)], device=R.embed_device)
    emb = R.embed(ids)
    ctx = R.ctx(emb, cache, cache.get_seq_length())
    masks, rel, pos = ctx.home
    ctx_deep = ctx
    if kv_drop is not None:
        q_pos = pos[0]
        deep = dict(masks)
        for key in ("full_attention", "sliding_attention"):
            r = rel[key]
            kv_pos = q_pos[0] - r[0]
            drop = kv_drop(kv_pos)[None, :] & (kv_pos[None, :] != q_pos[:, None])
            deep[key] = _drop_columns(masks[key], drop, emb.dtype)
            if probe is not None:
                probe(key, q_pos, kv_pos, masks[key], deep[key])
        ctx_deep = type(ctx)(deep, rel, pos)  # inkling2_self_spec.Ctx: copied to each device on use
    with R.adapter_off():
        h_pre, B_pre = R.run_pre(emb, ctx, cache)
        npre = B_pre.shape[-2]
        h, B = R.run_pass1(h_pre, B_pre, ctx, cache)
        for p in range(1, passes):
            h, B = R.run_pass(p, h_pre, B_pre, h, R.tail(B, npre), ctx_deep, cache)
        return R.head(*R.run_post(h, B, ctx, cache), emb.dtype, last=last)[0]


def _blocked(mask, q: int):
    """Bool [kv] of the columns row ``q`` of an eager mask blocks (additive: <= finfo.min / 2; bool keep-mask: False;
    None blocks nothing)."""
    import torch  # noqa: PLC0415

    if mask is None:
        return None
    row = mask[0, 0, q] if mask.dim() == 4 else mask[q]
    if row.dtype == torch.bool:
        return ~row
    return row <= torch.finfo(row.dtype).min / 2


class MaskColumnCheck:
    """A ``masked_forward`` probe asserting the EXACT pass-2..P mask columns (Astra #4): for every query row q, the
    newly blocked key columns are exactly the absolute positions in [lo, hi) the attention type holds (full layers:
    kv_pos must be 0..q; sliding layers: a contiguous tail ending at q), never q itself, every one of them visible
    before the mask, and every other column unchanged. ``window``: the sliding layers' expected tail length (checked
    when given). Each call appends a record to ``self.calls``; ``ok`` is the AND over calls."""

    def __init__(self, lo: int, hi: int, window: int | None = None):
        self.lo, self.hi, self.window = lo, hi, window
        self.calls: list[dict] = []

    def __call__(self, key, q_pos, kv_pos, before, after):
        import torch  # noqa: PLC0415

        kv = [int(x) for x in kv_pos.tolist()]
        kvs = set(kv)
        rec = {"type": key, "kv_len": len(kv), "kv_first": kv[0], "kv_last": kv[-1], "ok": True, "why": []}
        contiguous = kv == list(range(kv[0], kv[0] + len(kv)))
        if not contiguous:
            rec["why"].append("kv positions not contiguous")
        for qi, q in enumerate(int(x) for x in q_pos.tolist()):
            if key == "full_attention" and kv[0] != 0:
                rec["why"].append(f"full layer kv starts at {kv[0]}, not 0")
            if kv[-1] < q:
                rec["why"].append(f"kv ends at {kv[-1]} before the query {q}")
            if key == "sliding_attention" and self.window is not None and len(kv) > self.window:
                rec["why"].append(f"sliding kv_len {len(kv)} > window {self.window}")
            b, a = _blocked(before, qi), _blocked(after, qi)
            b = torch.zeros(len(kv), dtype=torch.bool, device=a.device) if b is None else b.to(a.device)
            new = (a & ~b).tolist()
            got = sorted(kv[j] for j, x in enumerate(new) if x)
            want = sorted(p for p in range(self.lo, self.hi) if p != q and p in kvs and p <= q)
            vis_before = {kv[j] for j, x in enumerate(b.tolist()) if not x}
            if got != want:
                rec["why"].append(f"q={q}: newly masked {got[:5]}.. ({len(got)}) != expected {want[:5]}.. ({len(want)})")
            if any(p not in vis_before for p in want):
                rec["why"].append(f"q={q}: an expected column was already blocked before the mask")
            if bool((b & ~a).any()):
                rec["why"].append(f"q={q}: a column blocked before is unblocked after")
            if (before is not None and after is not None and after.dtype != torch.bool
                    and not torch.equal(after[0, 0, qi][~(a & ~b)], before[0, 0, qi].to(after.device)[~(a & ~b)])):  # fmt: skip
                rec["why"].append(f"q={q}: an unmasked column changed value")
            rec.setdefault("n_masked", []).append(len(got))
        rec["ok"] = not rec["why"]
        self.calls.append(rec)

    @property
    def ok(self) -> bool:
        return bool(self.calls) and all(c["ok"] for c in self.calls)

    def by_type(self) -> dict:
        out: dict = {}
        for c in self.calls:
            o = out.setdefault(c["type"], {"calls": 0, "ok": True, "n_masked_last": None, "kv_len_last": None})
            o["calls"] += 1
            o["ok"] &= c["ok"]
            o["n_masked_last"], o["kv_len_last"] = c["n_masked"][-1], c["kv_len"]
            if c["why"]:
                o.setdefault("why", []).extend(c["why"][:3])
        return out


def range_drop(lo: int, hi: int):
    return lambda kv_pos: (kv_pos >= lo) & (kv_pos < hi)


def point_drop(p: int):
    return lambda kv_pos: kv_pos == p


_CLS = None


def lt_backend_class():
    """:class:`LTBackend`, built on first use (importing the harness only then, so this module and its pure helpers
    import without it)."""
    global _CLS  # noqa: PLW0603
    if _CLS is None:
        import inkling2_elastic_eval as EV  # noqa: PLC0415

        _CLS = type("LTBackend", (_LTMixin, EV.RunnerSpecBackend), {})
    return _CLS


class _LTMixin:
    """``loopthink_arms.Backend`` on the resident Mini (``--gpu_bank``, draft ``p1``), mixed in before
    ``RunnerSpecBackend``; recording never on."""

    recording = "off"

    def verifier_prefill(self, ids):
        self._need("verifier")
        self.vcache = self._new_cache()
        logits = self._fwd(ids, self.vcache, 1)[-1]
        if len(self.vcache.layers) != self._layers_at(self.vp):
            raise RuntimeError(
                f"verifier cache has {len(self.vcache.layers)} layers, expected {self._layers_at(self.vp)}"
            )
        return logits

    def draft_forward(self, tokens):
        self._need("draft")
        first = self.dcache is None
        if first:
            self.dcache = self._new_cache()
        logits = self._fwd(tokens, self.dcache, 1)[-1]
        if first and len(self.dcache.layers) != self._layers_at(self.dp):
            raise RuntimeError(
                f"draft cache has {len(self.dcache.layers)} layers, expected {self._layers_at(self.dp)}"
            )
        return logits

    def crop_draft(self, n: int) -> None:
        raise RuntimeError("loopthink arms never crop")

    crop_verifier = crop_draft

    def copy_deep(self, which: str) -> list[int]:  # "last" / "all" / "noop" (W0)
        self._need("verifier")
        return copy_deep(self.R, self.vcache, which)

    def bridge_deep(self) -> list[int]:  # KV_BRIDGE_ALL
        self._need("verifier")
        return bridge_deep(self.R, self.vcache)

    def verify_forward_masked(self, tokens, lo: int, hi: int):
        self._need("verifier")
        return masked_forward(self.R, tokens, self.vcache, range_drop(lo, hi) if hi > lo else None)

    def teacher_forced(self, prompt, toks, chunk: int = TF_CHUNK):
        """Rows deciding toks[0..n-1]: the prompt prefill's last row, then toks[:-1] in forwards of <= ``chunk``."""
        self._need("verifier")
        cache = self._new_cache()
        yield self._fwd(prompt, cache, 1)
        rest = list(toks[:-1])
        for i in range(0, len(rest), chunk):
            yield self._fwd(rest[i : i + chunk], cache, None)

    # -- FP_KV (STOCK's numerical regime: verifier_prefill's prompt forward, then verify_forward's width-1 step) --------
    def fp_prefill(self, ids):
        """A fresh 3-pass cache holding ``ids`` (one forward, last row only, as ``verifier_prefill``): (cache, row)."""
        self._need("verifier")
        cache = self._new_cache()
        row = self._fwd(list(ids), cache, 1)[-1]
        if len(cache.layers) != self._layers_at(self.vp):
            raise RuntimeError(f"FP cache has {len(cache.layers)} layers, expected {self._layers_at(self.vp)}")
        return cache, row

    def fp_step(self, cache, tok: int, mask=None, audit: list | None = None):
        """One width-1 forward of ``tok``: ``mask=None`` -> ``verify_forward``'s own call (``_fwd(.., None)``); an int
        p -> the segmented forward with key p dropped from passes 2..3; ``"none"`` -> the segmented forward with
        nothing dropped (W0's mask-path baseline). ``audit`` (W0, Astra review 3 #2): with an int ``mask`` a
        :class:`MaskColumnCheck` of exactly column p rides on this very forward and its record is appended."""
        self._need("verifier")
        if mask is None:
            return self._fwd([int(tok)], cache, None)[-1]
        probe = None
        if audit is not None and mask != "none":
            window = getattr(getattr(self.R, "cfg", None), "sliding_window_size", None)
            probe = MaskColumnCheck(int(mask), int(mask) + 1, window=window)
        row = masked_forward(self.R, [int(tok)], cache, None if mask == "none" else point_drop(int(mask)),
                             probe=probe)[-1]  # fmt: skip
        if probe is not None:
            audit.append({"ok": probe.ok, "col": int(mask), "by_type": probe.by_type()})
        return row

    def fp_audit_copy(self, base, cache) -> dict:
        """W0: :func:`loopthink_arms.audit_copy_last` of a clone after ``fp_copy_last`` against its base."""
        out = LA.audit_copy_last(base.layers, cache.layers, self.R.ls, self.R.le, deep_offsets_of(self.R))
        out["seq_len"] = int(cache.get_seq_length())
        return out

    def fp_clone(self, cache):
        return copy.deepcopy(cache)

    def fp_copy_last(self, cache) -> list[int]:
        return copy_deep(self.R, cache, "last")

    def fp_p1_margins_all(self, seq, nf=None, chunk: int = TF_CHUNK) -> list[float]:
        """p1 (1 pass) teacher-forced over ``seq``: the top1 - top2 margin of the row after ingesting each absolute
        position (source selection only; never compared bitwise). ``nf`` (a ``NonFinite``) scans every FULL logit
        block before the top-two reduction (Astra review 3 #2: a -inf below the top two never reaches a margin)."""
        out: list[float] = []
        self.use_draft()
        try:
            cache = self._new_cache()
            for i in range(0, len(seq), chunk):
                lg = self._fwd(list(seq[i : i + chunk]), cache, None)
                if nf is not None:
                    nf.scan(lg)
                out += LA.rows_top1_margin(lg)[1]
        finally:
            self.use_verifier()
        return out

    def peaks_reset(self) -> None:
        import torch  # noqa: PLC0415

        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)

    def peaks(self) -> dict:
        import torch  # noqa: PLC0415

        return {f"cuda:{i}": {"alloc_gib": round(torch.cuda.max_memory_allocated(i) / 2**30, 2),
                              "reserved_gib": round(torch.cuda.max_memory_reserved(i) / 2**30, 2)}
                for i in range(torch.cuda.device_count())}  # fmt: skip

    def reset(self) -> None:
        super().reset()
