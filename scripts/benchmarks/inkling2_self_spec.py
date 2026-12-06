#!/usr/bin/env python
"""Self-speculative decoding for Inkling-2-Mini: a Pass-1 draft verified by the stock Pass-3 model, greedy.

Inkling-2-Mini runs layers 0-5 (pre-loop), the looped layers 6-17 three times (passes 1-3, passes 2 and 3 reading
messages from the previous pass) and layers 18-23 (post-loop). Its 48 logical cache layers are 0-5, pass 1 at 6-17,
post-loop at 18-23, pass 2 at 24-35 (cache offset 18) and pass 3 at 36-47 (cache offset 30). The draft is the same
weights at one pass: 0-5, pass 1, 18-23 and the LM head (with a LoRA on 18-23 when ``--adapter_dir`` is given).

Adapters stack: ``--backbone_adapter_dir`` (Play A's full-model adapter, any layers) is merged into the base weights at
load, so the draft and the verifier both run it and parity is against the adapted model's serial Pass-3;
``--adapter_dir`` (Play B's post-loop coda, layers 18-23 only) stays a live PEFT adapter the verifier switches off.

Two decoders, both greedy-exact against the stock model by construction:

* ``independent`` (reference): the draft keeps a 24-layer cache of its own, and verification is the stock model
  forward over the round's tokens on the stock 48-layer cache (all 48 layer calls).
* ``split`` (shared-prefix split forward): for a given token the draft's layers 0-17 compute exactly what the
  verifier's pre-loop and first pass compute, so their cache layers are shared and each draft step records its
  pre-loop hidden and block states and its pass-1 hidden states and pass-1 blocks. Verification runs only pass 2,
  pass 3 and a post-loop bank of its own from those records, with masks, relative distances and positions from the
  verifier's cursor (the shared layers are ahead of it by the round's tokens). The draft's post-loop runs on a second
  bank of 18-23, both banks filled at prefill, so a draft adapter on 18-23 never reaches the verifier's cache.

A round runs S draft steps (inputs: the last emitted token, then the drafts), verifies the S drafts in one forward of
width S, emits the accepted prefix plus the verifier's token at the first mismatch (S tokens on full acceptance, the
same emission as S - 1 drafts plus a bonus token), and crops every cache bank by S - emitted. The short-convolution
states and sliding-window layers keep their past for that rollback via ``activate_past_recording``, switched on after
prefill.

Subcommands:
  tiny    fp32 logic parity on a random tiny Inkling2Loop (sliding window 16), every decoder and forced pattern;
          ``--fake_backbone_adapter`` / ``--fake_adapter`` add a random Play A / Play B adapter
  parity  greedy parity on the release model against stock serial greedy decoding
  bench   Phase-0: teacher-forced pass agreement, speculative acceptance, CUDA-synchronized step timings, oracle and
          real speedups for both decoders
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
import traceback

import torch
import torch.nn.functional as F
import transformers.core_model_loading as cml
import transformers.models.inkling2_loop.modeling_inkling2_loop as M
import yaml
from accelerate.hooks import remove_hook_from_module
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoTokenizer, DynamicCache
from transformers.cache_utils import Cache
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM,
    Inkling2LoopForConditionalGeneration,
)

# --------------------------------------------------------------------------------------------------------------------
# utilities


def sync_all() -> None:
    if torch.cuda.is_available():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


class Clock:
    """``clock()`` returns perf_counter seconds, after synchronizing every GPU when ``synced``."""

    def __init__(self, synced: bool):
        self.synced = synced

    def __call__(self) -> float:
        if self.synced:
            sync_all()
        return time.perf_counter()


def median(values):
    return statistics.median(values) if values else None


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


# --------------------------------------------------------------------------------------------------------------------
# the model, layer by layer


class Ctx:
    """Masks, relative distances and positions of one forward, copied once to each device that needs them."""

    def __init__(self, masks, rel, pos):
        self.home = (masks, rel, pos)
        self.by_dev = {}

    def on(self, dev):
        if dev not in self.by_dev:
            mv = lambda t: t.to(dev) if torch.is_tensor(t) else t  # noqa: E731
            masks, rel, pos = self.home
            self.by_dev[dev] = ({k: mv(v) for k, v in masks.items()}, {k: mv(v) for k, v in rel.items()}, mv(pos))
        return self.by_dev[dev]


def strip_accelerate_hooks(model) -> bool:
    """Drop every accelerate dispatch hook ``from_pretrained(device_map=...)`` attached; True when there were any.
    Spread over several GPUs, the per-module hooks re-send every input (the cache objects included) at each layer
    call: ~6.7 s per decode step even on a tiny model across 2 A6000s, against ~0.5 s without them."""
    if not any(hasattr(m, "_hf_hook") for m in model.modules()):
        return False

    remove_hook_from_module(model, recurse=True)
    return True


PLAY_A_RECIPE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "examples",
    "sft",
    "inkling2",
    "inkling2-mini-silent-sql.yaml",
)


def play_a_lora_regex() -> str:
    """Play A's ``lora_target_modules``: every layer's attention and the looped layers' message gates (264 on Mini)."""
    with open(PLAY_A_RECIPE) as f:
        return yaml.safe_load(f)["lora_target_modules"]


def merge_backbone_adapter(model, adapter_dir: str):
    """A PEFT adapter merged into the base weights once (``merge_and_unload``): plain modules again, active at every
    pass count and in every forward, the verifier's included, at no per-step LoRA cost."""
    peft_model = PeftModel.from_pretrained(model, adapter_dir)
    n_lora = sum(1 for n, _ in peft_model.named_modules() if n.endswith("lora_A"))
    if n_lora == 0:
        raise ValueError(f"{adapter_dir}: no LoRA modules were attached")
    merged = peft_model.merge_and_unload()
    left = [n for n, _ in merged.named_modules() if "lora_" in n]
    if left:
        raise RuntimeError(f"{adapter_dir}: LoRA modules survived the merge: {left[:4]}")
    merged.eval()
    log(f"backbone adapter {adapter_dir}: {n_lora} LoRA modules merged into the base weights")
    return merged, n_lora


class Runner:
    """Inkling2Loop's text forward split into its segments, over any cache whose ``layers`` hold the right cache layer
    at each logical index. Mirrors ``Inkling2LoopTextModel.forward`` (transformers 5.24.1) call for call. The decoders
    below need the release's 3 passes; ``stock_forward`` / ``full_forward`` run whatever ``loop_num_passes`` the
    config holds at call time."""

    def __init__(self, model, peft_model=None):
        self.model = model
        inner = model.model
        self.lm = inner.language_model if hasattr(inner, "language_model") else inner
        self.cfg = self.lm.config
        cfg = self.cfg
        self.ls, self.le, self.L = cfg.loop_layer_index_start, cfg.loop_layer_index_end, cfg.num_hidden_layers
        self.nloop = self.le - self.ls
        self.is_full = [t != "hybrid_sliding" for t in cfg.layer_types]
        self.peft = peft_model
        self.embed_device = self.lm.embed_tokens.weight.device
        # No accelerate hooks on any layout. On one device the stock forward runs as is; spread over several, each
        # segment's inputs are placed on its module's device here instead (``full_forward``).
        self.stripped_hooks = strip_accelerate_hooks(model)
        devices = {p.device for p in model.parameters()}
        self.manual = len(devices) > 1
        self.layer_dev = [next(layer.parameters()).device for layer in self.lm.layers]
        self.message_dev = self.lm.message_input.query.device
        self.final_dev = self.lm.final_input.query.device
        self.norm_dev = self.lm.norm.weight.device
        self.head_dev = model.lm_head.weight.device

    @property
    def passes(self) -> int:
        return self.cfg.loop_num_passes

    def offset(self, p: int) -> int:
        """Pass ``p`` (0-based) reads cache layer ``layer_idx + offset(p)``: 0, 18, 30, 42, ... on the release."""
        return 0 if p == 0 else self.L + (p - 1) * self.nloop - self.ls

    def require_three_passes(self):
        if self.passes != 3:
            raise ValueError(f"the speculative decoders verify against 3 loop passes, the config holds {self.passes}")

    # -- adapter ------------------------------------------------------------------------------------------------------
    def adapter_off(self):
        if self.peft is None:
            return contextlib.nullcontext()
        if getattr(self, "_fast", None) is not None:
            return self._fast_off()
        return self.peft.disable_adapter()

    def enable_merged_draft(self):
        """Replace PEFT's live adapter by a weight swap on the LoRA'd linears only: the draft (default state) runs each
        base linear on a pre-merged ``W + s * B @ A`` copy with the LoRA branch off; ``adapter_off`` swaps the original
        weight tensors back in (the verifier is bit for bit the release). ``disable_adapter`` walks every module of the
        model on each call and the live LoRA adds two small matmuls per module per draft step; this does neither."""
        self.disable_merged_draft()
        from peft.tuners.lora import LoraLayer  # noqa: PLC0415

        fast = []
        with torch.no_grad():
            for _, mod in self.peft.named_modules():
                if not isinstance(mod, LoraLayer):
                    continue
                name = mod.active_adapters[0]
                base = mod.get_base_layer()
                orig = base.weight
                delta = mod.get_delta_weight(name).to(orig.dtype)
                merged = torch.nn.Parameter(orig.data + delta, requires_grad=False)
                fast.append((mod, base, orig, merged))
                mod._disable_adapters = True
                base.weight = merged
        self._fast = fast
        return len(fast)

    def disable_merged_draft(self):
        for mod, base, orig, _ in getattr(self, "_fast", None) or []:
            base.weight = orig
            mod._disable_adapters = False
        self._fast = None

    @contextlib.contextmanager
    def _fast_off(self):
        fast = self._fast
        prev = [base.weight for _, base, _, _ in fast]
        for _, base, orig, _ in fast:
            base.weight = orig
        try:
            yield
        finally:
            for (_, base, _, _), w in zip(fast, prev, strict=True):
                base.weight = w

    # -- caches -------------------------------------------------------------------------------------------------------
    def stock_cache(self) -> DynamicCache:
        """The stock 48-layer cache, extended as ``Inkling2LoopTextModel.forward`` extends it."""
        cache = DynamicCache(config=self.cfg)
        assert len(cache.layers) == self.L, len(cache.layers)
        loop = cache.layers[self.ls : self.le]
        cache.layers += [copy.deepcopy(layer) for layer in loop * (self.passes - 1)]
        return cache

    def draft_cache(self) -> DynamicCache:
        return DynamicCache(config=self.cfg)

    def mask_view(self, layers_by_logical_idx) -> Cache:
        """A cache whose first full-attention and first sliding layers (the ones the mask builders and
        ``get_relative_distance`` read) are given layers of those types."""
        full = next(layer for i, layer in layers_by_logical_idx if self.is_full[i])
        sliding = next(layer for i, layer in layers_by_logical_idx if not self.is_full[i])
        return Cache(layers=[full if f else sliding for f in self.is_full])

    # -- forward pieces -----------------------------------------------------------------------------------------------
    def ctx(self, emb, mask_cache, cursor):
        q = emb.shape[1]
        if mask_cache is not None:
            seen = mask_cache.get_seq_length()
            if seen != cursor:
                raise RuntimeError(f"mask cache at {seen}, cursor at {cursor}")
        pos = (torch.arange(q, device=emb.device) + cursor).unsqueeze(0)
        kw = {
            "config": self.cfg,
            "inputs_embeds": emb,
            "attention_mask": None,
            "cache": mask_cache,
            "position_ids": pos,
        }
        masks = {
            "full_attention": M.create_causal_mask(**kw),
            "sliding_attention": M.create_sliding_window_causal_mask(**kw),
            "linear_attention": M.create_recurrent_attention_mask(**kw),
        }
        rel = {
            "full_attention": M.get_relative_distance(emb, mask_cache, is_sliding=False),
            "sliding_attention": M.get_relative_distance(emb, mask_cache, is_sliding=True),
        }
        return Ctx(masks, rel, pos)

    def _layer(self, i, h, B, ctx, cache, offset=0, messages=None):
        dev = self.layer_dev[i]
        if h.device != dev:
            h, B = h.to(dev), B.to(dev)
        if messages is not None and messages.device != dev:
            messages = messages.to(dev)
        masks, rel, pos = ctx.on(dev)
        layer = self.lm.layers[i]
        kw = {
            "attention_mask": masks[layer.attention_type],
            "relative_distance": rel[layer.attention_type],
            "conv_mask": masks["linear_attention"],
            "cache": cache,
            "position_ids": pos,
        }
        new = layer(h, B, messages, cache_offset=offset, **kw) if messages is not None else layer(h, B, **kw)
        if layer.is_block_boundary:
            B = torch.cat([B.to(h.device), h.unsqueeze(-2)], dim=-2)
        return new, B

    def run_pre(self, emb, ctx, cache):
        h, B = emb, emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1])
        for i in range(self.ls):
            h, B = self._layer(i, h, B, ctx, cache)
        return h, B

    def run_pass1(self, h, B, ctx, cache):
        for i in range(self.ls, self.le):
            h, B = self._layer(i, h, B, ctx, cache)
        return h, B

    def run_pass(self, p, h_pre, B_pre, h_prev, tail_prev, ctx, cache):
        """Pass ``p`` >= 1 from the pre-loop states, with messages from the previous pass's hidden states and the
        blocks it appended after its first (``block_states[..., num_pre_loop_blocks + 1:, :]``)."""
        h, B = h_pre, B_pre
        for j, i in enumerate(range(self.ls, self.le)):
            messages = self.lm.message_input(tail_prev.to(self.message_dev), h_prev.to(self.message_dev), j)
            h, B = self._layer(i, h, B, ctx, cache, self.offset(p), messages)
        return h, B

    def run_post(self, h, B, ctx, cache):
        for i in range(self.le, self.L):
            h, B = self._layer(i, h, B, ctx, cache)
        return h, B

    def head(self, h, B, dtype, last=None):
        h = self.lm.final_input(B.to(self.final_dev), h.to(self.final_dev))[0]
        h = self.lm.norm(h.to(self.norm_dev)).to(dtype)
        if last is not None:
            h = h[:, -last:]
        return self.model.logit_softcap(self.model.lm_head(h.to(self.head_dev)).float())

    @staticmethod
    def tail(B, npre):
        return B[..., npre + 1 :, :]

    def embed(self, ids):
        if not torch.is_tensor(ids):
            ids = torch.tensor([ids], device=self.embed_device)
        return self.lm.embed_tokens(ids.to(self.embed_device))

    # -- stock ----------------------------------------------------------------------------------------------------------
    def stock_forward(self, ids, cache, last=None):
        """The stock Pass-3 forward: ``model(...)`` on one device, its exact layer sequence run here when the model is
        spread over several (the tiny suite checks the two token for token)."""
        if self.manual:
            return self.full_forward(ids, cache, last)
        with self.adapter_off():
            kw = {} if last is None else {"logits_to_keep": last}
            return self.model(input_ids=ids, cache=cache, use_cache=True, **kw).logits[0]

    def full_forward(self, ids, cache, last=None):
        """``Inkling2LoopTextModel.forward`` plus the head, segment by segment, at the config's pass count on the stock
        cache (48 layers at 3 passes), with any draft adapter off."""
        passes = self.passes
        if len(cache.layers) == self.L:
            loop = cache.layers[self.ls : self.le]
            cache.layers += [copy.deepcopy(layer) for layer in loop * (passes - 1)]
        emb = self.embed(ids)
        ctx = self.ctx(emb, cache, cache.get_seq_length())
        with self.adapter_off():
            h_pre, B_pre = self.run_pre(emb, ctx, cache)
            npre = B_pre.shape[-2]
            h, B = self.run_pass1(h_pre, B_pre, ctx, cache)
            for p in range(1, passes):
                h, B = self.run_pass(p, h_pre, B_pre, h, self.tail(B, npre), ctx, cache)
            return self.head(*self.run_post(h, B, ctx, cache), emb.dtype, last=last)[0]

    # -- teacher forcing --------------------------------------------------------------------------------------------------
    def all_pass_logits(self, ids, n_last):
        """Logits of the last ``n_last`` positions at 1, 2 and 3 passes, one cacheless forward (draft = adapter on)."""
        emb = self.embed(ids)
        ctx = self.ctx(emb, None, 0)
        h_pre, B_pre = self.run_pre(emb, ctx, None)
        npre = B_pre.shape[-2]
        h1, B1 = self.run_pass1(h_pre, B_pre, ctx, None)
        out = [self.head(*self.run_post(h1, B1, ctx, None), emb.dtype, last=n_last)[0]]
        h2, B2 = self.run_pass(1, h_pre, B_pre, h1, self.tail(B1, npre), ctx, None)
        with self.adapter_off():
            out.append(self.head(*self.run_post(h2, B2, ctx, None), emb.dtype, last=n_last)[0])
            h3, B3 = self.run_pass(2, h_pre, B_pre, h2, self.tail(B2, npre), ctx, None)
            out.append(self.head(*self.run_post(h3, B3, ctx, None), emb.dtype, last=n_last)[0])
        return out


# --------------------------------------------------------------------------------------------------------------------
# decoder state


class SplitState:
    """Cache banks of the split decoder: the stock 48-layer cache (0-5 and pass 1 shared with the draft, 18-23 the
    verifier's post-loop bank, 24-47 passes 2 and 3) and the draft's own post-loop bank."""

    def __init__(self, R: Runner):
        R.require_three_passes()
        self.cache = R.stock_cache()
        self.post_draft = [copy.deepcopy(layer) for layer in self.cache.layers[R.le : R.L]]
        self.draft_view = Cache(layers=self.cache.layers[: R.le] + self.post_draft)
        off = R.offset(1)
        self.ver_mask = R.mask_view([(i, self.cache.layers[i + off]) for i in range(R.ls, R.le)])
        self.layers = self.cache.layers + self.post_draft
        self.cursor_s = 0  # tokens in the shared and draft banks
        self.cursor_v = 0  # tokens in the verifier banks
        self.rec = []


class IndependentState:
    def __init__(self, R: Runner):
        R.require_three_passes()
        self.cache = R.stock_cache()
        self.draft = R.draft_cache()
        self.draft_view = self.draft
        self.layers = self.cache.layers + self.draft.layers
        self.cursor_s = 0
        self.cursor_v = 0
        self.rec = None


def activate_recording(layers):
    for layer in layers:
        if hasattr(layer, "activate_past_recording"):
            layer.activate_past_recording()


def crop_layers(layers, remove):
    for layer in layers:
        layer.crop(-remove)


def prefill(R: Runner, ids, mode):
    """Prefills every bank of the decoder; returns (state, logits of the first emitted token)."""
    if mode == "split":
        st = SplitState(R)
        emb = R.embed(ids)
        ctx = R.ctx(emb, st.draft_view, 0)
        h_pre, B_pre = R.run_pre(emb, ctx, st.cache)
        npre = B_pre.shape[-2]
        h1, B1 = R.run_pass1(h_pre, B_pre, ctx, st.cache)
        with R.adapter_off():
            h2, B2 = R.run_pass(1, h_pre, B_pre, h1, R.tail(B1, npre), ctx, st.cache)
            h3, B3 = R.run_pass(2, h_pre, B_pre, h2, R.tail(B2, npre), ctx, st.cache)
            logits = R.head(*R.run_post(h3, B3, ctx, st.cache), emb.dtype, last=1)[0, -1]
        R.run_post(h1, B1, ctx, st.draft_view)  # the draft's post-loop bank, adapter on
    else:
        st = IndependentState(R)
        logits = R.stock_forward(ids, st.cache, last=1)[-1]
        emb = R.embed(ids)
        ctx = R.ctx(emb, st.draft, 0)
        h_pre, B_pre = R.run_pre(emb, ctx, st.draft)
        h1, B1 = R.run_pass1(h_pre, B_pre, ctx, st.draft)
        R.run_post(h1, B1, ctx, st.draft)
    st.cursor_s = st.cursor_v = ids.shape[1]
    activate_recording(st.layers)
    return st, logits


def draft_step(R: Runner, st, token):
    """One draft token at the shared cursor: 0-5, pass 1, the draft's post-loop and the head; records the states the
    split verifier reuses."""
    emb = R.embed([token])
    ctx = R.ctx(emb, st.draft_view, st.cursor_s)
    h_pre, B_pre = R.run_pre(emb, ctx, st.draft_view)
    h1, B1 = R.run_pass1(h_pre, B_pre, ctx, st.draft_view)
    if st.rec is not None:
        st.rec.append((h_pre, B_pre, h1, R.tail(B1, B_pre.shape[-2])))
    logits = R.head(*R.run_post(h1, B1, ctx, st.draft_view), emb.dtype)
    st.cursor_s += 1
    return logits[0, -1]


def verify_split(R: Runner, st):
    """Pass 2, pass 3 and the verifier's post-loop over the recorded draft positions, at the verifier's cursor."""
    rec, st.rec = st.rec, []
    dev = rec[0][0].device
    h_pre, B_pre, h1, tail1 = (torch.cat([r[k].to(dev) for r in rec], dim=1) for k in range(4))
    npre = B_pre.shape[-2]
    ctx = R.ctx(h_pre, st.ver_mask, st.cursor_v)
    with R.adapter_off():
        h2, B2 = R.run_pass(1, h_pre, B_pre, h1, tail1, ctx, st.cache)
        h3, B3 = R.run_pass(2, h_pre, B_pre, h2, R.tail(B2, npre), ctx, st.cache)
        logits = R.head(*R.run_post(h3, B3, ctx, st.cache), h_pre.dtype)
    st.cursor_v += len(rec)
    return logits[0]


def verify_full(R: Runner, st, tokens):
    logits = R.stock_forward(torch.tensor([tokens], device=R.embed_device), st.cache)
    st.cursor_v += len(tokens)
    return logits


# --------------------------------------------------------------------------------------------------------------------
# decoding


def stock_greedy(R: Runner, ids, max_new, eos, clock=None, margins=True):
    """Stock serial greedy decoding: prefill, then one cached single-token Pass-3 forward per token.

    Every forward's logits get one device-side non-finite count (no host sync; the speculative decoder pays the same
    per forward). ``margins`` adds a top-2 margin per token, a host sync: parity diagnostics only, never timed runs."""
    clock = clock or Clock(False)
    t0 = clock()
    cache = DynamicCache(config=R.cfg)
    logits = R.stock_forward(ids, cache, last=1)[-1]
    bad = [_nonfinite(logits)]
    toks, margin_list, steps = [int(logits.argmax())], [], []
    if margins:
        margin_list.append(_margin(logits))
    t_prefill = clock() - t0
    while len(toks) < max_new and toks[-1] not in eos:
        ts = clock()
        logits = R.stock_forward(torch.tensor([[toks[-1]]], device=R.embed_device), cache)[-1]
        bad.append(_nonfinite(logits))
        toks.append(int(logits.argmax()))
        steps.append(clock() - ts)
        if margins:
            margin_list.append(_margin(logits))
    total = clock() - t0
    nonfinite = _counts(bad)
    return {
        "tokens": toks,
        "margins": margin_list,
        "step_s": steps,
        "prefill_s": t_prefill,
        "total_s": total,
        "nonfinite_logits": sum(nonfinite),
        "first_nonfinite_step": next((i for i, n in enumerate(nonfinite) if n), None),
    }


def _nonfinite(logits):
    """Device scalar: NaN/Inf entries of ``logits`` (no host sync)."""
    return (~torch.isfinite(logits)).sum()


def _counts(device_scalars):
    return [int(v) for v in torch.stack([t.to(device_scalars[0].device) for t in device_scalars]).tolist()]


def _margin(logits):
    """Top-2 logit gap; NaN when either is non-finite (inf - inf), which is what ``min margin nan`` meant."""
    top = torch.topk(logits.float(), 2).values
    return float(top[0] - top[1])


def margin_summary(margins):
    """(min over finite margins, number of non-finite margins): the plain ``min`` of a list holding a NaN returns
    whatever the comparison order gives (NaN first -> NaN), so it hid how many steps were bad."""
    finite = [m for m in margins if m == m and abs(m) != float("inf")]
    return (min(finite) if finite else None), len(margins) - len(finite)


def spec_decode(R: Runner, ids, mode, S, max_new, eos, override=None, clock=None, margins=False):
    """Greedy self-speculative decoding; ``override(round, j, cont_idx, draft)`` may replace a draft token. Every
    forward (prefill, each draft step, each verify) gets the same device-side non-finite count as ``stock_greedy``;
    ``margins`` (verifier top-2 gaps, host syncs) is for untimed diagnostics only."""
    clock = clock or Clock(False)
    t0 = clock()
    st, logits = prefill(R, ids, mode)
    bad_v, bad_d = [_nonfinite(logits)], []
    toks = [int(logits.argmax())]
    t_prefill = clock() - t0
    rounds = []
    while len(toks) < max_new and toks[-1] not in eos:
        tr0 = clock()
        inp, drafts, inputs, d_times = toks[-1], [], [], []
        for j in range(S):
            inputs.append(inp)
            td = clock()
            dlog = draft_step(R, st, inp)
            bad_d.append(_nonfinite(dlog))
            d = int(dlog.argmax())
            d_times.append(clock() - td)
            if override is not None:
                d = override(len(rounds), j, len(toks) + j, d)
            drafts.append(d)
            inp = d
        tr1 = clock()
        vlog = verify_split(R, st) if mode == "split" else verify_full(R, st, inputs)
        bad_v.append(_nonfinite(vlog))
        target = vlog.argmax(-1).tolist()
        tr2 = clock()
        a = 0
        while a < S and drafts[a] == target[a]:
            a += 1
        emitted = drafts[:a] + ([target[a]] if a < S else [])
        remove = S - len(emitted)
        crop_layers(st.layers, remove)
        st.cursor_s -= remove
        st.cursor_v -= remove
        tr3 = clock()
        stop = False
        for tok in emitted:
            toks.append(tok)
            if tok in eos or len(toks) >= max_new:
                stop = True
                break
        rounds.append(
            {
                "accepted": a,
                "emitted": len(emitted),
                "draft_s": tr1 - tr0,
                "draft_step_s": d_times,
                "verify_s": tr2 - tr1,
                "crop_s": tr3 - tr2,
                "round_s": tr3 - tr0,
                "verify_margins": [_margin(vlog[k]) for k in range(min(a + 1, S))] if margins else None,
            }
        )
        if stop:
            break
    total = clock() - t0
    return {
        "tokens": toks[:max_new],
        "rounds": rounds,
        "prefill_s": t_prefill,
        "total_s": total,
        "nonfinite_verify_logits": sum(_counts(bad_v)),
        "nonfinite_draft_logits": sum(_counts(bad_d)) if bad_d else 0,
    }


def compare(ref, got):
    n = max(len(ref), len(got))
    mism = sum(1 for i in range(n) if i >= len(ref) or i >= len(got) or ref[i] != got[i])
    first = next((i for i in range(n) if i >= len(ref) or i >= len(got) or ref[i] != got[i]), None)
    return mism, first


# --------------------------------------------------------------------------------------------------------------------
# forced draft patterns (parity)


def make_override(pattern, ref, S, vocab, seed=0):
    """Draft overrides driven by the stock greedy continuation ``ref``: the oracle drafts ``ref``; a rejection drafts a
    token the verifier cannot pick at that position."""
    rng = random.Random(seed)
    plan = {}

    def reject_at(round_idx):
        if pattern == "oracle":
            return None
        if pattern == "reject_first":
            return 0
        if pattern == "reject_mid":
            return S // 2
        if pattern == "reject_last":
            return S - 1
        if pattern == "consecutive":  # four rejected rounds at the first draft, then alternate
            return 0 if round_idx < 4 else (None if round_idx % 2 else rng.randrange(S))
        if pattern == "random":
            if round_idx not in plan:
                plan[round_idx] = rng.choice([None, *range(S)])
            return plan[round_idx]
        raise ValueError(pattern)

    def override(round_idx, j, cont_idx, draft):
        if cont_idx >= len(ref):
            return draft
        if j == reject_at(round_idx):
            return (ref[cont_idx] + 1 + rng.randrange(vocab - 1)) % vocab
        return ref[cont_idx]

    return override


PATTERNS = ["oracle", "reject_first", "reject_mid", "reject_last", "consecutive", "random"]


def eos_case(ref):
    """A stop token whose first occurrence in ``ref`` is in the middle of the continuation: (token, index)."""
    for i in range(len(ref) // 3, len(ref) - 2):
        if ref[i] not in ref[:i]:
            return ref[i], i
    return None, None


def parity_suite(
    R,
    prompts,
    max_new,
    eos,
    vocab,
    K_real,
    K_forced,
    forced_prompts,
    decoders,
    record,
    budget_s=float("inf"),
    tok=None,
):
    """Every decoder against stock serial greedy; returns ``(summary, refs)``. ``summary`` counts completed, skipped
    and mismatching runs separately: a run skipped for the time budget (or with no EOS case) never counts as passed,
    and ``verdict`` is PASS only when every planned run completed with zero mismatches on finite logits."""
    t_begin = time.time()
    refs = {}
    for name, ids in prompts:
        refs[name] = r = stock_greedy(R, ids, max_new, eos)
        r["min_margin"], r["nonfinite_margins"] = margin_summary(r["margins"])
        text = tok.decode(r["tokens"])[:80] if tok is not None else r["tokens"][:12]
        log(
            f"stock {name}: {len(r['tokens'])} tokens, min finite margin {r['min_margin']}, "
            f"non-finite margins {r['nonfinite_margins']}/{len(r['margins'])}, non-finite logits "
            f"{r['nonfinite_logits']} (first at step {r['first_nonfinite_step']}), text {text!r}"
        )
    cases = []
    for name, ids in prompts:
        for mode in decoders:
            for S in K_real:
                cases.append((name, ids, mode, S, "real"))
    for name, ids in prompts:
        if name not in forced_prompts:
            continue
        for mode in decoders:
            for S in K_forced:
                for pattern in [*PATTERNS, "eos_in_block"]:
                    cases.append((name, ids, mode, S, pattern))
    summary = {"planned": len(cases), "completed": 0, "skipped": 0, "mismatching_runs": 0, "mismatched_tokens": 0}
    summary["stock_nonfinite_logits"] = sum(r["nonfinite_logits"] for r in refs.values())
    summary["spec_nonfinite_logits"] = 0
    for name, ids, mode, S, pattern in cases:
        if time.time() - t_begin > budget_s:
            record.append({"prompt": name, "mode": mode, "K": S, "pattern": pattern, "skipped": "time budget"})
            summary["skipped"] += 1
            continue
        ref = refs[name]["tokens"]
        run_eos, override = eos, None
        if pattern == "eos_in_block":
            stop_tok, stop_idx = eos_case(ref)
            if stop_tok is None:
                record.append({"prompt": name, "mode": mode, "K": S, "pattern": pattern, "skipped": "no EOS case"})
                summary["skipped"] += 1
                continue
            run_eos = set(eos) | {stop_tok}
            ref = ref[: stop_idx + 1]
            override = make_override("oracle", ref, S, vocab)
        elif pattern != "real":
            override = make_override(pattern, ref, S, vocab, seed=S)
        out = spec_decode(R, ids, mode, S, max_new, run_eos, override)
        mism, first = compare(ref, out["tokens"])
        summary["completed"] += 1
        summary["mismatched_tokens"] += mism
        summary["mismatching_runs"] += int(mism > 0)
        nonfinite = out["nonfinite_verify_logits"] + out["nonfinite_draft_logits"]
        summary["spec_nonfinite_logits"] += nonfinite
        acc = [r["accepted"] for r in out["rounds"]]
        entry = {
            "prompt": name,
            "mode": mode,
            "K": S,
            "pattern": pattern,
            "mismatches": mism,
            "first_mismatch": first,
            "n_tokens": len(out["tokens"]),
            "n_ref": len(ref),
            "rounds": len(acc),
            "mean_accepted": (sum(acc) / len(acc)) if acc else None,
            "nonfinite_logits": nonfinite,
        }
        if first is not None:
            m = refs[name]["margins"]
            entry["stock_margin_at_first_mismatch"] = m[first] if first < len(m) else None
            entry["ref_tok"] = ref[first] if first < len(ref) else None
            entry["got_tok"] = out["tokens"][first] if first < len(out["tokens"]) else None
        record.append(entry)
        log(
            f"{'OK ' if mism == 0 else 'BAD'} {name:>10} {mode:>11} K={S} {pattern:>12}: mism={mism} first={first} "
            f"rounds={len(acc)} acc={entry['mean_accepted']} nonfinite={nonfinite}"
        )
    summary["verdict"] = parity_verdict(summary)
    return summary, refs


def parity_verdict(summary) -> str:
    if summary["stock_nonfinite_logits"] or summary["spec_nonfinite_logits"]:
        return "FAIL (non-finite logits)"
    if summary["mismatching_runs"]:
        return "FAIL (mismatches)"
    if summary["skipped"] or summary["completed"] == 0:
        return "INCOMPLETE"
    return "PASS"


def parity_line(tag, summary) -> str:
    return (
        f"{tag}: {summary['verdict']}: completed {summary['completed']}/{summary['planned']}, skipped "
        f"{summary['skipped']}, mismatching runs {summary['mismatching_runs']} ({summary['mismatched_tokens']} tokens), "
        f"non-finite logits stock {summary['stock_nonfinite_logits']} spec {summary['spec_nonfinite_logits']}"
    )


# --------------------------------------------------------------------------------------------------------------------
# model loading


def patch_gpu_dequant():
    """transformers dequantizes the release's NVFP4/MXFP8 experts on the CPU; run it on the first GPU instead."""
    op = cml.Inkling2LoopDequantizeExperts
    if getattr(op.convert, "_halo_gpu", False):
        return
    original = op.convert

    def convert(self, input_dict, *args, **kwargs):
        free = [torch.cuda.mem_get_info(i)[0] for i in range(torch.cuda.device_count())]
        dev = torch.device("cuda", max(range(len(free)), key=free.__getitem__))
        move = lambda t: t.to(dev, non_blocking=True) if isinstance(t, torch.Tensor) else t  # noqa: E731
        moved = {k: ([move(t) for t in v] if isinstance(v, list) else move(v)) for k, v in input_dict.items()}
        return original(self, moved, *args, **kwargs)

    convert._halo_gpu = True
    op.convert = convert


def load_release(args):
    if torch.cuda.is_available():
        patch_gpu_dequant()
    path = snapshot_download(
        os.environ.get("INKLING_REPO", "thinkingmachines/Inkling-2-Mini"),
        revision=os.environ.get("INKLING_REV"),
        local_files_only=True,
    )
    ngpu = torch.cuda.device_count()
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        **placement(args.max_memory, ngpu),
    )
    model.eval()
    load_s = time.time() - t0

    load_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    model.config.text_config._experts_implementation = "eager" if args.experts == "auto" else args.experts
    model, peft_model = attach_adapters(model, args.backbone_adapter_dir, args.adapter_dir)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    info = {
        "path": path,
        "load_s": load_s,
        "load_peak_rss_gb": load_rss_gb,
        "max_memory": args.max_memory,
        "devices": sorted({str(p.device) for p in model.parameters()}),
        "adapter": args.adapter_dir,
        "backbone_adapter": args.backbone_adapter_dir,
        "eos": sorted(eos),
        "gpu_mem_gb": [torch.cuda.memory_allocated(i) / 2**30 for i in range(ngpu)],
        "gpus": [torch.cuda.get_device_name(i) for i in range(ngpu)],
        "capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "driver": _driver(),
    }
    log("loaded", info)
    R = Runner(model, peft_model)
    with torch.inference_mode():
        info["experts"] = _pick_experts(R, tok, eos, args.experts, info)
    log("experts implementation:", info["experts"])
    return R, tok, eos, info


def _max_memory(spec, ngpu):
    parts = spec.split(",")
    return {i: parts[min(i, len(parts) - 1)] for i in range(ngpu)}


def placement(max_memory_spec: str | None, ngpu: int) -> dict:
    """``from_pretrained`` placement: the whole model straight onto ``cuda:0`` on one GPU (an H200 holds the 52.8 GB
    bf16 model), accelerate's balanced split capped by ``max_memory_spec`` over several (2x A6000), on the CPU with
    none. ``Runner`` strips whatever dispatch hooks the load attached."""
    if ngpu == 0:
        return {"device_map": {"": "cpu"}}
    if ngpu == 1:
        return {"device_map": {"": 0}}
    return {"device_map": "auto", "max_memory": _max_memory(max_memory_spec or "30GiB,40GiB", ngpu)}


def post_loop_only(peft_model, text_cfg) -> list[str]:
    """LoRA modules of ``peft_model`` outside the post-loop layers (``loop_layer_index_end`` and up)."""
    post = range(text_cfg.loop_layer_index_end, text_cfg.num_hidden_layers)
    return [
        n
        for n, _ in peft_model.named_modules()
        if n.endswith("lora_A") and not any(f".layers.{i}." in n for i in post)
    ]


def attach_adapters(model, backbone_adapter_dir=None, adapter_dir=None):
    """``(model, peft_model)``. ``backbone_adapter_dir`` (Play A's adapter, any layers) is merged into the base weights
    first, so it is part of the draft and the verifier alike; ``adapter_dir`` (Play B's draft coda, post-loop layers
    only) stays a live PEFT adapter that the verifier switches off."""
    if backbone_adapter_dir:
        model, _ = merge_backbone_adapter(model, backbone_adapter_dir)
    peft_model = None
    if adapter_dir:
        peft_model = PeftModel.from_pretrained(model, adapter_dir)
        peft_model.eval()
        text_cfg = model.config.get_text_config()
        bad = post_loop_only(peft_model, text_cfg)
        if bad:
            raise ValueError(
                f"--adapter_dir is the draft-only coda and may only touch post-loop layers "
                f"{text_cfg.loop_layer_index_end}-{text_cfg.num_hidden_layers - 1}; it touches {bad[:4]}. A full-model "
                f"(Play A) adapter goes in --backbone_adapter_dir, which merges it into both draft and verifier."
            )
    return model, peft_model


def _driver():
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True
        ).stdout.split()[0]
    except Exception:
        return None


def _pick_experts(R, tok, eos, choice, info):
    """``auto``: time 16 stock decode steps per experts implementation and keep the fastest."""
    tc = R.cfg
    if choice != "auto":
        tc._experts_implementation = choice
        return choice
    ids = chat_ids(tok, PROMPTS["chat_sleep"][1], R.embed_device)
    trial = {}
    for impl in ("eager", "grouped_mm"):
        try:
            tc._experts_implementation = impl
            stock_greedy(R, ids, 4, set(), Clock(True))
            out = stock_greedy(R, ids, 18, set(), Clock(True))
            trial[impl] = {"T3_ms": median(out["step_s"][2:]) * 1e3, "tokens": out["tokens"]}
        except Exception as e:  # noqa: BLE001
            trial[impl] = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    ok = {k: v for k, v in trial.items() if "T3_ms" in v}
    best = min(ok, key=lambda k: ok[k]["T3_ms"])
    info["experts_trial"] = {k: {kk: vv for kk, vv in v.items() if kk != "tokens"} for k, v in trial.items()}
    if len(ok) == 2:
        info["experts_trial"]["same_greedy_tokens"] = ok["eager"]["tokens"] == ok["grouped_mm"]["tokens"]
    tc._experts_implementation = best
    return best


# --------------------------------------------------------------------------------------------------------------------
# prompts

PROMPTS = {
    "code_fib": (
        "code",
        "Write a Python function that returns the n-th Fibonacci number using memoization. Include a docstring.",
    ),
    "code_bsearch": (
        "code",
        "Implement binary search in C: return the index of a target in a sorted int array, or -1 if absent.",
    ),
    "code_sql": (
        "code",
        "Write a SQL query that finds the top 3 customers by total order amount, given tables customers(id, name) and orders(id, customer_id, amount).",
    ),
    "math_linear": ("math", "Solve for x: 3x + 7 = 22. Show your steps."),
    "math_odd": ("math", "What is the sum of the first 50 positive odd numbers? Explain briefly."),
    "math_rect": ("math", "A rectangle has a perimeter of 36 cm and its length is twice its width. Find its area."),
    "reason_syll": (
        "reasoning",
        "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Explain.",
    ),
    "reason_sheep": (
        "reasoning",
        "A farmer has 17 sheep and all but 9 run away. How many sheep are left? Explain your reasoning.",
    ),
    "reason_boxes": (
        "reasoning",
        "Three boxes are labeled apples, oranges and mixed, and every label is wrong. You may take one fruit from one box. How do you relabel all the boxes correctly?",
    ),
    "chat_weekend": ("chat", "Can you suggest a relaxing weekend plan for someone who lives in a big city?"),
    "chat_email": ("chat", "Write a short, friendly email to a colleague thanking them for helping with a project."),
    "chat_sleep": ("chat", "What are three practical tips for getting better sleep?"),
}

_COLORS = ["red", "blue", "green", "amber", "violet", "silver", "golden", "black"]
_ANIMALS = ["fox", "otter", "heron", "lynx", "badger", "falcon", "beaver", "gecko"]
_CITIES = ["Lisbon", "Oslo", "Kyoto", "Lima", "Accra", "Perth", "Quebec", "Tbilisi", "Hanoi", "Bergen"]
_FOODS = ["figs", "rice", "plums", "bread", "clams", "beans", "honey", "pears"]


def chat_ids(tok, text, device):
    out = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    return out["input_ids"].to(device)


def long_prompt(tok, target_len, device):
    """A fact list grown until the templated prompt reaches ``target_len`` tokens."""
    lines, n = [], 0
    while True:
        i = len(lines)
        lines.append(
            f"Fact {i + 1}: the {_COLORS[i % 8]} {_ANIMALS[(i * 3) % 8]} number {i + 1} lives in "
            f"{_CITIES[(i * 7) % 10]} and eats {_FOODS[(i * 5) % 8]}."
        )
        text = (
            "Here is a list of facts.\n"
            + "\n".join(lines)
            + (
                "\nQuestion: where does the animal of fact 7 live, and what does it eat? Answer, then summarize the list."
            )
        )
        ids = chat_ids(tok, text, device)
        n = ids.shape[1]
        if n >= target_len:
            return ids


# --------------------------------------------------------------------------------------------------------------------
# subcommands


def _patch_cpu_depthwise_conv1d():
    """macOS CPU depthwise ``conv1d`` takes milliseconds per call; the same sums as an unfold, for the CPU tiny run."""
    original = F.conv1d

    def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        if input.is_cuda or groups != input.shape[1] or weight.shape[1] != 1 or stride != 1 or dilation != 1:
            return original(input, weight, bias, stride, padding, dilation, groups)
        pad = padding if isinstance(padding, int) else padding[0]
        x = F.pad(input, (pad, pad)) if pad else input
        out = (x.unfold(-1, weight.shape[-1], 1) * weight[:, 0, :].unsqueeze(1)).sum(-1)
        return out if bias is None else out + bias[:, None]

    F.conv1d = conv1d
    torch.conv1d = conv1d


def cmd_tiny(args):
    """fp32 logic parity on a random tiny Inkling2Loop: exact token equality is expected everywhere."""
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    if dev == "cpu":
        _patch_cpu_depthwise_conv1d()
    text = {
        "hidden_size": 128,
        "num_hidden_layers": 24,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "swa_num_attention_heads": 4,
        "swa_num_key_value_heads": 2,
        "swa_head_dim": 32,
        "n_routed_experts": 8,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 64,
        "vocab_size": 512,
        "unpadded_vocab_size": 500,
        "sliding_window_size": 16,
        "rel_extent": 16,
        "d_rel": 4,
        "n_layers_per_attn_res_block": 6,
        "loop_layer_index_start": 6,
        "loop_layer_index_end": 18,
        "loop_num_passes": 3,
        "loop_gate_rank": 8,
        "eos_token_id": 2,
    }
    if args.small_layout:  # Halo's tiny layout: 8 layers, blocks of 2, loop 2-5, only layer 5 full attention
        text.update(
            num_hidden_layers=8, n_layers_per_attn_res_block=2, loop_layer_index_start=2, loop_layer_index_end=6
        )
    cfg = Inkling2LoopTextConfig(**text)
    cfg._attn_implementation = "eager"
    model = Inkling2LoopForCausalLM(cfg).to(dev, torch.float32).eval()
    with torch.no_grad():  # Mini starts its message queries and gates at zero: excite them, as Halo's tests do
        for name, param in model.named_parameters():
            if name.endswith("message_input.query"):
                param.normal_()
            elif "_message_gate." in name and "_gate_proj." in name:
                param.normal_(std=0.2)
    gen = torch.Generator().manual_seed(1)
    prompts = [(f"len{n}", torch.randint(3, 500, (1, n), generator=gen).to(dev)) for n in args.tiny_lens]
    backbone_ref = None
    if args.fake_backbone_adapter:  # Play A's adapter (its recipe's regex), from disk, merged into both sides
        regex = play_a_lora_regex().replace(r".*language_model\.", r".*(?:language_model\.)?")
        backbone = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=regex, init_lora_weights=False))
        backbone.eval()
        with torch.inference_mode():  # serial Pass-3 of the backbone-adapted model, adapter live (not merged)
            backbone_ref = {n: stock_greedy(Runner(model), ids, args.max_new, set())["tokens"] for n, ids in prompts}
        with tempfile.TemporaryDirectory() as tmp:
            backbone.save_pretrained(tmp)
            model = backbone.unload()
            model, _ = merge_backbone_adapter(model, tmp)
    peft_model = None
    if args.fake_adapter:
        targets = [
            n
            for n, m in model.named_modules()
            if isinstance(m, torch.nn.Linear)
            and any(f"layers.{i}." in n for i in range(cfg.loop_layer_index_end, cfg.num_hidden_layers))
            and n.endswith(("q_proj.linear", "o_proj.linear", "sink_proj"))
        ]
        peft_model = get_peft_model(
            model, LoraConfig(r=4, lora_alpha=8, target_modules=targets, init_lora_weights=False)
        )
        peft_model.eval()
    R = Runner(model, peft_model)
    record = []
    backbone_mism = None
    with torch.inference_mode():
        summary, refs = parity_suite(
            R,
            prompts,
            args.max_new,
            set(),
            500,
            args.K,
            args.K,
            [p[0] for p in prompts],
            ["independent", "split"],
            record,
        )
        if backbone_ref is not None:  # the merged verifier is the adapted model's own serial Pass-3
            backbone_mism = sum(compare(backbone_ref[n], refs[n]["tokens"])[0] for n in backbone_ref)
            log(f"merged backbone vs live-adapter serial Pass-3: {backbone_mism} mismatches")
            if backbone_mism:
                summary["mismatching_runs"] += 1
                summary["mismatched_tokens"] += backbone_mism
                summary["verdict"] = parity_verdict(summary)
        if peft_model is not None:  # the adapter must change drafts, never outputs
            on = R.all_pass_logits(prompts[0][1], 1)[0]
            with R.adapter_off():
                off = R.all_pass_logits(prompts[0][1], 1)[0]
            log(f"adapter changes pass-1 logits by {float((on - off).abs().max()):.4f}")
    log(parity_line("TINY", summary))
    _write(
        args,
        {
            "kind": "tiny",
            "parity": summary,
            "total_mismatches": summary["mismatched_tokens"],
            "runs": record,
            "small_layout": args.small_layout,
            "fake_adapter": args.fake_adapter,
            "fake_backbone_adapter": args.fake_backbone_adapter,
            "backbone_merge_mismatches": backbone_mism,
        },
    )
    return 0 if summary["verdict"] == "PASS" else 1


def build_prompts(tok, R, names, long_lens):
    dev = R.embed_device
    prompts = [(n, chat_ids(tok, PROMPTS[n][1], dev)) for n in names]
    prompts += [(f"long{n}", long_prompt(tok, n, dev)) for n in long_lens]
    return prompts


def cmd_parity(args):
    R, tok, eos, info = load_release(args)
    names = args.parity_prompts.split(",")
    with torch.inference_mode():
        prompts = build_prompts(tok, R, names, args.long_lens)
        for name, ids in prompts:
            log(f"prompt {name}: {ids.shape[1]} tokens")
        record = []
        res = {"kind": "parity", "info": info, "prompt_lens": {n: int(i.shape[1]) for n, i in prompts}}
        # the serial loop is model.generate's greedy decoding
        ids0 = prompts[0][1]
        res["manual_pipeline"] = R.manual
        if not R.manual:
            with R.adapter_off():
                gen = R.model.generate(input_ids=ids0, max_new_tokens=args.max_new, do_sample=False)
            gen = gen[0, ids0.shape[1] :].tolist()
            loop = stock_greedy(R, ids0, args.max_new, eos)["tokens"]
            res["generate_vs_serial_loop_mismatches"] = compare(gen, loop)[0]
            log(f"generate vs serial loop mismatches: {res['generate_vs_serial_loop_mismatches']}")
        forced = [n for n in args.forced_prompts.split(",") if n]
        summary, refs = parity_suite(
            R,
            prompts,
            args.max_new,
            eos,
            len(tok),
            args.K,
            args.K_forced,
            forced,
            ["independent", "split"],
            record,
            args.time_budget_s,
            tok=tok,
        )
        res.update(
            parity=summary,
            total_mismatches=summary["mismatched_tokens"],
            runs=record,
            stock={
                n: {
                    "tokens": r["tokens"],
                    "min_finite_margin": r["min_margin"],
                    "nonfinite_margins": r["nonfinite_margins"],
                    "nonfinite_logits": r["nonfinite_logits"],
                    "text": tok.decode(r["tokens"]),
                }
                for n, r in refs.items()
            },
        )
        log(parity_line("PARITY", summary))
        if summary["stock_nonfinite_logits"]:
            res["nonfinite_diagnosis"] = diagnose_nonfinite(R, prompts[0][1])
            log("non-finite diagnosis", json.dumps(res["nonfinite_diagnosis"]))
        _write(args, res)
        if args.flex_check:
            res["flex"] = flex_check(R, prompts[0][1], args)
            log("flex", res["flex"])
            _write(args, res)
    return 0 if summary["verdict"] == "PASS" else 1


def diagnose_nonfinite(R, ids):
    """The stock Pass-3 prefill over ``ids`` layer call by layer call on a fresh 48-layer cache, adapter off: the first
    segment whose output holds a NaN/Inf, the non-finite count and the finite max |x| after every call (bf16 overflow
    shows as a max |x| climbing towards 3e38 before the first Inf)."""
    out = {"calls": []}

    def note(name, t):
        t = t.float()
        fin = torch.isfinite(t)
        n_bad = int((~fin).sum())
        max_abs = float(t[fin].abs().max()) if bool(fin.any()) else None
        out["calls"].append({"call": name, "nonfinite": n_bad, "max_abs": max_abs})
        if n_bad and "first_nonfinite" not in out:
            out["first_nonfinite"] = name

    try:
        cache = R.stock_cache()
        emb = R.embed(ids)
        note("embed", emb)
        ctx = R.ctx(emb, cache, 0)
        with R.adapter_off():
            h, B = emb, emb.new_zeros(*emb.shape[:-1], 0, emb.shape[-1])
            for i in range(R.ls):
                h, B = R._layer(i, h, B, ctx, cache)
                note(f"pre.L{i}", h)
            h_pre, B_pre = h, B
            npre = B_pre.shape[-2]
            for i in range(R.ls, R.le):
                h, B = R._layer(i, h, B, ctx, cache)
                note(f"pass1.L{i}", h)
            for p in range(1, R.passes):
                h_prev, tail_prev = h, R.tail(B, npre)
                h, B = h_pre, B_pre
                for j, i in enumerate(range(R.ls, R.le)):
                    messages = R.lm.message_input(tail_prev.to(R.message_dev), h_prev.to(R.message_dev), j)
                    note(f"pass{p + 1}.messages{i}", messages)
                    h, B = R._layer(i, h, B, ctx, cache, R.offset(p), messages)
                    note(f"pass{p + 1}.L{i}", h)
            for i in range(R.le, R.L):
                h, B = R._layer(i, h, B, ctx, cache)
                note(f"post.L{i}", h)
            h = R.lm.final_input(B.to(R.final_dev), h.to(R.final_dev))[0]
            note("final_input", h)
            h = R.lm.norm(h.to(R.norm_dev)).to(emb.dtype)
            note("norm", h)
            raw = R.model.lm_head(h[:, -1:].to(R.head_dev)).float()
            note("lm_head", raw)
            note("softcap_logits", R.model.logit_softcap(raw))
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    out.setdefault("first_nonfinite", None)
    return out


def load_prompts_file(path, tok, device):
    """``bench --prompts_file``: JSONL rows with ``name``, optional ``category``, and the user turn as ``prompt`` (or
    ``messages`` whose first user message is used), rendered by ``chat_ids`` exactly as the built-in prompts are."""
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            text = row.get("prompt")
            if text is None:
                text = next(m["content"] for m in row["messages"] if m["role"] == "user")
            name = str(row.get("name") or row.get("id") or f"row{i}")
            rows.append((name, row.get("category") or row.get("domain") or "file", text))
    names = [n for n, _, _ in rows]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: duplicate prompt names")
    return {n: (c, t) for n, c, t in rows}, [(n, chat_ids(tok, t, device)) for n, _, t in rows]


def flex_check(R, ids, args):
    """Halo's ``inkling2_relative_flex`` attention (compiled FlexAttention) on this GPU: prefill logits and 24 greedy
    tokens against eager. Patches the model classes, so it runs last."""
    out = {}
    try:
        cache = DynamicCache(config=R.cfg)
        eager = R.stock_forward(ids, cache, last=1)[-1].float()
        ref = stock_greedy(R, ids, 24, set())["tokens"]
        # flex_check patches the model classes, so it imports Halo last
        from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex  # noqa: PLC0415
        from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415

        apply_inkling2_patches()
        name = register_inkling2_relative_flex()
        for cfg in {id(c): c for c in (R.model.config, R.cfg)}.values():
            cfg._attn_implementation = name
        t0 = time.time()
        cache = DynamicCache(config=R.cfg)
        flex = R.stock_forward(ids, cache, last=1)[-1].float()
        out["first_prefill_s"] = time.time() - t0
        out["prefill_lastlogit_maxdiff"] = float((flex - eager).abs().max())
        out["same_argmax"] = bool(flex.argmax() == eager.argmax())
        got = stock_greedy(R, ids, 24, set())["tokens"]
        out["greedy24_mismatches_vs_eager"] = compare(ref, got)[0]
        out["status"] = "PASS"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        out["status"] = f"FAIL {type(e).__name__}: {str(e)[:400]}"
    return out


def simulate_acceptance(match, S):
    """Rounds a greedy speculative decoder with S drafts per round runs over a continuation whose per-position draft
    agreement is ``match`` (match[c]: the Pass-1 argmax at continuation index c equals the stock token)."""
    pos, acc = 1, []
    while pos < len(match):
        a = 0
        while a < S and pos + a < len(match) and match[pos + a]:
            a += 1
        acc.append(a)
        pos += a + 1 if a < S else S
    return acc


def acceptance_stats(acc, S):
    n = len(acc)
    if not n:
        return {}
    return {
        "rounds": n,
        "mean_accepted": sum(acc) / n,
        "p_first_j_accepted": {j: sum(1 for a in acc if a >= j) / n for j in range(1, S + 1)},
        "mean_emitted": sum(a + 1 if a < S else S for a in acc) / n,
    }


def cmd_bench(args):
    R, tok, eos, info = load_release(args)
    clock = Clock(True)
    t_start = time.time()
    res = {
        "kind": "phase0",
        "info": info,
        "K": args.K,
        "max_new": args.max_new,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
    }

    def over_budget(stage):
        if time.time() - t_start > args.time_budget_s:
            log(f"time budget reached, skipping {stage}")
            res.setdefault("skipped", []).append(stage)
            return True
        return False

    with torch.inference_mode():
        if args.prompts_file:
            catalog, prompts = load_prompts_file(args.prompts_file, tok, R.embed_device)
            if args.max_prompts:
                prompts = prompts[: args.max_prompts]
            res["prompts_file"] = args.prompts_file
        else:
            catalog = PROMPTS
            prompts = build_prompts(tok, R, list(PROMPTS), [])
        names = [n for n, _ in prompts]
        res["prompt_lens"] = {n: int(i.shape[1]) for n, i in prompts}
        # warm-up
        stock_greedy(R, prompts[0][1], 8, eos, clock, margins=False)
        # 1. stock serial greedy: reference tokens and T3. Timed runs carry no top-2 margins (host syncs) on any arm;
        # every arm pays one device-side non-finite count per forward instead.
        stock = {}
        for name, ids in prompts:
            stock[name] = r = stock_greedy(R, ids, args.max_new, eos, clock, margins=False)
            log(
                f"stock {name}: {len(r['tokens'])} tok, T3 med {median(r['step_s'][2:]) * 1e3:.1f} ms, "
                f"non-finite logits {r['nonfinite_logits']}, text {tok.decode(r['tokens'])[:80]!r}"
            )
        bad = {n: r["nonfinite_logits"] for n, r in stock.items() if r["nonfinite_logits"]}
        res["stock_nonfinite_logits"] = sum(bad.values())
        if bad:
            res["stock"] = {n: {"tokens": r["tokens"], "text": tok.decode(r["tokens"])} for n, r in stock.items()}
            res["nonfinite_diagnosis"] = diagnose_nonfinite(R, prompts[0][1])
            _write(args, res)
            log("non-finite diagnosis", json.dumps(res["nonfinite_diagnosis"]))
            raise RuntimeError(
                f"stock Pass-3 produced NaN/Inf logits on {len(bad)}/{len(stock)} prompts ({bad}); first bad call "
                f"{res['nonfinite_diagnosis'].get('first_nonfinite')}: every speed or acceptance number would be void"
            )
        t3_all = [s for r in stock.values() for s in r["step_s"][2:]]
        T3 = median(t3_all)
        res["stock"] = {
            n: {
                "n_tokens": len(r["tokens"]),
                "prefill_ms": r["prefill_s"] * 1e3,
                "total_ms": r["total_s"] * 1e3,
                "tokens": r["tokens"],
                "text": tok.decode(r["tokens"]),
            }
            for n, r in stock.items()
        }
        stock_tok = sum(len(r["tokens"]) for r in stock.values())
        stock_total = sum(r["total_s"] for r in stock.values())
        res["T3_ms"] = T3 * 1e3
        res["stock_e2e_tok_s"] = stock_tok / stock_total
        _write(args, res)

        # 2. teacher-forced pass agreement and simulated acceptance
        tf = {}
        for name, ids in prompts:
            y = stock[name]["tokens"]
            full = torch.cat([ids, torch.tensor([y[:-1]], device=ids.device)], dim=1)
            l1, l2, l3 = R.all_pass_logits(full, len(y))
            nf = [int(_nonfinite(logits)) for logits in (l1, l2, l3)]
            if any(nf):
                raise RuntimeError(f"teacher-forced logits of {name} hold NaN/Inf at passes 1/2/3: {nf}")
            a1, a2, a3 = (logits.argmax(-1).tolist() for logits in (l1, l2, l3))
            tf[name] = {"p1": a1, "p2": a2, "p3": a3, "y": y, "cat": catalog[name][0]}
            if name == names[0]:
                ref_l3 = l3.detach().to("cpu", copy=True)
        res["teacher_forced"] = _tf_summary(tf, args.K)
        log("teacher-forced", json.dumps({k: v for k, v in res["teacher_forced"].items() if k != "per_prompt"}))
        _write(args, res)

        # 3. microbench: D, V_full(W), V_split(W), crop
        res["micro"] = microbench(R, prompts, stock, args, clock)
        _write(args, res)

        # 4. decoders: real (stock Pass-1 drafts) on every prompt, oracle on a subset
        runs = {}
        oracle = names if args.prompts_file else args.oracle_prompts.split(",")
        # cheap oracle ceilings first, then real runs by K with both decoders, so a time budget cut drops whole K's
        modes = tuple(args.modes)
        plan = [] if args.no_oracle else [(mode, S, "oracle", oracle) for S in args.K for mode in modes]
        plan += [(mode, S, "real", names) for S in args.K for mode in modes]
        for mode, S, kind, subset in plan:
            key = f"{mode}_K{S}_{kind}"
            if over_budget(key):
                continue
            per = {}
            for name, ids in prompts:
                if name not in subset:
                    continue
                y = stock[name]["tokens"]
                override = make_override("oracle", y, S, len(tok)) if kind == "oracle" else None
                out = spec_decode(R, ids, mode, S, args.max_new, eos, override, clock)
                mism, first = compare(y, out["tokens"])
                per[name] = dict(out, mismatches=mism, first_mismatch=first)
            runs[key] = _run_summary(per, S, T3, stock)
            log(key, json.dumps({k: v for k, v in runs[key].items() if k != "per_prompt"}))
            res["runs"] = runs
            res["table"] = _table(res)
            _write(args, res)
        res["table"] = _table(res)
        _write(args, res)
        log("TABLE", json.dumps(res["table"], indent=1))
        for line in _table_lines(res):
            log(line)

        # 5. trained drafts (--compare_adapters NAME=DIR ...) on the same prompts, stock tokens and T3: each one is
        # attached live to the same resident model, adapter-off exactness checked, then teacher forcing + real runs
        if args.compare_adapters:
            res["arms"] = {}
            for spec in args.compare_adapters:
                name, _, adir = spec.partition("=")
                if not adir:
                    raise ValueError(f"--compare_adapters takes NAME=DIR, got {spec!r}")
                if over_budget(f"arm {name}"):
                    continue
                arm = res["arms"][name] = {"adapter_dir": adir}
                arm["attach"] = attach_compare_adapter(R, name, adir)
                log(f"arm {name} attached", json.dumps(arm["attach"]))
                # adapter-off exactness: pass-3 teacher-forced logits of prompt 0 bit for bit, serial Pass-3 tokens
                n0, ids0 = prompts[0]
                y0 = stock[n0]["tokens"]
                full0 = torch.cat([ids0, torch.tensor([y0[:-1]], device=ids0.device)], dim=1)
                l1, _, l3 = R.all_pass_logits(full0, len(y0))
                with R.adapter_off():
                    l1_off = R.all_pass_logits(full0, len(y0))[0]
                san = {
                    "tf_pass3_logits_max_abs_diff": float((l3.float().cpu() - ref_l3.float()).abs().max()),
                    "tf_pass3_logits_bit_exact": bool(torch.equal(l3.cpu(), ref_l3)),
                    "adapter_changes_pass1_logits_by": float((l1.float() - l1_off.float()).abs().max()),
                }
                serial = {}
                for sname, sids in prompts[: args.sanity_prompts]:
                    r = stock_greedy(R, sids, args.max_new, eos, clock, margins=False)
                    serial[sname] = {
                        "match": r["tokens"] == stock[sname]["tokens"],
                        "nonfinite_logits": r["nonfinite_logits"],
                    }
                san["serial_pass3_adapter_attached"] = serial
                san["serial_pass3_all_match"] = all(v["match"] for v in serial.values())
                san["serial_nonfinite_logits"] = sum(v["nonfinite_logits"] for v in serial.values())
                arm["sanity"] = san
                log(f"arm {name} sanity", json.dumps(san))
                _write(args, res)
                tfa = {}
                for pname, ids in prompts:
                    y = stock[pname]["tokens"]
                    full = torch.cat([ids, torch.tensor([y[:-1]], device=ids.device)], dim=1)
                    a_l1, a_l2, a_l3 = R.all_pass_logits(full, len(y))
                    nf = [int(_nonfinite(logits)) for logits in (a_l1, a_l2, a_l3)]
                    if any(nf):
                        raise RuntimeError(f"arm {name}: teacher-forced logits of {pname} hold NaN/Inf: {nf}")
                    a1, a2, a3 = (logits.argmax(-1).tolist() for logits in (a_l1, a_l2, a_l3))
                    tfa[pname] = {"p1": a1, "p2": a2, "p3": a3, "y": y, "cat": catalog[pname][0]}
                arm["teacher_forced"] = _tf_summary(tfa, args.K)
                log(f"arm {name} teacher-forced", json.dumps({k: v for k, v in arm["teacher_forced"].items() if k != "per_prompt"}))
                _write(args, res)
                arm["runs"] = {}
                for S in args.K:
                    for mode in modes:
                        key = f"{mode}_K{S}_real"
                        if over_budget(f"arm {name} {key}"):
                            continue
                        per = {}
                        for pname, ids in prompts:
                            out = spec_decode(R, ids, mode, S, args.max_new, eos, None, clock)
                            mism, first = compare(stock[pname]["tokens"], out["tokens"])
                            per[pname] = dict(out, mismatches=mism, first_mismatch=first)
                        arm["runs"][key] = _run_summary(per, S, T3, stock)
                        log(f"arm {name} {key}", json.dumps({k: v for k, v in arm["runs"][key].items() if k != "per_prompt"}))
                        _write(args, res)
            for line in _arm_lines(res):
                log(line)
            _write(args, res)
    return 0


def attach_compare_adapter(R, name, adapter_dir):
    """Attach ``adapter_dir`` as the live draft adapter ``name`` on R's resident model (the first one wraps it in a
    ``PeftModel``, later ones load next to it) and make it the active one. Raises unless it is a post-loop-only coda
    whose LoRA B matrices are not all zero (a key mismatch would load nothing and leave the stock draft)."""
    R.disable_merged_draft()
    if R.peft is None:
        R.peft = PeftModel.from_pretrained(R.model, adapter_dir, adapter_name=name)
    else:
        R.peft.load_adapter(adapter_dir, adapter_name=name)
    R.peft.set_adapter(name)
    R.peft.eval()
    text_cfg = R.model.config.get_text_config()
    bad = post_loop_only(R.peft, text_cfg)
    if bad:
        raise ValueError(f"{adapter_dir}: LoRA outside the post-loop layers: {bad[:4]}")
    n_mod, b_norm = 0, 0.0
    for mod_name, mod in R.peft.named_modules():
        if mod_name.endswith("lora_B") and name in mod:
            n_mod += 1
            b_norm += float(mod[name].weight.float().norm()) ** 2
    if n_mod == 0 or b_norm == 0.0:
        raise RuntimeError(f"{adapter_dir}: {n_mod} LoRA modules named {name!r}, |B| = {b_norm ** 0.5}: nothing loaded")
    out = {"lora_modules": n_mod, "lora_B_norm": b_norm**0.5, "merged_draft": False}
    if MERGED_DRAFT:
        out["merged_draft"] = R.enable_merged_draft() == n_mod
        if not out["merged_draft"]:
            raise RuntimeError(f"{adapter_dir}: merged draft covered a different module count than {n_mod}")
    return out


MERGED_DRAFT = False


def _arm_lines(res):
    """Stock vs each trained draft: p1 agreement, per K and decoder emitted/round, P(first j), matched wall speedup vs
    serial Pass-3 and vs the stock draft's run."""
    lines = []
    base_tf = res["teacher_forced"]["p1_agreement"]
    lines.append(f"ARM stock: p1 agreement {_fmt(base_tf)}")
    arms = {"stock": {"runs": res.get("runs", {}), "teacher_forced": res["teacher_forced"]}}
    arms.update(res.get("arms", {}))
    for aname, arm in arms.items():
        if aname != "stock":
            tf = arm.get("teacher_forced", {})
            lines.append(f"ARM {aname}: p1 agreement {_fmt(tf.get('p1_agreement'))} sanity {json.dumps(arm.get('sanity', {}).get('serial_pass3_all_match'))} "
                         f"tf3 bit-exact {arm.get('sanity', {}).get('tf_pass3_logits_bit_exact')}")
        for key, run in sorted(arm.get("runs", {}).items()):
            if not key.endswith("_real"):
                continue
            stock_run = res.get("runs", {}).get(key)
            vs = stock_run["spec_total_wall_s"] / run["spec_total_wall_s"] if stock_run else None
            pj = " ".join(f"{_fmt(v, 2)}" for _, v in sorted(run["p_first_j_accepted"].items()))
            lines.append(
                f"  {aname} {key}: wall_speedup_vs_serial {_fmt(run['wall_speedup'])} vs_stock_spec {_fmt(vs)} "
                f"emitted/round {_fmt(run['emitted_per_round'], 2)} P(first j) [{pj}] e2e_tok_s {_fmt(run['e2e_tok_s'], 2)} "
                f"mismatches {run['mismatches_vs_stock']} nonfinite {run['nonfinite_logits']}"
            )
    return lines


def _tf_summary(tf, Ks):
    out, per = {}, {}
    agg = {"p1": [0, 0], "p2": [0, 0], "p3": [0, 0]}
    by_cat = {}
    sims = {S: [] for S in Ks}
    for name, d in tf.items():
        y = d["y"]
        row = {}
        for p in ("p1", "p2", "p3"):
            agree = sum(int(a == b) for a, b in zip(d[p], y, strict=False))
            row[f"{p}_vs_stock"] = agree / len(y)
            agg[p][0] += agree
            agg[p][1] += len(y)
        row["p1_vs_p3"] = sum(int(a == b) for a, b in zip(d["p1"], d["p3"], strict=False)) / len(y)
        row["p2_vs_p3"] = sum(int(a == b) for a, b in zip(d["p2"], d["p3"], strict=False)) / len(y)
        match = [int(a == b) for a, b in zip(d["p1"], y, strict=False)]
        for S in Ks:
            sims[S] += simulate_acceptance(match, S)
        by_cat.setdefault(d["cat"], []).append(row["p1_vs_stock"])
        per[name] = row
    out["p1_agreement"] = agg["p1"][0] / agg["p1"][1]
    out["p2_agreement"] = agg["p2"][0] / agg["p2"][1]
    out["p3_teacher_forced_vs_serial"] = agg["p3"][0] / agg["p3"][1]
    out["p1_agreement_by_category"] = {c: sum(v) / len(v) for c, v in by_cat.items()}
    out["simulated_acceptance"] = {S: acceptance_stats(sims[S], S) for S in Ks}
    out["per_prompt"] = per
    return out


def _run_summary(per, S, T3, stock):
    acc = [r["accepted"] for d in per.values() for r in d["rounds"]]
    emitted = sum(len(d["tokens"]) - 1 for d in per.values())  # the first token comes from prefill
    loop_s = sum(r["round_s"] for d in per.values() for r in d["rounds"])
    total_s = sum(d["total_s"] for d in per.values())
    tokens = sum(len(d["tokens"]) for d in per.values())
    stock_total = sum(stock[n]["total_s"] for n in per)
    out = acceptance_stats(acc, S)
    emitted_rounds = [r["emitted"] for d in per.values() for r in d["rounds"]]
    stock_lens = {n: len(stock[n]["tokens"]) for n in per}
    spec_lens = {n: len(d["tokens"]) for n, d in per.items()}
    out.update(
        # matched end-to-end decode wall time (prefill included) on the same prompts and max_new; the output lengths
        # match exactly when mismatches_vs_stock is 0 (same_output_lengths says so either way)
        stock_total_wall_s=stock_total,
        spec_total_wall_s=total_s,
        wall_speedup=stock_total / total_s,
        same_output_lengths=stock_lens == spec_lens,
        emitted_per_round=(sum(emitted_rounds) / len(emitted_rounds)) if emitted_rounds else None,
        emitted_per_round_max_possible=S,
        emitted_per_round_max_observed=max(emitted_rounds) if emitted_rounds else None,
        nonfinite_logits=sum(d["nonfinite_verify_logits"] + d["nonfinite_draft_logits"] for d in per.values()),
        mismatches_vs_stock=sum(d["mismatches"] for d in per.values()),
        draft_step_ms_median=median([t for d in per.values() for r in d["rounds"] for t in r["draft_step_s"]]) * 1e3,
        verify_ms_median=median([r["verify_s"] for d in per.values() for r in d["rounds"]]) * 1e3,
        crop_ms_median=median([r["crop_s"] for d in per.values() for r in d["rounds"]]) * 1e3,
        round_ms_median=median([r["round_s"] for d in per.values() for r in d["rounds"]]) * 1e3,
        decode_speedup_vs_T3=emitted * T3 / loop_s,
        e2e_tok_s=tokens / total_s,
        e2e_speedup_vs_stock=stock_total / total_s,
        per_prompt={
            n: {
                "mismatches": d["mismatches"],
                "first_mismatch": d["first_mismatch"],
                "rounds": len(d["rounds"]),
                "accepted": [r["accepted"] for r in d["rounds"]],
                "total_ms": d["total_s"] * 1e3,
                "prefill_ms": d["prefill_s"] * 1e3,
            }
            for n, d in per.items()
        },
    )
    return out


def microbench(R, prompts, stock, args, clock):
    """Medians of: a recording draft step (D), the stock verify forward (V_full) and the split verify (V_split) at
    widths 1..max, and the cache crop, each on real continuation tokens and rolled back after every rep."""
    out = {"D_ms": [], "widths": {}}
    names = args.micro_prompts.split(",")
    if not any(n in names for n, _ in prompts):  # --prompts_file: time the first two prompts
        names = [n for n, _ in prompts[:2]]
    samples = {w: {"full": [], "split": [], "crop": []} for w in range(1, args.max_width + 1)}
    d_times = []
    for name, ids in prompts:
        if name not in names:
            continue
        y = stock[name]["tokens"]
        base = 16  # time 16 tokens into the continuation, as decoding would see the caches
        ctx_ids = torch.cat([ids, torch.tensor([y[:base]], device=ids.device)], dim=1)
        sti, _ = prefill(R, ctx_ids, "independent")
        sts, _ = prefill(R, ctx_ids, "split")
        for w in range(1, args.max_width + 1):
            toks = y[base : base + w]
            if len(toks) < w:
                continue
            for rep in range(args.warmup + args.reps):
                t0 = clock()
                verify_full(R, sti, toks)
                t1 = clock()
                crop_layers(sti.cache.layers, w)
                sti.cursor_v -= w
                for t in toks:
                    t2 = clock()
                    draft_step(R, sts, t)
                    t3 = clock()
                    if rep >= args.warmup:
                        d_times.append(t3 - t2)
                t4 = clock()
                verify_split(R, sts)
                t5 = clock()
                crop_layers(sts.layers, w)
                t6 = clock()
                sts.cursor_s -= w
                sts.cursor_v -= w
                if rep >= args.warmup:
                    samples[w]["full"].append(t1 - t0)
                    samples[w]["split"].append(t5 - t4)
                    samples[w]["crop"].append(t6 - t5)
    out["D_ms"] = median(d_times) * 1e3
    for w, s in samples.items():
        if s["full"]:
            out["widths"][w] = {
                "V_full_ms": median(s["full"]) * 1e3,
                "V_split_ms": median(s["split"]) * 1e3,
                "crop_ms": median(s["crop"]) * 1e3,
                "n": len(s["full"]),
            }
    log("micro", json.dumps(out))
    return out


def _table(res):
    T3 = res["T3_ms"]
    micro = res["micro"]
    rows = {}
    for S in res["K"]:
        row = {"K": S, "T3_ms": T3, "D_ms": micro["D_ms"], "D_over_T3": micro["D_ms"] / T3}
        for w, tag in ((S, "K"), (S + 1, "K+1")):
            m = micro["widths"].get(w) or micro["widths"].get(str(w))
            if m:
                row[f"V_full_{tag}_ms"] = m["V_full_ms"]
                row[f"V_split_{tag}_ms"] = m["V_split_ms"]
                row[f"V_split_{tag}_over_T3"] = m["V_split_ms"] / T3
                row[f"V_full_{tag}_over_T3"] = m["V_full_ms"] / T3
        sim = res["teacher_forced"]["simulated_acceptance"].get(S, {})
        row["tf_simulated_p_first_j"] = sim.get("p_first_j_accepted")
        for mode in ("split", "independent"):
            real = res.get("runs", {}).get(f"{mode}_K{S}_real")
            orc = res.get("runs", {}).get(f"{mode}_K{S}_oracle")
            for kind, run in (("real", real), ("oracle", orc)):
                if not run:
                    continue
                row[f"{mode}_{kind}_wall_speedup"] = run["wall_speedup"]
                row[f"{mode}_{kind}_emitted_per_round"] = run["emitted_per_round"]
                row[f"{mode}_{kind}_decode_speedup"] = run["decode_speedup_vs_T3"]
                row[f"{mode}_{kind}_mismatches"] = run["mismatches_vs_stock"]
            if real:
                row[f"{mode}_real_p_first_j"] = real["p_first_j_accepted"]
                row[f"{mode}_real_mean_accepted"] = real["mean_accepted"]
                row[f"{mode}_real_e2e_speedup"] = real["e2e_speedup_vs_stock"]
                row[f"{mode}_real_e2e_tok_s"] = real["e2e_tok_s"]
                row[f"{mode}_real_same_output_lengths"] = real["same_output_lengths"]
        rows[S] = row
    return rows


def _fmt(v, nd=3):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _table_lines(res):
    """The Phase-0 verdict in plain lines: the per-step costs, then per K and decoder the matched wall-time speedup,
    the emitted tokens per round (of at most K) and P(first j accepted)."""
    micro = res["micro"]
    lines = [
        f"T3 {_fmt(res['T3_ms'], 2)} ms | D {_fmt(micro['D_ms'], 2)} ms | D/T3 {_fmt(micro['D_ms'] / res['T3_ms'])}"
    ]
    for w, m in sorted(micro["widths"].items(), key=lambda kv: int(kv[0])):
        lines.append(
            f"  W={w}: V_full {_fmt(m['V_full_ms'], 2)} ms ({_fmt(m['V_full_ms'] / res['T3_ms'])} T3), V_split "
            f"{_fmt(m['V_split_ms'], 2)} ms ({_fmt(m['V_split_ms'] / res['T3_ms'])} T3), crop {_fmt(m['crop_ms'], 2)} ms"
        )
    for S in res["K"]:
        for mode in ("split", "independent"):
            for kind in ("oracle", "real"):
                run = res.get("runs", {}).get(f"{mode}_K{S}_{kind}")
                if not run:
                    lines.append(f"K={S} {mode:>11} {kind:>6}: not run")
                    continue
                pj = " ".join(f"{_fmt(v, 2)}" for _, v in sorted(run["p_first_j_accepted"].items()))
                lines.append(
                    f"K={S} {mode:>11} {kind:>6}: wall_speedup {_fmt(run['wall_speedup'])} "
                    f"({_fmt(run['stock_total_wall_s'], 2)} s / {_fmt(run['spec_total_wall_s'], 2)} s, same lengths "
                    f"{run['same_output_lengths']}), emitted/round {_fmt(run['emitted_per_round'], 2)} (max {S}), "
                    f"P(first j acc) [{pj}], mismatches {run['mismatches_vs_stock']}"
                )
    return lines


def _write(args, res):
    if not args.out:
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1, default=str)
    os.replace(tmp, args.out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["tiny", "parity", "bench"])
    p.add_argument("--out", default=None)
    p.add_argument("--K", type=int, nargs="+", default=[2, 4, 6])
    p.add_argument("--K_forced", type=int, nargs="+", default=[4])
    p.add_argument("--max_new", type=int, default=64)
    p.add_argument(
        "--adapter_dir",
        default=None,
        help="Play B's draft-only coda: a PEFT adapter on post-loop layers 18-23, off in the verifier",
    )
    p.add_argument(
        "--backbone_adapter_dir",
        default=None,
        help="Play A's full-model PEFT adapter, merged into the base weights at load: draft and verifier",
    )
    p.add_argument(
        "--experts",
        default="auto",
        help="experts implementation: auto (fastest of eager/grouped_mm), eager, grouped_mm",
    )
    p.add_argument(
        "--max_memory",
        default="30GiB,40GiB",
        help="per-GPU cap over several GPUs, comma list (last entry repeats); one GPU takes the whole model",
    )
    p.add_argument("--flex_check", action="store_true")
    # tiny
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--small_layout", action="store_true")
    p.add_argument("--fake_adapter", action="store_true")
    p.add_argument("--fake_backbone_adapter", action="store_true")
    p.add_argument("--tiny_lens", type=int, nargs="+", default=[5, 12, 30])
    # parity
    p.add_argument("--parity_prompts", default="code_fib,math_odd,reason_boxes,chat_sleep")
    p.add_argument("--forced_prompts", default="math_odd,long1000")
    p.add_argument("--long_lens", type=int, nargs="*", default=[1000, 1300])
    # bench
    p.add_argument("--oracle_prompts", default="code_fib,math_odd,reason_boxes,chat_sleep")
    p.add_argument("--micro_prompts", default="code_bsearch,chat_weekend")
    p.add_argument("--max_width", type=int, default=8)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--time_budget_s", type=float, default=1e9)
    p.add_argument(
        "--prompts_file",
        default=None,
        help="bench on these JSONL prompts (name, category, prompt) instead of the built-in 12; oracle runs them all",
    )
    p.add_argument("--max_prompts", type=int, default=0, help="--prompts_file: keep the first N rows (0 = all)")
    p.add_argument("--modes", nargs="+", default=["split", "independent"], choices=["split", "independent"])
    p.add_argument("--no_oracle", action="store_true", help="bench: skip the oracle ceilings")
    p.add_argument(
        "--compare_adapters",
        nargs="*",
        default=[],
        help="bench: NAME=DIR trained draft adapters, each run after the stock arm on the same model and prompts",
    )
    p.add_argument("--sanity_prompts", type=int, default=4, help="--compare_adapters: serial Pass-3 exact-match prompts")
    p.add_argument(
        "--merged_draft",
        action="store_true",
        help="--compare_adapters: run each draft on pre-merged LoRA weights swapped out for the verifier (no PEFT toggling)",
    )
    args = p.parse_args(argv)
    global MERGED_DRAFT
    MERGED_DRAFT = args.merged_draft
    try:
        return {"tiny": cmd_tiny, "parity": cmd_parity, "bench": cmd_bench}[args.cmd](args)
    except Exception:
        traceback.print_exc()
        return 2


if __name__ == "__main__":
    sys.exit(main())
