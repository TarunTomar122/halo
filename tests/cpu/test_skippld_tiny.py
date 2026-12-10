"""The skip + p1-PLD + spec-bonus decoder's GPU backend (``inkling2_skippld.RunnerSkipBackend``: forward, past
recording, ``crop_layers``, the cursor check ``seq_len``) on a random fp32 tiny Inkling2Loop with transformers' real
cache layers (``LinearAttentionAnd{Full,SlidingWindow}AttentionLayer``: short-conv states and a sliding window of 16),
through ``inkling2_self_spec.Runner`` as on the GPU. The "draft" is the same weights at 1 pass, the verifier at 3
passes (the bank switch is a ``loop_num_passes`` change here; no adapter).

Checked, prompts and generations past the window's eviction, small chunks: after every branch (terminal states and
stops landing in every branch kind included) each started cache's consumed length is its cursor (``seq_len``: every attention layer agrees), and its logits for the owed tokens + a probe
token equal a fresh cache's one-shot forward over the same prefix (fp32 GEMM shapes differ: to 1e-5, measured 1.8e-7; the toy-model test
test_skippld.py checks the same bitwise); T = +inf gives serial 3-pass greedy token for token, T = -inf without lookup
stock's token zero then serial 1-pass greedy.
"""

from __future__ import annotations

import copy
import math
import os
import sys
from pathlib import Path

import pytest

if os.environ.get("LOOPTHINK_REQUIRE_TINY") == "1":
    import torch
    import transformers.models.inkling2_loop.modeling_inkling2_loop  # noqa: F401
else:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import inkling2_skippld as SK  # noqa: E402
import inkling2_specdec as SD  # noqa: E402

WINDOW = 16


@pytest.fixture(scope="module")
def R():
    import inkling2_self_spec as SS  # noqa: PLC0415
    from transformers import Inkling2LoopForCausalLM  # noqa: PLC0415
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: PLC0415

    torch.manual_seed(0)
    SS._patch_cpu_depthwise_conv1d()
    cfg = Inkling2LoopTextConfig(
        hidden_size=64, num_hidden_layers=24, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16, n_routed_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=32, vocab_size=64, unpadded_vocab_size=60,
        sliding_window_size=WINDOW, rel_extent=WINDOW, d_rel=4, n_layers_per_attn_res_block=6,
        loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3, loop_gate_rank=8, eos_token_id=2,
    )  # fmt: skip
    cfg._attn_implementation = "eager"
    model = Inkling2LoopForCausalLM(cfg).to(torch.float32).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("message_input.query"):
                param.normal_()
            elif "_message_gate." in name and "_gate_proj." in name:
                param.normal_(std=0.2)
    return SS.Runner(model)


def set_passes(R, n):
    for module in R.model.modules():
        cfg = getattr(module, "config", None)
        for level in (cfg, getattr(cfg, "text_config", None)):
            if level is not None and hasattr(level, "loop_num_passes"):
                level.loop_num_passes = n


class TinySkipBackend(SK.RunnerSkipBackend):
    """RunnerSkipBackend's forward / crop / seq_len on the tiny Runner; the 'bank' is the pass count only."""

    def __init__(self, R):
        import inkling2_self_spec as SS  # noqa: PLC0415

        self.R, self.spec, self.dp, self.vp = R, SS, 1, 3
        self.caches = {"d": None, "v": None}
        self.live = None

    def use_draft(self):
        set_passes(self.R, 1)
        self.live = "d"

    def use_verifier(self):
        set_passes(self.R, 3)
        self.live = "v"

    def sync(self):
        pass

    def reset(self):
        self.kept = dict(self.caches)
        self.caches = {"d": None, "v": None}
        set_passes(self.R, 3)


def one_shot(R, passes, seq):
    from transformers import DynamicCache  # noqa: PLC0415

    set_passes(R, passes)
    try:
        return R.stock_forward(torch.tensor([list(seq)]), DynamicCache(config=R.cfg), last=1)[-1]
    finally:
        set_passes(R, 3)


def serial(R, passes, prompt, n):
    from transformers import DynamicCache  # noqa: PLC0415

    set_passes(R, passes)
    try:
        c = DynamicCache(config=R.cfg)
        toks = [int(R.stock_forward(torch.tensor([prompt]), c, last=1)[-1].argmax())]
        while len(toks) < n:
            toks.append(int(R.stock_forward(torch.tensor([[toks[-1]]]), c, last=1)[-1].argmax()))
        return toks
    finally:
        set_passes(R, 3)


def prompt_of(n, seed):
    g = torch.Generator().manual_seed(seed)
    base = [int(x) for x in torch.randint(3, 60, (max(4, n // 3),), generator=g)]
    return (base * 4)[:n]


def make_hook(be, R, prompt):
    seen = []

    def hook(st):
        seen.append(st)  # terminal states too: the caches are compared before the decoder releases them
        S = list(prompt) + st["tokens"]
        assert st["vcur"] <= len(S) - 1 and st["dcur"] <= len(S)
        for w, cur, passes in (("d", st["dcur"], 1), ("v", st["vcur"], 3)):
            cache = be.caches[w]
            if cache is None:
                assert w == "d" and cur == 0
                continue
            assert be.seq_len(w) == cur
            probe = (S[-1] * 7 + 3) % 60
            set_passes(R, passes)
            try:
                got = R.stock_forward(torch.tensor([S[cur:] + [probe]]), copy.deepcopy(cache), last=1)[-1]
            finally:
                set_passes(R, 3 if be.live == "v" else 1)
            want = one_shot(R, passes, S + [probe])
            set_passes(R, 3 if be.live == "v" else 1)
            assert torch.allclose(got, want, rtol=1e-5, atol=1e-5), (w, st["branch"], float((got - want).abs().max()))

    return hook, seen


@pytest.mark.parametrize("T", [0.3, 1.0, 2.5])
@pytest.mark.parametrize("chunk", [None, 5])
def test_real_cache_layers_match_fresh_replay_past_eviction(R, T, chunk):
    prompt = prompt_of(20, 3)  # > the window: the first forward evicts already
    be = TinySkipBackend(R)
    hook, seen = make_hook(be, R, prompt)
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=T, max_new=40, lookup=SD.Lookup(2, 15), chunk=chunk, hook=hook,
                                 scan_nonfinite=True)  # fmt: skip
    assert res["stats"]["nonfinite_logits"] == 0 and len(res["tokens"]) == 40
    assert seen[0]["branch"] == "prefill" and {s["branch"] for s in seen} & {"esc_match", "esc_mismatch"}
    assert R.passes == 3


@pytest.mark.parametrize("n_stop", [2, 5, 9, 14, 21, 27])
def test_real_cache_layers_terminal_states_on_stops(R, n_stop):
    """A stop after n_stop tokens (whatever branch it lands in): the terminal caches equal a fresh replay."""
    prompt = prompt_of(20, 3)
    be = TinySkipBackend(R)
    hook, seen = make_hook(be, R, prompt)
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=1.0, max_new=40, lookup=SD.Lookup(2, 15), chunk=5, hook=hook,
                                 stop=lambda t: ("eos", None) if len(t) >= n_stop else None)  # fmt: skip
    assert len(res["tokens"]) == n_stop and seen[-1]["finished"]


def test_real_T_plus_inf_is_serial_3pass(R):
    prompt = prompt_of(19, 5)
    be = TinySkipBackend(R)
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=math.inf, max_new=30, lookup=SD.Lookup(2, 15), chunk=4)
        ref = serial(R, 3, prompt, 30)
    assert res["tokens"] == ref and res["src"][0] == "0" and set(res["src"][1:]) <= {"v", "b"}


def test_real_T_minus_inf_is_serial_1pass(R):
    prompt = prompt_of(18, 7)
    be = TinySkipBackend(R)
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=-math.inf, max_new=30, lookup=None)
        y0 = serial(R, 3, prompt, 1)[0]  # token zero: stock's prefill
        ref = [y0] + serial(R, 1, prompt + [y0], 29)
    assert res["tokens"] == ref and res["src"] == "0" + "s" * 29
    assert be.kept["v"] is not None and res["stats"]["verify_forwards"] == 0


def _history(cache):
    """(longest short-conv state, longest sliding-window k/v) over the cache's layers."""
    from transformers.cache_utils import DynamicSlidingWindowLayer  # noqa: PLC0415

    conv = swa = 0
    for layer in cache.layers:
        for c in (getattr(layer, "conv_states", None) or {}).values():
            if c is not None:
                conv = max(conv, int(c.shape[-1]))
        if isinstance(layer, DynamicSlidingWindowLayer) and getattr(layer, "is_initialized", False):
            swa = max(swa, int(layer.keys.shape[-2]))
    return conv, swa


def test_finite_scan_keeps_no_rollback_history(R):
    """The forward-only finite scan runs with past recording OFF: over a sequence many windows long, every layer's
    conv state and sliding window stay bounded (with recording on, the same scan grows them: the regression)."""
    seq = prompt_of(160, 11)
    got = {}
    for record in (False, True):
        be = TinySkipBackend(R)
        be.record_past = record
        bad = SK.scan_rows(be, seq, chunk=24)
        assert bad == {"v": 0, "d": 0}
        got[record] = {w: _history(be.caches[w]) for w in ("v", "d")}
        be.reset()
    for w in ("v", "d"):
        conv, swa = got[False][w]
        assert 0 < conv <= 8 and 0 < swa <= WINDOW, (w, conv, swa)
        assert got[True][w][0] > 24  # recording on: the conv history grows past a whole chunk
    assert SK.FINITE_SCAN_METHOD.startswith("teacher_forced/v2") and "COMMITTED sequence only" in SK.FINITE_SCAN_METHOD

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
