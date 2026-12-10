"""``inkling2_skippld_bridge`` (the skip-PLD decoder with KV-bridged verifier catch-up) on the random fp32 tiny
Inkling2Loop of test_skippld_tiny.py (real cache layers: short-conv states, a sliding window of 16, past recording).

* zero bridge: every bridged token's pass-2/3 keys, values and short-conv columns are its pass-1 ones, bit for bit;
* T = +inf (nothing skipped): no token is bridged and every verifier row equals the frozen arm's bit for bit, the
  tokens serial 3-pass greedy;
* the fused catch-up equals a sequential reference (a 1-pass forward over the bridged tokens, the bridge write by
  hand, a 3-pass forward over the row tokens): logits and every cache tensor;
* a full decode with a random bridge keeps every cache layer at its cursor (the decoder's ``seq_len`` check), counts
  every catch-up token once, and stays finite.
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
import inkling2_skippld_bridge as SB  # noqa: E402
import inkling2_specdec as SD  # noqa: E402

from halo.models import kv_bridge as KB  # noqa: E402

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


def zero_bridge(R):
    return KB.KVBridge.for_text_config(R.cfg, rank=4)


def random_bridge(R, seed=3, scale=0.3):
    bridge = KB.KVBridge.for_text_config(R.cfg, rank=4)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in bridge.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
    return bridge


class _Tiny:
    """The bank is the pass count only (test_skippld_tiny.TinySkipBackend); every verifier row is kept."""

    def _tiny_init(self, R):
        import inkling2_self_spec as SS  # noqa: PLC0415

        self.R, self.spec, self.dp, self.vp = R, SS, 1, 3
        self.caches = {"d": None, "v": None}
        self.live = None
        self.rows = []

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


class TinySkip(_Tiny, SK.RunnerSkipBackend):
    def __init__(self, R):
        self._tiny_init(R)

    def forward(self, which, tokens, last):
        out = super().forward(which, tokens, last)
        if which == "v":
            self.rows.append(out.clone())
        return out


class TinyBridge(_Tiny, SB.BridgeSkipBackend):
    def __init__(self, R, bridge, check_copy=False, check_nonfinite=True):
        self._tiny_init(R)
        self._init_bridge(bridge, check_nonfinite)
        self.check_copy = check_copy
        self.copy_checks = 0

    def forward(self, which, tokens, last):
        before = self.bstats["bridge_forwards"]
        out = super().forward(which, tokens, last)
        if which == "v":
            self.rows.append(out.clone())
        if self.check_copy and self.bstats["bridge_forwards"] > before:
            self._assert_pass1_copy(len(tokens), len(tokens) - last)
        return out

    def _assert_pass1_copy(self, n, n_b):
        """Right after a bridged catch-up (recording on, nothing cropped yet): the bridged rows of every pass-p copy
        are the pass-1 rows, keys, values and conv columns."""
        R, cache = self.R, self.caches["v"]
        r = n - n_b
        for i in range(R.ls, R.le):
            src = cache.layers[i]
            for p in (2, 3):
                dst = cache.layers[i + KB.deep_offset(R.L, R.ls, R.le, p)]
                assert torch.equal(dst.keys[:, :, -n:-r], src.keys[:, :, -n:-r])
                assert torch.equal(dst.values[:, :, -n:-r], src.values[:, :, -n:-r])
                for j in range(src.number_of_states):
                    if src.is_conv_states_initialized[j]:
                        assert torch.equal(dst.conv_states[j][..., -n:-r], src.conv_states[j][..., -n:-r])
                # the row tokens ran pass p themselves: not a copy of pass 1
                assert not torch.equal(dst.keys[:, :, -r:], src.keys[:, :, -r:])
        self.copy_checks += 1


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


def test_arm_names():
    a = SB.parse_bridge_arm("skippld_bridge:1.96:look2x15")
    assert a.arm == "skippld_bridge:1.96:look2x15" and a.model == "skippld_bridgep1" and a.T == 1.96
    assert a.lookup == SD.Lookup(2, 15) and not a.retry and isinstance(a, SK.SkipArm)
    assert SB.parse_bridge_arm("skippld:1.96:look2x15") is None
    assert SB.parse_bridge_arm("skippld_bridge:inf").arm == "skippld_bridge:inf"
    for bad in ("skippld_bridge:1.96@100", "skippld_bridge:x"):
        with pytest.raises(ValueError):
            SB.parse_bridge_arm(bad)


@pytest.mark.parametrize("chunk", [None, 5])
@pytest.mark.parametrize("T", [0.003, 0.01])
def test_zero_bridge_skipped_tokens_get_the_pass1_copy(R, T, chunk):
    """(the random tiny model's 1-pass margins are small: T of 0.003-0.03 skips; 0.3 and up escalates nearly all)"""
    prompt = prompt_of(20, 3)
    be = TinyBridge(R, zero_bridge(R), check_copy=True)
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=T, max_new=40, lookup=SD.Lookup(2, 15), chunk=chunk)
    st = SB.bridge_stats(be, R)
    assert len(res["tokens"]) == 40 and be.copy_checks == st["bridge_forwards"] > 0
    assert st["bridge_tokens"] > 0 and st["nonfinite"] == 0
    assert st["bridge_tokens"] + st["verify_tokens_3loop"] == res["stats"]["verify_tokens"]


@pytest.mark.parametrize("lookup", [None, SD.Lookup(2, 15)])
def test_T_plus_inf_is_the_frozen_arm_bit_for_bit_and_stock_greedy(R, lookup):
    prompt = prompt_of(19, 5)
    out = {}
    with torch.inference_mode():
        for name, be in (("frozen", TinySkip(R)), ("bridge", TinyBridge(R, random_bridge(R)))):
            res = SK.skip_pld_decode(be, prompt, T=math.inf, max_new=30, lookup=lookup, chunk=4)
            out[name] = (res, be)
        ref = serial(R, 3, prompt, 30)
    (fr, fbe), (br, bbe) = out["frozen"], out["bridge"]
    assert br["tokens"] == fr["tokens"] == ref and br["src"] == fr["src"]
    assert len(bbe.rows) == len(fbe.rows) and all(torch.equal(a, b) for a, b in zip(bbe.rows, fbe.rows, strict=True))
    st = SB.bridge_stats(bbe, R)
    assert st["bridge_tokens"] == st["bridge_forwards"] == 0 and st["verify_tokens_3loop"] == br["stats"]["verify_tokens"]
    for k in ("verify_forwards", "verify_tokens", "escalations", "unverified_tokens"):
        assert br["stats"][k] == fr["stats"][k]


def _cache_tensors(cache):
    out = {}
    for i, layer in enumerate(cache.layers):
        out[(i, "k")] = layer.keys
        out[(i, "v")] = layer.values
        for j, cs in (getattr(layer, "conv_states", None) or {}).items():
            if cs is not None:
                out[(i, f"c{j}")] = cs
    return out


def _reference_write(R, bridge, cache, n_b):
    """By hand: the last n_b pass-1 rows / conv columns of each looped layer -> the bridge -> appended to pass p."""
    for i in range(R.ls, R.le):
        src = cache.layers[i]
        for p in bridge.passes:
            idx = i + KB.deep_offset(R.L, R.ls, R.le, p)
            dst = cache.layers[idx]
            k, v = bridge(i, p, src.keys[:, :, -n_b:], src.values[:, :, -n_b:])
            dst.update(k, v)
            for j in range(src.number_of_states):
                if src.is_conv_states_initialized[j]:
                    dst.update_conv_state(src.conv_states[j][..., -n_b:].clone(), j,
                                          conv_kernel_size=dst.conv_kernel_size[j])  # fmt: skip


@pytest.mark.parametrize(("n_prompt", "n_b", "r"), [(10, 3, 2), (20, 7, 1), (20, 1, 2), (30, 12, 2)])
def test_fused_catchup_equals_a_sequential_reference(R, n_prompt, n_b, r):
    from transformers import DynamicCache  # noqa: PLC0415

    bridge = random_bridge(R)
    prompt = prompt_of(n_prompt, 9)
    toks = prompt_of(n_b + r, 13)
    with torch.inference_mode():
        set_passes(R, 3)
        cache = DynamicCache(config=R.cfg)
        R.stock_forward(torch.tensor([prompt]), cache, last=1)
        import inkling2_self_spec as SS  # noqa: PLC0415

        SS.activate_recording(cache.layers)  # the skip backend's regime after a cache's first forward
        ref = copy.deepcopy(cache)
        got = SB.fused_forward(R, bridge, toks, cache, n_b, r)
        set_passes(R, 1)
        R.full_forward(torch.tensor([toks[:n_b]]), ref, last=1)
        _reference_write(R, bridge, ref, n_b)
        set_passes(R, 3)
        want = R.full_forward(torch.tensor([toks[n_b:]]), ref, last=r)
        SS.crop_layers(cache.layers, 0)
        SS.crop_layers(ref.layers, 0)
    assert got.shape == want.shape == (r, R.model.lm_head.weight.shape[0])
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-5), float((got - want).abs().max())
    a, b = _cache_tensors(cache), _cache_tensors(ref)
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].shape == b[key].shape, key
        assert torch.allclose(a[key], b[key], rtol=1e-5, atol=1e-5), (key, float((a[key] - b[key]).abs().max()))
    lens = {layer.get_seq_length() for layer in cache.layers}
    assert lens == {n_prompt + n_b + r}


@pytest.mark.parametrize("chunk", [None, 5])
@pytest.mark.parametrize("T", [0.003, 0.03, 0.3])
def test_random_bridge_decode_keeps_every_layer_at_its_cursor(R, T, chunk):
    prompt = prompt_of(20, 3)
    be = TinyBridge(R, random_bridge(R))
    seen = []
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=T, max_new=40, lookup=SD.Lookup(2, 15), chunk=chunk,
                                 hook=seen.append, scan_nonfinite=True)  # fmt: skip
    st = SB.bridge_stats(be, R)
    assert len(res["tokens"]) == 40 and res["stats"]["nonfinite_logits"] == 0 and st["nonfinite"] == 0
    assert st["bridge_tokens"] + st["verify_tokens_3loop"] == res["stats"]["verify_tokens"]
    assert st["loop_slots_saved"] == 24 * st["bridge_tokens"]
    if T <= 0.03:
        assert st["bridge_tokens"] > 0
    assert R.passes == 3 and {s["branch"] for s in seen} & {"esc_match", "esc_mismatch"}


def test_timed_default_runs_no_nonfinite_check(R):
    prompt = prompt_of(20, 3)
    be = TinyBridge(R, random_bridge(R), check_nonfinite=False)
    calls = []
    be._bad = type("D", (dict,), {"get": lambda self, k: calls.append(k)})()
    with torch.inference_mode():
        res = SK.skip_pld_decode(be, prompt, T=0.01, max_new=30, lookup=SD.Lookup(2, 15))
    st = SB.bridge_stats(be, R)
    assert st["bridge_tokens"] > 0 and st["nonfinite"] is None and not calls and len(res["tokens"]) == 30

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
