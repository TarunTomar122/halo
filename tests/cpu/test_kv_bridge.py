"""The KV bridge (``halo.models.kv_bridge``), its loopthink arm (``KV_BRIDGE_ALL``) and its trainer
(``KVBridgeDistillationTrainer``) on random fp32 tiny Inkling-2 loop models.

Part A, transformers' real ``Inkling2LoopForCausalLM`` and cache classes at Mini's 24-layer / loop 6-17 / 3-pass layout
(sliding window 16), driven through ``inkling2_self_spec.Runner`` as the loopthink GPU backend drives it:

* a zero-initialized bridge writes exactly KV_COPY_ALL's values (cache tensors bit-identical; same decode);
* the bridge's shapes, save / load round trip and config checks;
* installed hooks, idle or capturing, leave the forward bit-identical to an unhooked model (the teacher is the stock
  forward);
* in student mode only the pass-2/3 keys and values of the masked positions change, to exactly the bridge's map of
  that forward's pass-1 keys and values;
* the student's teacher-forced logits equal a serial decode in which each masked token's pass-2/3 slots are
  overwritten with the bridge output right after its own forward (KV_COPY_ALL semantics, exact diagonal), past the
  sliding window's eviction.

Part B, Halo's tiny Inkling-2-Mini composite through ``KVBridgeDistillationTrainer``: two optimizer steps with the
parity checks on, every bridge map gets a gradient and moves, the trunk never changes, checkpoints hold the bridge
alone, eval KL is logged, and refused configurations raise. Skipped where torch / transformers' inkling2_loop / Halo's
trainer imports are missing."""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.inkling2_loop.modeling_inkling2_loop")
for _m in ("peft", "accelerate", "yaml", "safetensors"):
    pytest.importorskip(_m)

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "research" / "elastic_loop" / "loopthink", ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import kv_bridge_eval as KE  # noqa: E402
import loopthink_arms as LA  # noqa: E402
import loopthink_backend as LB  # noqa: E402

from halo.models import kv_bridge as KB  # noqa: E402

WINDOW = 16


@pytest.fixture(scope="module")
def tiny():
    import inkling2_self_spec as SS  # noqa: PLC0415
    from transformers import Inkling2LoopForCausalLM  # noqa: PLC0415
    from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig  # noqa: PLC0415

    torch.manual_seed(0)
    SS._patch_cpu_depthwise_conv1d()
    cfg = Inkling2LoopTextConfig(
        hidden_size=64, num_hidden_layers=24, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        swa_num_attention_heads=4, swa_num_key_value_heads=2, swa_head_dim=16, n_routed_experts=4,
        num_experts_per_tok=2, moe_intermediate_size=32, vocab_size=256, unpadded_vocab_size=250,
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
    return model, SS.Runner(model)


def new_cache(R):
    from transformers import DynamicCache  # noqa: PLC0415

    return DynamicCache(config=R.cfg)


def seq_of(n, seed=1):
    g = torch.Generator().manual_seed(seed)
    return [int(x) for x in torch.randint(3, 250, (n,), generator=g)]


def fwd(R, toks, cache, last=None):
    return R.stock_forward(torch.tensor([list(toks)]), cache, last=last)


def random_bridge(text, seed=3, scale=0.3):
    bridge = KB.KVBridge.for_text_config(text, rank=4)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in bridge.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * scale)
    return bridge


def cache_tensors(cache):
    out = {}
    for i, layer in enumerate(cache.layers):
        out[(i, "k")] = layer.keys.clone()
        out[(i, "v")] = layer.values.clone()
        for k, cs in (getattr(layer, "conv_states", None) or {}).items():
            if cs is not None:
                out[(i, f"c{k}")] = cs.clone()
    return out


# ------------------------------------------------------------------------------------------------- Part A: the bridge
def test_bridge_shapes_roundtrip_and_config_check(tiny, tmp_path):
    model, R = tiny
    text = model.config
    bridge = random_bridge(text)
    assert sorted(bridge.layer_dims) == list(range(6, 18)) and bridge.passes == [2, 3]
    assert len(bridge.down) == len(bridge.up) == 24
    k1, v1 = torch.randn(1, 2, 5, 16), torch.randn(1, 2, 5, 16)
    k, v = bridge(7, 2, k1, v1)
    assert k.shape == v.shape == k1.shape and k.dtype == k1.dtype
    dk, dv = bridge.delta(7, 3, k1.to(torch.bfloat16), v1.to(torch.bfloat16))
    assert dk.dtype == torch.bfloat16 and dk.shape == (1, 2, 5, 16)
    bridge.save(tmp_path / "b", extra={"global_step": 3})
    assert sorted(os.listdir(tmp_path / "b")) == sorted([KB.CONFIG_FILE, KB.WEIGHTS_FILE])
    again = KB.KVBridge.load(tmp_path / "b")
    assert all(torch.equal(a, b) for a, b in zip(again(7, 2, k1, v1), (k, v), strict=True))
    again.check_text_config(text)
    other = copy.deepcopy(text)
    other.loop_layer_index_end = 17
    with pytest.raises(ValueError):
        again.check_text_config(other)
    zero = KB.KVBridge.for_text_config(text, rank=4)
    assert all(torch.equal(a, b) for a, b in zip(zero(7, 2, k1, v1), (k1, v1), strict=True))
    # per-token: a token's output never depends on another token's input
    k_a, _ = bridge(9, 3, k1, v1)
    k1b = k1.clone()
    k1b[:, :, 0] += 1.0
    k_b, _ = bridge(9, 3, k1b, v1)
    assert torch.equal(k_a[:, :, 1:], k_b[:, :, 1:]) and not torch.equal(k_a[:, :, :1], k_b[:, :, :1])


@pytest.mark.parametrize("n_before", [8, 40])  # before / past the sliding window's eviction
def test_zero_bridge_write_is_exactly_kv_copy(tiny, n_before):
    model, R = tiny
    zero = KB.KVBridge.for_text_config(model.config, rank=4)
    seq = seq_of(n_before + 1)
    with torch.inference_mode():
        base = new_cache(R)
        fwd(R, seq[:n_before], base, 1)
        fwd(R, seq[n_before:], base)
        a, b = copy.deepcopy(base), copy.deepcopy(base)
        assert LB.copy_deep(R, a, "last") == [n_before]
        assert LB.bridge_deep(R, b, zero) == [n_before]
        ta, tb = cache_tensors(a), cache_tensors(b)
        assert ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta)
        c = copy.deepcopy(base)
        LB.bridge_deep(R, c, random_bridge(model.config))
        tc, t0 = cache_tensors(c), cache_tensors(base)
        deep = {i + o for i in range(6, 18) for o in (18, 30)}
        for (i, kind), x in t0.items():
            if i in deep and kind in ("k", "v"):
                assert torch.equal(x[:, :, :-1], tc[(i, kind)][:, :, :-1])
                assert not torch.equal(x[:, :, -1:], tc[(i, kind)][:, :, -1:])
            else:
                assert torch.equal(x, tc[(i, kind)]), (i, kind)


def test_idle_and_capture_hooks_leave_the_forward_bit_identical(tiny):
    model, R = tiny
    ids = torch.tensor([seq_of(30, 4)])
    plain = copy.deepcopy(model)
    hooked = copy.deepcopy(model)
    hooks = KB.KVBridgeHooks(hooked.model, random_bridge(hooked.config))
    with torch.no_grad():
        ref = plain(input_ids=ids, use_cache=False).logits
        idle = hooked(input_ids=ids, use_cache=False).logits
        with hooks.scope("capture"):
            cap = hooked(input_ids=ids, use_cache=False).logits
    assert torch.equal(ref, idle) and torch.equal(ref, cap)
    assert sorted(hooks.k1) == list(range(6, 18)) and len(hooks.target) == 12 * 2 * 2
    hooks.remove()
    with torch.no_grad():
        assert torch.equal(hooked(input_ids=ids, use_cache=False).logits, ref)


def test_student_substitutes_only_masked_pass23_kv_with_the_bridge_map(tiny):
    model, R = tiny
    m = copy.deepcopy(model)
    raw, final = {}, {}

    def recorder(store, layer, which):
        def hook(module, args, kwargs, output):
            store[(layer, int(kwargs.get("cache_offset", 0) or 0), which)] = output.detach().clone()

        return hook

    handles = []
    for layer in range(6, 18):  # registered BEFORE the bridge hooks: sees the computed output
        attn = m.model.layers[layer].self_attn
        handles.append(attn.k_proj.register_forward_hook(recorder(raw, layer, "k"), with_kwargs=True))
        handles.append(attn.v_proj.register_forward_hook(recorder(raw, layer, "v"), with_kwargs=True))
    bridge = random_bridge(m.config)
    hooks = KB.KVBridgeHooks(m.model, bridge)
    for layer in range(6, 18):  # registered AFTER: sees what attention reads
        attn = m.model.layers[layer].self_attn
        handles.append(attn.k_proj.register_forward_hook(recorder(final, layer, "k"), with_kwargs=True))
        handles.append(attn.v_proj.register_forward_hook(recorder(final, layer, "v"), with_kwargs=True))
    ids = torch.tensor([seq_of(28, 6)])
    sub = torch.zeros(1, 28, dtype=torch.bool)
    sub[0, [1, 4, 5, 17, 20, 27]] = True
    with torch.no_grad(), hooks.scope("student", sub):
        m(input_ids=ids, use_cache=False)
    assert hooks.calls["substituted"] == 24
    for (layer, offset, which), x in raw.items():
        y = final[(layer, offset, which)]
        if offset == 0:
            assert torch.equal(x, y)
            continue
        p = {18: 2, 30: 3}[offset]
        k_hat, v_hat = bridge(layer, p, raw[(layer, 0, "k")], raw[(layer, 0, "v")])
        want = k_hat if which == "k" else v_hat
        assert torch.equal(y[:, :, ~sub[0]], x[:, :, ~sub[0]])
        assert torch.equal(y[:, :, sub[0]], want[:, :, sub[0]])
    for h in handles:
        h.remove()
    hooks.remove()


@pytest.mark.parametrize("positions", [[3, 7, 8, 12], [1, 2, 9, 15, 16, 21, 26, 30, 33]])
def test_student_forward_equals_a_serial_decode_with_bridge_writes(tiny, positions):
    """Teacher-forced student logits == serial decode where each masked token's pass-2/3 slots get the bridge output
    right after its own forward (the KV_BRIDGE_ALL write), past the window (34 tokens > 16)."""
    model, R = tiny
    n = 34
    toks = seq_of(n, 8)
    bridge = random_bridge(model.config, seed=5, scale=0.2)
    sub = torch.zeros(1, n, dtype=torch.bool)
    sub[0, positions] = True
    student = copy.deepcopy(model)
    hooks = KB.KVBridgeHooks(student.model, bridge)
    with torch.no_grad(), hooks.scope("student", sub):
        tf = student(input_ids=torch.tensor([toks]), use_cache=False).logits[0]
    hooks.remove()
    rows = []
    with torch.inference_mode():
        cache = new_cache(R)
        for j, t in enumerate(toks):
            rows.append(fwd(R, [t], cache)[-1])
            if sub[0, j]:
                LB.bridge_deep(R, cache, bridge)
    serial = torch.stack(rows)
    assert torch.allclose(tf, serial, atol=2e-5, rtol=1e-4), float((tf - serial).abs().max())
    # and the substitution matters: the stock forward differs after the first masked position
    with torch.no_grad():
        stock = model(input_ids=torch.tensor([toks]), use_cache=False).logits[0]
    first = positions[0]
    assert torch.equal(stock[: first + 1], tf[: first + 1]) or torch.allclose(
        stock[: first + 1], tf[: first + 1], atol=1e-6
    )
    assert not torch.allclose(stock[first + 1 :], tf[first + 1 :], atol=1e-4)


def test_mask_sampling_and_kl_gate():
    am = torch.ones(2, 10, dtype=torch.long)
    am[1, 7:] = 0
    g = torch.Generator().manual_seed(0)
    sub = KB.sample_substitution_mask(am, 0.5, g, min_position=1)
    assert not sub[:, 0].any() and not sub[1, 7:].any() and sub.any(-1).all()
    sub = torch.zeros(2, 10, dtype=torch.bool)
    sub[0, 3] = sub[0, 6] = sub[1, 5] = True
    gate = KB.gate_after_first(sub, am)
    assert gate[0].tolist() == [False] * 4 + [True] * 6
    assert gate[1].tolist() == [False] * 6 + [True] + [False] * 3
    sparse = KB.sample_substitution_mask(torch.ones(1, 3, dtype=torch.long), 1e-9, g, min_position=1)
    assert sparse.sum() == 1 and not sparse[0, 0]


# --------------------------------------------------------------------------------------------- Part A: the eval arm
class TinyBackend:
    def __init__(self, R, bridge=None):
        self.R, self.vcache, self.bridge, self.writes = R, None, bridge, []

    def use_verifier(self):
        pass

    use_draft = use_verifier

    def verifier_prefill(self, ids):
        self.vcache = new_cache(self.R)
        return fwd(self.R, ids, self.vcache, 1)[-1]

    def verify_forward(self, tokens):
        return fwd(self.R, tokens, self.vcache)

    def copy_deep(self, which):
        pos = LB.copy_deep(self.R, self.vcache, which)
        self.writes += pos
        return pos

    def bridge_deep(self):
        pos = LB.bridge_deep(self.R, self.vcache, self.bridge)
        self.writes += pos
        return pos

    def sync(self):
        pass

    def reset(self):
        self.kept, self.vcache = self.vcache, None


def test_kv_bridge_all_arm(tiny):
    model, R = tiny
    arm = LA.parse_arm("KV_BRIDGE_ALL")
    assert arm.kind == "kv" and arm.copy_gen == "all" and arm.bridge and arm.readout == "stock3"
    assert not LA.parse_arm("KV_COPY_ALL").bridge
    prompt = seq_of(6, 5)
    rows = {}
    with torch.inference_mode():
        for name, bridge in (("KV_COPY_ALL", None), ("KV_BRIDGE_ALL", KB.KVBridge.for_text_config(model.config, 4)),
                             ("RANDOM", random_bridge(model.config))):  # fmt: skip
            be = TinyBackend(R, bridge)
            seen = []
            spec = "KV_COPY_ALL" if name == "KV_COPY_ALL" else "KV_BRIDGE_ALL"
            res = LA.run_arm(be, prompt, LA.parse_arm(spec), "tiny", max_new=24, done=lambda t: False,
                             sink=lambda x, seen=seen: seen.append(x.clone()))  # fmt: skip
            rows[name] = (res, torch.stack(seen), be.writes)
    copy_res, copy_rows, copy_w = rows["KV_COPY_ALL"]
    zero_res, zero_rows, zero_w = rows["KV_BRIDGE_ALL"]
    assert zero_res["tokens"] == copy_res["tokens"] and torch.equal(zero_rows, copy_rows)
    assert zero_w == copy_w == list(range(6, 6 + 23))
    assert zero_res["stats"]["kv_overwritten_tokens"] == 23 and zero_res["stats"]["nonfinite_logits"] == 0
    assert not torch.equal(rows["RANDOM"][1], copy_rows)
    LB.set_kv_bridge(None)
    with pytest.raises(RuntimeError, match="without a bridge"):
        LB.bridge_deep(R, new_cache(R))


# ---------------------------------------------------------------------------------------------- Part B: the trainer
trainer_mod = pytest.importorskip("halo.trainers.distillation.kv_bridge_distillation")


def _tiny_composite():
    from halo.models.families.inkling2 import apply_inkling2_patches  # noqa: PLC0415
    from tests.common.inkling2 import excite_messages  # noqa: PLC0415
    from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model  # noqa: PLC0415

    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    excite_messages(model)
    model.config._attn_implementation = "eager"
    return model


def _rows(n, seq=20, prompt=6, seed=1):
    from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT  # noqa: PLC0415

    vocab = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
    rows = []
    for i in range(n):
        ids = torch.randint(3, vocab, (seq,), generator=torch.Generator().manual_seed(seed + i)).tolist()
        labels = [-100] * prompt + ids[prompt:]
        rows.append({"input_ids": ids, "attention_mask": [1] * seq, "labels": labels})
    return rows


def _collate(rows):
    return {key: torch.tensor([row[key] for row in rows]) for key in rows[0]}


def _args(tmp_path, **overrides):
    from halo.configs.distillation import TeacherDistillationConfig  # noqa: PLC0415

    settings = {
        "output_dir": str(tmp_path), "use_cpu": True, "bf16": False, "max_length": 32,
        "per_device_train_batch_size": 1, "per_device_eval_batch_size": 1, "gradient_accumulation_steps": 2,
        "gradient_checkpointing": False, "use_chunked_distillation_loss": True, "use_liger_kernel": False,
        "remove_unused_columns": False, "dataloader_num_workers": 0, "eval_strategy": "steps", "eval_steps": 2,
        "save_strategy": "steps", "save_steps": 2, "report_to": "none", "learning_rate": 1e-2,
        "lr_scheduler_type": "constant", "logging_steps": 1, "seed": 7, "max_steps": 2, "distill_alpha": 1.0,
    }  # fmt: skip
    return TeacherDistillationConfig(**{**settings, **overrides})


def _trainer(tmp_path, model=None, **kw):
    from datasets import Dataset  # noqa: PLC0415

    from tests.common.offline_grpo import make_offline_tokenizer  # noqa: PLC0415
    from tests.common.parallelism import make_parallelism_config  # noqa: PLC0415

    arg_overrides = kw.pop("arg_overrides", {})
    return trainer_mod.KVBridgeDistillationTrainer(
        student_model=_tiny_composite() if model is None else model,
        args=_args(tmp_path, **arg_overrides),
        train_dataset=Dataset.from_list(_rows(4)),
        eval_dataset=Dataset.from_list(_rows(2, seed=50)),
        data_collator=_collate,
        processing_class=make_offline_tokenizer(),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        bridge_rank=kw.pop("bridge_rank_override", 4),
        distill_chunk_rows=8,
        **kw,
    )


def test_trainer_two_steps_train_the_bridge_alone(tmp_path):
    model = _tiny_composite()
    trunk = {n: p.detach().clone() for n, p in model.named_parameters()}
    trainer = _trainer(tmp_path, model=model)
    assert trainer.trainable_parameters == sum(p.numel() for p in trainer.bridge.parameters())
    trainer.train()
    assert trainer.gradient_report["dead"] == [] and trainer.gradient_report["up_matrices"] == len(trainer.bridge.up)
    report = trainer.parity_callback.report
    assert report["capture_vs_stock_max_abs_diff"] == 0.0 and report["teacher_max_abs_diff"] == 0.0
    assert report["bridge_up_dead"] == []
    for n, p in model.named_parameters():
        if n in trunk:
            assert torch.equal(p.detach(), trunk[n]), n
    ckpt = tmp_path / "checkpoint-2"
    files = set(os.listdir(ckpt))
    assert {KB.WEIGHTS_FILE, KB.CONFIG_FILE} <= files
    assert not any(f.startswith("model") for f in files)
    saved = KB.KVBridge.load(ckpt)
    assert all(
        torch.equal(a, b.cpu())
        for a, b in zip(saved.state_dict().values(), trainer.bridge.state_dict().values(), strict=True)
    )
    history = trainer.state.log_history
    assert any("eval_kl" in row for row in history) and any("kv_nmse" in row for row in history)
    losses = [row["loss"] for row in history if "loss" in row]
    assert losses and all(torch.isfinite(torch.tensor(x)) for x in losses)


def test_zero_rate_warmup_step_defers_the_update_check(tmp_path):
    """Cosine warmup (the recipe's): step 1 applies learning rate 0 and moves nothing; the check runs at step 2."""
    trainer = _trainer(tmp_path, arg_overrides={"lr_scheduler_type": "cosine", "warmup_steps": 1, "max_steps": 3,
                                                "eval_steps": 3, "save_steps": 3})  # fmt: skip
    trainer.train()
    report = trainer.parity_callback.report
    assert report["zero_lr_steps"] == 1 and report["step"] == 2 and report["step_lr"] > 0
    assert report["teacher_max_abs_diff"] == 0.0 and report["bridge_up_dead"] == []


def test_warm_start_from_a_saved_bridge_with_eval_on_start(tmp_path):
    """The v2 recipe's path: init_bridge_from a trained bridge (nonzero ``up``), substitute_rate 0.75, an eval before
    step 1. The trainer starts from the saved weights, the start eval scores them, and training moves them."""
    first = _trainer(tmp_path / "v1")
    first.train()
    saved = KB.KVBridge.load(tmp_path / "v1" / "checkpoint-2")
    assert any(float(p.detach().abs().max()) > 0 for p in saved.up.parameters())
    trainer = _trainer(tmp_path / "v2", init_bridge_from=str(tmp_path / "v1" / "checkpoint-2"), substitute_rate=0.75,
                       arg_overrides={"eval_on_start": True, "learning_rate": 5e-3})  # fmt: skip
    for a, b in zip(saved.state_dict().values(), trainer.bridge.state_dict().values(), strict=True):
        assert torch.equal(a, b.cpu())
    trainer.train()
    evals = [row for row in trainer.state.log_history if "eval_kl" in row]
    assert evals[0]["step"] == 0 and len(evals) >= 2
    assert all(torch.isfinite(torch.tensor(row["eval_kl"])) for row in evals)
    report = trainer.parity_callback.report
    assert report["teacher_max_abs_diff"] == 0.0 and report["bridge_up_dead"] == []
    after = KB.KVBridge.load(tmp_path / "v2" / "checkpoint-2")
    assert any(not torch.equal(a, b) for a, b in zip(saved.state_dict().values(), after.state_dict().values(),
                                                    strict=True))  # fmt: skip
    with pytest.raises(ValueError, match="rank"):
        _trainer(tmp_path / "v3", init_bridge_from=str(tmp_path / "v1" / "checkpoint-2"), bridge_rank_override=8)


def test_bf16_substituted_diagonal_reads_its_true_value():
    """BF16: with every key/value but the diagonal's equal to stock, a substituted query's output equals stock eager."""
    torch.manual_seed(0)
    B, H, S, D = 1, 2, 4, 8

    class M(torch.nn.Module):
        num_key_value_groups = 1
        training = False

    q, k, v = (torch.randn(B, H, S, D).bfloat16() for _ in range(3))
    sinks = torch.zeros(H, dtype=torch.bfloat16)
    causal = torch.full((S, S), float("-inf")).triu(1).bfloat16()[None, None]
    stock, _ = KB._stock_eager()(
        M(), q, k, v, causal, scaling=D**-0.5, dropout=0.0, sinks=sinks.view(1, H, 1, 1).expand(B, H, S, 1)
    )
    sub = torch.zeros(B, S, dtype=torch.bool)
    sub[0, 2] = True
    k_hat, v_hat = k.clone(), v.clone()
    k_hat[:, :, 2] += 3.0
    v_hat[:, :, 2] += 3.0
    m = M()
    m._kvb_stash = {"sub": sub, "k_true": k, "v_true": v}
    got, _ = KB.kv_bridge_attention(m, q, k_hat, v_hat, causal, scaling=D**-0.5,
                                    sinks=sinks.view(1, H, 1, 1).expand(B, H, S, 1))  # fmt: skip
    # positions 0..2 see no bridge row off the diagonal: they match stock (2 up to one bf16 rounding of the sum)
    assert torch.equal(got[:, :2], stock[:, :2])
    torch.testing.assert_close(got[:, 2].float(), stock[:, 2].float(), atol=4e-3, rtol=0)
    assert not torch.equal(got[:, 3], stock[:, 3])  # position 3 reads the bridge row of 2


def test_eval_masks_are_fixed_per_row_and_train_masks_vary(tmp_path):
    trainer = _trainer(tmp_path)
    am = torch.ones(1, 20, dtype=torch.long)
    ids = torch.arange(20)[None]
    trainer.model.eval()
    a, b = trainer._draw_mask(am, ids), trainer._draw_mask(am, ids)
    assert torch.equal(a, b)
    trainer.model.train()
    c, d = trainer._draw_mask(am, ids), trainer._draw_mask(am, ids)
    assert not torch.equal(c, d)


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"arg_overrides": {"gradient_checkpointing": True}}, "gradient checkpointing"),
        ({"arg_overrides": {"distill_alpha": 0.5}}, "distill_alpha"),
        ({"substitute_rate": 0.0}, "substitute_rate"),
        ({"kl_positions": "prompt"}, "kl_positions"),
    ],
)
def test_refused_configurations(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        _trainer(tmp_path, **kw)


def test_hooks_refuse_a_non_eager_model():
    model = _tiny_composite()
    backbone = trainer_mod.text_backbone(model)
    backbone.config._attn_implementation_internal = "sdpa"
    with pytest.raises(ValueError, match="eager"):
        KB.KVBridgeHooks(backbone, KB.KVBridge.for_text_config(backbone.config, 4))


# -- Part C: the eval driver's reference rows and declared gate --------------------------------------------------------
def test_eval_journal_refs_and_gate(tmp_path):
    j = tmp_path / "w1c" / "shard0"
    j.mkdir(parents=True)
    recs = [
        {"id": "a", "arm": "STOCK", "correct": True, "total_tokens": 100, "loopthink": {"stop_reason": "eos"}},
        {"id": "a", "arm": "KV_COPY_ALL", "correct": False, "total_tokens": 50, "loopthink": {"stop_reason": "cap"}},
        {"id": "b", "arm": "STOCK", "correct": True, "total_tokens": 80},
        {"id": "b", "arm": "KV_COPY_ALL", "correct": False, "total_tokens": 80},
        {"id": "c", "arm": "STOCK", "correct": False, "total_tokens": 70},  # c is not complete in this journal
        {"id": "z", "arm": "STOCK", "correct": True, "total_tokens": 70},  # z is not asked for
    ]
    (j / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    (j / "items.jsonl").write_text("".join(json.dumps({"id": i}) + "\n" for i in ("a", "b", "z")))
    lengths, refs = KE.journal_refs([str(tmp_path / "w1c")], {"a", "b", "c"})
    assert lengths == {"a": 100, "b": 80}
    assert sorted((r["id"], r["arm"]) for r in refs) == [
        ("a", "ref:KV_COPY_ALL"),
        ("a", "ref:STOCK"),
        ("b", "ref:KV_COPY_ALL"),
        ("b", "ref:STOCK"),
    ]

    def row(s, i, arm, ok, nf=0):
        return {
            "set": s,
            "id": i,
            "arm": arm,
            "correct": ok,
            "nonfinite_logits": nf,
            "stop_reason": "eos",
            "total_tokens": 10,
        }

    rows = [dict(r, set="calA") for r in refs]
    rows += [row("calA", "a", "KV_BRIDGE_ALL", True), row("calA", "b", "KV_BRIDGE_ALL", True)]
    rows += [
        row("fresh", "f1", arm, ok) for arm, ok in (("STOCK", True), ("KV_COPY_ALL", False), ("KV_BRIDGE_ALL", True))
    ]
    rows += [
        row("fresh", "f2", arm, ok) for arm, ok in (("STOCK", True), ("KV_COPY_ALL", True), ("KV_BRIDGE_ALL", False))
    ]
    expected = {"calA": ["a", "b"], "fresh": ["f1", "f2"]}
    g = KE.gate_check(rows, expected)
    assert g["vs_stock"]["n_paired"] == 4 and g["vs_stock"]["delta_pp"] == -25.0 and g["vs_stock"]["pass"] is False
    assert g["vs_copy"]["delta_pp"] == 50.0 and g["vs_copy"]["pass"] is True
    assert g["nonfinite"]["pass"] is True and g["pass"] is False
    # an in-job row wins over a reference row of the same item; a non-finite in-job row fails the gate
    rows2 = rows + [row("calA", "a", "STOCK", False, nf=1)]
    g2 = KE.gate_check(rows2, expected)
    assert g2["vs_stock"]["ref_correct"] == 3 and g2["nonfinite"]["count"] == 1 and g2["pass"] is False
    # an expected item without all three arms leaves the gate without a verdict; one item cannot stand for the set
    g3 = KE.gate_check(rows, {"calA": ["a", "b", "c"], "fresh": ["f1", "f2"]})
    assert g3["pass"] is None and g3["n_missing"] == 3
    assert KE.gate_check([r for r in rows if r["id"] != "f2"], expected)["pass"] is None
    # reference nonfinite logits count too
    g4 = KE.gate_check([dict(r, nonfinite_logits=1) if r["arm"] == "ref:STOCK" else r for r in rows], expected)
    assert g4["nonfinite"]["count"] == 2
    # journals that disagree on an item's arm stop the run
    j2 = tmp_path / "w1c" / "shard1"
    j2.mkdir()
    (j2 / "records.jsonl").write_text(json.dumps(dict(recs[0], correct=False)) + "\n")
    (j2 / "items.jsonl").write_text(json.dumps({"id": "a"}) + "\n")
    with pytest.raises(SystemExit, match="disagree"):
        KE.journal_refs([str(tmp_path / "w1c")], {"a", "b"})
    s = KE.summarize(rows2)
    assert s["calA"]["KV_BRIDGE_ALL_vs_ref:STOCK"]["n_paired"] == 2 and s["fresh"]["KV_BRIDGE_ALL"]["correct"] == 1


def test_eval_second_bridge_arm_parse_gate_and_pairing():
    """KV_BRIDGE_ALL_B runs KV_BRIDGE_ALL with --kv_bridge_b installed; it gets its own gate and is paired with
    KV_BRIDGE_ALL."""
    with pytest.raises(ValueError, match="kv_bridge_b"):
        KE.parse_eval_arms("STOCK,KV_BRIDGE_ALL,KV_BRIDGE_ALL_B")
    arms = KE.parse_eval_arms("STOCK,KV_BRIDGE_ALL,KV_BRIDGE_ALL_B", has_b=True)
    assert [(x.arm, x.spec.arm, x.bridge) for x in arms] == [
        ("STOCK", "STOCK", None), ("KV_BRIDGE_ALL", "KV_BRIDGE_ALL", "a"), ("KV_BRIDGE_ALL_B", "KV_BRIDGE_ALL", "b")]
    assert arms[2].spec.bridge and arms[2].spec.copy_gen == "all"
    with pytest.raises(ValueError, match="duplicated"):
        KE.parse_eval_arms("STOCK,KV_BRIDGE_ALL_B,KV_BRIDGE_ALL_B", has_b=True)

    def row(i, arm, ok):
        return {"set": "s", "id": i, "arm": arm, "correct": ok, "nonfinite_logits": 0, "stop_reason": "eos",
                "total_tokens": 10}

    rows = []
    for i, (st, cp, a, b) in enumerate([(1, 0, 1, 0), (1, 0, 1, 1), (1, 1, 0, 1), (0, 0, 1, 0)]):
        rows += [row(str(i), "STOCK", bool(st)), row(str(i), "KV_COPY_ALL", bool(cp)),
                 row(str(i), "KV_BRIDGE_ALL", bool(a)), row(str(i), "KV_BRIDGE_ALL_B", bool(b))]
    exp = {"s": ["0", "1", "2", "3"]}
    ga, gb = KE.gate_check(rows, exp), KE.gate_check(rows, exp, "KV_BRIDGE_ALL_B")
    assert ga["bridge_arm"] == "KV_BRIDGE_ALL" and ga["vs_stock"]["bridge_correct"] == 3
    assert gb["bridge_arm"] == "KV_BRIDGE_ALL_B" and gb["vs_stock"]["bridge_correct"] == 2
    s = KE.summarize(rows)["s"]
    pair = s["KV_BRIDGE_ALL_B_vs_KV_BRIDGE_ALL"]
    assert pair["n_paired"] == 4 and pair["bridge_correct"] == 2 and pair["ref_correct"] == 3
    assert pair["only_bridge"] == 1 and pair["only_ref"] == 2
    assert "KV_BRIDGE_ALL_vs_KV_BRIDGE_ALL" not in s and "KV_BRIDGE_ALL_vs_STOCK" in s

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
