#!/usr/bin/env python
"""``PassDistillationTrainer`` (Play B Phase 1) on the tiny Inkling-2-Mini composite: one resident model, a LoRA on the
post-loop attention only (the recipe's 30 modules at Mini's dimensions), the teacher at 3 passes with the adapter off
and no gradient, the student at 1 pass through its checkpointed backward, forward KL on the supervised tokens chunked
over positions; the adapter-off Pass-3 logits stay bit-for-bit the release's through training, save and reload, and
every exit and save restores the checkpoint's 3 passes. ``init_adapter_from`` starts the LoRA from a saved adapter of the
same layout with a fresh optimizer, refuses any other layout, and is off by default."""

import json
import re

import pytest
import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch.nn.functional import log_softmax
from transformers import GenerationConfig, PreTrainedTokenizerFast
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.configs.distillation import PassDistillScriptArguments, TeacherDistillationConfig
from halo.data.collators.factory import select_data_collator
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.trainers.distillation import pass_distillation
from halo.trainers.distillation.pass_distillation import (
    PassDistillationTrainer,
    check_native_reasoning_labels,
    reject_warm_start_overlap,
    require_post_loop_attention_lora,
    require_text_tower_lora,
)
from halo.trainers.distillation.teacher_distillation import DistributedTeacherDistillationTrainer
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, excite_messages
from tests.common.offline_grpo import make_offline_tokenizer
from tests.common.parallelism import make_parallelism_config
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_MOE_VLM_FAMILIES, tiny_family_model

RECIPE = REPO_ROOT / "examples" / "distillation" / "inkling2" / "mini-pass1-post-lora.yaml"
ELASTIC = REPO_ROOT / "research" / "elastic_loop" / "configs"
PASS2_RECIPE = ELASTIC / "elastic_pass2_r16.yaml"
PASS1_RECIPE = ELASTIC / "elastic_pass1_r32.yaml"
PLAY_A_RECIPE = REPO_ROOT / "examples" / "sft" / "inkling2" / "inkling2-mini-silent-sql.yaml"
LAYERS = TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
START = TINY_INKLING2_LOOP_TEXT["loop_layer_index_start"]
END = TINY_INKLING2_LOOP_TEXT["loop_layer_index_end"]
PASSES = TINY_INKLING2_LOOP_TEXT["loop_num_passes"]
VOCAB = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj")
SEQ_LEN, PROMPT_LEN = 24, 8
MINI_POST_LOOP_MODULES = 30


@pytest.fixture(autouse=True, scope="module")
def _patched():
    apply_inkling2_patches()


def _recipe() -> dict:
    return yaml.safe_load(RECIPE.read_text())


def _tiny_regex() -> str:
    """The recipe's regex with the tiny model's post-loop layers in place of Mini's 18-23."""
    layers = "|".join(str(i) for i in range(END, LAYERS))
    return _recipe()["lora_target_modules"].replace("18|19|20|21|22|23", layers)


def _tiny_composite():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_VLM_FAMILIES["inkling2_loop"])
    excite_messages(model)
    return model


def _lora_config(regex: str | None = None) -> LoraConfig:
    recipe = _recipe()
    return LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=recipe["lora_dropout"],
        target_modules=regex or _tiny_regex(),
        task_type="CAUSAL_LM",
    )


def _row(seed: int = 1) -> dict[str, torch.Tensor]:
    input_ids = torch.randint(3, VOCAB, (1, SEQ_LEN), generator=torch.Generator().manual_seed(seed))
    labels = input_ids.clone()
    labels[:, :PROMPT_LEN] = LABEL_IGNORE_INDEX
    return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "labels": labels}


def _collate(rows: list[dict]) -> dict[str, torch.Tensor]:
    return {key: torch.tensor([row[key] for row in rows]) for key in rows[0]}


def _args(tmp_path, **overrides) -> TeacherDistillationConfig:
    settings = {
        "output_dir": str(tmp_path),
        "use_cpu": True,
        "bf16": False,
        "max_length": SEQ_LEN,
        "per_device_train_batch_size": 1,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": True},
        "use_chunked_distillation_loss": True,
        "use_liger_kernel": False,
        "remove_unused_columns": False,
        "dataloader_num_workers": 0,
        "eval_strategy": "no",
        "save_strategy": "no",
        "report_to": "none",
        "learning_rate": 5e-3,
        "lr_scheduler_type": "constant",
        "logging_steps": 1,
        "seed": 7,
    }
    return TeacherDistillationConfig(**{**settings, **overrides})


def _trainer(tmp_path, *, model=None, regex=None, chunk_rows=4, rows=1, **arg_overrides) -> PassDistillationTrainer:
    model = _tiny_composite() if model is None else model
    row = {key: value[0].tolist() for key, value in _row().items()}
    trainer = PassDistillationTrainer(
        student_model=model,
        args=_args(tmp_path, **arg_overrides),
        train_dataset=Dataset.from_list([row] * rows),
        data_collator=_collate,
        processing_class=make_offline_tokenizer(),
        peft_config=_lora_config(regex),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        distill_chunk_rows=chunk_rows,
    )
    trainer.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs
    )
    return trainer


def _peft(trainer) -> PeftModel:
    return trainer.accelerator.unwrap_model(trainer.model)


def _excite_lora(model, seed: int = 11):
    """LoRA B starts at zero (student = base at 1 pass); give it values so an oracle sees the adapter."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05)


@torch.no_grad()
def _pass3_adapter_off(peft_model: PeftModel, input_ids: torch.Tensor) -> torch.Tensor:
    was_training = peft_model.training
    peft_model.eval()
    try:
        with peft_model.disable_adapter():
            return peft_model(input_ids=input_ids, use_cache=False).logits.clone()
    finally:
        peft_model.train(was_training)


def _set_passes(model, passes: int):
    for module in model.modules():
        config = getattr(module, "config", None)
        for level in (config, getattr(config, "text_config", None)):
            if hasattr(level, "loop_num_passes"):
                level.loop_num_passes = passes


# --- targets ---------------------------------------------------------------------------------------------------------


def test_the_recipe_regex_adapts_exactly_minis_30_post_loop_attention_projections():
    with torch.device("meta"):
        mini = Inkling2LoopForConditionalGeneration(Inkling2LoopConfig())
    text = mini.config.text_config
    assert (text.num_hidden_layers, text.loop_layer_index_end) == (24, 18)
    pattern = re.compile(_recipe()["lora_target_modules"])
    matched = {name for name, _ in mini.named_modules() if pattern.fullmatch(name)}
    assert matched == {
        f"model.language_model.layers.{i}.self_attn.{p}.linear" for i in range(18, 24) for p in PROJECTIONS
    }
    adapted = get_peft_model(mini, _lora_config(_recipe()["lora_target_modules"]))
    assert len(require_post_loop_attention_lora(adapted)) == MINI_POST_LOOP_MODULES == 5 * (24 - 18)


def test_the_trainer_adapts_only_the_post_loop_attention(tmp_path):
    trainer = _trainer(tmp_path)
    expected = sorted(
        f"base_model.model.model.language_model.layers.{i}.self_attn.{p}.linear"
        for i in range(END, LAYERS)
        for p in PROJECTIONS
    )
    assert trainer.adapted_modules == expected
    assert len(expected) == 5 * (LAYERS - END)
    trainable = [name for name, param in trainer.model.named_parameters() if param.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    assert all(int(re.search(r"layers\.(\d+)\.", name).group(1)) >= END for name in trainable)


@pytest.mark.parametrize(
    "regex",
    [
        pytest.param(yaml.safe_load(PLAY_A_RECIPE.read_text())["lora_target_modules"], id="play_a_reaches_the_loop"),
        pytest.param(r".*language_model\.layers\.7\.self_attn\.(q_proj|o_proj)\.linear", id="part_of_the_coda"),
    ],
)
def test_targets_beyond_or_short_of_the_post_loop_attention_are_refused(tmp_path, regex):
    with pytest.raises(ValueError, match="post-loop layers"):
        _trainer(tmp_path, regex=regex)


def test_the_full_logits_path_is_refused(tmp_path):
    with pytest.raises(ValueError, match="use_chunked_distillation_loss"):
        _trainer(tmp_path, use_chunked_distillation_loss=False)


def test_the_script_arguments_default_to_three_and_one_passes_and_refuse_a_deeper_student():
    defaults = PassDistillScriptArguments(dataset=["x"])
    assert (defaults.teacher_loop_passes, defaults.student_loop_passes, defaults.distill_chunk_rows) == (3, 1, 256)
    with pytest.raises(ValueError, match="student_loop_passes"):
        PassDistillScriptArguments(dataset=["x"], student_loop_passes=3)


# --- the objective ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_rows", [3, None])
def test_the_loss_is_forward_kl_of_the_pass3_release_onto_the_pass1_adapter(tmp_path, chunk_rows):
    """Against an independent oracle: a separate copy of the base model at 3 passes and the adapted model at 1, full
    logits, ``sum q (log q - log p)`` per supervised next-token position, pooled over them; chunking changes nothing."""
    trainer = _trainer(tmp_path, chunk_rows=chunk_rows)
    peft_model = _peft(trainer)
    _excite_lora(peft_model)
    batch = _row(3)
    teacher = _pass3_adapter_off(peft_model, batch["input_ids"])
    with torch.no_grad():
        _set_passes(peft_model, 1)
        student = peft_model(input_ids=batch["input_ids"], use_cache=False).logits
        _set_passes(peft_model, PASSES)
    kept = batch["labels"][:, 1:] != LABEL_IGNORE_INDEX
    q = log_softmax(teacher[:, :-1].float(), -1)
    p = log_softmax(student[:, :-1].float(), -1)
    expected = (q.exp() * (q - p)).sum(-1)[kept].mean()
    assert expected > 1e-4, "premise: 1 and 3 passes disagree"

    loss = trainer.compute_loss(trainer.model, dict(batch))
    torch.testing.assert_close(loss.detach(), expected, rtol=1e-5, atol=1e-6)
    assert trainer.live_loop_passes == PASSES


class _Calls:
    """(live passes, adapter disabled, grad enabled, training) at each call of a layer's attention. HF checkpoints a
    layer's ``forward``, so a hook on the layer itself misses the backward's recompute; one on its attention sees it."""

    def __init__(self, trainer, layer):
        self.seen = []
        lora = layer.self_attn.q_proj.linear
        lora = lora if hasattr(lora, "disable_adapters") else None  # a LoRA layer on the coda only
        configs = trainer._loop_configs

        def hook(*_):
            disabled = None if lora is None else bool(lora.disable_adapters)
            self.seen.append((configs[0].loop_num_passes, disabled, torch.is_grad_enabled(), layer.training))

        layer.self_attn.register_forward_hook(hook)


def test_a_step_runs_the_teacher_at_3_passes_adapter_off_and_the_student_at_1_through_its_backward(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.model.train()
    trainer.current_gradient_accumulation_steps = 1
    layers = _peft(trainer).base_model.model.model.language_model.layers
    looped, post = _Calls(trainer, layers[START]), _Calls(trainer, layers[END])
    loss = trainer.training_step(trainer.model, _row(), None)
    assert torch.isfinite(loss)
    # The teacher runs each looped layer once per pass and the coda once: eval mode, no gradient, adapter off. The
    # student runs each once at 1 pass inside its reentrant checkpoint (no gradient there) and once more in the
    # backward's recompute (gradient on), still at 1 pass with its adapter on.
    student = [(1, False, False, True), (1, False, True, True)]
    assert looped.seen == [(3, None, False, False)] * 3 + [(p, None, g, t) for p, _, g, t in student]
    assert post.seen == [(3, True, False, False)] + student
    grads = {name: param.grad for name, param in trainer.model.named_parameters() if "lora_B" in name}
    assert grads and all(grad is not None and grad.abs().sum() > 0 for grad in grads.values())
    assert trainer.live_loop_passes == PASSES
    assert (
        not _peft(trainer).base_model.model.model.language_model.layers[END].self_attn.q_proj.linear.disable_adapters
    )


# --- training, parity, save ------------------------------------------------------------------------------------------


def test_training_lowers_the_loss_and_never_moves_the_adapter_off_pass3_logits(tmp_path):
    """Three optimizer updates with gradient checkpointing on: the logged loss falls at each, and the adapter-off
    Pass-3 logits after them, and after save and a reload onto a fresh base, are the release's bit for bit."""
    trainer = _trainer(tmp_path, rows=3, max_steps=3)
    probe = _row(5)["input_ids"]
    before = _pass3_adapter_off(_peft(trainer), probe)
    trainer.train()
    assert _peft(trainer).base_model.model.is_gradient_checkpointing
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    assert len(losses) == 3
    assert losses[0] > losses[1] > losses[2], losses
    assert trainer.live_loop_passes == PASSES

    after = _pass3_adapter_off(_peft(trainer), probe)
    torch.testing.assert_close(after, before, rtol=0, atol=0)

    trainer.save_model(str(tmp_path / "adapter"))
    saved = yaml.safe_load((tmp_path / "adapter" / "adapter_config.json").read_text())
    assert re.compile(saved["target_modules"]).pattern == _tiny_regex()
    reloaded = PeftModel.from_pretrained(_tiny_composite(), str(tmp_path / "adapter")).eval()
    assert len(require_post_loop_attention_lora(reloaded)) == 5 * (LAYERS - END)
    torch.testing.assert_close(_pass3_adapter_off(reloaded, probe), before, rtol=0, atol=0)
    # The reload carries the trained draft: the 1-pass adapter-on logits match the trainer's own.
    with torch.no_grad():
        trained = _peft(trainer).eval()
        _set_passes(trained, 1)
        _set_passes(reloaded, 1)
        torch.testing.assert_close(
            reloaded(input_ids=probe, use_cache=False).logits,
            trained(input_ids=probe, use_cache=False).logits,
            rtol=0,
            atol=0,
        )


def test_a_failed_step_restores_three_passes_and_the_adapter(tmp_path, monkeypatch):
    trainer = _trainer(tmp_path)
    trainer.current_gradient_accumulation_steps = 1
    live = []

    def fail(self, *args, **kwargs):
        live.append(trainer.live_loop_passes)
        raise RuntimeError("injected")

    monkeypatch.setattr(DistributedTeacherDistillationTrainer, "compute_loss", fail)
    with pytest.raises(RuntimeError, match="injected"):
        trainer.training_step(trainer.model, _row(), None)
    assert live == [1]
    assert trainer.live_loop_passes == PASSES


def test_a_failed_teacher_forward_restores_the_students_depth_mode_and_adapter(tmp_path):
    trainer = _trainer(tmp_path)
    trainer.model.train()
    lora = _peft(trainer).base_model.model.model.language_model.layers[END].self_attn.q_proj.linear
    with trainer.loop_passes(1), pytest.raises(RuntimeError, match="injected"):
        with trainer.teacher_scope():
            assert (trainer.live_loop_passes, lora.disable_adapters, trainer.model.training) == (3, True, False)
            raise RuntimeError("injected")
    assert (trainer.live_loop_passes, lora.disable_adapters, trainer.model.training) == (PASSES, False, True)


@pytest.mark.parametrize("save", ["save_model", "_save_checkpoint"])
def test_every_save_sees_three_passes(tmp_path, monkeypatch, save):
    trainer = _trainer(tmp_path)
    live = []
    monkeypatch.setattr(
        DistributedTeacherDistillationTrainer, save, lambda self, *args, **kwargs: live.append(self.live_loop_passes)
    )
    trainer._set_loop_passes(1)
    getattr(trainer, save)(*(() if save == "save_model" else (trainer.model, None)))
    assert live == [PASSES]
    assert trainer.live_loop_passes == PASSES


# --- Elastic-Loop: adapter_scope text_tower --------------------------------------------------------------------------


def _yaml(path) -> dict:
    return yaml.safe_load(path.read_text())


def _elastic_lora(recipe: dict, regex: str | None = None) -> LoraConfig:
    return LoraConfig(
        r=recipe["lora_r"],
        lora_alpha=recipe["lora_alpha"],
        lora_dropout=recipe["lora_dropout"],
        target_modules=regex or recipe["lora_target_modules"],
        task_type="CAUSAL_LM",
    )


def _tt_trainer(
    tmp_path,
    recipe_path,
    *,
    regex=None,
    rows=1,
    verify=False,
    init_adapter_from=None,
    recipe=None,
    optimizers=(None, None),
    **arg_overrides,
) -> PassDistillationTrainer:
    recipe = recipe or _yaml(recipe_path)
    model = _tiny_composite()
    row = {key: value[0].tolist() for key, value in _row().items()}
    trainer = PassDistillationTrainer(
        student_model=model,
        args=_args(tmp_path, **arg_overrides),
        train_dataset=Dataset.from_list([row] * rows),
        data_collator=_collate,
        processing_class=make_offline_tokenizer(),
        peft_config=_elastic_lora(recipe, regex),
        parallelism_config=make_parallelism_config(world_size=1, gpus_per_node=1),
        distill_chunk_rows=4,
        student_loop_passes=recipe["student_loop_passes"],
        adapter_scope=recipe["adapter_scope"],
        verify_teacher_parity=verify,
        init_adapter_from=init_adapter_from,
        optimizers=optimizers,
    )
    trainer.model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs=trainer.args.gradient_checkpointing_kwargs
    )
    return trainer


@pytest.mark.parametrize(
    ("recipe_path", "passes", "modules", "params"),
    [(PASS2_RECIPE, 2, 264, 14_942_208), (PASS1_RECIPE, 1, 120, 15_433_728)],
    ids=["pass2_r16", "pass1_r32"],
)
def test_the_elastic_recipes_adapt_minis_exact_text_tower_manifest(recipe_path, passes, modules, params):
    recipe = _yaml(recipe_path)
    assert (recipe["student_loop_passes"], recipe["adapter_scope"], recipe["distill_alpha"]) == (
        passes,
        "text_tower",
        0.5,
    )
    assert recipe["eos_token"] == "<|end_message|>" and recipe["assistant_message_template"] == "<|message_model|>"
    assert (recipe["distill_loss"], recipe["distill_temperature"]) == ("kl_divergence", 1.0)
    with torch.device("meta"):
        mini = Inkling2LoopForConditionalGeneration(Inkling2LoopConfig())
    adapted = get_peft_model(mini, _elastic_lora(recipe))
    names = require_text_tower_lora(adapted, passes)
    assert len(names) == modules
    assert all("language_model" in name and "vision" not in name for name in names)
    gates = [name for name in names if "_message_gate." in name]
    assert len(gates) == (144 if passes == 2 else 0)
    assert {int(re.search(r"layers\.(\d+)\.", name).group(1)) for name in gates} <= set(range(6, 18))
    assert sum(p.numel() for p in adapted.parameters() if p.requires_grad) == params


def test_a_one_pass_text_tower_refuses_message_gates(tmp_path):
    with pytest.raises(ValueError, match="Pass 1 receives no messages"):
        _tt_trainer(tmp_path, PASS1_RECIPE, regex=_yaml(PASS2_RECIPE)["lora_target_modules"])


@pytest.mark.parametrize(
    "regex",
    [
        pytest.param(_yaml(PASS1_RECIPE)["lora_target_modules"], id="two_passes_without_gates"),
        pytest.param(r".*language_model\.layers\.\d+\.self_attn\.(q_proj|o_proj)\.linear", id="part_of_attention"),
        pytest.param(
            r".*language_model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)"
            r"\.linear|(?:q|k|v|mlp)_message_gate\.(?:down_proj|forget_gate_proj|message_gate_proj))|.*lm_head",
            id="lm_head",
        ),
    ],
)
def test_a_two_pass_text_tower_refuses_anything_but_its_264_module_manifest(tmp_path, regex):
    with pytest.raises(ValueError, match="text_tower"):
        _tt_trainer(tmp_path, PASS2_RECIPE, regex=regex)


@pytest.mark.parametrize("part", ["lm_head", "embed_tokens", "moe_router", "base weight"])
def test_text_tower_refuses_any_trainable_parameter_outside_the_lora(part):
    recipe = _yaml(PASS2_RECIPE)
    peft_model = get_peft_model(_tiny_composite(), _elastic_lora(recipe))
    require_text_tower_lora(peft_model, 2)
    pick = {
        "lm_head": lambda n: "lm_head" in n,
        "embed_tokens": lambda n: "embed_tokens" in n,
        "moe_router": lambda n: re.search(r"\.mlp\.(?:gate|router)\.", n) is not None,
        "base weight": lambda n: n.endswith("self_attn.q_proj.linear.base_layer.weight"),
    }[part]
    name, param = next((n, p) for n, p in peft_model.named_parameters() if pick(n))
    param.requires_grad_(True)
    with pytest.raises(ValueError, match=re.escape(f"({part})")):
        require_text_tower_lora(peft_model, 2)


def test_the_default_scope_is_unchanged():
    defaults = PassDistillScriptArguments(dataset=["x"])
    assert defaults.adapter_scope == "post_loop_only"
    assert (defaults.verify_labels, defaults.verify_teacher_parity, defaults.check_labels_only) == (True, True, False)


@pytest.mark.parametrize(
    ("recipe_path", "groups"),
    [
        (PASS2_RECIPE, {"attn_pre", "attn_loop", "attn_post", "gate_q", "gate_k", "gate_v", "gate_mlp"}),
        (PASS1_RECIPE, {"attn_pre", "attn_loop", "attn_post"}),
    ],
    ids=["pass2", "pass1"],
)
def test_text_tower_step_trains_every_group_and_keeps_the_teacher_bit_exact(tmp_path, recipe_path, groups):
    """One optimizer update with the parity check on: every intended LoRA group got a gradient at the first
    micro-batch, the update is nonzero, the adapter-off 3-pass teacher logits are unchanged (max_abs_diff == 0.0), the
    student ran at its own depth and every exit restored 3 passes."""
    trainer = _tt_trainer(tmp_path, recipe_path, rows=2, max_steps=1, verify=True)
    passes = _yaml(recipe_path)["student_loop_passes"]
    seen = []
    trainer.model.register_forward_pre_hook(lambda *_: seen.append(trainer.live_loop_passes))
    trainer.train()
    assert set(trainer.gradient_report) == groups
    assert all(entry["nonzero"] == entry["modules"] > 0 for entry in trainer.gradient_report.values())
    report = trainer.parity_callback.report
    assert report["teacher_max_abs_diff"] == 0.0 and report["max_lora_update"] > 0
    assert passes in seen
    assert trainer.live_loop_passes == PASSES


def test_the_parity_check_waits_out_a_zero_learning_rate_warmup_step(tmp_path):
    """A linear warmup's first step runs at learning rate 0 and cannot move a LoRA factor: the logits are still
    compared after it, and the update check lands on step 2, the first one taken at a nonzero rate."""
    trainer = _tt_trainer(
        tmp_path, PASS2_RECIPE, rows=2, max_steps=2, warmup_steps=1, lr_scheduler_type="linear", verify=True
    )
    trainer.train()
    report = trainer.parity_callback.report
    assert report["zero_lr_steps"] == 1 and report["step"] == 2 and report["step_lr"] > 0
    assert report["teacher_max_abs_diff"] == 0.0 and report["max_lora_update"] > 0


def test_the_parity_check_fails_loud_when_a_base_weight_moves(tmp_path):
    trainer = _tt_trainer(tmp_path, PASS2_RECIPE, verify=True)
    callback = trainer.parity_callback
    callback.on_train_begin(trainer.args, trainer.state, trainer.control)
    with torch.no_grad():
        next(p for n, p in trainer.model.named_parameters() if "lora_B" in n).add_(0.1)
        _peft(trainer).base_model.model.lm_head.weight.add_(1e-3)
    trainer.state.global_step = 1
    with pytest.raises(RuntimeError, match="teacher parity FAILED"):
        callback.on_step_end(trainer.args, trainer.state, trainer.control)


def test_the_gradient_check_fails_loud_on_a_dead_group(tmp_path):
    trainer = _tt_trainer(tmp_path, PASS2_RECIPE)
    for name, param in trainer.model.named_parameters():
        if "lora_B" in name:
            param.grad = torch.ones_like(param) if "_message_gate" not in name else None
    with pytest.raises(RuntimeError, match="gate_"):
        trainer.check_student_gradients()


# --- warm start (init_adapter_from) ----------------------------------------------------------------------------------


def _lora_state(trainer) -> dict[str, torch.Tensor]:
    return {name: param.detach().clone() for name, param in trainer.model.named_parameters() if "lora_" in name}


def _saved_parent(tmp_path, recipe_path=PASS1_RECIPE, **recipe_overrides):
    """A trained-looking parent: a text_tower trainer whose LoRA factors (A and B) hold random values, saved as the
    trainer saves a checkpoint's adapter. Returns ``(adapter_dir, its LoRA tensors)``."""
    recipe = {**_yaml(recipe_path), **recipe_overrides}
    parent = _tt_trainer(tmp_path / "parent_run", recipe_path, recipe=recipe)
    torch.manual_seed(23)
    with torch.no_grad():
        for name, param in parent.model.named_parameters():
            if "lora_" in name:
                param.normal_(std=0.05)
    out = tmp_path / "parent_adapter"
    parent.save_model(str(out))
    assert (out / "adapter_model.safetensors").is_file() and (out / "adapter_config.json").is_file()
    return out, _lora_state(parent)


def test_the_warm_start_is_off_by_default(tmp_path, monkeypatch):
    """Default off: the argument defaults to None, no adapter file is read, the LoRA starts at PEFT's init (B zero)."""
    assert PassDistillScriptArguments(dataset=["x"]).init_adapter_from is None
    with pytest.raises(ValueError, match="init_adapter_from must be a non-blank string"):
        PassDistillScriptArguments(dataset=["x"], init_adapter_from=" ")

    def refuse(*args, **kwargs):
        raise AssertionError("a run without init_adapter_from read an adapter")

    monkeypatch.setattr(pass_distillation, "restore_adapters", refuse)
    trainer = _tt_trainer(tmp_path, PASS1_RECIPE)
    assert trainer.warm_start is None
    lora_b = [p for n, p in trainer.model.named_parameters() if "lora_B" in n]
    assert lora_b and all(torch.count_nonzero(p) == 0 for p in lora_b)


def test_the_warm_start_loads_the_saved_adapter_with_a_fresh_optimizer(tmp_path):
    """Every LoRA tensor of the new run equals the saved adapter's bit for bit before training; the adapter-off teacher
    is untouched; no optimizer or schedule exists before train(), and after one step every optimizer state is at step 1
    and the schedule at step 1 (nothing restored), and the update moved the loaded factors."""
    adapter, saved = _saved_parent(tmp_path)
    probe = _row(5)["input_ids"]
    fresh = _tt_trainer(tmp_path / "fresh", PASS1_RECIPE)
    trainer = _tt_trainer(tmp_path / "anneal", PASS1_RECIPE, rows=2, max_steps=1, init_adapter_from=str(adapter))
    assert trainer.warm_start["adapter_file"] == str(adapter / "adapter_model.safetensors")
    loaded = _lora_state(trainer)
    assert loaded.keys() == saved.keys() and len(loaded) == 2 * len(trainer.adapted_modules) == 2 * 5 * LAYERS
    for name, value in saved.items():
        torch.testing.assert_close(loaded[name], value, rtol=0, atol=0)
    torch.testing.assert_close(_pass3_adapter_off(_peft(trainer), probe), _pass3_adapter_off(_peft(fresh), probe),
                               rtol=0, atol=0)  # fmt: skip
    assert trainer.optimizer is None and trainer.lr_scheduler is None and trainer.state.global_step == 0

    trainer.train()
    assert trainer.state.global_step == 1 and trainer.lr_scheduler.last_epoch == 1
    steps = [int(state["step"]) for state in trainer.optimizer.state.values() if "step" in state]
    assert len(steps) == len(saved) and set(steps) == {1}
    moved = max(float((p.detach() - saved[n]).abs().max()) for n, p in trainer.model.named_parameters() if n in saved)
    assert moved > 0


@pytest.mark.parametrize(
    ("parent_recipe", "overrides", "match"),
    [
        pytest.param(PASS1_RECIPE, {"lora_r": 16}, r"r: saved 16, live 32", id="rank"),
        pytest.param(PASS1_RECIPE, {"lora_alpha": 32}, "another LoRA scaling", id="alpha"),
        pytest.param(PASS2_RECIPE, {"lora_r": 32, "lora_alpha": 64}, "target_modules", id="targets"),
    ],
)
def test_the_warm_start_refuses_another_layout(tmp_path, parent_recipe, overrides, match):
    """The pass-1 r32 / alpha 64 run refuses an adapter saved at another rank, alpha or target set, before any copy."""
    adapter, _ = _saved_parent(tmp_path, parent_recipe, **overrides)
    with pytest.raises(ValueError, match=match):
        _tt_trainer(tmp_path / "anneal", PASS1_RECIPE, init_adapter_from=str(adapter))


_DAMAGE = {  # damage: (exception, message)
    "dropped tensor": (RuntimeError, "1 live tensor.s. missing from the file"),
    "reshaped tensor": (RuntimeError, "1 reshaped"),
    "no adapter_config.json": (ValueError, "holds no adapter_config.json"),
    "no weight file": (ValueError, "holds no adapter weight file"),
}


@pytest.mark.parametrize("damage", sorted(_DAMAGE))
def test_the_warm_start_refuses_a_damaged_adapter(tmp_path, damage):
    adapter, _ = _saved_parent(tmp_path)
    weights = adapter / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    key = sorted(k for k in tensors if "lora_A" in k)[0]
    if damage == "dropped tensor":
        save_file({k: v for k, v in tensors.items() if k != key}, str(weights))
    elif damage == "reshaped tensor":
        save_file({**tensors, key: tensors[key][:-1].contiguous()}, str(weights))
    elif damage == "no adapter_config.json":
        (adapter / "adapter_config.json").unlink()
    else:
        weights.unlink()
    exc, match = _DAMAGE[damage]
    with pytest.raises(exc, match=match):
        _tt_trainer(tmp_path / "anneal", PASS1_RECIPE, init_adapter_from=str(adapter))


@pytest.mark.parametrize("value", [True, 5, 1.5], ids=["bool", "int", "float"])
def test_the_warm_start_option_refuses_a_non_string(value):
    """Astra ee71a099 finding 9: a YAML boolean or number names the option instead of an AttributeError."""
    with pytest.raises(ValueError, match="PassDistillScriptArguments: init_adapter_from must be a non-blank string"):
        PassDistillScriptArguments(dataset=["x"], init_adapter_from=value)


@pytest.mark.parametrize("which", ["optimizer", "scheduler"])
def test_the_warm_start_refuses_a_supplied_optimizer_or_scheduler(tmp_path, monkeypatch, which):
    """Astra ee71a099 finding 8: a Python caller's optimizer or scheduler would carry its state into the warm start, so
    the trainer refuses it before any adapter is read."""
    adapter, _ = _saved_parent(tmp_path)
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    supplied = (optimizer, None) if which == "optimizer" else (None, scheduler)

    def refuse(*args, **kwargs):
        raise AssertionError("the adapter was restored under a supplied optimizer or scheduler")

    monkeypatch.setattr(pass_distillation, "restore_adapters", refuse)
    with pytest.raises(ValueError, match="fresh optimizer and schedule.*optimizers="):
        _tt_trainer(tmp_path / "anneal", PASS1_RECIPE, init_adapter_from=str(adapter), optimizers=supplied)


@pytest.mark.parametrize(
    ("config_bytes", "match"),
    [(b"{not json", "adapter_config.json is unreadable"), (b"[1, 2]", "is not a JSON object"),
     (b"\xff\xfe", "adapter_config.json is unreadable")],
    ids=["broken json", "json list", "not utf-8"],
)  # fmt: skip
def test_an_unreadable_warm_start_config_is_joined_across_ranks(tmp_path, monkeypatch, config_bytes, match):
    """Astra ee71a099 finding 9: a rank-local read or parse failure of the adapter config becomes that rank's reason,
    handed to the collective rejection, instead of raising before the rank joins its peers."""
    adapter, _ = _saved_parent(tmp_path)
    (adapter / "adapter_config.json").write_bytes(config_bytes)
    joined = []

    def join(reason, what, exc_type=RuntimeError):
        joined.append(reason)
        if reason:
            raise exc_type(reason)

    monkeypatch.setattr(pass_distillation, "reject_across_ranks", join)
    with pytest.raises(ValueError, match=match):
        _tt_trainer(tmp_path / "anneal", PASS1_RECIPE, init_adapter_from=str(adapter))
    assert len(joined) == 1 and re.search(match, joined[0])


def test_a_mixed_type_saved_layout_is_a_reason_not_an_exception(tmp_path):
    """Astra confirm 634cb1e1 finding 9 (edge): a saved layout list mixing element types is compared without raising,
    so the mismatch reaches the rank-joined rejection as a reason."""
    adapter, _ = _saved_parent(tmp_path)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    live = dict(cfg)
    cfg["target_modules"] = ["q_proj", 1, None]
    (adapter / "adapter_config.json").write_text(json.dumps(cfg))
    reason = pass_distillation.warm_start_config_mismatch(str(adapter), live)
    assert reason is not None and "target_modules" in reason


def test_a_warm_started_run_resumes_only_its_own_checkpoints(tmp_path):
    out = tmp_path / "anneal"
    parent = tmp_path / "parent" / "checkpoint-300"
    reject_warm_start_overlap(None, str(out), str(parent))  # off: nothing to check
    reject_warm_start_overlap(str(parent), str(out), None)
    reject_warm_start_overlap(str(parent), str(out), str(out / "checkpoint-10"))
    with pytest.raises(ValueError, match="lies inside output_dir"):
        reject_warm_start_overlap(str(parent), str(tmp_path / "parent"), None)
    with pytest.raises(ValueError, match="outside output_dir"):
        reject_warm_start_overlap(str(parent), str(out), str(parent))


# --- native reasoning labels -----------------------------------------------------------------------------------------

_NATIVE = [
    "<|message_user|>",
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
]


def _native_tokenizer(eos: str):
    vocab = {"<unk>": 0, "<pad>": 1, **{t: i + 2 for i, t in enumerate(_NATIVE)}}
    for word in dict.fromkeys("what is two plus think add them answer four".split()):
        vocab[word] = len(vocab)
    tok = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", eos_token=eos, unk_token="<unk>", additional_special_tokens=_NATIVE
    )


def _native_row(tok) -> dict:
    text = (
        "<|message_user|> what is two plus two <|end_message|> <|message_model|> <|content_thinking|> think add them "
        "<|end_message|> <|message_model|> <|content_text|> answer four <|end_message|> <|content_model_end_sampling|>"
    )
    ids = tok(text, add_special_tokens=False)["input_ids"]
    assert 0 not in ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _native_collator(tok):
    """As the run builds it: the release's generation config names only ``<|content_model_end_sampling|>``; the
    recipe's ``eos_token`` (the tokenizer's) adds ``<|end_message|>`` or not."""
    eos = [tok.convert_tokens_to_ids("<|content_model_end_sampling|>")]
    return select_data_collator(
        tok,
        train_on_completions_only=True,
        assistant_message_template="<|message_model|>",
        generation_config=GenerationConfig(eos_token_id=eos),
    )


def test_the_label_check_passes_halos_collator_with_the_end_message_eos():
    tok = _native_tokenizer("<|end_message|>")
    report = check_native_reasoning_labels([_native_row(tok)], _native_collator(tok), tok, min_reasoning_rows=1)
    row = report["rows"][0]
    assert report["reasoning_rows"] == 1
    assert (row["prompt_tokens"], row["thinking_tokens"], row["answer_tokens"]) == (7, 3, 2)


def test_the_label_check_catches_the_masked_thinking_message_without_the_eos_fix():
    tok = _native_tokenizer("<|content_model_end_sampling|>")
    with pytest.raises(ValueError, match="label check FAILED"):
        check_native_reasoning_labels([_native_row(tok)], _native_collator(tok), tok, min_reasoning_rows=1)


def _fake_collator(labels_fn):
    def collate(rows):
        ids = torch.tensor([rows[0]["input_ids"] + [1, 1]])
        attention = torch.tensor([[1] * len(rows[0]["input_ids"]) + [0, 0]])
        return {"input_ids": ids, "attention_mask": attention, "labels": labels_fn(ids.clone(), attention)}

    return collate


def _correct_labels(tok):
    def labels(ids, attention):
        lab = ids.clone()
        start = ids[0].tolist().index(tok.convert_tokens_to_ids("<|content_thinking|>")) - 1
        lab[0, :start] = -100
        lab[attention == 0] = -100
        return lab

    return labels


@pytest.mark.parametrize(
    ("breaks", "match"),
    [
        (lambda lab, ids: lab.__setitem__((0, 1), ids[0, 1]), "prompt position"),
        (lambda lab, ids: lab.__setitem__((0, -1), 1), "padding position"),
        (lambda lab, ids: lab.__setitem__((0, 13), -100), "transition"),
        (lambda lab, ids: lab.__setitem__((0, 15), -100), "answer_body"),
        (lambda lab, ids: lab.__setitem__((0, 10), -100), "thinking_body"),
        (lambda lab, ids: lab.__setitem__((0, 17), -100), "answer_end_message"),
    ],
    ids=["prompt", "padding", "transition", "answer", "thinking", "answer_end"],
)
def test_the_label_check_names_each_unsupervised_or_leaked_span(breaks, match):
    tok = _native_tokenizer("<|end_message|>")
    row = _native_row(tok)
    good = _correct_labels(tok)

    def labels(ids, attention):
        lab = good(ids, attention)
        breaks(lab, ids)
        return lab

    check_native_reasoning_labels([row], _fake_collator(good), tok, min_reasoning_rows=1)
    with pytest.raises(ValueError, match=match):
        check_native_reasoning_labels([row], _fake_collator(labels), tok, min_reasoning_rows=1)


def test_the_label_check_requires_a_reasoning_row_when_asked():
    tok = _native_tokenizer("<|end_message|>")
    plain = tok(
        "<|message_user|> what <|end_message|> <|message_model|> <|content_text|> four <|end_message|>",
        add_special_tokens=False,
    )["input_ids"]
    rows = [{"input_ids": plain, "attention_mask": [1] * len(plain)}]
    collate = _fake_collator(lambda ids, attention: ids.masked_fill(attention == 0, -100))
    assert check_native_reasoning_labels(rows, collate, tok, min_reasoning_rows=0)["reasoning_rows"] == 0
    with pytest.raises(ValueError, match="native reasoning turn"):
        check_native_reasoning_labels(rows, collate, tok, min_reasoning_rows=1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
