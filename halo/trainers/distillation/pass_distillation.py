"""Pass distillation on a looped decoder (Inkling-2-Mini) with one resident model: the teacher is the policy's own
weights with its adapter off at ``teacher_loop_passes`` (no gradient, eval mode), the student the same weights with a
LoRA at ``student_loop_passes``. The loss is the teacher-distillation trainer's chunked projected divergence (forward KL
at ``T = 1`` by default, mixed with the gold-token cross-entropy below ``distill_alpha = 1``) over the supervised
completion tokens. Adapter-off logits never change, so the teacher, and a speculative verifier reading the same
checkpoint, stay the release.

Two adapter scopes (``adapter_scope``):

* ``post_loop_only`` (the default, the Play B draft): exactly the attention projections of the post-loop layers.
* ``text_tower`` (Elastic-Loop): the attention projections of every text layer (120 on Inkling-2-Mini), plus, when the
  student runs 2 or more passes, the looped layers' q/k/v/mlp message gates (144 more, 264 in all). A 1-pass student
  never reads a message gate (pass 1 receives no messages), so gates are refused there. Every adapted module and every
  trainable parameter is checked against that manifest; the head, the embeddings, the vision tower, the MoE routers and
  experts and every base weight stay frozen."""

import functools
import logging
import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Literal

import torch
from torch import nn
from transformers import TrainerCallback

from halo.checkpoint.adapters import read_adapter_config
from halo.checkpoint.parallel.adapters import restore_adapters
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model
from halo.runtime.consensus import reject_across_ranks
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distillation.teacher_distillation import (
    DistributedTeacherDistillationTrainer,
    _ChunkedLossModules,
)
from halo.trainers.hidden_state_forward import ProjectedModel
from halo.trainers.silent_loop_sft import LoopPassesMixin

logger = logging.getLogger(__name__)

POST_LOOP_ATTENTION = re.compile(
    r".*(?:language_model\.)?layers\.(\d+)\.self_attn\.(?:q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
ATTENTION_PROJECTIONS = 5
AdapterScope = Literal["post_loop_only", "text_tower"]
ADAPTER_SCOPES = ("post_loop_only", "text_tower")
TEXT_ATTENTION = re.compile(
    r"(?:.*\.)?language_model\.layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
MESSAGE_GATE = re.compile(
    r"(?:.*\.)?language_model\.layers\.(\d+)\.(q|k|v|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj)"
)
MESSAGE_GATE_PROJECTIONS = 4 * 3  # q/k/v/mlp gates x down/forget/message projections, per looped layer
# Named so a refusal says which frozen part a stray trainable parameter belongs to.
FROZEN_PARTS = (
    ("lm_head", re.compile(r"(?:^|\.)lm_head(?:\.|$)")),
    ("embed_tokens", re.compile(r"(?:^|\.)embed_tokens(?:\.|$)")),
    ("vision_tower", re.compile(r"(?:^|\.)(?:vision_tower|visual|vision_model|multi_modal_projector)(?:\.|$)")),
    ("moe_router", re.compile(r"\.mlp\.(?:gate|router)(?:\.|$)")),
    ("moe_experts", re.compile(r"\.experts(?:\.|$)")),
    ("message_gate", re.compile(r"_message_gate\.")),
)
# A warm start's adapter_config.json must name these as the run does; its LoRA scaling and tensor layout are
# restore_adapters' checks.
WARM_START_CONFIG_FIELDS = ("r", "rank_pattern", "target_modules")


def require_post_loop_attention_lora(model: nn.Module) -> list[str]:
    """The adapted modules, sorted; raises unless they are exactly the attention projections of every post-loop layer
    (``loop_layer_index_end`` and up): 5 x 6 = 30 on Inkling-2-Mini. Nothing the teacher shares with the student
    before the coda, nor the head, may carry an adapter, or the student's prefix would drift from the teacher's."""
    text = text_config(base_transformers_model(model).config)
    end, layers = text.loop_layer_index_end, text.num_hidden_layers
    adapted = sorted(name[: -len(".lora_A")] for name, _ in model.named_modules() if name.endswith(".lora_A"))
    outside = []
    for name in adapted:
        match = POST_LOOP_ATTENTION.fullmatch(name)
        if match is None or int(match.group(1)) < end:
            outside.append(name)
    expected = ATTENTION_PROJECTIONS * (layers - end)
    if outside or len(adapted) != expected:
        raise ValueError(
            f"Pass distillation adapts the {expected} attention projections of post-loop layers {end}-{layers - 1} "
            f"and nothing else; lora_target_modules matched {len(adapted)} module(s)"
            + (f", {len(outside)} outside them (e.g. {outside[:3]})" if outside else "")
            + ". Use '.*language_model\\.layers\\.(18|19|20|21|22|23)\\.self_attn\\.(q_proj|k_proj|v_proj|"
            "relative_position_bias|o_proj)\\.linear' on Inkling-2-Mini."
        )
    return adapted


def _frozen_part(name: str) -> str | None:
    for part, pattern in FROZEN_PARTS:
        if pattern.search(name):
            return part
    return None


def text_tower_manifest(model: nn.Module, student_loop_passes: int) -> tuple[list[str], list[str]]:
    """``(allowed, gates)``: the module names a ``text_tower`` adapter must cover exactly, read off the model itself
    (PEFT wrappers keep the wrapped module's name). ``allowed`` is every text layer's attention projections, plus the
    looped layers' message gates when the student runs 2 or more passes; ``gates`` is every message-gate projection,
    allowed or not."""
    attention, gates = [], []
    for name, _ in model.named_modules():
        if TEXT_ATTENTION.fullmatch(name):
            attention.append(name)
        elif MESSAGE_GATE.fullmatch(name):
            gates.append(name)
    return sorted(attention + (gates if student_loop_passes >= 2 else [])), sorted(gates)


def require_text_tower_lora(model: nn.Module, student_loop_passes: int) -> list[str]:
    """The adapted modules, sorted; raises unless they are exactly :func:`text_tower_manifest`'s ``allowed`` and every
    trainable parameter is a LoRA factor of one of them. On Inkling-2-Mini: 5 x 24 = 120 attention projections at 1
    pass, plus 12 x 12 = 144 message-gate projections (264) at 2 or more."""
    text = text_config(base_transformers_model(model).config)
    start, end, layers = text.loop_layer_index_start, text.loop_layer_index_end, text.num_hidden_layers
    allowed, gates = text_tower_manifest(model, student_loop_passes)
    adapted = sorted(name[: -len(".lora_A")] for name, _ in model.named_modules() if name.endswith(".lora_A"))
    expected = ATTENTION_PROJECTIONS * layers + (
        MESSAGE_GATE_PROJECTIONS * (end - start) if student_loop_passes >= 2 else 0
    )
    if len(allowed) != expected:
        raise ValueError(
            f"text_tower manifest: the model holds {len(allowed)} adaptable text-tower modules at "
            f"{student_loop_passes} pass(es), expected {expected} ({ATTENTION_PROJECTIONS} attention projections x "
            f"{layers} layers"
            + (
                f" + {MESSAGE_GATE_PROJECTIONS} message-gate projections x {end - start} looped layers)"
                if student_loop_passes >= 2
                else ")"
            )
        )
    adapted_gates = sorted(set(adapted) & set(gates))
    if student_loop_passes == 1 and adapted_gates:
        raise ValueError(
            f"text_tower at 1 pass: {len(adapted_gates)} message-gate module(s) adapted (e.g. {adapted_gates[:3]}). "
            "Pass 1 receives no messages, so a 1-pass student never runs a message gate: its LoRA would train "
            "nothing and ship dead weights. Target the attention projections only."
        )
    allowed_set = set(allowed)
    outside = [name for name in adapted if name not in allowed_set]
    missing = [name for name in allowed if name not in set(adapted)]
    if outside or missing:
        raise ValueError(
            f"text_tower at {student_loop_passes} pass(es) adapts exactly the {expected} modules of its manifest; "
            f"lora_target_modules matched {len(adapted)}"
            + (f", {len(outside)} outside it (e.g. {outside[:3]})" if outside else "")
            + (f", {len(missing)} of it missing (e.g. {missing[:3]})" if missing else "")
            + ". Use the elastic_pass1_r32.yaml (1 pass) or elastic_pass2_r16.yaml (2 passes) regex."
        )
    stray = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        owner = name.split(".lora_", 1)[0] if ".lora_" in name else None
        if owner is None or owner not in allowed_set:
            part = _frozen_part(name) or "base weight"
            stray.append(f"{name} ({part})")
    if stray:
        raise ValueError(
            f"text_tower trains LoRA factors of its manifest only; {len(stray)} other trainable parameter(s): "
            f"{stray[:5]}. lm_head, embed_tokens, the vision tower, MoE routers and experts and every base weight "
            "stay frozen."
        )
    return adapted


def trainable_lora_groups(
    model: nn.Module, loop_start: int, loop_end: int
) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """The trainable ``lora_B`` factors by group: ``attn_pre`` / ``attn_loop`` / ``attn_post`` by layer span, and
    ``gate_q`` / ``gate_k`` / ``gate_v`` / ``gate_mlp``. ``lora_B`` (not ``lora_A``) because B starts at zero, so at the
    first step only B can carry a gradient."""
    groups: dict[str, list] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad or ".lora_B" not in name:
            continue
        owner = name.split(".lora_", 1)[0]
        gate = MESSAGE_GATE.fullmatch(owner)
        if gate is not None:
            key = f"gate_{gate.group(2)}"
        else:
            attn = TEXT_ATTENTION.fullmatch(owner)
            if attn is None:
                key = "other"
            else:
                layer = int(attn.group(1))
                key = "attn_pre" if layer < loop_start else ("attn_loop" if layer < loop_end else "attn_post")
        groups.setdefault(key, []).append((name, param))
    return groups


def _comparable(value):
    """An order-free form of a list-like config value; mixed element types (a malformed saved layout) sort by type and
    repr instead of raising, so the mismatch is reported through the rank-joined reason, never an exception."""
    if isinstance(value, (list, set, tuple)):
        return sorted(value, key=lambda v: (type(v).__name__, repr(v)))
    return value


def warm_start_config_mismatch(adapter_dir: str, live: dict) -> str | None:
    """Why the saved adapter's ``adapter_config.json`` names another rank, rank pattern or target set than the live
    LoRA config ``live``, or None; a missing, unreadable or malformed file counts, since nothing else records what the
    adapter targets. Never raises on a read failure: the caller joins the reason across ranks."""
    try:
        saved = read_adapter_config(adapter_dir, missing_ok=True)
    except (OSError, ValueError) as exc:  # ValueError covers a JSON or UTF-8 decode error
        return f"init_adapter_from={adapter_dir}: adapter_config.json is unreadable ({type(exc).__name__}: {exc})."
    if saved is None:
        return f"init_adapter_from={adapter_dir} holds no adapter_config.json: name a saved adapter directory."
    if not isinstance(saved, dict):
        return f"init_adapter_from={adapter_dir}: adapter_config.json is not a JSON object."
    changed = [
        f"{key}: saved {saved.get(key)!r}, live {live.get(key)!r}"
        for key in WARM_START_CONFIG_FIELDS
        if _comparable(saved.get(key)) != _comparable(live.get(key))
    ]
    if not changed:
        return None
    return (
        f"init_adapter_from={adapter_dir} was saved with another LoRA layout than this run ({'; '.join(changed)}). "
        "Set lora_r and lora_target_modules to the saved adapter's."
    )


def reject_warm_start_overlap(init_adapter_from: str | None, output_dir: str, resume_checkpoint: str | None) -> None:
    """Refuse a warm start a resume would turn into a continuation of its source run: a source inside ``output_dir``
    (an auto-resume could pick the source run's own checkpoint and optimizer), or a resume checkpoint outside it."""
    if init_adapter_from is None:
        return
    out = os.path.realpath(output_dir)

    def inside(path: str) -> bool:
        real = os.path.realpath(path)
        return real == out or real.startswith(out + os.sep)

    if inside(init_adapter_from):
        raise ValueError(
            f"init_adapter_from={init_adapter_from} lies inside output_dir={output_dir}: a warm start writes a new run. "
            "Give the run its own output_dir."
        )
    if resume_checkpoint is not None and not inside(resume_checkpoint):
        raise ValueError(
            f"resume_from_checkpoint resolves to {resume_checkpoint}, outside output_dir={output_dir}: a warm-started "
            "run resumes only its own checkpoints, and another run's would restore that run's optimizer and schedule. "
            "Resume from a checkpoint of this run, or drop resume_from_checkpoint to start fresh from the adapter."
        )


# -- native reasoning labels ------------------------------------------------------------------------------------------
NATIVE_TOKENS = (
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
)


def check_native_reasoning_labels(
    rows: Sequence[dict], collator, tokenizer, *, ignore_index: int = -100, min_reasoning_rows: int = 1
) -> dict:
    """Collate each row alone exactly as training does and assert Inkling's native reasoning turn is supervised:
    everything before the assistant's ``<|message_model|><|content_thinking|>`` header (the prompt) and every padding
    position are masked; ``<|content_thinking|>``, the thinking body, the 3-token transition ``<|end_message|>
    <|message_model|><|content_text|>``, the answer body and its ``<|end_message|>`` all carry a label. Raises
    ``ValueError`` on the first violation, or when fewer than ``min_reasoning_rows`` rows hold a reasoning turn; returns
    a per-row report."""
    sp = {}
    for token in NATIVE_TOKENS:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or token_id == getattr(tokenizer, "unk_token_id", None):
            raise ValueError(f"label check: {token} is not a single token of this tokenizer")
        sp[token] = int(token_id)
    report = {"rows": [], "reasoning_rows": 0}
    for index, row in enumerate(rows):
        features = {key: row[key] for key in ("input_ids", "attention_mask") if key in row}
        batch = collator([features])
        ids = batch["input_ids"][0].tolist()
        labels = batch["labels"][0].tolist()
        attention = batch["attention_mask"][0].tolist() if "attention_mask" in batch else [1] * len(ids)
        entry = {"row": index, "tokens": len(ids), "supervised": sum(lab != ignore_index for lab in labels)}
        padded = [i for i, a in enumerate(attention) if not a]
        if any(labels[i] != ignore_index for i in padded):
            raise ValueError(f"label check FAILED (row {index}): a padding position carries a label")
        if sp["<|content_thinking|>"] not in ids:
            entry["reasoning"] = False
            report["rows"].append(entry)
            continue
        think = ids.index(sp["<|content_thinking|>"])
        if think == 0 or ids[think - 1] != sp["<|message_model|>"]:
            raise ValueError(f"label check FAILED (row {index}): <|content_thinking|> opens no assistant message")
        header = think - 1
        transition = next(
            (
                i
                for i in range(think + 1, len(ids) - 2)
                if ids[i : i + 3] == [sp["<|end_message|>"], sp["<|message_model|>"], sp["<|content_text|>"]]
            ),
            None,
        )
        if transition is None:
            raise ValueError(f"label check FAILED (row {index}): no native thinking -> text transition in the row")
        answer_end = next((i for i in range(transition + 3, len(ids)) if ids[i] == sp["<|end_message|>"]), None)
        if answer_end is None:
            raise ValueError(f"label check FAILED (row {index}): the answer message is never closed")
        prompt_labeled = [i for i in range(header) if labels[i] != ignore_index]
        if prompt_labeled:
            raise ValueError(
                f"label check FAILED (row {index}): {len(prompt_labeled)} prompt position(s) carry a label, e.g. "
                f"{tokenizer.decode([ids[i] for i in prompt_labeled[:12]])!r}"
            )
        spans = {
            "content_thinking": [think],
            "thinking_body": list(range(think + 1, transition)),
            "transition": list(range(transition, transition + 3)),
            "answer_body": list(range(transition + 3, answer_end)),
            "answer_end_message": [answer_end],
        }
        for span, positions in spans.items():
            unlabeled = [i for i in positions if labels[i] == ignore_index]
            if unlabeled:
                raise ValueError(
                    f"label check FAILED (row {index}): {len(unlabeled)}/{len(positions)} {span} position(s) carry "
                    f"no label, e.g. {tokenizer.decode([ids[i] for i in unlabeled[:12]])!r}. A Mini reasoning turn "
                    'needs eos_token: "<|end_message|>" and assistant_message_template: "<|message_model|>".'
                )
        if not spans["thinking_body"] or not spans["answer_body"]:
            raise ValueError(f"label check FAILED (row {index}): empty thinking or answer body")
        entry.update(
            reasoning=True,
            prompt_tokens=header,
            thinking_tokens=len(spans["thinking_body"]),
            answer_tokens=len(spans["answer_body"]),
            header_supervised=labels[header] != ignore_index,
            end_sampling_supervised=[
                labels[i] != ignore_index for i in range(answer_end + 1, len(ids)) if ids[i] == sp[NATIVE_TOKENS[-1]]
            ],
            padding=len(padded),
        )
        report["reasoning_rows"] += 1
        report["rows"].append(entry)
    if report["reasoning_rows"] < min_reasoning_rows:
        raise ValueError(
            f"label check FAILED: {report['reasoning_rows']} of {len(rows)} checked rows hold a native reasoning turn "
            f"(<|content_thinking|>), need {min_reasoning_rows}"
        )
    return report


class _TeacherParityCallback(TrainerCallback):
    """Fail-loud acceptance of the first optimizer update: before training, the teacher's logits (adapter off,
    ``teacher_loop_passes``) on a probe row and a copy of every LoRA factor; at the first micro-batch's backward, a
    nonzero gradient in every intended LoRA group; after step 1, a nonzero update and teacher logits identical to the
    pre-step ones (``max_abs_diff == 0.0``). A step taken at learning rate 0 (the first step of a linear warmup) cannot
    move a factor: the logits are still compared after it, and the update check moves to the first step taken at a
    nonzero rate (at most ``max_zero_lr_steps`` steps later)."""

    max_zero_lr_steps = 16

    def __init__(self, trainer: "PassDistillationTrainer", probe_tokens: int):
        self.trainer = trainer
        self.probe_tokens = probe_tokens
        self.before = None
        self.lora_before = None
        self.done = False
        self.step_lr = None
        self.report: dict = {}

    def _probe(self) -> dict[str, torch.Tensor]:
        trainer = self.trainer
        row = trainer.train_dataset[0]
        features = {key: row[key] for key in ("input_ids", "attention_mask") if key in row}
        batch = trainer.data_collator([features])
        device = trainer.args.device
        out = {}
        for key in ("input_ids", "attention_mask"):
            if key in batch:
                out[key] = torch.as_tensor(batch[key])[:, : self.probe_tokens].to(device)
        return out

    def teacher_logits(self) -> torch.Tensor:
        trainer = self.trainer
        with trainer.teacher_scope():
            policy = trainer.accelerator.unwrap_model(trainer.model)
            return policy(**self.probe, use_cache=False).logits.detach().float().cpu()

    def on_train_begin(self, args, state, control, **kwargs):
        if self.done or self.before is not None:
            return
        self.probe = self._probe()
        self.before = self.teacher_logits()
        if not torch.isfinite(self.before).all():
            raise RuntimeError("teacher parity: the pristine teacher logits are not finite")
        self.lora_before = {
            name: param.detach().float().cpu().clone()
            for name, param in self.trainer.model.named_parameters()
            if param.requires_grad
        }

    def on_step_begin(self, args, state, control, **kwargs):
        optimizer = getattr(self.trainer, "optimizer", None)
        if not self.done and optimizer is not None:
            self.step_lr = max(float(group["lr"]) for group in optimizer.param_groups)

    def on_step_end(self, args, state, control, **kwargs):
        if self.done or self.before is None or state.global_step < 1:
            return
        after = self.teacher_logits()
        diff = float((after - self.before).abs().max())
        moved = {
            name: float((param.detach().float().cpu() - self.lora_before[name]).abs().max())
            for name, param in self.trainer.model.named_parameters()
            if name in self.lora_before
        }
        update = max(moved.values(), default=0.0)
        step = state.global_step
        self.report.update(
            step=step,
            step_lr=self.step_lr,
            teacher_max_abs_diff=diff,
            max_lora_update=update,
            probe_tokens=self.before.shape[1],
        )
        if diff != 0.0:
            raise RuntimeError(
                f"teacher parity FAILED: after step {step} the adapter-off {self.trainer._teacher_passes}-pass teacher "
                f"logits moved by max_abs_diff={diff!r} (must be 0.0): a base weight is training"
            )
        if update == 0.0:
            if self.step_lr == 0.0 and step < self.max_zero_lr_steps:
                self.report["zero_lr_steps"] = step
                if is_global_main_process():
                    logger.info(f"Teacher parity after step {step} (learning rate 0, update check deferred): {self.report}")
                return
            raise RuntimeError(
                f"teacher parity: step {step} (learning rate {self.step_lr}) changed no LoRA factor (a zero optimizer "
                "update)"
            )
        self.done = True
        if is_global_main_process():
            logger.info(f"Teacher parity after step {step}: {self.report}")


class _ResidentTeacher(nn.Module):
    """The policy as its own teacher: calling it runs the policy's weights through ``run``. It registers no parameter
    or submodule, so placing and freezing it (``place_frozen_scorer``) touches nothing the student trains."""

    def __init__(self, config, run):
        super().__init__()
        self.config = config
        self._run = run

    def forward(self, **inputs):
        return self._run(**inputs)


class PassDistillationTrainer(LoopPassesMixin, DistributedTeacherDistillationTrainer):
    """``DistributedTeacherDistillationTrainer`` with the teacher resident in the student: every micro-batch runs at
    ``student_loop_passes`` through its checkpointed backward; the teacher forward inside it switches to
    ``teacher_loop_passes``, adapter off, eval mode, no gradient, and switches back. Eval runs the same pair; every save
    sees the checkpoint's own pass count."""

    _tag_names = ["trl", "distillation", "pass-distillation"]
    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "a pass count is set on the whole resident model for a micro-batch, which no pipeline stage owns"
    SUPPORTS_LOWP_PRECISION = False

    def __init__(
        self,
        student_model: nn.Module,
        *args,
        teacher_loop_passes: int = 3,
        student_loop_passes: int = 1,
        distill_chunk_rows: int | None = 256,
        adapter_scope: AdapterScope = "post_loop_only",
        verify_teacher_parity: bool = False,
        parity_probe_tokens: int = 512,
        init_adapter_from: str | None = None,
        **kwargs,
    ):
        if kwargs.pop("teacher_model", None) is not None:
            raise TypeError("Pass distillation takes no teacher_model: the teacher is the student's own weights.")
        if student_loop_passes >= teacher_loop_passes:
            raise ValueError(
                f"student_loop_passes ({student_loop_passes}) must be below teacher_loop_passes ({teacher_loop_passes})."
            )
        if adapter_scope not in ADAPTER_SCOPES:
            raise ValueError(f"adapter_scope must be one of {ADAPTER_SCOPES}, got {adapter_scope!r}")
        self.adapter_scope = adapter_scope
        self._teacher_passes = teacher_loop_passes
        self._student_passes = student_loop_passes
        self._distill_chunk_rows = distill_chunk_rows
        processing_class = kwargs.get("processing_class")
        kwargs.setdefault(
            "teacher_tokenizer", None if processing_class is None else resolve_tokenizer(processing_class)
        )
        teacher = _ResidentTeacher(student_model.config, self._teacher_forward)
        super().__init__(student_model, teacher, *args, **kwargs)
        if not self.args.use_chunked_distillation_loss:
            raise ValueError(
                "Pass distillation projects the supervised positions a chunk at a time (use_chunked_distillation_loss: "
                "true); the full-logits path would hold two [tokens, vocab] planes of a 201k vocabulary."
            )
        self._init_loop_passes()
        if self._original_passes != teacher_loop_passes:
            raise ValueError(
                f"teacher_loop_passes ({teacher_loop_passes}) is not the checkpoint's loop_num_passes "
                f"({self._original_passes}): the teacher is the checkpoint as released."
            )
        if adapter_scope == "text_tower":
            self.adapted_modules = require_text_tower_lora(self.model, student_loop_passes)
        else:
            self.adapted_modules = require_post_loop_attention_lora(self.model)
        self.warm_start = None if init_adapter_from is None else self._load_warm_start_adapter(init_adapter_from)
        text = text_config(base_transformers_model(self.model).config)
        self._lora_groups = trainable_lora_groups(self.model, text.loop_layer_index_start, text.loop_layer_index_end)
        self.trainable_parameters = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self._grad_check_pending = verify_teacher_parity
        self.gradient_report: dict = {}
        self.parity_callback = None
        if verify_teacher_parity:
            self.parity_callback = _TeacherParityCallback(self, parity_probe_tokens)
            self.add_callback(self.parity_callback)
        if is_global_main_process():
            logger.info(
                f"Pass distillation ({adapter_scope}): teacher {teacher_loop_passes} passes (adapter off), student "
                f"{student_loop_passes} pass(es); {self.trainable_parameters:,} trainable parameters in "
                f"{len(self.adapted_modules)} adapted modules:\n  " + "\n  ".join(self.adapted_modules)
            )

    def _load_warm_start_adapter(self, adapter_dir: str) -> dict:
        """COLLECTIVE. Copy the saved adapter at ``adapter_dir`` into the freshly wrapped LoRA, before any optimizer
        exists, so the run starts from its weights with a fresh optimizer, schedule and step count. Raises before any
        copy on a supplied optimizer or scheduler, and on every rank on another rank, rank pattern or target set, an
        unreadable adapter config and a directory with no adapter file;
        ``restore_adapters`` refuses another LoRA scaling and any key or shape mismatch."""
        if self.optimizer is not None or self.lr_scheduler is not None:
            raise ValueError(
                f"init_adapter_from={adapter_dir} starts a run with a fresh optimizer and schedule, and this trainer "
                "was given an optimizer or scheduler (optimizers=...). Drop it: the trainer builds both at train()."
            )
        peft_model = find_peft_model(self.accelerator.unwrap_model(self.model))
        if peft_model is None:
            raise ValueError(
                f"init_adapter_from={adapter_dir} starts a LoRA, and this run has none: set use_peft: true with the "
                "saved adapter's lora_r, lora_alpha and lora_target_modules."
            )
        reject_across_ranks(
            warm_start_config_mismatch(adapter_dir, peft_model.peft_config["default"].to_dict()),
            f"init_adapter_from {adapter_dir}",
            ValueError,
        )
        loaded = restore_adapters(adapter_dir, self.model, is_cp_mode=False)
        if loaded is None:
            raise ValueError(
                f"init_adapter_from={adapter_dir} holds no adapter weight file (adapter_model.safetensors): the LoRA "
                "would start from initialization."
            )
        report = {"adapter_dir": adapter_dir, "adapter_file": loaded}
        if is_global_main_process():
            logger.info(f"Warm start: LoRA initialized from {loaded}; optimizer and schedule start fresh")
        return report

    def check_student_gradients(self) -> dict:
        """Every intended LoRA group (by layer span and message gate) holds a nonzero ``lora_B`` gradient; raises
        otherwise. At 2+ passes under ``text_tower`` that includes all four message-gate groups."""
        report = {}
        for group, params in sorted(self._lora_groups.items()):
            norms = [0.0 if p.grad is None else float(p.grad.detach().float().norm()) for _, p in params]
            report[group] = {"modules": len(norms), "nonzero": sum(n > 0 for n in norms), "grad_norm": sum(norms)}
        dead = [group for group, entry in report.items() if entry["nonzero"] == 0 or group == "other"]
        if dead or not report:
            raise RuntimeError(
                f"student gradient check FAILED: LoRA group(s) {dead or 'all'} got no gradient: {report}"
            )
        self.gradient_report = report
        if is_global_main_process():
            logger.info(f"Student LoRA gradients at the first micro-batch: {report}")
        return report

    # -- the resident teacher -----------------------------------------------------------------------------------------
    @contextmanager
    def teacher_scope(self) -> Iterator[None]:
        """The release: every adapter off, ``teacher_loop_passes``, eval mode (no checkpointing, no train-only
        routing), no gradient. Restores the pass count, the training mode and the adapters on any exit."""
        policy = self.accelerator.unwrap_model(self.model)
        was_training = policy.training
        policy.eval()
        try:
            with torch.no_grad(), policy.disable_adapter(), self.loop_passes(self._teacher_passes):
                yield
        finally:
            policy.train(was_training)

    def _teacher_forward(self, **inputs):
        with self.teacher_scope():
            return self.accelerator.unwrap_model(self.model)(**inputs)

    def _teacher_backbone(self, backbone, **inputs):
        with self.teacher_scope():
            return backbone(**inputs)

    def _resolve_chunked_loss_modules(self) -> _ChunkedLossModules:
        """The teacher shares the student's backbone and head: its backbone call runs under :meth:`teacher_scope`.
        The head carries no adapter (``require_post_loop_attention_lora``), so one projector serves both."""
        if self._chunked_loss_modules is None:
            student = self._resolve_projected_model(self.model)
            teacher = ProjectedModel(functools.partial(self._teacher_backbone, student.backbone), student.head)
            self._chunked_loss_modules = _ChunkedLossModules(student=student, teacher=teacher)
        return self._chunked_loss_modules

    # -- the student's depth ------------------------------------------------------------------------------------------
    def training_step(self, model, inputs, num_items_in_batch=None):
        """Held at ``student_loop_passes`` through the forward, the backward and every checkpoint recompute in it."""
        with self.loop_passes(self._student_passes):
            loss = super().training_step(model, inputs, num_items_in_batch)
        if self._grad_check_pending:
            self._grad_check_pending = False
            self.check_student_gradients()
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        with self.loop_passes(self._student_passes):
            return super().prediction_step(model, inputs, prediction_loss_only, ignore_keys=ignore_keys)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        with self.loop_passes(self._student_passes):
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
