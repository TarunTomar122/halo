"""KV-bridge distillation on Inkling-2-Mini (``halo.models.kv_bridge``): the trunk is frozen; only a small bridge
trains, mapping a token's pass-1 keys and values in each looped layer to its pass-2/3 keys and values.

One resident model, as ``PassDistillationTrainer``: the teacher is the stock 3-pass forward (eval mode, no gradient,
bridge hooks recording only); the student is the same teacher-forced 3-pass forward in which a random ``substitute_rate``
share of each row's positions (never position 0) have their pass-2/3 keys and values in every looped layer replaced by
the bridge's map of that forward's own pass-1 keys and values, for every later query (each substituted token's own
query keeps its computed key and value: the decode semantics of KV_COPY_ALL, where a slot is overwritten after its
token's forward). Queries are unchanged.

Loss = forward KL(teacher || student) on next-token logits at every real position after the row's first substituted
one (Halo's chunked projected divergence, ``distill_alpha = 1``), plus ``kv_mse_weight`` x the normalized MSE of the
bridge output against the teacher's own pass-p keys and values at the substituted positions (each layer/pass/K-or-V
term divided by its target's mean square, then averaged).

Gradient checkpointing is refused: Halo checkpoints MoE models reentrantly, which drops gradients to parameters a
layer reaches only through hooks, and the student's autograd graph begins at the first substituted pass-2 layer
anyway (pre-loop and pass 1 carry nothing that needs a gradient). Checkpoints hold the bridge alone
(``kv_bridge.safetensors`` + ``kv_bridge_config.json``), never the 49 GB trunk."""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import time
from typing import Literal

import torch
from torch import nn
from transformers import TrainerCallback

from halo.env import env_float
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.kv_bridge import (
    CONFIG_FILE,
    WEIGHTS_FILE,
    KVBridge,
    KVBridgeHooks,
    gate_after_first,
    sample_substitution_mask,
)
from halo.runtime.ranks import is_global_main_process
from halo.trainers.distillation.pass_distillation import _ResidentTeacher
from halo.trainers.distillation.teacher_distillation import (
    DistributedTeacherDistillationTrainer,
    _ChunkedLossModules,
)
from halo.trainers.hidden_state_forward import ProjectedModel

logger = logging.getLogger(__name__)

KLPositions = Literal["all", "completion"]
BRIDGE_ATTR = "kv_bridge"


def text_backbone(model: nn.Module) -> nn.Module:
    """The module holding the decoder ``layers`` and the loop config (``Inkling2LoopTextModel``)."""
    root = hidden_state_backbone(base_transformers_model(model))
    for module in root.modules():
        if isinstance(getattr(module, "layers", None), nn.ModuleList) and hasattr(
            getattr(module, "config", None), "loop_num_passes"
        ):
            return module
    raise ValueError(f"KV bridge needs a looped Inkling-2 text backbone, found none under {type(root).__name__}")


def row_seed(input_ids: torch.Tensor, salt: int) -> int:
    digest = hashlib.sha256(input_ids.detach().cpu().numpy().tobytes() + str(salt).encode()).hexdigest()
    return int(digest[:15], 16)


class _TimeBudgetCallback(TrainerCallback):
    """Stops training (with a checkpoint save) at the first step end past ``budget_s`` seconds after train begin, or
    past the wall-clock time ``HALO_STOP_AT_UNIX`` (env, seconds since the epoch) when set: a launcher with a hard
    container timeout sets it so a slow model load cannot push the final save past that timeout."""

    def __init__(self, budget_s: float):
        self.budget_s = budget_s
        self.stop_at = env_float("HALO_STOP_AT_UNIX", None)
        self.t0 = None
        self.fired = False

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()
        if self.stop_at is not None:
            self.budget_s = min(self.budget_s, self.stop_at - self.t0)

    def on_step_end(self, args, state, control, **kwargs):
        if self.t0 is not None and not self.fired and time.time() - self.t0 > self.budget_s:
            self.fired = True
            control.should_save = True
            control.should_training_stop = True
            if is_global_main_process():
                logger.warning(f"time budget {self.budget_s:.0f}s reached at step {state.global_step}: save and stop")


class _TeacherParityCallback(TrainerCallback):
    """Before training: the teacher's logits on a probe row and the stock forward's (hooks idle) must be bit-identical;
    after step 1: identical again and every bridge ``up`` matrix moved (the trunk never trains)."""

    def __init__(self, trainer: KVBridgeDistillationTrainer, probe_tokens: int = 256):
        self.trainer = trainer
        self.probe_tokens = probe_tokens
        self.before = None
        self.up_before = None
        self.report: dict = {}

    def _logits(self, hooks_mode):
        trainer = self.trainer
        row = trainer.train_dataset[0]
        ids = torch.as_tensor(row["input_ids"])[None, : self.probe_tokens].to(trainer.args.device)
        policy = trainer.accelerator.unwrap_model(trainer.model)
        was = policy.training
        policy.eval()
        try:
            with torch.no_grad(), trainer.hooks.scope(hooks_mode):
                out = policy(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        finally:
            policy.train(was)
            trainer.hooks.clear()
        return out.detach().float().cpu()

    def on_train_begin(self, args, state, control, **kwargs):
        if self.before is not None:
            return
        stock = self._logits(None)
        teacher = self._logits("capture")
        if not torch.isfinite(stock).all():
            raise RuntimeError("teacher parity: stock logits are not finite")
        diff = float((stock - teacher).abs().max())
        if diff != 0.0:
            raise RuntimeError(f"teacher parity FAILED: capture-mode logits differ from stock by {diff!r}")
        self.before = stock
        self.up_before = {n: p.detach().float().cpu().clone() for n, p in self.trainer.bridge.up.named_parameters()}
        self.report["capture_vs_stock_max_abs_diff"] = diff

    def on_step_begin(self, args, state, control, **kwargs):
        optimizer = self.trainer.optimizer
        if optimizer is not None:  # the rate this step's update applies (the scheduler advances before on_step_end)
            self.step_lr = max(float(g["lr"]) for g in optimizer.param_groups)

    def on_step_end(self, args, state, control, **kwargs):
        if "step" in self.report or self.before is None or state.global_step < 1:
            return
        if getattr(self, "step_lr", None) == 0.0:  # a zero-rate warmup step moves nothing: check the next step
            if state.global_step >= 16:
                raise RuntimeError(f"bridge update check FAILED: learning rate still 0 at step {state.global_step}")
            after = self._logits(None)
            if float((after - self.before).abs().max()) != 0.0:
                raise RuntimeError(f"teacher parity FAILED after step {state.global_step}: stock logits moved")
            self.report["zero_lr_steps"] = state.global_step
            return
        after = self._logits(None)
        diff = float((after - self.before).abs().max())
        moved = {
            n: float((p.detach().float().cpu() - self.up_before[n]).abs().max())
            for n, p in self.trainer.bridge.up.named_parameters()
        }
        dead = sorted(n for n, v in moved.items() if v == 0.0)
        self.report.update(step=state.global_step, step_lr=getattr(self, "step_lr", None), teacher_max_abs_diff=diff,
                           bridge_up_dead=dead,
                           max_up_update=max(moved.values()))  # fmt: skip
        if diff != 0.0:
            raise RuntimeError(f"teacher parity FAILED after step {state.global_step}: stock logits moved by {diff!r}")
        if dead:
            raise RuntimeError(f"bridge update check FAILED: {len(dead)} up matrices did not move (e.g. {dead[:3]})")
        if is_global_main_process():
            logger.info(f"Teacher parity / bridge update after step {state.global_step}: {self.report}")


class KVBridgeDistillationTrainer(DistributedTeacherDistillationTrainer):
    _tag_names = ["trl", "distillation", "kv-bridge"]
    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "the bridge hooks span every looped layer of one resident model, which no pipeline stage owns"
    SUPPORTS_LOWP_PRECISION = False

    def __init__(
        self,
        student_model: nn.Module,
        *args,
        bridge_rank: int = 64,
        substitute_rate: float = 0.5,
        kv_mse_weight: float = 0.1,
        kl_positions: KLPositions = "all",
        distill_chunk_rows: int | None = 256,
        verify_teacher_parity: bool = True,
        time_budget_s: float | None = None,
        init_bridge_from: str | None = None,
        substitution_seed: int = 20261208,
        **kwargs,
    ):
        if kwargs.pop("teacher_model", None) is not None:
            raise TypeError("KV-bridge distillation takes no teacher_model: the teacher is the student's own weights.")
        if kwargs.get("peft_config") is not None:
            raise ValueError("KV-bridge distillation trains the bridge alone: drop use_peft / peft_config.")
        if not 0.0 < substitute_rate <= 1.0:
            raise ValueError(f"substitute_rate must be in (0, 1], got {substitute_rate}")
        if kl_positions not in ("all", "completion"):
            raise ValueError(f"kl_positions must be 'all' or 'completion', got {kl_positions!r}")
        training_args = kwargs.get("args", args[0] if args else None)
        if training_args is not None and getattr(training_args, "gradient_checkpointing", False):
            raise ValueError(
                "KV-bridge distillation runs without gradient checkpointing (gradient_checkpointing: false): Halo "
                "checkpoints MoE layers reentrantly, which would drop the bridge's gradient, and the student's graph "
                "starts at the first substituted pass-2 layer, so there is little to checkpoint."
            )
        base = base_transformers_model(student_model)
        text = text_config(base.config)
        for param in student_model.parameters():
            param.requires_grad_(False)
        bridge = KVBridge(
            KVBridge.for_text_config(text, bridge_rank).layer_dims, list(range(2, text.loop_num_passes + 1)),
            bridge_rank,
        )  # fmt: skip
        if init_bridge_from is not None:
            loaded = KVBridge.load(init_bridge_from)
            loaded.check_text_config(text)
            if loaded.rank != bridge_rank:
                raise ValueError(f"init_bridge_from rank {loaded.rank} != bridge_rank {bridge_rank}")
            bridge.load_state_dict(loaded.state_dict())
        device = next(student_model.parameters()).device
        bridge.to(device)
        setattr(base, BRIDGE_ATTR, bridge)
        self.bridge = bridge
        self.hooks = KVBridgeHooks(text_backbone(student_model), bridge)
        self.substitute_rate = substitute_rate
        self.kv_mse_weight = kv_mse_weight
        self.kl_positions = kl_positions
        self._distill_chunk_rows = distill_chunk_rows
        self._train_gen = torch.Generator().manual_seed(substitution_seed)
        self._substitution_seed = substitution_seed
        self._sub: torch.Tensor | None = None
        self._grad_check_pending = True
        self.gradient_report: dict = {}
        processing_class = kwargs.get("processing_class")
        if "teacher_tokenizer" not in kwargs:
            from halo.model_loading.tokenizer_setup import resolve_tokenizer  # noqa: PLC0415

            kwargs["teacher_tokenizer"] = None if processing_class is None else resolve_tokenizer(processing_class)
        teacher = _ResidentTeacher(student_model.config, self._teacher_forward)
        super().__init__(student_model, teacher, *args, **kwargs)
        if not self.args.use_chunked_distillation_loss:
            raise ValueError(
                "KV-bridge distillation projects the logits a chunk at a time: use_chunked_distillation_loss."
            )
        if self.args.distill_alpha != 1.0:
            raise ValueError("KV-bridge distillation is pure KL to the teacher: distill_alpha must be 1.0.")
        stray = [n for n, p in self.model.named_parameters() if p.requires_grad and f".{BRIDGE_ATTR}." not in f".{n}"]
        if stray:
            raise ValueError(f"only the bridge trains; {len(stray)} other trainable parameter(s), e.g. {stray[:3]}")
        self.trainable_parameters = sum(p.numel() for p in bridge.parameters())
        self.parity_callback = None
        if verify_teacher_parity:
            self.parity_callback = _TeacherParityCallback(self)
            self.add_callback(self.parity_callback)
        if time_budget_s:
            self.add_callback(_TimeBudgetCallback(float(time_budget_s)))
        if is_global_main_process():
            logger.info(
                f"KV bridge: layers {sorted(bridge.layer_dims)} passes {bridge.passes} rank {bridge.rank}, "
                f"{self.trainable_parameters:,} trainable parameters; substitute_rate {substitute_rate}, kv_mse_weight "
                f"{kv_mse_weight}, kl_positions {kl_positions}"
            )

    # -- forwards -----------------------------------------------------------------------------------------------------
    def _teacher_forward(self, **inputs):
        policy = self.accelerator.unwrap_model(self.model)
        was = policy.training
        policy.eval()
        try:
            with torch.no_grad(), self.hooks.scope("capture"):
                return policy(**inputs)
        finally:
            policy.train(was)

    def _teacher_backbone(self, backbone, **inputs):
        policy = self.accelerator.unwrap_model(self.model)
        was = policy.training
        policy.eval()
        try:
            with torch.no_grad(), self.hooks.scope("capture"):
                return backbone(**inputs)
        finally:
            policy.train(was)

    def _student_backbone(self, backbone, **inputs):
        with self.hooks.scope("student", self._sub):
            return backbone(**inputs)

    def _resolve_chunked_loss_modules(self) -> _ChunkedLossModules:
        if self._chunked_loss_modules is None:
            student = self._resolve_projected_model(self.model)
            self._chunked_loss_modules = _ChunkedLossModules(
                student=ProjectedModel(functools.partial(self._student_backbone, student.backbone), student.head),
                teacher=ProjectedModel(functools.partial(self._teacher_backbone, student.backbone), student.head),
            )
        return self._chunked_loss_modules

    # -- loss ---------------------------------------------------------------------------------------------------------
    def _draw_mask(self, attention_mask: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        if self.model.training:
            gen = self._train_gen
        else:  # eval: the same mask for the same row at every checkpoint
            gen = torch.Generator().manual_seed(row_seed(input_ids, self._substitution_seed))
        return sample_substitution_mask(attention_mask, self.substitute_rate, gen, min_position=1)

    def kv_mse(self, sub: torch.Tensor) -> torch.Tensor:
        """Normalized MSE of the bridge on the teacher's pass-1 K/V against the teacher's pass-p K/V, at ``sub``."""
        hooks = self.hooks
        terms = []
        for layer in sorted(self.bridge.layer_dims):
            k1, v1 = hooks.k1[layer], hooks.v1[layer]
            m = sub.to(k1.device)
            k1s = k1.transpose(1, 2)[m]  # [N, heads, dim]
            v1s = v1.transpose(1, 2)[m]
            for p in self.bridge.passes:
                k_hat, v_hat = self.bridge(layer, p, k1s.transpose(0, 1)[None], v1s.transpose(0, 1)[None])
                for which, pred in (("k", k_hat), ("v", v_hat)):
                    target = hooks.target[(layer, p, which)].transpose(1, 2)[m].transpose(0, 1)[None].float()
                    terms.append((pred.float() - target).pow(2).mean() / target.pow(2).mean().clamp_min(1e-8))
        return torch.stack(terms).mean()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        attention_mask = inputs.get("attention_mask")
        if attention_mask is None:
            attention_mask = torch.ones_like(inputs["input_ids"])
        sub = self._draw_mask(attention_mask, inputs["input_ids"])
        gate = gate_after_first(sub, attention_mask)  # over logit positions t
        labels = torch.full_like(inputs["input_ids"], LABEL_IGNORE_INDEX)
        keep = gate[:, :-1]  # logit t predicts token t + 1 = labels[:, t + 1]
        if self.kl_positions == "completion":
            keep = keep & (inputs["labels"][:, 1:] != LABEL_IGNORE_INDEX)
        labels[:, 1:] = torch.where(keep, inputs["input_ids"][:, 1:], labels[:, 1:])
        self._sub = sub
        try:
            out = super().compute_loss(model, {**inputs, "labels": labels}, return_outputs, num_items_in_batch)
            loss = out[0] if return_outputs else out
            mode = "train" if self.model.training else "eval"
            kl = loss.detach()
            mse = self.kv_mse(sub)
            if self.kv_mse_weight:
                loss = loss + self.kv_mse_weight * mse
            self.store_batch_metrics(
                {"kv_nmse": mse.detach(), "kl": kl, "substituted_share": sub.float().sum() / attention_mask.sum(),
                 "kl_positions": keep.sum().float()},
                mode, inputs["input_ids"].size(0),
            )  # fmt: skip
        finally:
            self._sub = None
            self.hooks.clear()
        return (loss, out[1]) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        if self._grad_check_pending:
            self._grad_check_pending = False
            self.check_bridge_gradients()
        return loss

    def check_bridge_gradients(self) -> dict:
        """Every bridge ``up`` matrix holds a nonzero gradient after the first micro-batch (``up`` starts at zero, so
        only it can carry one at step 1)."""
        norms = {
            name: 0.0 if p.grad is None else float(p.grad.detach().float().norm())
            for name, p in self.bridge.up.named_parameters()
        }
        dead = sorted(n for n, v in norms.items() if v == 0.0)
        self.gradient_report = {"up_matrices": len(norms), "dead": dead, "grad_norm_sum": sum(norms.values())}
        if dead:
            raise RuntimeError(f"bridge gradient check FAILED: {len(dead)} up matrices got no gradient: {dead[:4]}")
        if is_global_main_process():
            logger.info(f"Bridge gradients at the first micro-batch: {self.gradient_report}")
        return self.gradient_report

    # -- checkpoints: the bridge alone ----------------------------------------------------------------------------
    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        """The bridge files alone, whatever the trunk's parallel layout (Halo's own payload writer would stream the
        frozen trunk, ~53 GB on Mini, through its EP gathered save)."""
        if self.args.should_save:
            self._save(output_dir or self.args.output_dir)
        self._mark_model_save_collectives_done()

    def _save(self, output_dir: str | None = None, state_dict=None) -> None:
        output_dir = output_dir or self.args.output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.bridge.save(output_dir, extra={"global_step": int(self.state.global_step)})
        torch.save(self.args, os.path.join(output_dir, "training_args.bin"))

    def _load_from_checkpoint(self, resume_from_checkpoint, model=None):
        loaded = KVBridge.load(resume_from_checkpoint)
        self.bridge.load_state_dict(loaded.state_dict())
        if is_global_main_process():
            logger.info(f"Resumed the KV bridge from {resume_from_checkpoint}")

    def _load_best_model(self):
        raise ValueError("load_best_model_at_end is not supported for the KV bridge; pick the checkpoint by eval KL.")


def bridge_checkpoint_files(directory: str) -> list[str]:
    return [os.path.join(directory, WEIGHTS_FILE), os.path.join(directory, CONFIG_FILE)]


def eval_kl_by_checkpoint(trainer_state_path: str) -> dict[int, float]:
    """``{step: eval_kl}`` from a ``trainer_state.json`` log history (the metric the bridge picks its checkpoint by)."""
    with open(trainer_state_path) as f:
        history = json.load(f)["log_history"]
    return {int(row["step"]): float(row["eval_kl"]) for row in history if "eval_kl" in row}
