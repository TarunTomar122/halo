"""SFT on a looped decoder (Inkling-2-Mini) at several pass counts: each optimizer update runs at one pass count of a
seeded cycle, and paired hard-error rows add a log-prob margin of chosen over rejected at the pass count they name.
Eval and every save see the checkpoint's own ``loop_num_passes``."""

import logging
import random
from collections.abc import Iterator
from contextlib import contextmanager

import torch

from halo.kernels.logprobs import loss_token_counts_per_row, sequence_logprobs
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.ranks import is_global_main_process
from halo.trainers.sft import DistributedSFTTrainer

logger = logging.getLogger(__name__)

LOOP_PASSES_FIELD = "loop_num_passes"
# A paired hard-error row: the chosen completion rides in input_ids / labels, the rejected one beside it.
PAIRED_ROW_KEYS = ("rejected_input_ids", "rejected_attention_mask", "rejected_labels", "target_depth")


def live_loop_configs(model: torch.nn.Module) -> tuple:
    """Every distinct config object a module of ``model`` reads ``loop_num_passes`` from (a composite's text tower keeps
    its own copy of ``text_config``), plus the root's text config, which a save writes. Raises when none carries it."""
    configs = {}
    root = base_transformers_model(model)
    for module in root.modules():
        config = getattr(module, "config", None)
        if config is None:
            continue
        for level in (config, text_config(config)):
            if isinstance(getattr(level, LOOP_PASSES_FIELD, None), int):
                configs[id(level)] = level
    if not configs:
        raise ValueError(
            f"{type(root).__name__} carries no {LOOP_PASSES_FIELD} on any config, so it loops nothing to schedule. "
            "A loop-depth trainer (loop_depth_schedule, loop_margin_weight, pass distillation) trains a looped "
            "decoder (Inkling-2-Mini); use the stock trainer for this model."
        )
    originals = {level.loop_num_passes for level in configs.values()}
    if len(originals) != 1:
        raise ValueError(f"The model's configs disagree on {LOOP_PASSES_FIELD}: {sorted(originals)}.")
    return tuple(configs.values())


def resolve_scheduled_passes(cycle: tuple[int, ...], seed: int, step: int) -> int:
    """The pass count of optimizer update ``step``: block ``step // len(cycle)`` visits a permutation of ``cycle``
    seeded by ``(seed, block)``, so the sequence is a function of the step alone and an exact resume continues it."""
    block, slot = divmod(step, len(cycle))
    return random.Random(f"{seed}:{block}").sample(cycle, len(cycle))[slot]


def _mean_completion_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """``[B]`` mean log-prob of each row's next-token targets (``labels != -100`` after the shift); raises on a row with
    none, whose mean is undefined."""
    counts = loss_token_counts_per_row(labels)
    if bool((counts == 0).any()):
        raise ValueError(
            "A paired row has no completion token in its labels (or rejected_labels); its mean is undefined."
        )
    return sequence_logprobs(logits, labels) / counts


class LoopPassesMixin:
    """The live ``loop_num_passes`` of a trainer's model: set for a block and restored on any exit, the checkpoint's
    own count before every save. Call :meth:`_init_loop_passes` once the trainer holds its model."""

    def _init_loop_passes(self) -> None:
        self._loop_configs = live_loop_configs(self.model)
        self._original_passes = self._loop_configs[0].loop_num_passes

    @property
    def live_loop_passes(self) -> int:
        return self._loop_configs[0].loop_num_passes

    def restore_loop_passes(self) -> None:
        self._set_loop_passes(self._original_passes)

    @contextmanager
    def loop_passes(self, passes: int) -> Iterator[None]:
        """Run the block at ``passes``, restoring the count it found on any exit."""
        previous = self.live_loop_passes
        self._set_loop_passes(passes)
        try:
            yield
        finally:
            self._set_loop_passes(previous)

    def save_model(self, *args, **kwargs):
        self.restore_loop_passes()
        return super().save_model(*args, **kwargs)

    def _save_checkpoint(self, model, trial):
        self.restore_loop_passes()
        return super()._save_checkpoint(model, trial)

    def _set_loop_passes(self, passes: int) -> None:
        if not isinstance(passes, int) or passes < 1:
            raise ValueError(f"{LOOP_PASSES_FIELD} must be a positive int, got {passes!r}")
        for config in self._loop_configs:
            config.loop_num_passes = passes


class SilentLoopSFTTrainer(LoopPassesMixin, DistributedSFTTrainer):
    # The depth is one per update on every rank; a CP chunk or a PP stage holds part of a pass.
    SUPPORTS_CP = False
    SUPPORTS_HYBRID_CP = False
    PP_REFUSAL = "a pass count is set on the whole model for an update, which no pipeline stage owns"
    # The margin reads both forwards' logits.
    LOSS_READS_LOGITS = True

    def __init__(
        self,
        *args,
        loop_depth_cycle: tuple[int, ...] | None = None,
        loop_margin_weight: float = 0.0,
        loop_margin_delta: float = 0.1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._init_loop_passes()
        self._loop_depth_cycle = tuple(loop_depth_cycle) if loop_depth_cycle is not None else None
        self._loop_margin_weight = float(loop_margin_weight)
        self._loop_margin_delta = float(loop_margin_delta)
        if self._loop_margin_weight > 0 and self.accelerator.num_processes > 1:
            # A paired row's target_depth is per rank, and every rank must run each layer as often per backward.
            raise ValueError(
                "loop_margin_weight runs each paired micro-batch at its own target_depth, which ranks would not "
                "agree on; train it on one process."
            )
        if is_global_main_process():
            logger.info(
                f"Loop depths: cycle {self._loop_depth_cycle} (checkpoint {self._original_passes} passes), margin "
                f"weight {self._loop_margin_weight}"
            )

    def scheduled_loop_passes(self) -> int:
        """The pass count of the update in progress; the checkpoint's own without a cycle."""
        if self._loop_depth_cycle is None:
            return self._original_passes
        return resolve_scheduled_passes(self._loop_depth_cycle, self.args.seed, self.state.global_step)

    def training_step(self, model, inputs, num_items_in_batch=None):
        """One micro-batch at the update's pass count (a paired row's ``target_depth``), held through its backward and
        every checkpoint recompute in it."""
        passes = self._paired_target_depth(inputs) or self.scheduled_loop_passes()
        self._metrics["train"][LOOP_PASSES_FIELD].append(float(passes))
        with self.loop_passes(passes):
            return super().training_step(model, inputs, num_items_in_batch)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """The stock SFT loss; on a paired row, plus ``weight x max(0, delta - s(chosen) + s(rejected))`` averaged over
        the rows, at the row's ``target_depth``."""
        target = self._paired_target_depth(inputs)
        if target is None:
            return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
        rejected = {key: inputs.pop(key, None) for key in PAIRED_ROW_KEYS}
        labels = inputs["labels"]
        with self.loop_passes(target):
            loss, outputs = super().compute_loss(model, inputs, True, num_items_in_batch)
            rejected_ids = rejected["rejected_input_ids"]
            rejected_mask = rejected["rejected_attention_mask"]
            rejected_outputs = model(
                input_ids=rejected_ids,
                attention_mask=torch.ones_like(rejected_ids) if rejected_mask is None else rejected_mask,
                use_cache=False,
            )
        if outputs.logits is None or rejected_outputs.logits is None:
            raise ValueError("loop_margin_weight reads both forwards' logits, and the model returned none.")
        chosen_logps = _mean_completion_logprobs(outputs.logits, labels)
        rejected_logps = _mean_completion_logprobs(rejected_outputs.logits, rejected["rejected_labels"])
        margin = torch.relu(self._loop_margin_delta - chosen_logps + rejected_logps).mean()
        term = self._loop_margin_weight * margin
        if model.training and num_items_in_batch is not None and self.model_accepts_loss_kwargs:
            # HF leaves a num_items_in_batch loss undivided by the accumulation; the CE already carries it.
            term = term / self.current_gradient_accumulation_steps
        metrics = self._loss_metrics["train" if model.training else "eval"]
        metrics.fraction("loop_margin_loss", margin.detach(), 1)
        metrics.fraction("loop_margin_gap", (chosen_logps - rejected_logps).detach().sum(), chosen_logps.numel())
        loss = loss + term
        return (loss, outputs) if return_outputs else loss

    def _paired_target_depth(self, inputs) -> int | None:
        """A paired row's one ``target_depth``, ``None`` for an ordinary batch; raises on a half-paired batch, on rows
        naming different depths, and on pairs with the margin off."""
        present = [key for key in PAIRED_ROW_KEYS if inputs.get(key) is not None]
        if not present:
            return None
        if self._loop_margin_weight == 0:
            raise ValueError(f"A batch carries paired-row columns {present} and loop_margin_weight is 0.")
        missing = [key for key in ("rejected_input_ids", "rejected_labels", "target_depth") if key not in present]
        if missing:
            raise ValueError(f"A paired batch lacks {missing}; it carries {present}.")
        depths = torch.as_tensor(inputs["target_depth"]).flatten().unique().tolist()
        if len(depths) != 1:
            raise ValueError(f"One micro-batch runs at one pass count, and its rows name target_depth {depths}.")
        return int(depths[0])
