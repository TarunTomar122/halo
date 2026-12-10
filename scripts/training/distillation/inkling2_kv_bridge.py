#!/usr/bin/env python
"""KV-bridge distillation on Inkling-2-Mini (``KVBridgeDistillationTrainer``): the trunk frozen at its 3 loop passes,
a rank-``bridge_rank`` bridge per looped layer and later pass maps a token's pass-1 keys and values to its pass-2/3 keys
and values; trained by forward KL to the stock 3-pass forward with ``substitute_rate`` of each row's positions
substituted, plus a small normalized K/V MSE. Text rows only, one process, eager attention, no gradient checkpointing.
Checkpoints hold the bridge alone (``kv_bridge.safetensors`` + ``kv_bridge_config.json``).

Before the model loads, ``verify_labels`` (default on) renders ``label_check_rows`` training rows through the same row
processor and collator with the tokenizer alone (``--check_labels_only=true`` prints that report and exits). Before
step 1 the trainer checks the capture-mode teacher against the stock forward bit for bit, after the first micro-batch
that every bridge map got a gradient, and after step 1 that the stock logits are unchanged and every map moved."""

import copy
import json
import logging
import time

import torch
from transformers import TrainerCallback

from halo.configs.distillation import KVBridgeScriptArguments, TeacherDistillationConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.factory import select_data_collator
from halo.data.collators.padded import DataCollatorForCausalLMWithPadding
from halo.entrypoints.data_setup import (
    apply_vision_options,
    load_script_datasets,
    log_script_dataset_examples,
    prepare_chat_text_split,
    resolve_vlm_run,
)
from halo.entrypoints.model_setup import (
    apply_max_length,
    apply_text_path_padding_side,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.runtime.collectives import barrier
from halo.trainers.distillation.kv_bridge_distillation import KVBridgeDistillationTrainer
from halo.trainers.distillation.pass_distillation import check_native_reasoning_labels

logger = logging.getLogger(__name__)


class _PeakMemoryCallback(TrainerCallback):
    """Logs the device's peak allocated / reserved memory after steps 1 and 2, every ``every`` steps and at the end,
    with the wall-clock seconds since training began (a 71 GB MIG slice leaves little margin at 2k tokens)."""

    def __init__(self, every: int = 10):
        self.every = every
        self.t0 = None

    def _report(self, state, tag: str) -> None:
        if not torch.cuda.is_available():
            return
        gib = 2**30
        stats = {
            "step": state.global_step,
            "max_memory_allocated_gib": round(torch.cuda.max_memory_allocated() / gib, 2),
            "max_memory_reserved_gib": round(torch.cuda.max_memory_reserved() / gib, 2),
            "device_total_gib": round(
                torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / gib, 2
            ),
            "train_wall_s": round(time.time() - self.t0, 1) if self.t0 else None,
        }
        logger.info(f"Peak GPU memory ({tag}): " + json.dumps(stats))

    def on_train_begin(self, args, state, control, **kwargs):
        self.t0 = time.time()

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step in (1, 2) or state.global_step % self.every == 0:
            self._report(state, f"step {state.global_step}")

    def on_train_end(self, args, state, control, **kwargs):
        self._report(state, "train end")


def _label_report(args, train_dataset, data_collator, tokenizer) -> dict:
    rows = [train_dataset[i] for i in range(min(args.label_check_rows, len(train_dataset)))]
    report = check_native_reasoning_labels(
        rows, data_collator, tokenizer, min_reasoning_rows=1 if args.require_reasoning_labels else 0
    )
    logger.info("Label check PASSED: " + json.dumps(report))
    return report


def tokenizer_only_label_check(args, training_config, model_config, ds) -> dict:
    """The label check with no model: the checkpoint's tokenizer, config and generation config, set up as the run sets
    them up (``configure_run_tokenizer``: eos / pad tokens, max_length), then the run's own row processor and
    collator."""
    from transformers import AutoConfig, GenerationConfig  # noqa: PLC0415

    from halo.model_loading.tokenizer_setup import (  # noqa: PLC0415
        configure_run_tokenizer,
        load_processing_class,
        resolve_tokenizer,
    )

    path, revision = model_config.model_name_or_path, getattr(model_config, "model_revision", None)
    trust = bool(getattr(model_config, "trust_remote_code", False))
    tokenizer = resolve_tokenizer(load_processing_class(path, trust_remote_code=trust, revision=revision))
    tokenizer = configure_run_tokenizer(
        args, None, tokenizer, training_config.max_length, embeddings_sharded=lambda _model: False
    )
    apply_text_path_padding_side(tokenizer, False)
    config = AutoConfig.from_pretrained(path, revision=revision, trust_remote_code=trust)
    try:
        generation_config = GenerationConfig.from_pretrained(path, revision=revision)
    except OSError:
        generation_config = None
    train_dataset, _ = prepare_chat_text_split(
        ds, tokenizer, args, training_config, config, generation_config, desc="Processing pass-distillation dataset"
    )
    collator = select_data_collator(
        tokenizer=tokenizer,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=config,
        generation_config=generation_config,
    ) or DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)
    return _label_report(args, train_dataset, collator, tokenizer)


def load_train_and_heldout(args, parallelism_config):
    """``dataset`` as the train split and, with ``eval_dataset`` set, that file as the held-out split (each through
    Halo's own loader, so rows are normalized alike); without it, the loader's own split (``test_size``)."""
    ds, presharded = load_script_datasets(args, parallelism_config, conversation_field=args.conversation_field)
    if not args.eval_dataset:
        return ds, presharded
    from datasets import DatasetDict  # noqa: PLC0415

    held_args = copy.copy(args)
    held_args.dataset = [args.eval_dataset]
    held_args.dataset_ratio = None
    held_args.test_size = None
    held, _ = load_script_datasets(held_args, parallelism_config, conversation_field=args.conversation_field)
    return DatasetDict(train=ds["train"], test=held["train"]), presharded


def main():
    args, training_config, model_config, dist_args = parse_script_args(
        KVBridgeScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments
    )
    if (model_config.attn_implementation or "") != "eager":
        raise ValueError(
            f"KV-bridge distillation runs eager attention (attn_implementation: eager), got "
            f"{model_config.attn_implementation!r}: the bridge's exact-diagonal attention is the eager computation, "
            "and the teacher must match the stock forward bit for bit."
        )
    if getattr(args, "use_peft", False) or getattr(model_config, "use_peft", False):
        raise ValueError("KV-bridge distillation trains the bridge alone: use_peft must be false.")
    context = init_training_script(
        args,
        training_config,
        model_config,
        dist_args,
        script_prefix="kv-bridge",
        trainer_cls=KVBridgeDistillationTrainer,
    )
    parallelism_config = context.parallelism_config

    ds, dataset_presharded = load_train_and_heldout(args, parallelism_config)
    if resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model):
        raise ValueError("KV-bridge distillation trains on text rows; these rows carry images.")
    if args.verify_labels or args.check_labels_only:
        report = tokenizer_only_label_check(args, training_config, model_config, ds)
        if args.check_labels_only:
            print(json.dumps(report, indent=1), flush=True)
            return

    policy = load_policy_model(context, training_config, model_config, args, vlm_run=False, attn_default="eager")
    model = policy.model
    tokenizer = apply_max_length(training_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, False)
    apply_vision_options(args, model, model_config, processing_class, is_vlm=False)
    log_model_info(model, tokenizer)

    train_dataset, eval_dataset = prepare_chat_text_split(
        ds,
        tokenizer,
        args,
        training_config,
        model.config,
        model.generation_config,
        desc="Processing KV-bridge dataset",
    )
    data_collator = select_data_collator(
        tokenizer=tokenizer,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=model.config,
        generation_config=model.generation_config,
    ) or DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)
    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, training_config)
    if args.verify_labels:
        _label_report(args, train_dataset, data_collator, tokenizer)

    callbacks = configure_balancing_and_build_callbacks(
        args, training_config, model, context, teacher_is_student_checkpoint=True
    )
    callbacks = [*(callbacks or []), _PeakMemoryCallback()]
    barrier()

    trainer = KVBridgeDistillationTrainer(
        student_model=model,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processing_class,
        callbacks=callbacks,
        bridge_rank=args.bridge_rank,
        substitute_rate=args.substitute_rate,
        kv_mse_weight=args.kv_mse_weight,
        kl_positions=args.kl_positions,
        distill_chunk_rows=args.distill_chunk_rows,
        verify_teacher_parity=args.verify_teacher_parity,
        time_budget_s=args.time_budget_s,
        init_bridge_from=args.init_bridge_from,
        substitution_seed=args.substitution_seed,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(trainer, context, method_name="KV-bridge distillation", extra_start_log=["modality: text"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
