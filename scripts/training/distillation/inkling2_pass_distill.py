#!/usr/bin/env python
"""Pass distillation on Inkling-2-Mini with one resident model: the checkpoint at ``teacher_loop_passes`` (adapter off,
no gradient) teaches a LoRA at ``student_loop_passes``: on the post-loop attention (``adapter_scope: post_loop_only``,
a self-speculative draft) or on the whole text tower (``adapter_scope: text_tower``, Elastic-Loop: attention, plus the
message gates at 2+ passes). Text rows only, one process (``PassDistillationTrainer``).

Before the model loads, ``verify_labels`` (default on) renders ``label_check_rows`` training rows through the same row
processor and collator with the tokenizer alone and fails unless the prompt and padding are masked and every native
reasoning turn (``<|content_thinking|>``, thinking, the ``<|end_message|><|message_model|><|content_text|>``
transition, answer, endings) is supervised; ``--check_labels_only=true`` prints that report and exits. After the first
optimizer update ``verify_teacher_parity`` (default on) fails the run unless the adapter-off teacher's logits are
bit-identical to the pre-step ones and every intended LoRA group got a gradient. ``init_adapter_from`` starts the LoRA
from a saved adapter of the same layout, with a fresh optimizer and schedule."""

import json
import logging
import time

import torch
from transformers import TrainerCallback

from halo.configs.distillation import PassDistillScriptArguments, TeacherDistillationConfig
from halo.configs.parallelism_arguments import ParallelismArguments
from halo.configs.script_arguments import ModelArguments
from halo.data.collators.collator_rules import evaluation_batch_size, rows_reach_varlen_kernel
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
    default_padded_attn_implementation,
    install_resolved_tokenizer,
    load_policy_model,
    log_model_info,
    reject_fa4_varlen_request,
)
from halo.entrypoints.script import (
    configure_balancing_and_build_callbacks,
    distributed_trainer_kwargs,
    init_training_script,
    parse_script_args,
    run_trainer,
    with_distributed_teardown,
)
from halo.model_loading.dtype import resolve_training_dtype
from halo.model_loading.parallel.peft_setup import configure_adapter_training
from halo.models.attention.gpt_oss_sinks import SinksPolicy
from halo.runtime.collectives import barrier
from halo.trainers.distillation.pass_distillation import (
    PassDistillationTrainer,
    check_native_reasoning_labels,
    reject_warm_start_overlap,
)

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
            "device_total_gib": round(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / gib, 2),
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


def main():
    args, training_config, model_config, dist_args = parse_script_args(
        PassDistillScriptArguments, TeacherDistillationConfig, ModelArguments, ParallelismArguments
    )
    context = init_training_script(
        args,
        training_config,
        model_config,
        dist_args,
        script_prefix="pass-distill",
        trainer_cls=PassDistillationTrainer,
    )
    parallelism_config = context.parallelism_config
    reject_warm_start_overlap(args.init_adapter_from, training_config.output_dir, context.resume_checkpoint)

    ds, dataset_presharded = load_script_datasets(args, parallelism_config, conversation_field=args.conversation_field)
    if resolve_vlm_run(args, model_config, ds, text_only_model=args.text_only_model):
        raise ValueError("Pass distillation trains on text rows; these rows carry images.")
    if args.verify_labels or args.check_labels_only:
        report = tokenizer_only_label_check(args, training_config, model_config, ds)
        if args.check_labels_only:
            print(json.dumps(report, indent=1), flush=True)
            return

    # One request for the teacher and the student forward: they are the same module.
    attn_default = default_padded_attn_implementation(model_config, sinks_reset=args.reset_sinks)
    reject_fa4_varlen_request(
        model_config,
        attn_default,
        varlen_rows=rows_reach_varlen_kernel(
            packing=False,
            padding_free=False,
            per_device_train_batch_size=training_config.per_device_train_batch_size,
            per_device_eval_batch_size=evaluation_batch_size(training_config),
        ),
        dtype=resolve_training_dtype(training_config),
        sinks_policy=SinksPolicy.from_flags(reset_sinks=args.reset_sinks, train_sinks=args.train_sinks),
    )
    policy = load_policy_model(context, training_config, model_config, args, vlm_run=False, attn_default=attn_default)
    model = policy.model
    tokenizer = apply_max_length(training_config, args, model, policy.tokenizer)
    processing_class = install_resolved_tokenizer(policy.processing_class, tokenizer)
    apply_text_path_padding_side(tokenizer, False)

    peft_config = configure_adapter_training(args, model, model_config, "CAUSAL_LM")
    apply_vision_options(args, model, model_config, processing_class, is_vlm=False)
    log_model_info(model, tokenizer)

    train_dataset, eval_dataset = prepare_chat_text_split(
        ds,
        tokenizer,
        args,
        training_config,
        model.config,
        model.generation_config,
        desc="Processing pass-distillation dataset",
    )
    data_collator = select_data_collator(
        tokenizer=tokenizer,
        train_on_completions_only=args.train_on_completions_only,
        assistant_message_template=args.assistant_message_template,
        model_config=model.config,
        generation_config=model.generation_config,
    ) or DataCollatorForCausalLMWithPadding(tokenizer=tokenizer, mlm=False)
    log_script_dataset_examples({"train": train_dataset, "test": eval_dataset}, tokenizer, args, training_config)
    if args.verify_labels:  # the same check on the rows and collator the trainer will read
        _label_report(args, train_dataset, data_collator, tokenizer)

    callbacks = configure_balancing_and_build_callbacks(
        args, training_config, model, context, teacher_is_student_checkpoint=True
    )
    callbacks = [*(callbacks or []), _PeakMemoryCallback()]
    barrier()

    trainer = PassDistillationTrainer(
        student_model=model,
        args=training_config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        processing_class=processing_class,
        callbacks=callbacks,
        peft_config=peft_config,
        teacher_loop_passes=args.teacher_loop_passes,
        student_loop_passes=args.student_loop_passes,
        distill_chunk_rows=args.distill_chunk_rows,
        adapter_scope=args.adapter_scope,
        verify_teacher_parity=args.verify_teacher_parity,
        init_adapter_from=args.init_adapter_from,
        **distributed_trainer_kwargs(args, parallelism_config, dataset_presharded=dataset_presharded),
    )
    run_trainer(trainer, context, method_name="Pass distillation", extra_start_log=["modality: text"])


if __name__ == "__main__":
    with_distributed_teardown(main)()
