#!/usr/bin/env python
"""OP1 mask audit, REQUIRED before training (PLAN-op1-onpolicy-study.md v2 section 2.4): the trainer's own startup path
(``inkling2_pass_distill.main`` with ``--check_labels_only=true``: the run's tokenizer, row processor and collator,
no model load) with its label check widened from the first ``label_check_rows`` training rows to EVERY row of both
splits (train and the 3 % eval split). Each row must pass ``check_native_reasoning_labels`` (prompt and padding
masked; thinking, transition, answer and the answer-closing ``<|end_message|>`` supervised) and
``op1_checks.mask_report_problems`` (every row audited, each a reasoning row, the template-added
``<|content_model_end_sampling|>`` after the answer present and masked). Any failing row aborts (exit 1); the report
is written to ``--audit_out``.

  python research/elastic_loop/op1/mask_audit.py --expected_rows N --audit_out $OUT/mask_audit.json -- \\
      $PRIVATE_TRAIN_CONFIG --model_name_or_path=$SNAP --seed=42 --max_length=2048 --output_dir=$CKDIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import op1_checks
import recipe as rc


def install(T, check, expected_rows: int, audit_out: Path) -> dict:
    """Widen trainer module ``T``'s label report to every row of both splits (``check``: the trainer's
    ``check_native_reasoning_labels``); returns the dict the report lands in. ``T.tokenizer_only_label_check`` reads
    ``prepare_chat_text_split`` and ``_label_report`` from the module at call time, so both are replaced there."""
    state: dict = {}
    prepare = T.prepare_chat_text_split

    def capture(*a, **k):
        train, held = prepare(*a, **k)
        state["splits"] = (train, held)
        return train, held

    def audit(args, train_dataset, data_collator, tokenizer) -> dict:
        train, held = state["splits"]
        if train is not train_dataset:
            raise SystemExit("op1 mask audit FAILED: the label check read another dataset than the split it audits")
        rows = [train[i] for i in range(len(train))] + [held[i] for i in range(len(held))]
        doc = {"rows": len(rows), "train_rows": len(train), "eval_rows": len(held) if held is not None else 0}
        try:
            report = check(rows, data_collator, tokenizer, min_reasoning_rows=len(rows))
        except ValueError as e:  # the trainer's check stops at the first violating row
            report, problems = None, [f"the trainer's label check: {e}"]
        else:
            problems = op1_checks.mask_report_problems(report, expected_rows)
        doc.update(problems=problems, report=report)
        doc["pass"] = not problems
        audit_out.write_text(json.dumps(doc, indent=1))
        if problems:
            raise SystemExit(f"op1 mask audit FAILED on {len(problems)} problems, e.g. {problems[:4]}")
        state["doc"] = doc
        return report

    T.prepare_chat_text_split = capture
    T._label_report = audit
    return state


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: mask_audit.py --expected_rows N --audit_out PATH -- <trainer config and overrides>")
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--expected_rows", type=int, required=True)
    p.add_argument("--audit_out", required=True)
    a = p.parse_args(argv[:cut])
    sys.path.insert(0, str(rc.ROOT / "scripts" / "training" / "distillation"))
    import inkling2_pass_distill as T  # noqa: PLC0415 - the trainer's entry point (needs the training stack)

    from halo.trainers.distillation.pass_distillation import check_native_reasoning_labels  # noqa: PLC0415

    audit_out = rc.check_output_file(a.audit_out)  # inside $H/op1 (resolved), never through a symlink
    state = install(T, check_native_reasoning_labels, a.expected_rows, audit_out)
    sys.argv = [T.__file__, *argv[cut + 1 :], "--verify_labels=true", "--check_labels_only=true"]
    T.main()
    if "doc" not in state:
        raise SystemExit("op1 mask audit FAILED: the trainer never ran its label check")
    print(f"op1 mask audit PASSED: {state['doc']['rows']} rows", flush=True)


if __name__ == "__main__":
    main()
