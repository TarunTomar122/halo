#!/usr/bin/env python
"""v4 mask audit, REQUIRED before training: OP1's audit (op1/mask_audit.py ``install``: the trainer's own startup path
with ``--check_labels_only=true``, the run's tokenizer, row processor and collator, no model load, its label check
widened to EVERY row of both splits, each row checked by ``check_native_reasoning_labels`` and
``op1_checks.mask_report_problems``) with v4's output path (OP1's main writes only inside $H/op1), and the collator's
supervised-token counts summed by ``v4_source`` x ``v4_family`` where the processed rows still carry them. Any failing
row aborts (exit 1).

  python research/elastic_loop/v4/mask_audit_v4.py --expected_rows N --audit_out /outputs/train/mask_audit.json -- \\
      $PRIVATE_TRAIN_CONFIG --model_name_or_path=$SNAP --seed=42 --max_length=2048 --output_dir=$AUDIT_DIR
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import v4_common as V  # noqa: E402 - sets sys.path

import mask_audit as MA  # noqa: E402 - OP1's audit


def with_sources(check):
    """The trainer's label check, then the per-row supervised counts summed by source x family."""

    def run(rows, collator, tokenizer, **kw):
        report = check(rows, collator, tokenizer, **kw)
        agg: dict = {}
        for row, e in zip(rows, report.get("rows", [])):
            key = f"{row.get('v4_source', '?')}|{row.get('v4_family', '?')}" if isinstance(row, dict) else "?|?"
            s = agg.setdefault(key, {"rows": 0, "supervised": 0, "tokens": 0})
            s["rows"] += 1
            s["supervised"] += int(e.get("supervised", 0))
            s["tokens"] += int(e.get("tokens", 0))
        report["v4_supervised_by_source_family"] = dict(sorted(agg.items()))
        return report

    return run


def main() -> None:
    argv = sys.argv[1:]
    V.need("--" in argv, "usage: mask_audit_v4.py --expected_rows N --audit_out PATH -- <trainer config and overrides>")
    cut = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--expected_rows", type=int, required=True)
    p.add_argument("--audit_out", required=True)
    a = p.parse_args(argv[:cut])
    out = Path(a.audit_out)
    V.need(not os.path.lexists(out), f"{out} exists: one audit per attempt")
    V.need(not V.private_output_problems(out) and not V.private_output_problems(out.parent), f"refused {out}")
    sys.path.insert(0, str(V.ROOT / "scripts" / "training" / "distillation"))
    import inkling2_pass_distill as T  # noqa: PLC0415 - the trainer's entry point (needs the training stack)

    from halo.trainers.distillation.pass_distillation import check_native_reasoning_labels  # noqa: PLC0415

    state = MA.install(T, with_sources(check_native_reasoning_labels), a.expected_rows, out)
    sys.argv = [T.__file__, *argv[cut + 1 :], "--verify_labels=true", "--check_labels_only=true"]
    T.main()
    V.need("doc" in state, "the trainer never ran its label check")
    print(f"v4 mask audit PASSED: {state['doc']['rows']} rows", flush=True)


if __name__ == "__main__":
    main()
