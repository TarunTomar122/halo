#!/usr/bin/env python3
"""Router v4 offline gate, GPU half: teacher-forced agreement of p1 (old draft) AND p1acc (new draft) with stock Mini's
serial token on the 180 cal-A stock trajectories (router_v2/spec_gate.py's method, reused).

One model load, one bank: pristine targets (the 120 attention modules both drafts adapt), p1 merged and p1acc merged
(``GpuDepthWeightBank.add``: PEFT merge, snapshot, pristine restored byte for byte). Per item, item-major:
  stock3 = pristine at 3 passes (the sanity column), p1 = p1 merged at 1 pass, p1acc = p1acc merged at 1 pass,
each ONE forward over ``prompt + y[:-1]`` through the harness's prefill path (``spec_gate.teacher_force_item``),
keeping per position the argmax, the top1 - top2 margin, the entropy and agree = argmax == y_t. Writes
``teacher_forced.npz`` (spec_gate's schema with configs stock3 / p1 / p1acc) and ``tf_summary.json``. Timings are not
re-measured: p1acc merges the same 120 modules as p1, so the per-forward costs are p1's (recipe_v4.yaml sim.timings).

Never prints item text. Adapters are checked against their sha256 pins before use (p1: spec_gate's ADAPTER_PINS;
p1acc: the training job's final_adapter.json digests, which must differ from p1's).

    python research/elastic_loop/v4/gate_tf.py --records /inputs/cal_a1_mini3.jsonl --p1 DIR --p1acc DIR \\
        --p1acc_sha SHA --p1acc_config_sha SHA --out /outputs/gate [--max_items 4] [--time_budget_min 90]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import v4_common as V  # noqa: E402 - sets sys.path

import cal_records as CR  # noqa: E402
import spec_gate as SG  # noqa: E402

CONFIGS = {"stock3": ("pristine", 3), "p1": ("p1", 1), "p1acc": ("p1acc", 1)}  # name -> (bank set, passes)


def log(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def check_p1acc(adir: str, weights_sha: str, config_sha: str) -> dict:
    got = {}
    for f, want in (("adapter_model.safetensors", weights_sha), ("adapter_config.json", config_sha)):
        p = Path(adir) / f
        V.need(p.is_file() and not p.is_symlink(), f"p1acc: {p} is missing or a symlink")
        got[f] = SG.sha256_file(p)
        V.need(got[f] == want, f"p1acc: {f} has sha256 {got[f]}, pinned {want}")
    V.need(weights_sha != SG.ADAPTER_PINS["p1"]["adapter_model.safetensors"], "p1acc's weights are p1's")
    return got


def load_rows(path: str, max_items: int | None) -> list[dict]:
    V.pinned_bytes(path, V.RECIPE["data"]["cal_records_sha256"], "the cal-A stock records")
    rows = CR.merge_records([path], "mini:3")
    V.need(len(rows) == V.RECIPE["data"]["cal_records_n"], f"{len(rows)} cal ids, not {V.RECIPE['data']['cal_records_n']}")
    return rows[:max_items] if max_items else rows


class V4Gate:
    """The resident model, its Runner and a bank holding pristine, p1 and p1acc."""

    def __init__(self, p1: str, p1acc: str, experts: str):
        import inkling2_elastic_eval as EV  # noqa: PLC0415
        import torch  # noqa: PLC0415

        from halo.trainers.distillation.pass_distillation import text_tower_manifest  # noqa: PLC0415

        V.need(torch.cuda.is_available(), "the v4 gate needs a GPU")
        self.torch, self.EV = torch, EV
        path = EV.mini_path()
        self.model, _, secs = EV.load_checkpoint(path, experts)
        log(f"loaded Mini from {path} in {secs:.0f}s")
        m1, _ = text_tower_manifest(self.model, 1)
        self.bank = EV.GpuDepthWeightBank(self.model, [f"{m}.weight" for m in m1])
        self.bank.add("p1", p1, expect_modules=m1)
        self.bank.add("p1acc", p1acc, expect_modules=m1)
        self.R = EV._spec().Runner(self.model)
        self.info = {"mini_path": path, "load_s": round(secs, 1), "modules": len(m1), "bank": self.bank.report()}
        self.switch("stock3")

    def switch(self, cfg: str) -> None:
        name, depth = CONFIGS[cfg]
        self.bank.use(name)
        self.EV._set_loop_passes(self.bank._configs, depth)
        if self.R.passes != depth or self.bank.current != name:
            raise RuntimeError(f"switch({cfg}) left {self.bank.current} at {self.R.passes} passes")

    def forward_last(self, ids, k):
        from transformers import DynamicCache  # noqa: PLC0415

        with self.torch.inference_mode():
            t = self.torch.tensor([list(ids)], device=self.R.embed_device)
            return self.R.stock_forward(t, DynamicCache(config=self.R.cfg), last=k)


def run(g, rows: list[dict], budget_min: float | None) -> tuple[list[dict], dict]:
    results = {c: [] for c in CONFIGS}
    done, t0 = [], time.time()
    for i, r in enumerate(rows):
        if budget_min is not None and (time.time() - t0) / 60 > budget_min:
            log(f"time budget {budget_min} min reached after {len(done)} items; stopping")
            break
        for cfg in CONFIGS:
            g.switch(cfg)
            results[cfg].append(SG.teacher_force_item(g.forward_last, r["prompt_token_ids"], r["generated_token_ids"]))
        done.append(r)
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            rates = {c: float(np.mean(np.concatenate([s["agree"] for s in res]))) for c, res in results.items()}
            log(f"{i + 1}/{len(rows)} items, {time.time() - t0:.0f}s, agree "
                + " ".join(f"{c}={v:.4f}" for c, v in rates.items()))  # fmt: skip
    g.switch("stock3")
    return done, results


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", required=True)
    p.add_argument("--p1", required=True)
    p.add_argument("--p1acc", required=True)
    p.add_argument("--p1acc_sha", required=True)
    p.add_argument("--p1acc_config_sha", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--experts", default="grouped_mm")
    p.add_argument("--max_items", type=int, default=None, help="first N items only (smoke; never a gate)")
    p.add_argument("--time_budget_min", type=float, default=None)
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(a.records, a.max_items)
    adapters = {"p1": SG.check_adapter("p1", a.p1), "p1acc": check_p1acc(a.p1acc, a.p1acc_sha, a.p1acc_config_sha)}
    log(f"{len(rows)} cal items; adapters match their pins")
    t0 = time.time()
    g = V4Gate(a.p1, a.p1acc, a.experts)
    done, results = run(g, rows, a.time_budget_min)
    arrays = SG.build_npz(done, results)
    sha = SG.write_npz(out / "teacher_forced.npz", arrays)
    summary = SG.summarize(arrays, CONFIGS)
    summary.update(npz_sha256=sha, complete=len(done) == len(rows), ids_requested=len(rows), smoke=bool(a.max_items),
                   adapters=adapters, env=SG.env_info(None), bank=g.info, wall_s=round(time.time() - t0, 1))  # fmt: skip
    (out / "tf_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for cfg, s in summary["configs"].items():
        log(f"agree {cfg}: {s['agree']:.4f}; " + " ".join(f"{f}={v['agree']:.4f}" for f, v in s["by_family"].items()))
    log(f"teacher_forced.npz sha256 {sha}")
    return 0 if summary["complete"] else 3


if __name__ == "__main__":
    sys.exit(main())
