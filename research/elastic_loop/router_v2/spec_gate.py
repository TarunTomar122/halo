#!/usr/bin/env python3
"""Router v2, option A's cal gate, GPU half: teacher-forced agreement of p1 / p2 with stock Mini, and target timings.

One model load (the harness's ``load_checkpoint`` + ``GpuDepthWeightBank``: pristine, p2 and p1 merged weights on the
GPU), then:

a. Teacher forcing (``teacher_forced.npz``). For each cal item and each config
     stock3 = pristine weights at 3 passes, p2 = p2 merged at 2 passes, p1 = p1 merged at 1 pass
   ONE forward over ``prompt_token_ids + y[:-1]`` (y = the record's ``generated_token_ids``, stock Mini's greedy
   continuation) through the harness's own prefill path (``Runner.stock_forward`` on a fresh cache), keeping the
   logits of the last T = len(y) positions: the logit at position len(prompt) - 1 + t predicts y_t. Per position:
   argmax (int32), top1 - top2 log-prob margin (float16), entropy in nats (float16), agree = argmax == y_t. Items
   run item-major (3 bank switches per item), so a time budget stops with every config complete on the same items.
b. Timings (``timings.json``), CUDA-synchronized, median of >= 7 repeats after warm-up, at context lengths ~256 /
   1536 / 3000 built from the longest cal prompt + continuation: per config the single-token decode step on a KV
   cache; the stock3 verify forward of width w appended to the cache and rolled back (cache crop, the self-spec
   decoder's rollback; re-prefill fallback when the cache cannot crop); catch-up prefill of n tokens under each
   config; the bank switch in each direction; plus a rollback parity check (a decode step after all the crops equals
   the same step taken right after the prefill).

Never prints item text: counts, ids and rates only. Adapters are checked against their sha256 pins before use.

    python research/elastic_loop/router_v2/spec_gate.py --records cal_a1_mini3.jsonl --arm mini:3 --out OUT \
        --p1 DIR --p2 DIR [--max_items 4] [--skip_timing | --timing_only] [--time_budget_min 50]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (HERE, ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cal_records as CR  # noqa: E402

CONFIGS = {"stock3": 3, "p2": 2, "p1": 1}  # name -> depth (GpuDepthWeightBank.DEPTH_SETS: 3 pristine, 2 p2, 1 p1)
# ~/elastic-loop-weights/README.md (each equals the digest pinned on the cluster)
ADAPTER_PINS = {
    "p1": {
        "adapter_model.safetensors": "2539d15f77e6a4b2424d2cdb32bfb6d77a3a005e06cb614f7429fb61a68637cd",
        "adapter_config.json": "d49d1c1c933806a9fed62833d006b195d4c183e54317a105417c53bab090915f",
    },
    "p2": {
        "adapter_model.safetensors": "7de52b568501d139351fc2c2611029186bac4f0a1ff4e7ff4a81f9903f3a99ff",
        "adapter_config.json": "c9e1983ed90382dfdb2d7da10f09be51be47231858f9779378450fa9c01778f8",
    },
}
# The published p1 (https://huggingface.co/tarat122/inkling-selfspec-p1-draft): the same adapter_model.safetensors; its
# adapter_config.json differs only in base_model_name_or_path (the Hub id thinkingmachines/Inkling-2-Mini instead of
# the training site's local snapshot path) and revision (the pinned Mini revision instead of null).
PUBLISHED_CONFIG_PINS = {"p1": "27dc296ba1e41f5b94e3f06f169b2d090b31eeeb170001cafa76ec745cd0d05f"}
CONTEXTS = (256, 1536, 3000)
VERIFY_WIDTHS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16)
CATCHUP_N = (4, 8, 16, 32, 64)
SWITCH_PAIRS = ((3, 1), (3, 2), (2, 1))
STAT_CHUNK = 512  # rows of [T, V] logits turned into stats at a time
NPZ_VERSION = 1


def log(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def check_adapter(name: str, adir: str) -> dict:
    got = {}
    for f, want in ADAPTER_PINS[name].items():
        p = Path(adir) / f
        if not p.is_file():
            raise SystemExit(f"FAILED: adapter {name}: {p} is missing")
        got[f] = sha256_file(p)
        accepted = {want}
        if f == "adapter_config.json" and name in PUBLISHED_CONFIG_PINS:
            accepted.add(PUBLISHED_CONFIG_PINS[name])
        if got[f] not in accepted:
            pins = " or ".join(sorted(accepted))
            raise SystemExit(f"FAILED: adapter {name}: {f} has sha256 {got[f]}, pinned {pins}")
    return got


# ------------------------------------------------------------------------------------------- teacher forcing (pure)
def tf_stats(logits, y, chunk: int = STAT_CHUNK) -> dict:
    """Per-row stats of ``logits`` [T, V] (any float dtype) against targets ``y`` [T]: numpy argmax int32, margin
    float16 (top1 - top2 log-prob = logit gap), entropy float16 (nats, fp32 math), agree bool, and the count of rows
    holding a non-finite value."""
    import torch  # noqa: PLC0415

    T = logits.shape[0]
    y = torch.as_tensor(y, device=logits.device, dtype=torch.long)
    if y.shape != (T,):
        raise ValueError(f"targets {tuple(y.shape)} vs logits rows {T}")
    am, mg, en, nf = [], [], [], 0
    for s in range(0, T, chunk):
        x = logits[s : s + chunk].float()
        finite = torch.isfinite(x).all(dim=-1)
        nf += int((~finite).sum())
        top = torch.topk(x, 2, dim=-1)
        am.append(top.indices[:, 0].to(torch.int32).cpu())
        mg.append((top.values[:, 0] - top.values[:, 1]).cpu())
        lp = torch.log_softmax(x, dim=-1)
        en.append((-(lp.exp() * lp).sum(-1)).cpu())
    argmax = torch.cat(am).numpy().astype(np.int32)
    return {
        "argmax": argmax,
        "margin": torch.cat(mg).numpy().astype(np.float16),
        "entropy": torch.cat(en).numpy().astype(np.float16),
        "agree": argmax == y.cpu().numpy(),
        "nonfinite_rows": nf,
    }


def teacher_force_item(forward_last, prompt: list[int], y: list[int]) -> dict:
    """``forward_last(ids, k)`` returns the logits [k, V] of the last k positions of ``ids``. One forward over
    ``prompt + y[:-1]``; the logit at position len(prompt) - 1 + t predicts y_t, i.e. the last len(y) rows."""
    if not prompt or not y:
        raise ValueError("empty prompt or continuation")
    ids = list(prompt) + list(y[:-1])
    T = len(y)
    logits = forward_last(ids, T)
    if tuple(logits.shape[:1]) != (T,):
        raise RuntimeError(f"forward returned {tuple(logits.shape)} for {T} targets")
    return tf_stats(logits, y)


def build_npz(rows: list[dict], results: dict[str, list[dict]]) -> dict[str, np.ndarray]:
    """The arrays of teacher_forced.npz from the record rows (in order) and each config's per-item stats."""
    n = len(rows)
    for cfg, res in results.items():
        if len(res) != n:
            raise ValueError(f"{cfg}: {len(res)} items, rows {n}")
    y_len = np.array([len(r["generated_token_ids"]) for r in rows], dtype=np.int64)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(y_len, out=offsets[1:])
    out = {
        "npz_version": np.array(NPZ_VERSION, dtype=np.int64),
        "ids": np.array([str(r["id"]) for r in rows], dtype=str),
        "domain": np.array([str(r["domain"]) for r in rows], dtype=str),
        "family": np.array([CR.family(str(r["domain"])) for r in rows], dtype=str),
        "correct": np.array([bool(r.get("correct")) for r in rows], dtype=bool),
        "truncated": np.array([bool(r.get("truncated")) for r in rows], dtype=bool),
        "offsets": offsets,
        "prompt_len": np.array([len(r["prompt_token_ids"]) for r in rows], dtype=np.int64),
        "y_len": y_len,
        "y": np.concatenate([np.asarray(r["generated_token_ids"], dtype=np.int32) for r in rows])
        if n else np.zeros(0, np.int32),
        "stock_total_sec": np.array([float(r["total_sec"]) for r in rows], dtype=np.float64),
        "stock_decode_sec": np.array([float(r["decode_sec"]) for r in rows], dtype=np.float64),
        "stock_prefill_sec": np.array([float(r["prefill_sec"]) for r in rows], dtype=np.float64),
    }
    for cfg, res in results.items():
        for k, dt in (("argmax", np.int32), ("margin", np.float16), ("entropy", np.float16), ("agree", bool)):
            arr = np.concatenate([np.asarray(s[k], dtype=dt) for s in res]) if n else np.zeros(0, dt)
            if arr.shape != (int(offsets[-1]),):
                raise ValueError(f"{cfg}_{k}: {arr.shape} vs {int(offsets[-1])} positions")
            out[f"{cfg}_{k}"] = arr
        out[f"{cfg}_nonfinite_rows"] = np.array([s["nonfinite_rows"] for s in res], dtype=np.int64)
    return out


def summarize(npz: dict[str, np.ndarray], configs) -> dict:
    """Agreement rates per config, overall and per family (positions pooled), and mean per-item agreement."""
    fam = npz["family"]
    off = npz["offsets"]
    per_pos_fam = np.repeat(fam, npz["y_len"]) if len(fam) else np.zeros(0, str)
    out = {"items": int(len(fam)), "positions": int(off[-1]), "configs": {}}
    for cfg in configs:
        a = npz[f"{cfg}_agree"]
        item_rates = [float(a[off[i] : off[i + 1]].mean()) for i in range(len(fam)) if off[i + 1] > off[i]]
        out["configs"][cfg] = {
            "agree": float(a.mean()) if a.size else None,
            "agree_item_mean": float(np.mean(item_rates)) if item_rates else None,
            "nonfinite_rows": int(npz[f"{cfg}_nonfinite_rows"].sum()),
            "by_family": {str(f): {"items": int((fam == f).sum()), "positions": int((per_pos_fam == f).sum()),
                                   "agree": float(a[per_pos_fam == f].mean())}
                          for f in sorted(set(fam.tolist()))},  # fmt: skip
        }
    return out


def write_npz(path: Path, arrays: dict[str, np.ndarray]) -> str:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return sha256_file(path)


# --------------------------------------------------------------------------------------------------------- GPU side
class Gate:
    """The resident model, its Runner and its depth bank."""

    def __init__(self, args):
        import inkling2_elastic_eval as EV  # noqa: PLC0415 - imports competition.*, needs the repo on sys.path
        import torch  # noqa: PLC0415

        self.torch, self.EV, self.args = torch, EV, args
        if not torch.cuda.is_available():
            raise SystemExit("FAILED: spec_gate needs a GPU")
        path = EV.mini_path()
        self.model, linfo, secs = EV.load_checkpoint(path, args.experts)
        log(f"loaded Mini from {path} in {secs:.0f}s")
        self.bank = EV.GpuDepthWeightBank.build(self.model, args.p2, args.p1)
        self.R = EV._spec().Runner(self.model)
        self.spec = EV._spec()
        self.info = {"mini_path": path, "load_s": round(secs, 1), "bank": self.bank.report(),
                     "experts": self.model.config.text_config._experts_implementation}  # fmt: skip
        self.switch(3)
        eq = self.bank.live_equals("pristine")
        if not eq["equal"]:
            raise SystemExit(f"FAILED: live weights are not pristine after the bank build: {eq}")

    def sync(self) -> None:
        self.torch.cuda.synchronize()

    def switch(self, depth: int) -> None:
        self.bank.switch_to(depth)
        if self.R.passes != depth:
            raise RuntimeError(f"switch_to({depth}) left loop_num_passes={self.R.passes}")

    def new_cache(self):
        from transformers import DynamicCache  # noqa: PLC0415

        return DynamicCache(config=self.R.cfg)

    def forward(self, ids, cache, last=None):
        t = self.torch.tensor([list(ids)], device=self.R.embed_device)
        return self.R.stock_forward(t, cache, last=last)

    def forward_last(self, ids, k):
        with self.torch.inference_mode():
            return self.forward(ids, self.new_cache(), last=k)

    def warm(self) -> None:
        with self.torch.inference_mode():
            for d in CONFIGS.values():
                self.switch(d)
                c = self.new_cache()
                self.forward(list(range(100, 140)), c, last=1)
                self.forward([7], c, last=1)
        self.switch(3)
        self.sync()


def run_teacher_forcing(g: Gate, rows: list[dict], out: Path, budget_min: float | None) -> dict:
    results = {c: [] for c in CONFIGS}
    t0 = time.time()
    done = []
    for i, r in enumerate(rows):
        if budget_min is not None and (time.time() - t0) / 60 > budget_min:
            log(f"teacher forcing: time budget {budget_min} min reached after {len(done)} items; stopping")
            break
        for cfg, depth in CONFIGS.items():
            g.switch(depth)
            results[cfg].append(teacher_force_item(g.forward_last, r["prompt_token_ids"], r["generated_token_ids"]))
        done.append(r)
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            rates = {c: float(np.mean(np.concatenate([s["agree"] for s in res]))) for c, res in results.items()}
            log(f"teacher forcing {i + 1}/{len(rows)} items, {time.time() - t0:.0f}s, agree "
                + " ".join(f"{c}={v:.4f}" for c, v in rates.items()))  # fmt: skip
    g.switch(3)
    arrays = build_npz(done, results)
    sha = write_npz(out / "teacher_forced.npz", arrays)
    summary = summarize(arrays, CONFIGS)
    summary.update(npz_sha256=sha, seconds=round(time.time() - t0, 1), complete=len(done) == len(rows),
                   ids_requested=len(rows))  # fmt: skip
    for cfg, s in summary["configs"].items():
        if not summary["items"]:
            log(f"agree {cfg}: no item completed")
            continue
        fams = " ".join(f"{f}={v['agree']:.4f}" for f, v in s["by_family"].items())
        log(f"agree {cfg}: {s['agree']:.4f} overall (item mean {s['agree_item_mean']:.4f}); {fams}")
        if s["nonfinite_rows"]:
            log(f"WARNING {cfg}: {s['nonfinite_rows']} positions with non-finite logits")
    return summary


def _med(xs):
    return statistics.median(xs) if xs else None


def _timed(g: Gate, fn):
    g.sync()
    t = time.perf_counter()
    r = fn()
    g.sync()
    return time.perf_counter() - t, r


class Rollback:
    """Append-then-discard on one prefilled cache: crop (recording layers, as the self-spec decoder) or, when the
    cache cannot crop, re-prefill the context."""

    def __init__(self, g: Gate, ctx: list[int]):
        self.g, self.ctx = g, ctx
        self.mode = "crop"
        self.prefill_s = []
        self.reset()

    def reset(self):
        self.cache = self.g.new_cache()
        dt, _ = _timed(self.g, lambda: self.g.forward(self.ctx, self.cache, last=1))
        self.prefill_s.append(dt)
        if self.mode == "crop":
            self.g.spec.activate_recording(self.cache.layers)

    def seq(self) -> int:
        return int(self.cache.get_seq_length())

    def discard(self, n: int) -> float:
        if self.mode == "crop":
            try:
                dt, _ = _timed(self.g, lambda: self.g.spec.crop_layers(self.cache.layers, n))
                if self.seq() == len(self.ctx):
                    return dt
                log(f"crop left {self.seq()} tokens, expected {len(self.ctx)}: falling back to re-prefill")
            except Exception as e:  # noqa: BLE001
                log(f"crop failed ({type(e).__name__}: {str(e)[:120]}): falling back to re-prefill")
            self.mode = "reprefill"
        self.reset()
        return float("nan")


def run_timing(g: Gate, rows: list[dict], reps: int, warmup: int) -> dict:
    torch = g.torch
    src = max(rows, key=lambda r: (len(r["prompt_token_ids"]) + len(r["generated_token_ids"]), r["id"]))
    seq = list(src["prompt_token_ids"]) + list(src["generated_token_ids"])
    need = max(CONTEXTS) + max(max(VERIFY_WIDTHS), max(CATCHUP_N)) + warmup + reps + 1
    log(f"timing: context source id {src['id']} ({len(seq)} tokens; {need} needed)")
    if len(seq) < need:  # extend by repeating the continuation: timing only depends on the token count
        seq = seq + list(src["generated_token_ids"]) * (need // max(1, len(src["generated_token_ids"])) + 1)
    res: dict = {"source_id": src["id"], "source_tokens": len(src["prompt_token_ids"]) + len(src["generated_token_ids"]),
                 "reps": reps, "warmup": warmup, "contexts": {}}  # fmt: skip
    with torch.inference_mode():
        for L in CONTEXTS:
            ctx, nxt = seq[:L], seq[L:]
            per: dict = {}
            for cfg, depth in CONFIGS.items():
                g.switch(depth)
                rb = Rollback(g, ctx)
                c: dict = {"cache_layers": len(rb.cache.layers)}
                ref = None
                if cfg == "stock3":  # rollback parity: the same step before and after every crop below
                    ref = g.forward(nxt[:1], rb.cache, last=1)[-1].float().cpu()
                    rb.discard(1)
                # catch-up prefill of n tokens (and, for stock3, the verify forward of width w: all w logits)
                widths = [("catchup", n) for n in CATCHUP_N] + (
                    [("verify", w) for w in VERIFY_WIDTHS] if cfg == "stock3" else [])
                for kind, n in widths:
                    toks = nxt[:n]
                    fwd, crop = [], []
                    for k in range(warmup + reps):
                        last = None if kind == "verify" else 1
                        dt, lg = _timed(g, lambda toks=toks, last=last, rb=rb: g.forward(toks, rb.cache, last=last))
                        if kind == "verify" and lg.shape[0] != n:
                            raise RuntimeError(f"verify width {n} returned {tuple(lg.shape)} logits")
                        del lg
                        dc = rb.discard(n)
                        if k >= warmup:
                            fwd.append(dt)
                            crop.append(dc)
                    c.setdefault(kind, {})[str(n)] = {"median_s": _med(fwd), "samples_s": fwd,
                                                      "rollback_median_s": _med([x for x in crop if x == x]),
                                                      "rollback_samples_s": crop}  # fmt: skip
                if ref is not None:
                    after = g.forward(nxt[:1], rb.cache, last=1)[-1].float().cpu()
                    c["rollback_parity_max_abs_diff"] = float((after - ref).abs().max())
                    c["rollback_parity_argmax_equal"] = bool(int(after.argmax()) == int(ref.argmax()))
                    rb.discard(1)
                c["rollback_mode"] = rb.mode
                c["prefill_ctx_s"] = {"median_s": _med(rb.prefill_s), "samples_s": rb.prefill_s}
                # single-token decode steps on the cache (it grows by one per step, as in decoding)
                steps = []
                for k in range(warmup + reps):
                    dt, _ = _timed(g, lambda k=k, nxt=nxt, rb=rb: g.forward(nxt[k : k + 1], rb.cache, last=1))
                    if k >= warmup:
                        steps.append(dt)
                c["decode_step"] = {"median_s": _med(steps), "samples_s": steps}
                per[cfg] = c
                rb.cache = None  # free this config's KV cache before the next
                torch.cuda.empty_cache()
                log(f"timing L={L} {cfg}: decode {c['decode_step']['median_s'] * 1e3:.1f} ms"
                    + (f", verify w4 {c['verify']['4']['median_s'] * 1e3:.1f} ms, parity "
                       f"{c['rollback_parity_max_abs_diff']:.3g} ({c['rollback_mode']})" if cfg == "stock3" else ""))  # fmt: skip
            res["contexts"][str(L)] = per
        # bank switches, each direction (weights + loop_num_passes), synchronized
        sw = {}
        for a, b in SWITCH_PAIRS:
            ab, ba = [], []
            for k in range(warmup + reps):
                g.switch(a)
                d1, _ = _timed(g, lambda b=b: g.switch(b))
                d2, _ = _timed(g, lambda a=a: g.switch(a))
                if k >= warmup:
                    ab.append(d1)
                    ba.append(d2)
            sw[f"{a}->{b}"] = {"median_s": _med(ab), "samples_s": ab}
            sw[f"{b}->{a}"] = {"median_s": _med(ba), "samples_s": ba}
        res["bank_switch"] = sw
        g.switch(3)
        log("bank switch medians (ms): " + " ".join(f"{k}={v['median_s'] * 1e3:.2f}" for k, v in sw.items()))
    return res


def env_info(g: Gate | None) -> dict:
    import torch  # noqa: PLC0415

    info = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "inkling_rev": os.environ.get("INKLING_REV")}  # fmt: skip
    try:
        import transformers  # noqa: PLC0415

        info["transformers"] = transformers.__version__
    except Exception:  # noqa: BLE001
        pass
    if g is not None:
        info.update(experts=g.info["experts"], load_s=g.info["load_s"], mini_path=g.info["mini_path"],
                    bank_total_gib=round(g.info["bank"]["total_gib"], 3))  # fmt: skip
    return info


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", nargs="+", required=True, help="records file(s) or glob(s); deduped per (arm, id)")
    p.add_argument("--arm", default="mini:3")
    p.add_argument("--out", required=True)
    p.add_argument("--p1", default=os.path.expanduser("~/elastic-loop-weights/loop1_p1r64_v2_anneal"))
    p.add_argument("--p2", default=os.path.expanduser("~/elastic-loop-weights/loop2_p2r32_v2_g20"))
    p.add_argument("--experts", default="grouped_mm")
    p.add_argument("--max_items", type=int, default=None, help="first N items only (smoke)")
    p.add_argument("--expect", type=int, default=None, help="refuse unless the records hold exactly N ids")
    p.add_argument("--time_budget_min", type=float, default=None, help="teacher forcing starts no item after this")
    p.add_argument("--reps", type=int, default=9)
    p.add_argument("--warmup", type=int, default=3)
    g_ = p.add_mutually_exclusive_group()
    g_.add_argument("--skip_timing", action="store_true")
    g_.add_argument("--timing_only", action="store_true")
    a = p.parse_args(argv)
    if a.reps < 7:
        raise SystemExit("FAILED: --reps must be >= 7")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = CR.merge_records(a.records, a.arm)
    if a.expect is not None and len(rows) != a.expect:
        raise SystemExit(f"FAILED: {len(rows)} ids of {a.arm} in the records, expected {a.expect}")
    n_all = len(rows)
    if a.max_items is not None:
        rows = rows[: a.max_items]
    if not rows:
        raise SystemExit("FAILED: no records selected")
    log(f"{n_all} ids of {a.arm}; using {len(rows)}")
    adapters = {"p1": check_adapter("p1", a.p1), "p2": check_adapter("p2", a.p2)}
    log("adapters match their sha256 pins")
    t0 = time.time()
    g = Gate(a)
    g.warm()
    meta = {"args": dict(vars(a)), "env": env_info(g), "adapters": adapters,
            "configs": CONFIGS, "records_ids": n_all, "items": len(rows)}  # fmt: skip
    rc = 0
    if not a.timing_only:
        meta["teacher_forcing"] = run_teacher_forcing(g, rows, out, a.time_budget_min)
        (out / "summary.json").write_text(json.dumps(meta, indent=1) + "\n")
        if not meta["teacher_forcing"]["complete"]:
            rc = 3
    if not a.skip_timing:
        t = run_timing(g, rows, a.reps, a.warmup)
        timings = {"env": env_info(g), "adapters": adapters, "context_lengths": list(CONTEXTS),
                   "verify_widths": list(VERIFY_WIDTHS), "catchup_n": list(CATCHUP_N), **t}  # fmt: skip
        (out / "timings.json").write_text(json.dumps(timings, indent=1) + "\n")
        meta["timing_written"] = True
    meta["wall_s"] = round(time.time() - t0, 1)
    (out / "summary.json").write_text(json.dumps(meta, indent=1) + "\n")
    log(f"done in {meta['wall_s']}s (exit {rc})")
    return rc


if __name__ == "__main__":
    sys.exit(main())
