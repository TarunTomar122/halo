#!/usr/bin/env python
"""Exact-literal Python output prediction for Inkling-2-Mini at any loop-pass count, with or without reasoning.

Datasets (``--data``, rows with ``id``, ``prompt``, ``answer`` = the gold value's Python literal, ``family``):
  * a Silent-PyExec split from ``scripts/before_training/generate_silent_pyexec.py`` (``pilot_32_a.jsonl``,
    ``pilot_32_b.jsonl``, ``val_256.jsonl``, ``sealed_judge_256.jsonl``): per-family breakdown A/B/C/D
  * CRUXEval-O from ``scripts/before_training/prepare_cruxeval.py`` (``cruxeval_o.jsonl``, 800 functions): breakdown
    by the gold value's type

Arms (``--arms direct:1,direct:3,direct:5,cot:3``), prompts and template handling are those of
``inkling2_silent_sql.py`` (imported from beside this file, with its hook-free model loading through
``inkling2_self_spec.Runner``): ``direct`` renders the prompt at ``--direct_effort`` (default ``none``, the level the
Play A SFT rows carry) and prefills ``<|message_model|><|content_text|>``; ``cot`` renders at ``--cot_effort``
(default ``high``) with nothing prefilled and takes the answer from the final text message only. ``--adapter_dir``
(Play A's LoRA) is merged into the base weights (``--adapter_mode peft`` keeps it live; one device only).

Grading is ``competition.silent_pyexec.grade_pyexec``: fences / ``Answer:`` prefixes stripped, ``ast.literal_eval``,
exact type-and-value equality (``True != 1``). Per arm: strict accuracy, parseable rate, truncation rate (no stop
token within the budget), accuracy among parseable answers, per-group accuracy, mean thinking / final tokens, mean and
p95 latency, and verified solves per GPU-minute (correct / (sum of per-item GPU seconds x GPUs / 60)). Pairs of arms
get exact McNemar tests on the same items.

Batching (``--batch_size N``, default 1): greedy decoding of N prompts at once, left-padded, with a 2-D attention mask
and per-row position ids through the stock forward (one device) or the hook-free segment pipeline (several). The
release's masks take padding (causal / sliding masks from the 2-D mask; the recurrent ``conv_mask`` zeroes pad
positions before every short convolution), relative-position distances only depend on index differences, and the
log-scaled norms read the per-row positions. Before the first arm, ``--batch_check K`` items are decoded both ways;
if more than ``--batch_mismatch_tol`` of them differ in their first ``--batch_check_tokens`` tokens the run falls back
to batch 1 and logs why. Per-item ``latency_s`` is the time from its batch's start until the item emitted its stop
token; ``gpu_s`` is the batch's wall time split evenly over its rows (what the solves/GPU-min figure uses). At batch 1
the two are the item's own wall time.

  python scripts/benchmarks/inkling2_silent_pyexec.py check_template --data ~/halo-inkling/data/silent_pyexec/pilot_32_a.jsonl
  python scripts/benchmarks/inkling2_silent_pyexec.py eval --data .../pilot_32_a.jsonl \\
      --arms direct:1,direct:3,direct:5,cot:3 --batch_size 8 --out ~/halo-inkling/results/silent_pyexec/pilot_a_base
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import inkling2_silent_sql as SQL  # noqa: E402 - prompts, loading, greedy decoding, beside this file

from competition import silent_pyexec as PX  # noqa: E402

log = SQL.log


# --------------------------------------------------------------------------------------------------------------------
# data


def load_items(path: str, limit: int | None) -> list[dict]:
    with open(os.path.expanduser(path)) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if limit:
        rows = rows[:limit]
    for r in rows:
        for key in ("id", "prompt", "answer"):
            if key not in r:
                raise ValueError(f"{path}: rows need '{key}'")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: repeated id")
    return rows


def group_of(item: dict) -> str:
    return item.get("group") or item.get("family") or "all"


# --------------------------------------------------------------------------------------------------------------------
# batched greedy decoding


def batch_forward(R, ids: torch.Tensor, attn: torch.Tensor, pos: torch.Tensor, cache) -> torch.Tensor:
    """Last-position logits ``(B, V)`` of a left-padded batch at the config's pass count."""
    if not R.manual:
        out = R.model(
            input_ids=ids, attention_mask=attn, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=1
        )
        return out.logits[:, -1]
    spec = SQL._self_spec()
    M = spec.M
    passes = R.passes
    if len(cache.layers) == R.L:
        loop = cache.layers[R.ls : R.le]
        cache.layers += [copy.deepcopy(layer) for layer in loop * (passes - 1)]
    emb = R.embed(ids)
    attn, pos = attn.to(emb.device), pos.to(emb.device)
    kw = {"config": R.cfg, "inputs_embeds": emb, "attention_mask": attn, "cache": cache, "position_ids": pos}
    masks = {
        "full_attention": M.create_causal_mask(**kw),
        "sliding_attention": M.create_sliding_window_causal_mask(**kw),
        "linear_attention": M.create_recurrent_attention_mask(**kw),
    }
    rel = {
        "full_attention": M.get_relative_distance(emb, cache, is_sliding=False),
        "sliding_attention": M.get_relative_distance(emb, cache, is_sliding=True),
    }
    ctx = spec.Ctx(masks, rel, pos)
    with R.adapter_off():
        h_pre, B_pre = R.run_pre(emb, ctx, cache)
        npre = B_pre.shape[-2]
        h, B = R.run_pass1(h_pre, B_pre, ctx, cache)
        for p in range(1, passes):
            h, B = R.run_pass(p, h_pre, B_pre, h, R.tail(B, npre), ctx, cache)
        return R.head(*R.run_post(h, B, ctx, cache), emb.dtype, last=1)[:, -1]


def greedy_batch(R, batch: list[list[int]], max_new: int, stop: set[int], pad_id: int):
    """Greedy decoding of several prompts at once: ``([(tokens, done_s)], prefill_s, total_s)``. A row stops at its
    first stop token or at ``max_new`` tokens, exactly as ``inkling2_silent_sql.greedy`` does for one prompt."""
    dev = R.embed_device
    width = max(len(x) for x in batch)
    ids = torch.tensor([[pad_id] * (width - len(x)) + list(x) for x in batch], device=dev)
    attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch], device=dev)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache(config=R.cfg)
    sync = SQL._self_spec().sync_all
    sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        nxt = batch_forward(R, ids, attn, pos, cache).argmax(-1)
        toks = [[t] for t in nxt.tolist()]
        now = time.perf_counter() - t0
        t_prefill = now
        done_at = [now if (t[-1] in stop or max_new <= 1) else None for t in toks]
        while any(d is None for d in done_at):
            attn = torch.cat([attn, attn.new_ones(len(batch), 1)], dim=1)
            pos = pos[:, -1:] + 1
            nxt = batch_forward(R, nxt[:, None], attn, pos, cache).argmax(-1)
            step = nxt.tolist()
            now = time.perf_counter() - t0
            for b, t in enumerate(step):
                if done_at[b] is None:
                    toks[b].append(t)
                    if t in stop or len(toks[b]) >= max_new:
                        done_at[b] = now
    sync()
    total = time.perf_counter() - t0
    return [(toks[b], done_at[b]) for b in range(len(batch))], t_prefill, total


def batch_check(R, prompts: list[list[int]], batch_size: int, n_tokens: int, stop: set[int], pad_id: int) -> dict:
    """Tokens of ``prompts`` decoded one at a time and in batches of ``batch_size``; first divergence per item."""
    singles = [SQL.greedy(R, ids, n_tokens, stop)[0] for ids in prompts]
    batched = []
    for i in range(0, len(prompts), batch_size):
        rows, _, _ = greedy_batch(R, prompts[i : i + batch_size], n_tokens, stop, pad_id)
        batched += [t for t, _ in rows]
    first_diff = []
    for a, b in zip(singles, batched, strict=False):
        d = next((j for j, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
        if d is None and len(a) != len(b):
            d = min(len(a), len(b))
        first_diff.append(d)
    mism = [d for d in first_diff if d is not None]
    return {
        "items": len(prompts),
        "batch_size": batch_size,
        "tokens": n_tokens,
        "mismatched_items": len(mism),
        "first_divergence": first_diff,
    }


# --------------------------------------------------------------------------------------------------------------------
# summaries


def summarize(records: list[dict], n_gpus: int) -> dict:
    arms: dict[str, list[dict]] = {}
    for r in records:
        arms.setdefault(r["arm"], []).append(r)
    out = {"arms": {}, "paired": {}}
    for arm, rs in arms.items():
        n = len(rs)
        lat = [r["latency_s"] for r in rs]
        gpu_min = sum(r["gpu_s"] for r in rs) * n_gpus / 60
        correct = sum(r["correct"] for r in rs)
        parseable = sum(r["parseable"] for r in rs)
        groups: dict[str, list[bool]] = {}
        for r in rs:
            groups.setdefault(r["group"], []).append(r["correct"])
        out["arms"][arm] = {
            "n": n,
            "correct": correct,
            "acc": correct / n,
            "parseable_rate": parseable / n,
            "truncation_rate": sum(r["truncated"] for r in rs) / n,
            "acc_among_parseable": correct / parseable if parseable else None,
            "by_group": {g: {"n": len(v), "acc": sum(v) / len(v)} for g, v in sorted(groups.items())},
            "mean_thinking_tokens": statistics.mean(r["thinking_tokens"] for r in rs),
            "mean_final_tokens": statistics.mean(r["final_tokens"] for r in rs),
            "mean_generated_tokens": statistics.mean(r["generated_tokens"] for r in rs),
            "mean_latency_s": statistics.mean(lat),
            "p95_latency_s": SQL.p95(lat),
            "gpu_minutes": gpu_min,
            "verified_solves_per_gpu_minute": correct / gpu_min if gpu_min else None,
            "batch_sizes": sorted({r["batch_size"] for r in rs}),
            "status": dict(sorted({s: sum(r["status"] == s for r in rs) for s in {r["status"] for r in rs}}.items())),
        }
    names = sorted(arms)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            ra = {r["id"]: r["correct"] for r in arms[a]}
            rb = {r["id"]: r["correct"] for r in arms[b]}
            common = sorted(set(ra) & set(rb))
            only_a = sum(ra[k] and not rb[k] for k in common)
            only_b = sum(rb[k] and not ra[k] for k in common)
            out["paired"][f"{a} vs {b}"] = {
                "n": len(common),
                "only_first": only_a,
                "only_second": only_b,
                "acc_diff": (sum(ra[k] for k in common) - sum(rb[k] for k in common)) / max(1, len(common)),
                "mcnemar_p": SQL.mcnemar(only_a, only_b),
            }
    return out


def table(summary: dict) -> str:
    lines = [
        f"{'arm':10s} {'n':>4s} {'acc':>6s} {'parse':>6s} {'trunc':>6s} {'acc|p':>6s} {'think':>7s} "
        f"{'final':>6s} {'lat':>7s} {'p95':>7s} {'solves/GPU-min':>15s}"
    ]
    for arm, s in summary["arms"].items():
        lines.append(
            f"{arm:10s} {s['n']:4d} {s['acc']:6.3f} {s['parseable_rate']:6.3f} {s['truncation_rate']:6.3f} "
            f"{s['acc_among_parseable'] or 0:6.3f} {s['mean_thinking_tokens']:7.1f} {s['mean_final_tokens']:6.1f} "
            f"{s['mean_latency_s']:7.2f} {s['p95_latency_s']:7.2f} {s['verified_solves_per_gpu_minute'] or 0:15.2f}"
        )
        lines.append("    " + "  ".join(f"{g}={v['acc']:.3f}" for g, v in list(s["by_group"].items())[:12]))
    for k, v in summary["paired"].items():
        lines.append(
            f"{k}: diff {v['acc_diff']:+.3f}  discordant {v['only_first']}/{v['only_second']}  "
            f"McNemar p={v['mcnemar_p']:.3g}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
# eval


def parse_arms(spec: str) -> list[tuple[str, int]]:
    out = []
    for a in spec.split(","):
        mode, p = a.strip().split(":")
        if mode not in ("direct", "cot") or int(p) < 1:
            raise ValueError(f"bad arm {a}")
        out.append((mode, int(p)))
    return out


def stops(sp: dict, mode: str) -> set[int]:
    if mode == "direct":
        return {sp["<|end_message|>"], sp["<|content_model_end_sampling|>"], sp["<|endoftext|>"]}
    return {sp["<|content_model_end_sampling|>"], sp["<|endoftext|>"], sp["<|message_user|>"]}


def record_for(tok, sp, item, arm, mode, passes, ids, toks, stop, latency, gpu_s, prefill, batch_size) -> dict:
    parts = SQL.split_output(tok, toks, sp, mode)
    truncated = toks[-1] not in stop
    g = PX.grade_pyexec(parts["final_text"], item["answer"], truncated=truncated)
    return {
        "arm": arm,
        "mode": mode,
        "passes": passes,
        "id": item["id"],
        "group": group_of(item),
        "correct": g["correct"],
        "parseable": g["parseable"],
        "truncated": truncated,
        "status": g["status"],
        "pred": g["pred_repr"],
        "final_text": parts["final_text"][:300],
        "gold": item["answer"],
        "prompt_tokens": len(ids),
        "generated_tokens": len(toks),
        "thinking_tokens": parts["thinking_tokens"],
        "final_tokens": parts["final_tokens"],
        "prefill_s": prefill,
        "latency_s": latency,
        "gpu_s": gpu_s,
        "batch_size": batch_size,
        "thinking_head": parts["thinking_text_head"][:400] if mode == "cot" else "",
    }


def cmd_eval(args):
    items = load_items(args.data, args.limit)
    arms = parse_arms(args.arms)
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    done, records = set(), []
    if rec_path.exists() and args.resume:
        with open(rec_path) as f:
            for line in f:
                r = json.loads(line)
                records.append(r)
                done.add((r["arm"], r["id"]))
        log(f"resuming: {len(done)} records")
    elif rec_path.exists():
        rec_path.unlink()
    R, info = SQL.load_model(args)
    tok = SQL.load_tokenizer(info["path"])
    sp = SQL.special_ids(tok)
    pad_id = sp["<|endoftext|>"]
    batch_size = max(1, args.batch_size)
    check = None
    if batch_size > 1:
        mode, passes = arms[0]
        SQL.set_passes(R, passes)
        prompts = [
            SQL.prompt_ids(
                tok, it["prompt"], args.direct_effort if mode == "direct" else args.cot_effort, mode == "direct", sp
            )
            for it in items[: args.batch_check]
        ]
        try:
            check = batch_check(R, prompts, batch_size, args.batch_check_tokens, stops(sp, mode), pad_id)
            frac = check["mismatched_items"] / max(1, check["items"])
            check["fallback"] = frac > args.batch_mismatch_tol
            if check["fallback"]:
                check["reason"] = (
                    f"{check['mismatched_items']}/{check['items']} items diverge from batch-1 greedy "
                    f"within {args.batch_check_tokens} tokens (> tol {args.batch_mismatch_tol})"
                )
        except Exception as e:  # noqa: BLE001 - a batched forward this layout cannot run
            check = {"fallback": True, "reason": f"batched forward failed: {type(e).__name__}: {str(e)[:300]}"}
        log("batch check", check)
        if check["fallback"]:
            log(f"falling back to batch_size=1: {check['reason']}")
            batch_size = 1
    (out / "config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "model": info,
                "special_ids": sp,
                "arms": arms,
                "n_items": len(items),
                "batch_size_effective": batch_size,
                "batch_check": check,
            },
            indent=1,
        )
    )
    t_start = time.time()
    stop_budget = False
    with open(rec_path, "a") as rec_f:
        for mode, passes in arms:
            arm = f"{mode}:{passes}"
            SQL.set_passes(R, passes)
            effort = args.direct_effort if mode == "direct" else args.cot_effort
            max_new = args.direct_max_new if mode == "direct" else args.cot_max_new
            stop = stops(sp, mode)
            warm = SQL.prompt_ids(tok, items[0]["prompt"], effort, mode == "direct", sp)
            try:
                SQL.greedy(R, warm, 4, stop)
            except Exception as e:  # noqa: BLE001
                if info["experts"] == "eager":
                    raise
                log(f"experts={info['experts']} failed ({type(e).__name__}: {str(e)[:200]}); using eager")
                SQL.set_experts(R, "eager")
                info["experts"] = "eager"
                SQL.greedy(R, warm, 4, stop)
            todo = [it for it in items if (arm, it["id"]) not in done]
            prompts = {it["id"]: SQL.prompt_ids(tok, it["prompt"], effort, mode == "direct", sp) for it in todo}
            if batch_size > 1:  # shortest prompts together: least padding
                todo.sort(key=lambda it: len(prompts[it["id"]]))
            log(
                f"arm {arm}: {len(todo)}/{len(items)} items to run, effort={effort}, max_new={max_new}, "
                f"batch={batch_size}"
            )
            for i in range(0, len(todo), batch_size):
                if (time.time() - t_start) / 60 > args.time_budget_min:
                    log("time budget reached; stopping")
                    stop_budget = True
                    break
                chunk = todo[i : i + batch_size]
                if batch_size == 1:
                    ids = prompts[chunk[0]["id"]]
                    toks, t_pre, t_tot = SQL.greedy(R, ids, max_new, stop)
                    results = [(toks, t_tot)]
                    gpu_each = t_tot
                else:
                    results, t_pre, t_tot = greedy_batch(R, [prompts[it["id"]] for it in chunk], max_new, stop, pad_id)
                    gpu_each = t_tot / len(chunk)
                for it, (toks, t_done) in zip(chunk, results, strict=False):
                    r = record_for(
                        tok,
                        sp,
                        it,
                        arm,
                        mode,
                        passes,
                        prompts[it["id"]],
                        toks,
                        stop,
                        t_done,
                        gpu_each,
                        t_pre,
                        len(chunk),
                    )
                    rec_f.write(json.dumps(r) + "\n")
                    records.append(r)
                rec_f.flush()
                acc = [x["correct"] for x in records if x["arm"] == arm]
                log(
                    f"{arm} {min(i + batch_size, len(todo))}/{len(todo)} acc so far {sum(acc)}/{len(acc)} "
                    f"batch {t_tot:.2f}s ({max(len(t) for t, _ in results)} tok max)"
                )
            if stop_budget:
                break
    summary = summarize(records, info["n_gpus"])
    summary.update(
        model=info, data=args.data, complete=not stop_budget, batch_size_effective=batch_size, batch_check=check
    )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    txt = table(summary)
    (out / "summary.txt").write_text(txt + "\n")
    print(txt, flush=True)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["eval", "check_template"])
    p.add_argument("--data", required=True, help="a Silent-PyExec split or cruxeval_o.jsonl")
    p.add_argument("--out", default=None)
    p.add_argument("--arms", default="direct:1,direct:3,direct:5,cot:3", help="comma list of mode:passes")
    p.add_argument("--direct_effort", default="none")
    p.add_argument("--cot_effort", default="high")
    p.add_argument("--direct_max_new", type=int, default=64)
    p.add_argument("--cot_max_new", type=int, default=4096)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--batch_check", type=int, default=8, help="items decoded both ways before batching (0: skip)")
    p.add_argument("--batch_check_tokens", type=int, default=32)
    p.add_argument(
        "--batch_mismatch_tol",
        type=float,
        default=0.25,
        help="fall back to batch 1 when more than this fraction of checked items diverge",
    )
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--adapter_dir", default=None, help="Play A's PEFT adapter")
    p.add_argument("--adapter_mode", choices=["merge", "peft"], default="merge")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--model_path", default=None, help="local model dir (default: the pinned Inkling-2-Mini snapshot)")
    p.add_argument("--experts", default="grouped_mm", help="experts implementation: grouped_mm or eager")
    p.add_argument("--max_memory", default=None, help="per-GPU cap over several GPUs (see inkling2_silent_sql.py)")
    p.add_argument("--time_budget_min", type=float, default=1e9)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "check_template":
        return SQL.cmd_check_template(args)
    if not args.out:
        p.error("--out is required for eval")
    return cmd_eval(args)


if __name__ == "__main__":
    main()
