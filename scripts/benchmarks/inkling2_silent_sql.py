#!/usr/bin/env python
"""Verified text-to-SQL execution accuracy for Inkling-2-Mini at any loop-pass count, with or without reasoning.

Datasets (``--data``):
  * a Silent-SQL eval split (``pilot_96.jsonl``, ``val_256.jsonl``, ``sealed_judge_256.jsonl``): an answer is right only
    when it matches gold on all 8 of the item's fixture databases (``competition.silent_sql.grade_item``)
  * Spider dev (``dev.jsonl`` from ``scripts/before_training/prepare_spider_dev.py``): execution accuracy against the
    item's database file, read-only, ``text_factory = bytes``

Arms (``--arms direct:3,direct:5,cot:3`` or ``--mode direct --num_passes 1,2,3,4,5``):
  * ``direct``: the prompt rendered by the release's chat template at ``--direct_effort`` (default ``none``, the level
    the Play A SFT rows carry), then the answer header ``<|message_model|><|content_text|>`` prefilled as token IDs, so
    the model writes the SQL with no reasoning; stops at ``<|end_message|>``.
  * ``cot``: the same prompt at ``--cot_effort`` (default ``high`` = the template's default 0.9) with nothing
    prefilled; the model opens its own thinking and text messages and stops at ``<|content_model_end_sampling|>``.
    Thinking tokens (inside ``<|content_thinking|>``) and final tokens (inside ``<|content_text|>``) are counted apart;
    the SQL is taken from the final text only.

The release's template ends the prompt after the last ``<|end_message|>`` (it has no generation header), so the
prompt IDs are ``apply_chat_template(..., tokenize=True)`` exactly and the direct prefill is two special-token IDs
appended to them. ``check_template`` prints and asserts them with the tokenizer alone (CPU).

Greedy decoding, batch 1, one fresh cache per item, CUDA-synchronized wall time per item (prefill + decode). The pass
count is ``text_config.loop_num_passes``, read by every forward. Per arm: verified EX, per-tier (or per-database)
accuracy, mean thinking / final tokens, mean and p95 latency, and verified solves per GPU-minute (correct answers /
(sum of item latencies x GPUs holding the model / 60)). Pairs of arms get exact McNemar tests on the same items.

  python scripts/benchmarks/inkling2_silent_sql.py check_template --data ~/halo-inkling/data/silent_sql/pilot_96.jsonl
  python scripts/benchmarks/inkling2_silent_sql.py eval --data .../pilot_96.jsonl --arms direct:3,direct:5,cot:3 \\
      --out ~/halo-inkling/results/silent_sql/pilot_base
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoTokenizer, DynamicCache
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import inkling2_self_spec  # noqa: E402 - the hook-free Runner, placement and adapter merge, beside this file

from competition import silent_sql as S  # noqa: E402

SPECIAL = [
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|endoftext|>",
]


def log(*args):
    print(f"[{time.strftime('%H:%M:%S')}]", *args, flush=True)


# --------------------------------------------------------------------------------------------------------------------
# data


def load_items(path: str, limit: int | None) -> tuple[list[dict], str]:
    with open(os.path.expanduser(path)) as f:
        rows = [json.loads(line) for line in f]
    if limit:
        rows = rows[:limit]
    kind = "spider" if rows and "db_path" in rows[0] else "silent_sql"
    for r in rows:
        if "prompt" not in r:
            raise ValueError(f"{path}: rows need a 'prompt' field")
    return rows, kind


def grade(kind: str, item: dict, sql: str, timeout_s: float, max_steps: int) -> dict:
    if kind == "spider":
        g = S.grade_sql(sql, item["query"], item["db_path"], timeout_s=timeout_s, max_steps=max_steps)
        return {"correct": g.correct, "status": g.status, "detail": g.detail[:200]}
    g = S.grade_item(sql, item, timeout_s=timeout_s, max_steps=max_steps)
    return {"correct": g["correct"], "status": g["status"], "detail": str(g.get("detail", ""))[:200]}


def group_of(kind: str, item: dict) -> str:
    return f"tier{item['tier']}" if kind == "silent_sql" else item.get("hardness") or item["db_id"]


# --------------------------------------------------------------------------------------------------------------------
# tokenizer and prompts


def load_tokenizer(path: str):
    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def special_ids(tok) -> dict:
    ids = {}
    for t in SPECIAL:
        i = tok.convert_tokens_to_ids(t)
        if i is None or i == tok.unk_token_id:
            raise ValueError(f"{t} is not a single token")
        ids[t] = int(i)
    return ids


def prompt_ids(tok, prompt: str, effort: str, prefill: bool, sp: dict) -> list[int]:
    ids = tok.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=True, reasoning_effort=effort, return_dict=True
    )["input_ids"]
    ids = list(ids[0] if ids and isinstance(ids[0], list) else ids)
    if ids[-1] != sp["<|end_message|>"]:
        raise ValueError(f"prompt does not end with <|end_message|>: {ids[-5:]}")
    if prefill:
        ids += [sp["<|message_model|>"], sp["<|content_text|>"]]
    return ids


def model_path() -> str:
    return snapshot_download(
        os.environ.get("INKLING_REPO", "thinkingmachines/Inkling-2-Mini"),
        revision=os.environ.get("INKLING_REV"),
        local_files_only=True,
    )


def cmd_check_template(args):
    path = args.model_path or model_path()
    tok = load_tokenizer(path)
    sp = special_ids(tok)
    items, kind = load_items(args.data, 2)
    text = tok.apply_chat_template(
        [{"role": "user", "content": items[0]["prompt"]}], tokenize=False, reasoning_effort=args.direct_effort
    )
    direct = prompt_ids(tok, items[0]["prompt"], args.direct_effort, True, sp)
    cot = prompt_ids(tok, items[0]["prompt"], args.cot_effort, False, sp)
    rendered_direct = tok.decode(direct, skip_special_tokens=False)
    assert rendered_direct == text + "<|message_model|><|content_text|>", "decode(direct ids) != template + prefill"
    # the SFT row (user + assistant SQL) must render as prompt + prefill + SQL + <|end_message|><|content_model_end...|>
    sft = tok.apply_chat_template(
        [{"role": "user", "content": items[0]["prompt"]}, {"role": "assistant", "content": "SELECT 1"}],
        tokenize=False,
        reasoning_effort=args.direct_effort,
    )
    assert sft == rendered_direct + "SELECT 1<|end_message|><|content_model_end_sampling|>", sft[-200:]
    out = {
        "model_path": path,
        "special_token_ids": sp,
        "eos_token_id_generation_config": 200006,
        "direct_effort": args.direct_effort,
        "cot_effort": args.cot_effort,
        "direct_prefill_ids": direct[-2:],
        "direct_prompt_tail_ids": direct[-8:],
        "direct_prompt_len": len(direct),
        "cot_prompt_tail_ids": cot[-6:],
        "cot_prompt_len": len(cot),
        "rendered_head": text[:160],
        "rendered_tail": rendered_direct[-120:],
        "effort_line_direct": text[: text.index("<|message_user|>")],
        "effort_line_cot": tok.apply_chat_template(
            [{"role": "user", "content": "x"}], tokenize=False, reasoning_effort=args.cot_effort
        ).split("<|message_user|>")[0],
        "sft_render_matches_direct_prefill": True,
    }
    print(json.dumps(out, indent=1))


# --------------------------------------------------------------------------------------------------------------------
# model


def _self_spec():
    """``scripts/benchmarks/inkling2_self_spec.py``: its hook-free ``Runner``, placement and adapter merge."""
    return inkling2_self_spec


def load_model(args):
    """The release with no accelerate dispatch hooks: straight onto ``cuda:0`` on one GPU, split by ``--max_memory``
    and run segment by segment (``Runner.full_forward``) over several. ``--adapter_dir`` (Play A's LoRA) is merged
    into the base weights, so every pass count and every layout runs the adapted model; ``--adapter_mode peft`` keeps
    it a live PEFT adapter instead (one device only), as training ran it."""
    spec = _self_spec()
    path = args.model_path or model_path()
    ngpu = torch.cuda.device_count()
    if ngpu:
        spec.patch_gpu_dequant()
    t0 = time.time()
    model = Inkling2LoopForConditionalGeneration.from_pretrained(
        path,
        local_files_only=True,
        dtype=getattr(torch, args.dtype),
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        **spec.placement(args.max_memory, ngpu),
    )
    model.eval()
    model.config.text_config._experts_implementation = args.experts
    n_lora = 0
    if args.adapter_dir and args.adapter_mode == "merge":
        model, n_lora = spec.merge_backbone_adapter(model, args.adapter_dir)
    R = spec.Runner(model)
    if args.adapter_dir and args.adapter_mode == "peft":
        if R.manual:
            raise ValueError("--adapter_mode peft runs the stock forward on one device; use --adapter_mode merge")
        peft_model = PeftModel.from_pretrained(model, args.adapter_dir).eval()
        n_lora = sum(1 for n, _ in peft_model.named_modules() if n.endswith("lora_A"))
        if n_lora == 0:
            raise ValueError(f"{args.adapter_dir}: no LoRA modules were attached")
        log(f"adapter {args.adapter_dir}: {n_lora} live LoRA modules")
    hooks = [n for n, m in model.named_modules() if hasattr(m, "_hf_hook")]
    if hooks:
        raise RuntimeError(f"accelerate hooks survived: {hooks[:4]}")
    gpus = sorted({str(p.device) for p in model.parameters() if p.device.type == "cuda"})
    info = {
        "path": path,
        "load_s": round(time.time() - t0, 1),
        "devices": sorted({str(p.device) for p in model.parameters()}),
        "n_gpus": max(1, len(gpus)),
        "manual_pipeline": R.manual,
        "stripped_hooks": R.stripped_hooks,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(ngpu)],
        "adapter": args.adapter_dir,
        "adapter_mode": args.adapter_mode if args.adapter_dir else None,
        "adapter_lora_modules": n_lora,
        "experts": args.experts,
        "dtype": args.dtype,
        "torch": torch.__version__,
    }
    log("loaded", info)
    return R, info


def text_configs(R):
    """Every config object that carries loop_num_passes (the text config may be shared or copied)."""
    cfgs = {id(c): c for c in (R.model.config.text_config, R.cfg) if hasattr(c, "loop_num_passes")}
    return list(cfgs.values())


def set_passes(R, n: int):
    for c in text_configs(R):
        c.loop_num_passes = n


def set_experts(R, impl: str):
    for c in text_configs(R):
        c._experts_implementation = impl


def greedy(R, ids: list[int], max_new: int, stop: set[int]):
    """Greedy decoding at the config's pass count through ``Runner.stock_forward`` (the stock forward on one device,
    the hook-free segment pipeline over several): ``(tokens, prefill_s, total_s)``."""
    cache = DynamicCache(config=R.cfg)
    sync = _self_spec().sync_all
    sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        logits = R.stock_forward(torch.tensor([ids], device=R.embed_device), cache, last=1)[-1]
        toks = [int(logits.argmax())]
        sync()
        t_prefill = time.perf_counter() - t0
        while len(toks) < max_new and toks[-1] not in stop:
            logits = R.stock_forward(torch.tensor([[toks[-1]]], device=R.embed_device), cache)[-1]
            toks.append(int(logits.argmax()))
    sync()
    return toks, t_prefill, time.perf_counter() - t0


def split_output(tok, toks: list[int], sp: dict, mode: str) -> dict:
    """Thinking / final token counts and the final text. Direct mode starts inside the prefilled text message."""
    state = "final" if mode == "direct" else "none"
    thinking, final, final_ids, think_ids = 0, 0, [], []
    for t in toks:
        if t == sp["<|content_thinking|>"]:
            state = "thinking"
        elif t == sp["<|content_text|>"]:
            state = "final"
        elif t == sp["<|message_model|>"]:
            continue  # a message header; its content token follows
        elif t in (sp["<|end_message|>"], sp["<|content_model_end_sampling|>"]):
            state = "none"
        elif state == "thinking":
            thinking += 1
            think_ids.append(t)
        elif state == "final":
            final += 1
            final_ids.append(t)
    return {
        "thinking_tokens": thinking,
        "final_tokens": final,
        "final_text": tok.decode(final_ids, skip_special_tokens=True),
        "thinking_text_head": tok.decode(think_ids[:200], skip_special_tokens=True),
    }


# --------------------------------------------------------------------------------------------------------------------
# summaries


def p95(xs):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)] if xs else None


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def summarize(records: list[dict], n_gpus: int) -> dict:
    arms = {}
    for r in records:
        arms.setdefault(r["arm"], []).append(r)
    out = {"arms": {}, "paired": {}}
    for arm, rs in arms.items():
        lat = [r["latency_s"] for r in rs]
        groups = {}
        for r in rs:
            groups.setdefault(r["group"], []).append(r["correct"])
        gpu_min = sum(lat) * n_gpus / 60
        correct = sum(r["correct"] for r in rs)
        out["arms"][arm] = {
            "n": len(rs),
            "correct": correct,
            "ex": correct / len(rs),
            "by_group": {g: {"n": len(v), "ex": sum(v) / len(v)} for g, v in sorted(groups.items())},
            "mean_thinking_tokens": statistics.mean(r["thinking_tokens"] for r in rs),
            "mean_final_tokens": statistics.mean(r["final_tokens"] for r in rs),
            "mean_generated_tokens": statistics.mean(r["generated_tokens"] for r in rs),
            "mean_latency_s": statistics.mean(lat),
            "p95_latency_s": p95(lat),
            "mean_prefill_s": statistics.mean(r["prefill_s"] for r in rs),
            "truncated": sum(r["truncated"] for r in rs),
            "gpu_minutes": gpu_min,
            "verified_solves_per_gpu_minute": correct / gpu_min if gpu_min else None,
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
                "ex_diff": (sum(ra[k] for k in common) - sum(rb[k] for k in common)) / max(1, len(common)),
                "mcnemar_p": mcnemar(only_a, only_b),
            }
    return out


def table(summary: dict) -> str:
    lines = [
        f"{'arm':12s} {'n':>4s} {'EX':>6s} {'think':>7s} {'final':>6s} {'lat':>7s} {'p95':>7s} {'solves/GPU-min':>15s}"
    ]
    for arm, s in summary["arms"].items():
        lines.append(
            f"{arm:12s} {s['n']:4d} {s['ex']:6.3f} {s['mean_thinking_tokens']:7.1f} "
            f"{s['mean_final_tokens']:6.1f} {s['mean_latency_s']:7.2f} {s['p95_latency_s']:7.2f} "
            f"{s['verified_solves_per_gpu_minute'] or 0:15.2f}"
        )
        lines.append("    " + "  ".join(f"{g}={v['ex']:.3f}" for g, v in list(s["by_group"].items())[:12]))
    for k, v in summary["paired"].items():
        lines.append(
            f"{k}: diff {v['ex_diff']:+.3f}  discordant {v['only_first']}/{v['only_second']}  "
            f"McNemar p={v['mcnemar_p']:.3g}"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------------------
# eval


def parse_arms(args) -> list[tuple[str, int]]:
    if args.arms:
        out = []
        for a in args.arms.split(","):
            mode, p = a.split(":")
            out.append((mode, int(p)))
    else:
        out = [(args.mode, int(p)) for p in args.num_passes.split(",")]
    for mode, p in out:
        if mode not in ("direct", "cot") or p < 1:
            raise ValueError(f"bad arm {mode}:{p}")
    return out


def cmd_eval(args):
    items, kind = load_items(args.data, args.limit)
    arms = parse_arms(args)
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    done = set()
    records = []
    if rec_path.exists() and args.resume:
        with open(rec_path) as f:
            for line in f:
                r = json.loads(line)
                records.append(r)
                done.add((r["arm"], r["id"]))
        log(f"resuming: {len(done)} records")
    R, info = load_model(args)
    path = info["path"]
    tok = load_tokenizer(path)
    sp = special_ids(tok)
    log("special ids", sp)
    (out / "config.json").write_text(
        json.dumps(
            {"args": vars(args), "model": info, "special_ids": sp, "arms": arms, "kind": kind, "n_items": len(items)},
            indent=1,
        )
    )
    t_start = time.time()
    stop_budget = False
    with open(rec_path, "a") as rec_f:
        for mode, passes in arms:
            arm = f"{mode}:{passes}"
            set_passes(R, passes)
            effort = args.direct_effort if mode == "direct" else args.cot_effort
            max_new = args.direct_max_new if mode == "direct" else args.cot_max_new
            stop = (
                {sp["<|end_message|>"], sp["<|content_model_end_sampling|>"], sp["<|endoftext|>"]}
                if mode == "direct"
                else {sp["<|content_model_end_sampling|>"], sp["<|endoftext|>"], sp["<|message_user|>"]}
            )
            # warm-up (not recorded): kernels, allocator, autotuning at this pass count; fall back to eager experts
            warm = prompt_ids(tok, items[0]["prompt"], effort, mode == "direct", sp)
            try:
                greedy(R, warm, 4, stop)
            except Exception as e:  # noqa: BLE001
                if info["experts"] == "eager":
                    raise
                log(f"experts={info['experts']} failed ({type(e).__name__}: {str(e)[:200]}); using eager")
                set_experts(R, "eager")
                info["experts"] = "eager"
                greedy(R, warm, 4, stop)
            log(f"arm {arm}: {len(items)} items, effort={effort}, max_new={max_new}")
            for i, item in enumerate(items):
                iid = item.get("id") or f"{item.get('db_id')}-{i}"
                if (arm, iid) in done:
                    continue
                if (time.time() - t_start) / 60 > args.time_budget_min:
                    log("time budget reached; stopping")
                    stop_budget = True
                    break
                ids = prompt_ids(tok, item["prompt"], effort, mode == "direct", sp)
                toks, t_pre, t_tot = greedy(R, ids, max_new, stop)
                parts = split_output(tok, toks, sp, mode)
                sql = S.extract_sql(parts["final_text"])
                g = grade(kind, item, sql, args.timeout_s, args.max_steps)
                r = {
                    "arm": arm,
                    "mode": mode,
                    "passes": passes,
                    "id": iid,
                    "group": group_of(kind, item),
                    "correct": bool(g["correct"]),
                    "status": g["status"],
                    "detail": g["detail"],
                    "sql": sql,
                    "prompt_tokens": len(ids),
                    "generated_tokens": len(toks),
                    "thinking_tokens": parts["thinking_tokens"],
                    "final_tokens": parts["final_tokens"],
                    "truncated": toks[-1] not in stop,
                    "prefill_s": t_pre,
                    "latency_s": t_tot,
                    "thinking_head": parts["thinking_text_head"][:400] if mode == "cot" else "",
                }
                rec_f.write(json.dumps(r) + "\n")
                rec_f.flush()
                records.append(r)
                if i % 10 == 0:
                    acc = [x["correct"] for x in records if x["arm"] == arm]
                    log(
                        f"{arm} {i + 1}/{len(items)} EX so far {sum(acc)}/{len(acc)} last {t_tot:.2f}s "
                        f"({len(toks)} tok, {parts['thinking_tokens']} thinking) {g['status']}"
                    )
            if stop_budget:
                break
    summary = summarize(records, info["n_gpus"])
    summary.update(model=info, kind=kind, data=args.data, complete=not stop_budget)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    txt = table(summary)
    (out / "summary.txt").write_text(txt + "\n")
    print(txt, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["eval", "check_template"])
    p.add_argument("--data", required=True, help="pilot/val/sealed jsonl or Spider dev.jsonl")
    p.add_argument("--out", default=None)
    p.add_argument("--arms", default=None, help="comma list of mode:passes, e.g. direct:3,direct:5,cot:3")
    p.add_argument("--mode", choices=["direct", "cot"], default="direct")
    p.add_argument("--num_passes", default="3", help="comma list, used with --mode when --arms is not given")
    p.add_argument("--direct_effort", default="none")
    p.add_argument("--cot_effort", default="high")
    p.add_argument("--direct_max_new", type=int, default=512)
    p.add_argument("--cot_max_new", type=int, default=4096)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--adapter_dir", default=None, help="Play A's PEFT adapter (any layers)")
    p.add_argument(
        "--adapter_mode",
        choices=["merge", "peft"],
        default="merge",
        help="merge: into the base weights at load (any layout); peft: a live adapter (one device)",
    )
    p.add_argument("--dtype", default="bfloat16", help="load dtype (bfloat16; float32 for CPU checks)")
    p.add_argument("--model_path", default=None, help="local model dir (default: the pinned Inkling-2-Mini snapshot)")
    p.add_argument("--experts", default="grouped_mm", help="experts implementation: grouped_mm or eager")
    p.add_argument(
        "--max_memory",
        default=None,
        help="per-GPU cap over several GPUs, comma list (last entry repeats); one GPU takes the whole model",
    )
    p.add_argument("--timeout_s", type=float, default=2.0)
    p.add_argument("--max_steps", type=int, default=5_000_000)
    p.add_argument("--time_budget_min", type=float, default=1e9)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "check_template":
        return cmd_check_template(args)
    if not args.out:
        p.error("--out is required for eval")
    return cmd_eval(args)


if __name__ == "__main__":
    main()
