#!/usr/bin/env python
"""Elastic-Loop Mini: one evaluator and teacher-trace generator for Inkling-2-Mini (stock at any pass count, or with a
PEFT adapter, merged or live) and ``thinkingmachines/TML-d24-varloop-research`` (same ``inkling2_loop`` architecture),
on the hook-free ``inkling2_self_spec.Runner`` (no accelerate dispatch hooks; one GPU holds the whole model).

Models (``--arms MODEL:PASSES,...``; ``--models NAME=SPEC,...`` adds names):
  mini            the pinned Inkling-2-Mini snapshot (INKLING_REPO / INKLING_REV)
  varloop         TML-d24-varloop-research at ``--varloop_rev`` (offline snapshot)
  NAME=adapter:DIR   Mini with a PEFT adapter: merged into the weights (``--merge_adapter``, default) or live
  NAME=path:DIR      any local inkling2_loop checkpoint
  specNAME:K[:tau]   (an --arms entry, needs --gpu_bank) greedy self-speculative decoding: adapter NAME merged at 1 pass
                     drafts up to K tokens, pristine Mini at 3 passes verifies them in one forward of width K + 1
                     (``inkling2_specdec``); output = mini:3's greedy output up to bf16 near-ties. ``tau``: stop drafting
                     at the first proposal whose top1 - top2 logit margin is < tau. Records carry every static field
                     (``passes`` = 3) plus ``spec`` (rounds, accepted per round, histograms, time breakdown)
  specNAME:K[:tau]:look<MIN_N>[-<MAX_N>]x<L>   the same plus prompt-lookup rounds: where the last n tokens (n = MAX_N
                     (4) .. MIN_N) of prompt + output occurred before, the up to L tokens that followed the most recent
                     occurrence are verified instead of drafting (``inkling2_specdec.Lookup``; ``spec.lookup`` stats)
  ...@CAP            (suffix of any spec arm) this arm's max_new_tokens instead of --max_new_tokens
Several weight sets share one resident module: each is loaded once through ``from_pretrained`` (GPU dequant), copied
to host memory, and copied back in place before its arms run (``WeightBank``; configs must match on every
forward-relevant field, else the run refuses). Items run in order and every item runs all arms before the next, so
any prefix of completed items is a fully paired comparison.

Decoding: greedy, native CoT at ``--effort`` (nothing prefilled). Generation continues past the thinking message's
``<|end_message|>`` and stops at ``<|content_model_end_sampling|>`` / ``<|endoftext|>`` / ``<|message_user|>`` or at
an ``<|end_message|>`` after ``<|content_text|>`` (the answer message's end), or at ``--max_new_tokens``. Every record
keeps the FULL, unclipped ``reasoning_content`` and ``content``, ``generated_token_ids``, ``prompt_token_ids``,
``natural_transition`` (the model wrote ``<|end_message|><|message_model|><|content_text|>`` after thinking),
``truncated``, ``parse_ok``, ``correct``, ``prefill_sec`` / ``decode_sec`` / ``total_sec`` (CUDA-synchronized),
``thinking_tokens`` / ``answer_tokens`` / ``total_tokens`` and ``ms_per_tok``. Grading: ``competition.elastic_loop``.

Modes
  --mode eval             batch 1; records.jsonl (resumable), summary.json / summary.txt: per arm accuracy, parse and
                          truncation rates, mean thinking / total tokens, mean and p95 latency, verified solves per
                          GPU-minute, per-domain breakdown, MMLU-Pro extraction-method rates and Strict-Explicit
                          accuracy; ``paired`` restricts to items complete in every arm.
                          ``--start_idx / --end_idx`` evaluate rows [start, end) of --data (absolute indices) so shards
                          of one file run as separate jobs and concatenate into one paired records file.
                          General-capability rows (``E.CAPABILITY_DOMAINS``: the IFEval / MMLU-Pro / BFCL v3 files of
                          ``prepare_general_traces_data.py``) are graded by ``competition.capability_eval``; their
                          extra grade fields go to ``grade_detail``. BFCL rows render their question with their
                          ``tools``, stop only at a hard stop (a text message may precede the calls), and are graded on
                          the tool-call messages cut from the generated ids. IFEval needs ``lm-eval[ifeval]`` and
                          NLTK's punkt_tab, checked before any model loads.
  --mode generate_traces  ``--batch_size`` (4) left-padded batches (startup parity check vs batch 1, falls back unless
                          ``--no_parity_fallback``: the check is still run and logged, only a crashing batched forward
                          falls back; every trace stays individually verified), shard
                          ``--shard_idx K --num_shards N`` (items i % N == K; ``--shard_name`` overrides the file
                          suffix, default shardK), incremental flush and resume:
                          attempts_shardK.jsonl (every attempt, with its reject_reasons) and
                          verified_traces_shardK.jsonl (correct, parsed, natural transition, not truncated, rendered
                          length <= --max_length, and the chat template re-renders prompt + trace to exactly the
                          generated token ids), Halo chat rows with reasoning_content + content. Open-ended rows
                          (``E.GENERAL_DOMAINS``, no ``answer``) replace correct / parsed with Neon checks 5-8
                          (``E.grade_general``: non-empty thinking and answer, no leaked special tokens, no repetition
                          loop, English answer); each failed check is a reject reason. ``--quota_manifest`` (required
                          for general prompts) caps verified rows per source at the shard's quota and the shard total
                          at ``--target_verified``: a batch never overshoots; a source whose prompts run out exits 4.
                          A mixed build's manifest_expansion.json is refused unless its splits, prompts, report and
                          both manifests are one complete build (``mixed_build_problems``); a row whose messages,
                          problem or program carry another text than its ``prompt`` is refused.
                          Resume rebuilds the verified file from the attempt journal under the current prompt pool,
                          teacher and acceptance policy (``reconcile``; dropped rows go to excluded_shardK.jsonl).
  --mode verify_varloop   strict key accounting (checkpoint index vs Mini's, loading info), forward hooks proving 1 / 2 /
                          3 executions of every looped layer on a fresh cache, tokenizer parity with Mini, finite logits.
                          ``--verify_varloop`` runs it at the start of ``eval`` too (no second load).
  --mode self_test        CPU, tokenizer only: template round trip, stop rule, output parsing.
  --mode merge_traces     verified_traces_shard*.jsonl (--traces_dir) and/or --traces_files -> one deduplicated training
                          file; eval IDs and normalized eval prompts refused. With general rows, the Stage-4 corpus:
                          exactly the frozen Stage-3 file (--s3_traces) plus the general generation shard files, every
                          general row backed by its shard's attempt journal and the prep pool (--quota_manifest), at
                          its per-source quotas (a shortfall fails unless --allow_shortfall), generated from the
                          current pool prompt (Mini's tokenizer, --tokenizer_path) by the pinned production teacher
                          (stock Mini at its pinned snapshot, --teacher_passes 3, --teacher_effort high, greedy,
                          --teacher_max_new_tokens 1536); --shuffle_seed interleaves math/code with general rows.
                          --expansion_manifest (a mixed build's manifest_expansion.json, bound with its splits) and
                          --expansion_shards add the expansion rows: one shard file per generation shard, every row
                          replayed from its journal on the current pool prompt and gold through the current grader by
                          the same production teacher (the build's teacher_policy), the latest counting attempt per
                          prompt deciding as on resume, within the teacher's max_new_tokens and the trainer's
                          --max_length, at its per-source and per-shard quotas in journal order (--allow_shortfall
                          down to the build's acceptance floor); the build's sealed splits join the refused eval rows.
                          Expansion output (rows of the reserved expansion sources or the build's pool, a
                          verified_traces_expansion* file, a shard whose config names an expansion prompt file or
                          manifest) given any other way (--traces_dir / --traces_files) is refused.
                          --p1_out also writes the p1 subset (rows of <= --p1_max_tokens rendered tokens, 1024).
  --mode benchmark_weight_bank (or --benchmark_weight_bank) --p2_adapter DIR --p1_adapter DIR: acceptance test of the
                          immutable GPU weight bank (``GpuDepthWeightBank``): bytes, switch p50/p95, exact parity.
  --gpu_bank (eval)       merged adapters share one Mini load through ``GpuDepthWeightBank`` (target tensors only, on
                          the GPU) instead of the host ``WeightBank`` (full state dicts, ~53 GB of host RAM each).
  --router (eval)         adds the ``elastic_routed`` arm. ``domain``: the frozen domain gate (2 passes for math / code,
                          else 3), a copy of the chosen static arm's generation timed over decision + switch +
                          generation. ``prelude`` / ``prompt`` --router_artifact NPZ: a fitted ``competition.elastic_router``
                          (depth 1 / 2 / 3 = --routed_p1:1 / --routed_p2:2 / mini:3, all in --arms; their weights must
                          be the ones the artifact was fitted with: adapter sha256s and base snapshot); per item the
                          routed request runs first, live, as one span starting from the state the PREVIOUS routed
                          request left (restored outside the span, also on resume: the routed requests are one stream
                          in arrival order, unaffected by the static arms in between): bank -> pristine + prelude probe
                          (prelude router), the decision, the depth switch and generation; its record carries
                          routed_depth, prev_routed_to, weight_switches, depth_changed, router_p / router_s /
                          router_utility, route_sec / probe_sec / switch_sec; summary router.switch_counts. The
                          fingerprint binds the artifact's sha256. ``--serve_arms p1:1,p2:2,mini:3`` separates the
                          arms the router may serve (loaded, decoded only when routed to) from ``--arms`` (the
                          baselines generated for every item, e.g. ``mini:3``): a routed mini:3 choice is that
                          baseline's generation (one write, separate timing spans); another depth is a routed record
                          only, and the baseline is decoded after it (fresh probe B). Fresh probe A only:
                          ``--blind_outcomes`` keeps every verdict out of the journal, summaries and logs (each
                          record keeps its token ids, timing and target; the probe's sealed report regrades them;
                          fingerprinted), and ``--stop_file`` / ``--item_reserve_sec`` start no item that cannot
                          finish before the epoch the file holds (re-read before each item; exit 3).
  --mode router_features  router features of --data rows (prompt-only, prelude scalars, pooled pristine prelude states
                          and probe time) to router_features.npz for research/elastic_loop/fit_router.py; checks the
                          hook probe against the Runner's prelude segment (exact). ``--prompt_features_only``: no GPU.

  python scripts/benchmarks/inkling2_elastic_eval.py --mode eval --verify_varloop --data .../dev_64.jsonl \\
      --limit 16 --arms mini:1,mini:2,mini:3,varloop:1,varloop:2,varloop:3 --out ~/halo-inkling/results/elastic/base16
  python scripts/benchmarks/inkling2_elastic_eval.py --mode eval --data .../dev_64.jsonl --start_idx 10 --end_idx 37 \\
      --arms mini:3,varloop:1,varloop:2,varloop:3 --out ~/halo-inkling/results/elastic/dev64_s0   # rows 10..36
  python scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces --data .../train_teacher_prompts_1200.jsonl \\
      --arms mini:3 --batch_size 4 --num_shards 2 --shard_idx 0 --target_verified 200 --out .../traces
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import gc
import glob
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _path in (ROOT, Path(__file__).resolve().parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from competition import elastic_loop as E  # noqa: E402
from competition import elastic_router as ER  # noqa: E402
from competition import silent_pyexec as PX  # noqa: E402

import inkling2_specdec as SD  # noqa: E402 - stdlib-only at import (torch inside its functions)

VARLOOP_REPO = "thinkingmachines/TML-d24-varloop-research"
VARLOOP_REV = "422ff4f8301c1e26ffbc3ec999a16f4bb450e78c"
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
# Inkling 2's tool-call content tokens: the chat template renders an assistant tool call as its own message
# ``<|message_model|>NAME<|content_invoke_tool_json|>{"name":NAME,"args":{...}}<|end_message|>``; the text variant is
# in the vocabulary but never rendered by the template.
TOOL_SPECIAL = ["<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>"]
# Config fields a weight swap may differ in: none of them changes the forward of a given pass count.
SWAP_IGNORED_FIELDS = {
    "_name_or_path",
    "transformers_version",
    "architectures",
    "loop_num_passes",
    "_experts_implementation",
    "_attn_implementation",
    "_attn_implementation_internal",
    "_commit_hash",
    "dtype",
    "torch_dtype",
    "quantization_config",
    "auto_map",
    # chat / tool-call rendering only (VarLoop: "independent", Mini: None); never read by the forward
    "tool_call_author_name_mode",
}
# Keys of the raw ``loop_config`` kwarg nothing reads: transformers parses core_start / core_end / num_passes /
# gate_rank out of it into loop_layer_index_start / _end / loop_num_passes / loop_gate_rank (compared as fields).
LOOP_CONFIG_IGNORED = {"is_varloop"}


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def read_jsonl(path) -> list[dict]:
    with open(os.path.expanduser(str(path))) as f:
        return [json.loads(line) for line in f if line.strip()]


def p95(xs):
    """Nearest-rank 95th percentile: the ceil(0.95 n)-th smallest value (31st of 32)."""
    xs = sorted(xs)
    return xs[max(0, math.ceil(0.95 * len(xs)) - 1)] if xs else 0.0


# =====================================================================================================================
# tokens: prompts, stop rule, parsing, round trip


def special_ids(tok, names: list[str] = SPECIAL) -> dict:
    out = {}
    for t in names:
        i = tok.convert_tokens_to_ids(t)
        if i is None or i == tok.unk_token_id:
            raise ValueError(f"{t} is not a single token")
        out[t] = int(i)
    return out


def render_ids(
    tok, messages: list[dict], effort: str | None, *, generation_prompt: bool = False, tools: list[dict] | None = None
) -> list[int]:
    kw = {"tokenize": True, "return_dict": True}
    if tools is not None:  # absent for every non-tool row, so their rendering is unchanged
        kw["tools"] = tools
    if effort is not None:
        kw["reasoning_effort"] = effort
    if generation_prompt:
        kw["add_generation_prompt"] = True
    ids = tok.apply_chat_template(messages, **kw)["input_ids"]
    return list(ids[0] if ids and isinstance(ids[0], list) else ids)


def prompt_ids(
    tok,
    prompt: str,
    effort: str | None,
    sp: dict,
    *,
    tools: list[dict] | None = None,
    messages: list[dict] | None = None,
) -> list[int]:
    """The rendered prompt: ``messages`` (default: one user turn holding ``prompt``), with ``tools`` declared when
    given (the template's ``tool_declare`` system message)."""
    ids = render_ids(tok, messages or [{"role": "user", "content": prompt}], effort, tools=tools)
    if ids[-1] != sp["<|end_message|>"]:
        raise ValueError(f"prompt does not end with <|end_message|>: {ids[-5:]}")
    return ids


def item_messages(item: dict) -> list[dict]:
    """A BFCL row's own question turns (its system and user messages, first turn), else one user turn of
    ``prompt``."""
    q = item.get("question") if item["domain"] in E.TOOL_DOMAINS else None
    if not q:
        return [{"role": "user", "content": item["prompt"]}]
    turns = q[0] if isinstance(q[0], list) else q
    msgs = [{"role": m["role"], "content": m["content"]} for m in turns if m.get("role") in ("system", "user")]
    if not any(m["role"] == "user" for m in msgs):
        raise ValueError(f"{item['id']}: BFCL question has no user message")
    return msgs


def item_prompt_ids(tok, item: dict, effort: str | None, sp: dict) -> list[int]:
    """:func:`prompt_ids` for an eval row: tool rows (``E.TOOL_DOMAINS``) render their question with their ``tools``;
    every other row is its ``prompt`` as one user turn, exactly as before."""
    if item["domain"] in E.TOOL_DOMAINS:
        return prompt_ids(tok, item["prompt"], effort, sp, tools=item["tools"], messages=item_messages(item))
    if item.get("messages"):  # a multi-turn non-tool row (the chat check): its own user / assistant turns
        msgs = [{"role": m["role"], "content": m["content"]} for m in item["messages"]]
        if msgs[-1]["role"] != "user" or msgs[-1]["content"] != item["prompt"] or any(
                m["role"] not in ("user", "assistant") for m in msgs):  # fmt: skip
            raise ValueError(f"{item['id']}: messages must be user/assistant turns ending in the prompt's user turn")
        return prompt_ids(tok, item["prompt"], effort, sp, messages=msgs)
    return prompt_ids(tok, item["prompt"], effort, sp)


def hard_stops(sp: dict) -> set[int]:
    return {sp["<|content_model_end_sampling|>"], sp["<|endoftext|>"], sp["<|message_user|>"]}


class StopRule:
    """Native CoT stop: a hard stop token, or the ``<|end_message|>`` that closes a text (answer) message. The thinking
    message's own ``<|end_message|>`` never stops generation. ``stop_after_text=False`` (tool rows) stops at a hard
    stop only: a reply may write a text message and then its tool calls (one message each), and the assistant turn
    ends with ``<|content_model_end_sampling|>``."""

    def __init__(self, sp: dict, *, stop_after_text: bool = True):
        self.sp = sp
        self.hard = hard_stops(sp)
        self.stop_after_text = stop_after_text

    def done(self, toks: list[int]) -> bool:
        if not toks:
            return False
        last = toks[-1]
        if last in self.hard:
            return True
        if last == self.sp["<|end_message|>"] and self.stop_after_text:
            state = None
            for t in toks[:-1]:
                if t == self.sp["<|content_thinking|>"]:
                    state = "thinking"
                elif t == self.sp["<|content_text|>"]:
                    state = "text"
            return state == "text"
        return False


def parse_generation(tok, toks: list[int], sp: dict) -> dict:
    """Thinking / answer token ids and texts (full, unclipped), and whether the model made the native transition
    ``<|end_message|><|message_model|><|content_text|>`` after its thinking message."""
    state, think, text = "none", [], []
    for t in toks:
        if t == sp["<|content_thinking|>"]:
            state = "thinking"
        elif t == sp["<|content_text|>"]:
            state = "text"
        elif t == sp["<|message_model|>"]:
            continue
        elif t in (sp["<|end_message|>"], sp["<|content_model_end_sampling|>"], sp["<|endoftext|>"]):
            state = "none"
        elif state == "thinking":
            think.append(t)
        elif state == "text":
            text.append(t)
    natural = False
    if sp["<|content_thinking|>"] in toks:
        start = toks.index(sp["<|content_thinking|>"])
        tri = [sp["<|end_message|>"], sp["<|message_model|>"], sp["<|content_text|>"]]
        natural = any(toks[i : i + 3] == tri for i in range(start + 1, len(toks) - 2))
    return {
        "thinking_ids": think,
        "answer_ids": text,
        "reasoning_content": tok.decode(think, skip_special_tokens=False),
        "content": tok.decode(text, skip_special_tokens=False),
        "natural_transition": natural,
    }


def tool_call_segments(tok, toks: list[int], sp: dict, tsp: dict) -> list[dict]:
    """The generated tool-call messages, in order: ``<|message_model|>`` HEADER, an invoke token, BODY, then
    ``<|end_message|>`` (``closed``) or anything else special / the end of the generation (not closed). ``{"header",
    "format": "json" | "text", "body", "closed"}``, texts decoded with special tokens kept."""
    invoke = {tsp["<|content_invoke_tool_json|>"]: "json", tsp["<|content_invoke_tool_text|>"]: "text"}
    special = set(sp.values()) | set(invoke)
    out, mode, header, body, fmt = [], None, [], [], None

    def close(closed: bool):
        out.append(
            {
                "header": tok.decode(header, skip_special_tokens=False),
                "format": fmt,
                "body": tok.decode(body, skip_special_tokens=False),
                "closed": closed,
            }
        )

    for t in toks:
        if mode == "body":
            if t == sp["<|end_message|>"]:
                close(True)
                mode = None
                continue
            if t not in special:
                body.append(t)
                continue
            close(False)
            mode = None
        if t == sp["<|message_model|>"]:
            mode, header = "header", []
        elif mode == "header" and t in invoke:
            mode, fmt, body = "body", invoke[t], []
        elif mode == "header" and t in special:
            mode = None
        elif mode == "header":
            header.append(t)
    if mode == "body":
        close(False)
    return out


def round_trip_ok(tok, prompt: str, effort: str | None, p_ids: list[int], toks: list[int], parts: dict, sp: dict):
    """The chat template renders (user, assistant{reasoning_content, content}) to exactly ``p_ids + toks`` (with the
    template's closing ``<|content_model_end_sampling|>`` appended when generation stopped at the answer's
    ``<|end_message|>``). ``(ok, detail)``."""
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "reasoning_content": parts["reasoning_content"], "content": parts["content"]},
    ]
    try:
        full = render_ids(tok, messages, effort)
    except Exception as e:  # noqa: BLE001
        return False, f"render failed: {type(e).__name__}: {e}"
    want = list(p_ids) + list(toks)
    if toks and toks[-1] == sp["<|end_message|>"]:
        want = want + [sp["<|content_model_end_sampling|>"]]
    if full == want:
        return True, "exact"
    at = next((i for i, (a, b) in enumerate(zip(full, want, strict=False)) if a != b), min(len(full), len(want)))
    return (
        False,
        f"diverges at {at} (render {len(full)} vs generated {len(want)}): {full[at : at + 4]} vs {want[at : at + 4]}",
    )


# =====================================================================================================================
# model loading, weight banks


def _spec():
    import inkling2_self_spec  # noqa: PLC0415 - beside this file; imports torch / transformers

    return inkling2_self_spec


def snapshot(repo: str, rev: str | None) -> str:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return snapshot_download(repo, revision=rev, local_files_only=True)


def mini_path() -> str:
    return snapshot(os.environ.get("INKLING_REPO", "thinkingmachines/Inkling-2-Mini"), os.environ.get("INKLING_REV"))


def checkpoint_keys(path: str) -> list[str]:
    index = Path(path) / "model.safetensors.index.json"
    if index.exists():
        return sorted(json.loads(index.read_text())["weight_map"])
    from safetensors import safe_open  # noqa: PLC0415

    keys = []
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt") as h:
            keys += list(h.keys())
    return sorted(keys)


def load_checkpoint(path: str, experts: str):
    """``(model, loading_info, seconds)``: bf16, eager attention, the whole model on ``cuda:0`` (CPU without a GPU)."""
    import torch  # noqa: PLC0415
    from transformers.models.inkling2_loop.modeling_inkling2_loop import (  # noqa: PLC0415
        Inkling2LoopForConditionalGeneration,
    )

    spec = _spec()
    ngpu = torch.cuda.device_count()
    if ngpu:
        spec.patch_gpu_dequant()
    t0 = time.time()
    kw = dict(
        local_files_only=True,
        dtype=torch.bfloat16 if ngpu else torch.float32,
        low_cpu_mem_usage=True,
        attn_implementation="eager",
        **spec.placement(None, min(ngpu, 1)),
    )
    try:
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(path, output_loading_info=True, **kw)
    except TypeError:
        model, info = Inkling2LoopForConditionalGeneration.from_pretrained(path, **kw), {}
    model.eval()
    model.config.text_config._experts_implementation = experts
    info = {k: sorted(map(str, v)) if isinstance(v, (list, set, tuple)) else str(v) for k, v in dict(info).items()}
    return model, info, time.time() - t0


def forward_config(model) -> dict:
    cfg = model.config.text_config.to_dict()
    if isinstance(cfg.get("loop_config"), dict):
        cfg["loop_config"] = {k: v for k, v in cfg["loop_config"].items() if k not in LOOP_CONFIG_IGNORED}
    return {k: v for k, v in sorted(cfg.items()) if k not in SWAP_IGNORED_FIELDS}


class WeightBank:
    """Named host copies of the resident module's full ``state_dict``; ``use(name)`` copies one back in place."""

    def __init__(self):
        self.banks: dict[str, dict] = {}
        self.configs: dict[str, dict] = {}
        self.current: str | None = None
        self.swap_s: list[float] = []

    def capture(self, name: str, model) -> None:
        import torch  # noqa: PLC0415

        t0 = time.time()
        with torch.no_grad():
            self.banks[name] = {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}
        self.configs[name] = forward_config(model)
        self.current = name
        log(f"bank {name}: {len(self.banks[name])} tensors to host in {time.time() - t0:.1f}s")

    def check_compatible(self) -> None:
        names = list(self.configs)
        ref = self.configs[names[0]]
        for name in names[1:]:
            diff = {k: (ref.get(k), self.configs[name].get(k)) for k in set(ref) | set(self.configs[name])}
            diff = {k: v for k, v in diff.items() if v[0] != v[1]}
            if diff:
                raise RuntimeError(f"weight swap refused: {names[0]} and {name} configs differ on {diff}")
            if set(self.banks[name]) != set(self.banks[names[0]]):
                raise RuntimeError(f"weight swap refused: {names[0]} and {name} hold different tensors")

    def use(self, name: str, model) -> None:
        import torch  # noqa: PLC0415

        if self.current == name:
            return
        t0 = time.time()
        bank = self.banks[name]
        with torch.no_grad():
            for k, v in model.state_dict().items():
                v.copy_(bank[k], non_blocking=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.current = name
        self.swap_s.append(time.time() - t0)
        log(f"weights -> {name} ({self.swap_s[-1]:.1f}s)")


def _set_loop_passes(configs: list, n: int) -> None:
    for cfg in configs:
        cfg.loop_num_passes = n


def loop_configs(model) -> list:
    """Every config object (and text sub-config) in ``model`` that holds ``loop_num_passes``, deduplicated."""
    seen, out = set(), []
    for module in model.modules():
        cfg = getattr(module, "config", None)
        for level in (cfg, getattr(cfg, "text_config", None)):
            if level is not None and hasattr(level, "loop_num_passes") and id(level) not in seen:
                seen.add(id(level))
                out.append(level)
    return out


class GpuDepthWeightBank:
    """Immutable GPU copies of ONLY the LoRA-target parameters of one resident model, one set per merged adapter, so
    switching weight sets is a few hundred in-place device copies and decode runs on plain merged weights (no PEFT
    module, no hook, no per-token LoRA cost).

    ``pristine`` holds every target tensor of the untouched base. ``add(name, adapter_dir)`` attaches the adapter with
    PEFT, merges it (``merge_and_unload``: the exact op ``--merge_adapter`` runs), snapshots the merged values of the
    adapter's own targets, then restores the pristine values byte for byte. ``use(name)`` copies ``name``'s tensors in
    (every target the previous set touched but ``name`` does not goes back to pristine in the same call, so the live
    weights are always exactly one bank's state); ``use(current)`` is a no-op (0 copies). Each tensor keeps its
    parameter's own dtype and device (bf16 attention / gate down_proj, fp32 forget / message gates on Mini).

    Depth mode (Elastic-Loop): ``build(model, p2_adapter, p1_adapter)`` banks ``p2`` (264 modules: 120 attention + 144
    message gates, checked against the text_tower manifest at 2 passes) and ``p1`` (120 attention, manifest at 1
    pass); ``switch_to(depth)`` selects pristine / p2 / p1 for depth 3 / 2 / 1 and sets ``loop_num_passes``.
    """

    PRISTINE = "pristine"
    DEPTH_SETS = {3: "pristine", 2: "p2", 1: "p1"}

    def __init__(self, model, targets: list[str] | None = None):
        import torch  # noqa: PLC0415

        self._torch = torch
        self.model = model
        self.sets: dict[str, dict] = {}
        self.adapters: dict[str, dict] = {}
        self.current = self.PRISTINE
        self.dirty = False  # a switch is in progress / failed: the live targets are in an unknown state
        self.depth: int | None = None
        self.copies = 0  # tensor copies issued by use(), for accounting / tests
        self._configs = loop_configs(model)
        self._params: dict = {}
        self._targets: list[str] = []
        self.sets[self.PRISTINE] = {}
        if targets:
            self._extend_pristine(targets)

    # -- building -----------------------------------------------------------------------------------------------------
    def _named_params(self) -> dict:
        return dict(self.model.named_parameters())

    def _extend_pristine(self, params: list[str]) -> None:
        live = self._named_params()
        missing = [n for n in params if n not in live]
        if missing:
            raise KeyError(f"no such parameter(s): {missing[:4]}")
        for n in params:
            if n not in self.sets[self.PRISTINE]:
                self.sets[self.PRISTINE][n] = live[n].detach().clone()
                self._targets.append(n)
        self._params = {n: live[n] for n in self._targets}

    def _require_pristine(self, where: str) -> None:
        bad = [n for n, p in self._params.items() if not self._torch.equal(p, self.sets[self.PRISTINE][n])]
        if bad:
            raise RuntimeError(f"{where}: {len(bad)} target tensor(s) differ from pristine, e.g. {bad[:3]}")

    def add(self, name: str, adapter_dir: str, expect_modules: list[str] | None = None) -> dict:
        """Merge ``adapter_dir`` onto the pristine base, snapshot its targets as set ``name``, restore pristine."""
        if name in self.sets:
            raise ValueError(f"bank set {name!r} exists")
        from peft import PeftModel  # noqa: PLC0415

        torch = self._torch
        if self.current != self.PRISTINE:
            self.use(self.PRISTINE)
        self._require_pristine(f"add({name}) before merge")
        t0 = time.time()
        peft_model = PeftModel.from_pretrained(self.model, adapter_dir)
        modules = sorted(
            n[: -len(".lora_A")].removeprefix("base_model.model.")
            for n, _ in peft_model.named_modules()
            if n.endswith(".lora_A")
        )
        if not modules:
            raise ValueError(f"{adapter_dir}: no LoRA modules were attached")
        if expect_modules is not None and modules != sorted(expect_modules):
            extra, miss = sorted(set(modules) - set(expect_modules)), sorted(set(expect_modules) - set(modules))
            raise ValueError(
                f"{adapter_dir}: adapts {len(modules)} modules, expected {len(expect_modules)} "
                f"(extra {extra[:3]}, missing {miss[:3]})"
            )
        merged = peft_model.merge_and_unload()
        if merged is not self.model:
            raise RuntimeError("merge_and_unload returned a different module object")
        left = [n for n, _ in self.model.named_modules() if "lora_" in n]
        if left:
            raise RuntimeError(f"{adapter_dir}: LoRA modules survived the merge: {left[:4]}")
        self.model.eval()
        names = [f"{m}.weight" for m in modules]
        new = [n for n in names if n not in self.sets[self.PRISTINE]]
        if new:
            # not banked yet: the pristine value is still recoverable only if it was captured before the merge
            raise RuntimeError(f"{len(new)} target(s) of {name} were not captured as pristine first: {new[:3]}")
        live = self._named_params()
        self._params = {n: live[n] for n in self._targets}
        with torch.no_grad():
            self.sets[name] = {n: live[n].detach().clone() for n in names}
            changed = sum(not torch.equal(self.sets[name][n], self.sets[self.PRISTINE][n]) for n in names)
            for n in names:
                self._params[n].copy_(self.sets[self.PRISTINE][n])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._require_pristine(f"add({name}) after restore")
        info = {
            "adapter": adapter_dir,
            "modules": len(modules),
            "changed_by_merge": changed,
            "bytes": self.set_bytes(name),
            "build_s": round(time.time() - t0, 2),
        }
        self.adapters[name] = info
        log(
            f"gpu bank {name}: {len(modules)} modules ({changed} changed by the merge), {info['bytes'] / 2**30:.3f} GiB"
        )
        return info

    @classmethod
    def build(cls, model, p2_adapter: str, p1_adapter: str):
        """Depth bank: pristine (every 2-pass manifest target), p2 (264 modules), p1 (120 attention modules)."""
        from halo.trainers.distillation.pass_distillation import text_tower_manifest  # noqa: PLC0415

        m2, gates = text_tower_manifest(model, 2)
        m1, _ = text_tower_manifest(model, 1)
        if not gates or set(m1) & set(gates) or set(m1) | set(gates) != set(m2):
            raise RuntimeError(
                f"unexpected text_tower manifest: {len(m2)} at 2 passes, {len(m1)} at 1, {len(gates)} gates"
            )
        bank = cls(model, [f"{m}.weight" for m in m2])
        bank.add("p2", p2_adapter, expect_modules=m2)
        bank.add("p1", p1_adapter, expect_modules=m1)
        bank.depth = None
        return bank

    # -- accounting ---------------------------------------------------------------------------------------------------
    def set_bytes(self, name: str) -> int:
        return sum(t.numel() * t.element_size() for t in self.sets[name].values())

    def total_bytes(self) -> int:
        return sum(self.set_bytes(n) for n in self.sets)

    def report(self) -> dict:
        def dtypes(name):
            out: dict[str, int] = {}
            for t in self.sets[name].values():
                out[str(t.dtype)] = out.get(str(t.dtype), 0) + 1
            return out

        return {
            "sets": {
                n: {
                    "tensors": len(s),
                    "bytes": self.set_bytes(n),
                    "gib": self.set_bytes(n) / 2**30,
                    "dtypes": dtypes(n),
                }
                for n, s in self.sets.items()
            },
            "total_bytes": self.total_bytes(),
            "total_gib": self.total_bytes() / 2**30,
            "adapters": self.adapters,
        }

    # -- switching ----------------------------------------------------------------------------------------------------
    def use(self, name: str) -> int:
        """Make the live target weights exactly set ``name`` (pristine elsewhere); returns the tensor copies issued.
        Forgets the cached depth: after a direct ``use`` the pass count is the caller's, so the next ``switch_to``
        always sets both weights and passes."""
        self.depth = None
        return self._use(name)

    def _use(self, name: str) -> int:
        """Switch exception safety: the bank is marked ``dirty`` before the first copy and clean only after the last;
        a copy that raises partway forces a full pristine restore (every target, whatever ``current`` says) before
        any marker changes, then re-raises. A bank left dirty (the restore itself failed) never takes the
        ``use(current)`` shortcut: the next switch starts with a full pristine restore."""
        if name == self.current and not self.dirty:
            return 0
        src = self.sets[name]
        pristine = self.sets[self.PRISTINE]
        if self.dirty:  # unknown live state: every target back to pristine first
            self.force_pristine()
        restore = [n for n in self.sets[self.current] if n not in src] if self.current != self.PRISTINE else []
        self.dirty = True
        self.depth = None
        try:
            with self._torch.no_grad():
                for n in restore:
                    self._params[n].copy_(pristine[n])
                if name == self.PRISTINE:
                    for n in self.sets[self.current]:
                        self._params[n].copy_(pristine[n])
                    n_copies = len(self.sets[self.current])
                else:
                    for n, t in src.items():
                        self._params[n].copy_(t)
                    n_copies = len(src) + len(restore)
        except BaseException:
            self.force_pristine()  # marks clean + current = pristine only if every copy lands
            raise
        self.copies += n_copies
        self.current = name
        self.dirty = False
        return n_copies

    def force_pristine(self) -> int:
        """Copy EVERY target tensor back to pristine, ignoring ``current`` (recovery after a failed switch). The bank
        stays ``dirty`` if a copy raises here; clean, ``current`` = pristine and ``depth`` unknown on success."""
        self.dirty = True
        self.depth = None
        pristine = self.sets[self.PRISTINE]
        with self._torch.no_grad():
            for n, p in self._params.items():
                p.copy_(pristine[n])
        self.copies += len(self._params)
        self.current = self.PRISTINE
        self.dirty = False
        return len(self._params)

    def switch_to(self, depth: int) -> int:
        """Weights and ``loop_num_passes`` for ``depth`` (3 pristine, 2 p2, 1 p1); no-op at the current depth."""
        if depth == self.depth and self.current == self.DEPTH_SETS[depth] and not self.dirty:
            return 0
        n = self._use(self.DEPTH_SETS[depth])
        _set_loop_passes(self._configs, depth)
        self.depth = depth
        return n

    def live_equals(self, name: str) -> dict:
        """``{"equal": bool, "mismatched": [...]}``: the live targets are exactly set ``name`` (pristine elsewhere)."""
        want = dict(self.sets[self.PRISTINE])
        want.update(self.sets[name])
        bad = [n for n, p in self._params.items() if not self._torch.equal(p, want[n])]
        return {"equal": not bad, "mismatched": bad[:5], "n_mismatched": len(bad)}


def parse_models(spec: str | None) -> dict[str, str]:
    models = {"mini": "mini", "varloop": "varloop"}
    for part in (spec or "").split(","):
        if part.strip():
            name, value = part.split("=", 1)
            models[name.strip()] = value.strip()
    return models


def parse_arms(spec: str) -> list[tuple[str, int]]:
    arms = []
    for part in spec.split(","):
        name, passes = part.strip().rsplit(":", 1)
        if int(passes) < 1:
            raise ValueError(f"bad arm {part}")
        arms.append((name, int(passes)))
    return arms


def resolve_path(value: str, args) -> str:
    if value == "mini":
        return mini_path()
    if value == "varloop":
        return args.varloop_path or snapshot(VARLOOP_REPO, args.varloop_rev)
    if value.startswith("path:"):
        return os.path.expanduser(value[5:])
    raise ValueError(value)


class Models:
    """The resident model and its weight banks for every model name the arms use."""

    def __init__(self, args, names: list[str]):
        self.args = args
        self.specs = parse_models(args.models)
        self.names = names
        self.bank = WeightBank()
        self.R = None
        self.model = None
        self.info: dict = {"models": {}}
        self.live_adapter = False

    def _runner(self):
        self.R = _spec().Runner(self.model)
        hooks = [n for n, m in self.model.named_modules() if hasattr(m, "_hf_hook")]
        if hooks:
            raise RuntimeError(f"accelerate hooks survived: {hooks[:4]}")

    def _drop(self):
        """Free the resident model before the next load (a 71 GB MIG holds one 53 GB model, never two)."""
        import torch  # noqa: PLC0415

        self.model, self.R = None, None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            held = torch.cuda.memory_allocated() / 2**30
            log(f"dropped the resident model: {held:.2f} GiB still allocated")
            if held > 2:
                raise RuntimeError(f"the previous model was not freed ({held:.1f} GiB still allocated)")

    def load_all(self, first: str | None = None, on_loaded=None) -> None:
        """Load every needed base checkpoint (``first`` first; ``on_loaded(name, model, path, info)`` runs right after
        each load), bank them, merge adapters; leave the resident module holding the last bank."""
        bases, adapters = [], []
        for name in self.names:
            value = self.specs[name]
            if value.startswith("adapter:"):
                adapters.append(name)
                if "mini" not in bases:
                    bases.append("mini")
            elif name not in bases:
                bases.append(name)
        if first in bases:
            bases.remove(first)
            bases.insert(0, first)
        # Bank only when the arms switch between weight sets: an adapter's own base (``mini`` with no ``mini:`` arm)
        # is loaded under it, never run, so one adapter alone (merged or live) needs no bank.
        need_bank = sum(b in self.names for b in bases) + len(adapters) > 1
        if adapters and not self.args.merge_adapter and need_bank:
            raise ValueError("a live (unmerged) adapter runs alone: give it its own run or use --merge_adapter")
        if getattr(self.args, "gpu_bank", False):
            self._load_gpu_bank(bases, adapters, on_loaded)
            return
        for name in bases:
            if self.model is not None:
                self._drop()
            path = resolve_path(self.specs.get(name, name), self.args)
            # straight into self.model: a local reference would keep this model alive through the next load
            self.model, linfo, secs = load_checkpoint(path, self.args.experts)
            self.info["models"][name] = {"path": path, "load_s": round(secs, 1), "loading_info": linfo}
            log(f"loaded {name} from {path} in {secs:.0f}s")
            if on_loaded is not None:
                self._runner()
                on_loaded(name, self.model, path, linfo)
            if need_bank:
                self.bank.capture(name, self.model)
        for name in adapters:
            adir = os.path.expanduser(self.specs[name].split(":", 1)[1])
            if need_bank:
                self.bank.use("mini", self.model)
            if self.args.merge_adapter:
                self.model, n_lora = _spec().merge_backbone_adapter(self.model, adir)
            else:
                from peft import PeftModel  # noqa: PLC0415

                PeftModel.from_pretrained(self.model, adir).eval()
                n_lora = sum(1 for n, _ in self.model.named_modules() if n.endswith("lora_A"))
                self.live_adapter = True
            self.info["models"][name] = {"adapter": adir, "lora_modules": n_lora, "merged": self.args.merge_adapter}
            if need_bank:
                self.bank.capture(name, self.model)
        if need_bank:
            self.bank.check_compatible()
        self._runner()
        self.info["banked"] = need_bank

    def _load_gpu_bank(self, bases: list[str], adapters: list[str], on_loaded) -> None:
        """``--gpu_bank``: Mini loaded once; each adapter merged, its target tensors banked on the GPU
        (:class:`GpuDepthWeightBank`), pristine restored. Swaps are in-place device copies of the targets only."""
        if bases != ["mini"] or not adapters or not self.args.merge_adapter:
            raise ValueError("--gpu_bank banks merged adapters over Mini (arms: mini and/or NAME=adapter:DIR only)")
        if parse_models(self.args.models).get("mini", "mini") != "mini":
            raise ValueError("--gpu_bank loads the stock Mini snapshot: a --models mini=... override is refused")
        from halo.trainers.distillation.pass_distillation import text_tower_manifest  # noqa: PLC0415

        path = resolve_path("mini", self.args)
        self.model, linfo, secs = load_checkpoint(path, self.args.experts)
        self.info["models"]["mini"] = {"path": path, "load_s": round(secs, 1), "loading_info": linfo}
        log(f"loaded mini from {path} in {secs:.0f}s")
        if on_loaded is not None:
            self._runner()
            on_loaded("mini", self.model, path, linfo)
        manifest, _ = text_tower_manifest(self.model, 2)
        self.gpu_bank = GpuDepthWeightBank(self.model, [f"{m}.weight" for m in manifest])
        for name in adapters:
            adir = os.path.expanduser(self.specs[name].split(":", 1)[1])
            binfo = self.gpu_bank.add(name, adir)
            self.info["models"][name] = {"adapter": adir, "lora_modules": binfo["modules"], "merged": True}
        self.info["gpu_bank"] = self.gpu_bank.report()
        self.info["banked"] = "gpu"
        self._runner()

    def use(self, name: str) -> None:
        if self.info.get("banked") == "gpu":
            self.gpu_bank.use(GpuDepthWeightBank.PRISTINE if name == "mini" else name)
            self.bank.current = name
        elif self.info.get("banked"):
            self.bank.use(name, self.model)


# =====================================================================================================================
# decoding


def set_passes(R, n: int) -> None:
    for module in R.model.modules():
        cfg = getattr(module, "config", None)
        for level in (cfg, getattr(cfg, "text_config", None)):
            if level is not None and hasattr(level, "loop_num_passes"):
                level.loop_num_passes = n


def _cuda_sync() -> None:
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def greedy_one(R, ids: list[int], max_new: int, rule: StopRule, setup=None, clock=time.perf_counter):
    """Batch-1 greedy through ``Runner.stock_forward``: ``(tokens, prefill_s, total_s)``. The timer has the speculative
    arm's boundaries (``inkling2_specdec.spec_decode``): ONE sync before the clock starts, before ``setup()`` (the
    arm selection, when the caller passes it), the cache construction and the prefill; ONE sync after the last token
    and its stop check. ``prefill_s`` is read at the first token's argmax (a host readback; no extra sync)."""
    import torch  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    sync = _spec().sync_all
    sync()
    t0 = clock()
    if setup is not None:
        setup()
    cache = DynamicCache(config=R.cfg)
    with torch.inference_mode():
        logits = R.stock_forward(torch.tensor([ids], device=R.embed_device), cache, last=1)[-1]
        toks = [int(logits.argmax())]
        t_prefill = clock() - t0
        while len(toks) < max_new and not rule.done(toks):
            logits = R.stock_forward(torch.tensor([[toks[-1]]], device=R.embed_device), cache)[-1]
            toks.append(int(logits.argmax()))
    sync()
    return toks, t_prefill, clock() - t0


def greedy_batch(R, batch: list[list[int]], max_new: int, rule: StopRule, pad_id: int):
    """Left-padded batched greedy (``inkling2_silent_pyexec.batch_forward``): ``([(tokens, done_s)], prefill_s,
    total_s)``; a row stops at the stop rule or ``max_new`` tokens."""
    import inkling2_silent_pyexec as PYX  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    dev = R.embed_device
    width = max(len(x) for x in batch)
    ids = torch.tensor([[pad_id] * (width - len(x)) + list(x) for x in batch], device=dev)
    attn = torch.tensor([[0] * (width - len(x)) + [1] * len(x) for x in batch], device=dev)
    pos = (attn.cumsum(-1) - 1).clamp(min=0)
    cache = DynamicCache(config=R.cfg)
    sync = _spec().sync_all
    sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        nxt = PYX.batch_forward(R, ids, attn, pos, cache).argmax(-1)
        toks = [[t] for t in nxt.tolist()]
        sync()
        t_prefill = time.perf_counter() - t0
        done = [t_prefill if (rule.done(t) or max_new <= 1) else None for t in toks]
        while any(d is None for d in done):
            attn = torch.cat([attn, attn.new_ones(len(batch), 1)], dim=1)
            pos = pos[:, -1:] + 1
            nxt = PYX.batch_forward(R, nxt[:, None], attn, pos, cache).argmax(-1)
            now = time.perf_counter() - t0
            for b, t in enumerate(nxt.tolist()):
                if done[b] is None:
                    toks[b].append(t)
                    if rule.done(toks[b]) or len(toks[b]) >= max_new:
                        done[b] = now
    sync()
    return [(toks[b], done[b]) for b in range(len(batch))], t_prefill, time.perf_counter() - t0


def batch_parity(R, prompts: list[list[int]], batch_size: int, n_tokens: int, rule: StopRule, pad_id: int) -> dict:
    singles = [greedy_one(R, p, n_tokens, rule)[0] for p in prompts]
    mism = []
    for i in range(0, len(prompts), batch_size):
        rows, _, _ = greedy_batch(R, prompts[i : i + batch_size], n_tokens, rule, pad_id)
        for j, (toks, _) in enumerate(rows):
            ref = singles[i + j]
            n = min(len(ref), len(toks))
            first = next((k for k in range(n) if ref[k] != toks[k]), None if len(ref) == len(toks) else n)
            if first is not None:
                mism.append({"item": i + j, "first_diff": first})
    return {"items": len(prompts), "tokens": n_tokens, "mismatched_items": len(mism), "mismatches": mism}


class RunnerSpecBackend:
    """``inkling2_specdec.SpecBackend`` on the resident Mini (``--gpu_bank``): the draft is bank set ``draft`` (a
    merged adapter) at ``draft_passes`` passes, the verifier the pristine set at ``verify_passes``; one KV cache each
    (``DynamicCache``: 24 cache layers at 1 pass, 48 at 3, extended by the model's own forward), both driven through
    ``Runner.stock_forward`` (the exact forward ``greedy_one`` runs). Rollback is the self-spec decoder's: past
    recording switched on after each cache's first forward, then ``crop`` of every cache layer (sliding-window keys and
    short-conv states included). A forward under the wrong bank state raises."""

    def __init__(self, models, draft: str, draft_passes: int = 1, verify_passes: int = 3):
        if models.info.get("banked") != "gpu":
            raise ValueError("speculative arms need --gpu_bank (the draft and the verifier share one resident Mini)")
        self.R, self.bank = models.R, models.gpu_bank
        if draft not in self.bank.sets or draft == GpuDepthWeightBank.PRISTINE:
            raise ValueError(f"draft {draft!r} is not a merged adapter in the GPU bank ({sorted(self.bank.sets)})")
        self.draft, self.dp, self.vp = draft, draft_passes, verify_passes
        self.spec = _spec()
        self.dcache = self.vcache = None
        self.live: str | None = None

    def _set(self, name: str, passes: int, live: str) -> None:
        self.bank.use(name)
        _set_loop_passes(self.bank._configs, passes)
        if self.R.passes != passes:
            raise RuntimeError(f"bank switch left loop_num_passes={self.R.passes}, wanted {passes}")
        self.live = live

    def use_draft(self) -> None:
        self._set(self.draft, self.dp, "draft")

    def use_verifier(self) -> None:
        self._set(GpuDepthWeightBank.PRISTINE, self.vp, "verifier")

    def _need(self, live: str) -> None:
        if self.live != live:
            raise RuntimeError(f"{live} forward with the bank in state {self.live!r}")

    def _layers_at(self, passes: int) -> int:
        return self.R.L + (passes - 1) * self.R.nloop

    def _fwd(self, tokens: list[int], cache, last):
        import torch  # noqa: PLC0415

        return self.R.stock_forward(torch.tensor([list(tokens)], device=self.R.embed_device), cache, last=last)

    def _new_cache(self):
        from transformers import DynamicCache  # noqa: PLC0415

        return DynamicCache(config=self.R.cfg)

    def verifier_prefill(self, ids: list[int]):
        self._need("verifier")
        self.vcache = self._new_cache()
        logits = self._fwd(ids, self.vcache, 1)[-1]
        if len(self.vcache.layers) != self._layers_at(self.vp):
            raise RuntimeError(f"verifier cache has {len(self.vcache.layers)} layers, expected {self._layers_at(self.vp)}")
        self.spec.activate_recording(self.vcache.layers)
        return logits

    def draft_forward(self, tokens: list[int]):
        self._need("draft")
        first = self.dcache is None
        if first:
            self.dcache = self._new_cache()
        logits = self._fwd(tokens, self.dcache, 1)[-1]
        if first:
            if len(self.dcache.layers) != self._layers_at(self.dp):
                raise RuntimeError(f"draft cache has {len(self.dcache.layers)} layers, expected {self._layers_at(self.dp)}")
            self.spec.activate_recording(self.dcache.layers)
        return logits

    def verify_forward(self, tokens: list[int]):
        self._need("verifier")
        return self._fwd(tokens, self.vcache, None)

    def crop_draft(self, n: int) -> None:
        self.spec.crop_layers(self.dcache.layers, n)

    def crop_verifier(self, n: int) -> None:
        self.spec.crop_layers(self.vcache.layers, n)

    def sync(self) -> None:
        _cuda_sync()

    def reset(self) -> None:
        self.dcache = self.vcache = None


def spec_one(models, sa: SD.SpecArm, ids: list[int], max_new: int, rule: StopRule, done=None, **kw) -> dict:
    """One greedy speculative generation (``inkling2_specdec.spec_decode``) on the resident Mini; leaves the bank
    pristine at ``sa.verify_passes`` (``Models.use("mini")``'s state), also after an exception (a dirty bank gets a
    full pristine restore). ``done`` replaces ``rule.done`` (the untimed divergence replay stops early with it)."""
    import torch  # noqa: PLC0415

    be = RunnerSpecBackend(models, sa.draft, sa.draft_passes, sa.verify_passes)
    bank = models.gpu_bank
    try:
        with torch.inference_mode():
            res = SD.spec_decode(be, ids, k=sa.k, tau=sa.tau, max_new=max_new, done=done or rule.done,
                                 lookup=sa.lookup, **kw)  # fmt: skip
    finally:
        if bank.dirty or bank.current != GpuDepthWeightBank.PRISTINE:  # a failed switch / restore: full restore
            bank.force_pristine()  # before any marker below changes; raises (bank stays dirty) if a copy fails
        _set_loop_passes(bank._configs, sa.verify_passes)
        models.bank.current = "mini"
    if models.gpu_bank.current != GpuDepthWeightBank.PRISTINE or models.R.passes != sa.verify_passes:
        raise RuntimeError("speculative decode did not restore the pristine verifier")
    return res


def spec_record(tok, sp, item, sa: SD.SpecArm, p_ids, res: dict, rule, effort, max_new: int | None = None) -> dict:
    """:func:`make_record` for a speculative generation (every field a static arm's record has, so the graders and
    analyses read it unchanged; ``passes`` is the verifier's), plus ``spec`` (rounds, accepted per round, histograms,
    draft steps, verify widths; the time breakdown in diagnostics mode only) and the arm's settings; ``max_new``
    (the cap the decode ran with) is recorded as ``max_new_tokens`` when given."""
    r = make_record(tok, sp, item, sa.model, sa.verify_passes, p_ids, res["tokens"], rule, res["prefill_s"],
                    res["total_s"], effort, 1, res["total_s"])  # fmt: skip
    t = res["stats"]["time_s"]  # the switch split exists only in diagnostics mode (timed mode: not measured)
    r.update(arm=sa.arm, route_sec=0.0, switch_sec=t.get("switch"), spec_draft=sa.draft, spec_k=sa.k, spec_tau=sa.tau,
             spec_draft_passes=sa.draft_passes, spec=res["stats"])  # fmt: skip
    if sa.lookup is not None:
        r.update(spec_lookup={"min_n": sa.lookup.min_n, "max_n": sa.lookup.max_n, "L": sa.lookup.L})
    if max_new is not None:
        r["max_new_tokens"] = int(max_new)
    return r


def eval_arms(args) -> tuple[list[tuple[str, int]], list[SD.SpecArm]]:
    """``--arms`` -> (static ``MODEL:PASSES`` arms, speculative ``spec<DRAFT>:K[:tau]`` arms). Without a speculative
    arm the static list is exactly ``parse_arms(args.arms)``."""
    static, spec_arms = SD.split_arms(args.arms)
    if not spec_arms:
        return parse_arms(args.arms), []
    if getattr(args, "router", "none") not in (None, "none") or serve_arms(args):
        raise SystemExit("speculative arms run without --router / --serve_arms")
    if not args.gpu_bank or not args.merge_adapter:
        raise SystemExit("speculative arms need --gpu_bank --merge_adapter (one resident Mini, merged draft in the bank)")
    specs = parse_models(args.models)
    for sa in spec_arms:
        if not specs.get(sa.draft, "").startswith("adapter:"):
            raise SystemExit(f"{sa.arm}: the draft {sa.draft!r} must be a --models {sa.draft}=adapter:DIR")
    return (parse_arms(static) if static else []), spec_arms


# grade fields every record carries under its own name; the rest of a grade goes to ``grade_detail``
GRADE_CORE = (
    "parse_ok", "correct", "pred", "method", "truncated", "grader_version", "capability_grader_version", "fail_reasons",
)  # fmt: skip


# the item fields that are a capability domain's grading target when it has no scalar ``answer`` (``gold`` is null):
# copied onto its records so a paired report can check that every arm was graded against the same target (cap6)
GOLD_FIELDS = E.CE.TARGET_FIELDS
# what ``--blind_outcomes`` (fresh probe A) keeps out of every journal, summary and log line: the verdicts and the
# decoded texts a verdict can be read from (a record keeps its token ids, timing and grading target)
BLIND_FIELDS = ("correct", "parse_ok", "pred", "grade_method", "grade_fail_reasons", "reasoning_content", "content",
                "grade_detail", "truncated", "natural_transition", "thinking_tokens", "answer_tokens")  # fmt: skip


PROBE_LABEL = ("EXPLORATORY fresh-probe diagnostic (non-sealed, never pooled into a registered result; domains are "
               "the graders', e.g. templated arithmetic grades as gsm8k)")  # fmt: skip


def blind_record(r: dict) -> dict:
    """``r`` without :data:`BLIND_FIELDS`, marked ``blind_outcomes`` (fresh probe A's journal)."""
    return {**{k: v for k, v in r.items() if k not in BLIND_FIELDS}, "blind_outcomes": True}


def probe_stop(args) -> float | None:
    """The stop epoch ``--stop_file`` holds now (``None``: no file option; a missing / unreadable file: stop now)."""
    if not getattr(args, "stop_file", None):
        return None
    try:
        return float(Path(os.path.expanduser(args.stop_file)).read_text().strip())
    except (OSError, ValueError):
        return 0.0


def make_record(tok, sp, item, model_name, passes, p_ids, toks, rule, prefill, total, effort, batch_size, gpu_s):
    parts = parse_generation(tok, toks, sp)
    truncated = not rule.done(toks)
    segments = (
        tool_call_segments(tok, toks, sp, special_ids(tok, TOOL_SPECIAL)) if item["domain"] in E.TOOL_DOMAINS else None
    )
    grade = E.grade_item(
        item,
        parts["content"],
        truncated=truncated,
        reasoning_text=parts["reasoning_content"],
        answer_tokens=len(parts["answer_ids"]),
        thinking_tokens=len(parts["thinking_ids"]),
        tool_segments=segments,
    )
    detail = {k: v for k, v in grade.items() if k not in GRADE_CORE}
    if segments is not None:
        detail["tool_call_segments"] = segments
    decode = max(0.0, total - prefill)
    record = {
        "arm": f"{model_name}:{passes}",
        "model": model_name,
        "passes": passes,
        "id": item["id"],
        "domain": item["domain"],
        "source": item.get("source"),
        "effort": effort,
        "correct": grade["correct"],
        "parse_ok": grade["parse_ok"],
        "pred": grade["pred"],
        "grade_method": grade["method"],
        "grader_version": grade["grader_version"],
        "gold": item.get("answer"),
        "grade_fail_reasons": grade.get("fail_reasons", []),
        "truncated": truncated,
        "natural_transition": parts["natural_transition"],
        "reasoning_content": parts["reasoning_content"],
        "content": parts["content"],
        "thinking_tokens": len(parts["thinking_ids"]),
        "answer_tokens": len(parts["answer_ids"]),
        "total_tokens": len(toks),
        "prompt_tokens": len(p_ids),
        # what the chat template renders for (prompt, trace): the closing <|content_model_end_sampling|> is added
        # after an answer's <|end_message|> (round_trip_ok); the trainer drops rows longer than its max_length
        "rendered_tokens": len(p_ids) + len(toks) + (1 if toks and toks[-1] == sp["<|end_message|>"] else 0),
        "prefill_sec": prefill,
        "decode_sec": decode,
        "total_sec": total,
        "gpu_sec": gpu_s,
        "ms_per_tok": 1000.0 * decode / max(1, len(toks) - 1),
        "batch_size": batch_size,
        "prompt_token_ids": list(p_ids),
        "generated_token_ids": list(toks),
    }
    if "capability_grader_version" in grade:  # capability eval rows only: math / Python / general keep their fields
        record["capability_grader_version"] = grade["capability_grader_version"]
    for k in GOLD_FIELDS.get(item["domain"], ()):  # a target that is no scalar ``answer``, for paired-report checks
        record[k] = item.get(k)
    if "probe_stage" in item:  # a fresh probe item (research/elastic_loop/fresh): its provenance stays with the record
        record["probe_stage"] = item["probe_stage"]
        record["probe_family"] = item.get("family")
    if detail:
        record["grade_detail"] = detail
    return record


# =====================================================================================================================
# summaries


def ifeval_stats(rs: list[dict]) -> dict:
    """IFEval's instruction-level strict / loose accuracy and prompt-level loose accuracy over the records that carry
    them (prompt-level strict is ``accuracy``); empty when none do."""
    details = [r["grade_detail"] for r in rs if "instruction_strict" in r.get("grade_detail", {})]
    if not details:
        return {}
    n_inst = sum(len(d["instruction_strict"]) for d in details)
    return {
        "ifeval_prompts": len(details),
        "ifeval_instructions": n_inst,
        "ifeval_prompt_strict": sum(all(d["instruction_strict"]) for d in details) / len(details),
        "ifeval_prompt_loose": sum(d["prompt_loose"] for d in details) / len(details),
        "ifeval_instruction_strict": sum(sum(d["instruction_strict"]) for d in details) / max(1, n_inst),
        "ifeval_instruction_loose": sum(sum(d["instruction_loose"]) for d in details) / max(1, n_inst),
    }


def mmlu_pro_strict_pred(r: dict) -> str:
    """A MMLU-Pro record's Strict-Explicit letter (``CE.extract_choice_strict``): ``grade_detail["strict_pred"]``, or
    for a record without it the primary letter when an explicit stage found it ("" = no answer)."""
    detail = r.get("grade_detail") or {}
    if "strict_pred" in detail:
        return detail["strict_pred"]
    return (r.get("pred") or "") if r.get("grade_method") in E.CE.EXPLICIT_METHODS else ""


def mmlu_pro_stats(rs: list[dict]) -> dict:
    """The MMLU-Pro parse-robustness check (NEON-mmlu-pro-scoring.md Section 4) over the MMLU-Pro records in ``rs``:
    count and rate of each extraction ``method``, primary and Strict-Explicit accuracy, and how often the two agree on
    the letter and on correctness; empty when there are none."""
    sub = [r for r in rs if r["domain"] == "mmlu_pro"]
    if not sub:
        return {}
    n = len(sub)
    strict = [mmlu_pro_strict_pred(r) for r in sub]
    strict_ok = [p != "" and p == r.get("gold") for p, r in zip(strict, sub, strict=True)]
    methods = {m: sum(r.get("grade_method") == m for r in sub) for m in E.CE.MMLU_PRO_METHODS}
    return {
        "mmlu_pro": {
            "n": n,
            "accuracy": sum(bool(r["correct"]) for r in sub) / n,
            "strict_accuracy": sum(strict_ok) / n,
            "agreement_pred": sum(p == (r.get("pred") or "") for p, r in zip(strict, sub, strict=True)) / n,
            "agreement_correct": sum(ok == bool(r["correct"]) for ok, r in zip(strict_ok, sub, strict=True)) / n,
            "methods": methods,
            "method_rates": {m: c / n for m, c in methods.items()},
        }
    }


def summarize(records: list[dict], arms: list[str]) -> dict:
    by_arm = {a: [r for r in records if r["arm"] == a] for a in arms}
    complete = None
    for rs in by_arm.values():
        ids = {r["id"] for r in rs}
        complete = ids if complete is None else complete & ids
    complete = complete or set()

    def stats(rs: list[dict]) -> dict:
        if not rs:
            return {"n": 0}
        n = len(rs)
        correct = sum(r["correct"] for r in rs)
        gpu_min = sum(r.get("gpu_sec", r["total_sec"]) for r in rs) / 60
        out = {
            "n": n,
            "accuracy": correct / n,
            "correct": correct,
            "parse_rate": sum(r["parse_ok"] for r in rs) / n,
            "truncation_rate": sum(r["truncated"] for r in rs) / n,
            "natural_transition_rate": sum(r["natural_transition"] for r in rs) / n,
            "mean_thinking_tokens": statistics.mean(r["thinking_tokens"] for r in rs),
            "mean_total_tokens": statistics.mean(r["total_tokens"] for r in rs),
            "mean_latency_s": statistics.mean(r["total_sec"] for r in rs),
            "p95_latency_s": p95([r["total_sec"] for r in rs]),
            "mean_ms_per_tok": statistics.mean(r["ms_per_tok"] for r in rs),
            "verified_solves_per_gpu_min": correct / gpu_min if gpu_min > 0 else 0.0,
        }
        out.update(ifeval_stats(rs))
        out.update(mmlu_pro_stats(rs))
        unknown = sum(bool(r.get("grade_detail", {}).get("tool_call_unknown_format")) for r in rs)
        if unknown:  # BFCL calls in an unverified encoding: graded wrong, counted so they are inspected
            out["tool_call_unknown_format"] = unknown
        domains = sorted({r["domain"] for r in rs})
        if len(domains) > 1:
            out["by_domain"] = {
                d: {
                    "n": len(sub),
                    "accuracy": sum(r["correct"] for r in sub) / len(sub),
                    "mean_total_tokens": statistics.mean(r["total_tokens"] for r in sub),
                    "truncation_rate": sum(r["truncated"] for r in sub) / len(sub),
                    **ifeval_stats(sub),
                }
                for d in domains
                for sub in [[r for r in rs if r["domain"] == d]]
            }
        return out

    return {
        "arms": {a: stats(rs) for a, rs in by_arm.items()},
        "paired_items": len(complete),
        "paired": {a: stats([r for r in rs if r["id"] in complete]) for a, rs in by_arm.items()},
    }


def table(summary: dict) -> str:
    head = "| arm | n | acc | parse | trunc | natural | think | total | mean s | p95 s | ms/tok | solves/GPU-min |"
    lines = [f"paired items: {summary['paired_items']}", head, "|" + "---|" * 12]
    for arm, s in summary["paired"].items():
        if not s.get("n"):
            continue
        lines.append(
            f"| {arm} | {s['n']} | {s['accuracy']:.3f} | {s['parse_rate']:.2f} | {s['truncation_rate']:.2f} | "
            f"{s['natural_transition_rate']:.2f} | {s['mean_thinking_tokens']:.0f} | {s['mean_total_tokens']:.0f} | "
            f"{s['mean_latency_s']:.1f} | {s['p95_latency_s']:.1f} | {s['mean_ms_per_tok']:.1f} | "
            f"{s['verified_solves_per_gpu_min']:.2f} |"
        )
        for d, ds in s.get("by_domain", {}).items():
            lines.append(
                f"|   {d} | {ds['n']} | {ds['accuracy']:.3f} | | {ds['truncation_rate']:.2f} | | | "
                f"{ds['mean_total_tokens']:.0f} | | | | |"
            )
    mmlu = {arm: s["mmlu_pro"] for arm, s in summary["paired"].items() if "mmlu_pro" in s}
    if mmlu:
        methods = E.CE.MMLU_PRO_METHODS
        lines += ["", "MMLU-Pro extraction (paired items): method rates, Strict-Explicit (no last_letter) accuracy"]
        lines += ["| arm | n | acc | strict acc | agree pred | " + " | ".join(methods) + " |", "|---" * 11 + "|"]
        lines += [
            f"| {arm} | {m['n']} | {m['accuracy']:.3f} | {m['strict_accuracy']:.3f} | {m['agreement_pred']:.3f} | "
            + " | ".join(f"{m['method_rates'][k]:.2f}" for k in methods)
            + " |"
            for arm, m in mmlu.items()
        ]
    return "\n".join(lines)


# =====================================================================================================================
# verify_varloop


def verify_varloop(args, R, varloop_path: str, tok, mini_tok, linfo: dict) -> dict:
    """Key accounting, loop-execution counts on a fresh cache at 1 / 2 / 3 passes, tokenizer parity, finite logits."""
    import torch  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    report: dict = {"path": varloop_path, "revision": args.varloop_rev}
    vkeys, mkeys = checkpoint_keys(varloop_path), checkpoint_keys(mini_path())
    report["keys"] = {
        "varloop": len(vkeys),
        "mini": len(mkeys),
        "same_names": vkeys == mkeys,
        "only_varloop": sorted(set(vkeys) - set(mkeys))[:10],
        "only_mini": sorted(set(mkeys) - set(vkeys))[:10],
        "missing_keys": linfo.get("missing_keys", []),
        "unexpected_keys": linfo.get("unexpected_keys", [])[:20],
        "n_unexpected": len(linfo.get("unexpected_keys", [])),
        "mismatched_keys": linfo.get("mismatched_keys", []),
        "error_msgs": linfo.get("error_msgs", []),
    }
    cfg = R.model.config
    report["model_type"] = cfg.model_type
    keys_ok = (
        len(vkeys) == args.expect_keys
        and vkeys == mkeys
        and not report["keys"]["missing_keys"]
        and not report["keys"]["mismatched_keys"]
        and all(k.startswith(("mtp", "model.mtp")) for k in linfo.get("unexpected_keys", []))
    )
    # loop executions: forward pre-hooks on every layer, one fresh-cache prefill per pass count
    layers = R.lm.layers
    counts = [0] * len(layers)
    handles = [
        layer.register_forward_pre_hook(lambda m, a, kw=None, i=i: counts.__setitem__(i, counts[i] + 1))
        for i, layer in enumerate(layers)
    ]
    sp = special_ids(tok)
    probe = prompt_ids(tok, "What is 17 * 23? Answer briefly.", args.effort, sp)
    runs, logits_by_pass, nonfinite = {}, {}, {}
    try:
        for p in (1, 2, 3):
            set_passes(R, p)
            counts[:] = [0] * len(layers)
            cache = DynamicCache(config=R.cfg)
            with torch.inference_mode():
                logits = R.model(
                    input_ids=torch.tensor([probe], device=R.embed_device), cache=cache, use_cache=True
                ).logits
            loop_calls = counts[R.ls : R.le]
            other = counts[: R.ls] + counts[R.le :]
            runs[p] = {
                "loop_layer_calls": sorted(set(loop_calls)),
                "other_layer_calls": sorted(set(other)),
                "middle_layer_calls": counts[(R.ls + R.le) // 2],
                "cache_layers": len(cache.layers),
                "expected_cache_layers": R.L + (p - 1) * (R.le - R.ls),
            }
            nonfinite[p] = int((~torch.isfinite(logits.float())).sum())
            logits_by_pass[p] = logits[0, -1].float().cpu()
    finally:
        for h in handles:
            h.remove()
        set_passes(R, 3)
    report["loop_runs"] = runs
    report["nonfinite_logits"] = nonfinite
    report["argmax_by_pass"] = {p: int(v.argmax()) for p, v in logits_by_pass.items()}
    report["max_abs_logit_diff_p1_p3"] = float((logits_by_pass[1] - logits_by_pass[3]).abs().max())
    loops_ok = all(
        r["loop_layer_calls"] == [p]
        and r["other_layer_calls"] == [1]
        and r["middle_layer_calls"] == p
        and r["cache_layers"] == r["expected_cache_layers"]
        for p, r in runs.items()
    )
    # tokenizer parity
    tv, mv = tok.get_vocab(), mini_tok.get_vocab()
    samples = [
        "Hello, world!",
        "def f(x):\n    return x[::-1]",
        "\\boxed{\\frac{1}{2}}",
        "<|message_model|><|content_text|>",
    ]
    report["tokenizer"] = {
        "vocab_equal": tv == mv,
        "vocab_size": [len(tv), len(mv)],
        "special_ids_equal": special_ids(tok) == special_ids(mini_tok),
        "encode_equal": all(
            tok.encode(s, add_special_tokens=False) == mini_tok.encode(s, add_special_tokens=False) for s in samples
        ),
        "chat_template_equal": tok.chat_template == mini_tok.chat_template,
        "prompt_ids_equal": prompt_ids(tok, "x", args.effort, sp)
        == prompt_ids(mini_tok, "x", args.effort, special_ids(mini_tok)),
    }
    tok_ok = all(
        report["tokenizer"][k] for k in ("vocab_equal", "special_ids_equal", "encode_equal", "prompt_ids_equal")
    )
    finite_ok = all(v == 0 for v in nonfinite.values())
    report["checks"] = {"keys": keys_ok, "loops": loops_ok, "tokenizer": tok_ok, "finite": finite_ok}
    report["pass"] = all(report["checks"].values())
    return report


# =====================================================================================================================
# modes


def load_items(path: str, limit: int | None, start: int = 0, end: int | None = None) -> list[dict]:
    """Rows ``[start:end]`` of ``path`` (after ``limit`` truncation): an eval shard by absolute row index. Every row
    needs ``id``, ``prompt`` and ``domain``; a non-None ``answer`` too unless its domain is open-ended
    (``E.GENERAL_DOMAINS``) or a capability eval (``E.CAPABILITY_DOMAINS``), which needs the fields its scorer reads
    (``competition.capability_eval.item_problems``)."""
    return read_items(path, limit, start, end)[0]


def read_items(path: str, limit: int | None, start: int = 0, end: int | None = None) -> tuple[list[dict], str]:
    """``(load_items rows, sha256)`` of ONE read of ``path``: the digest a run records (:func:`run_fingerprint`'s
    ``data_sha256``) is of the bytes its rows were parsed from, never of a file replaced in between."""
    blob = _read_bytes(path)
    if blob is None:
        raise SystemExit(f"{path}: no data file")
    return check_items(_jsonl_rows(blob), path, limit, start, end), hashlib.sha256(blob).hexdigest()


def check_items(rows: list[dict], path: str, limit: int | None, start: int = 0, end: int | None = None) -> list[dict]:
    """:func:`load_items` of rows already read from ``path`` (for a reader that verifies the exact bytes it parsed)."""
    if limit:
        rows = rows[:limit]
    rows = rows[start:end]
    for r in rows:
        for key in ("id", "prompt", "domain"):
            if key not in r:
                raise ValueError(f"{path}: rows need '{key}'")
        if r["domain"] in E.CAPABILITY_DOMAINS:
            problems = E.CE.item_problems(r)
            if problems:
                raise ValueError(f"{path}: {r['id']} ({r['domain']}): {'; '.join(problems)}")
        elif r["domain"] not in E.GENERAL_DOMAINS and r.get("answer") is None:
            raise ValueError(f"{path}: {r['id']} ({r['domain']}) needs an 'answer'")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError(f"{path}: repeated id")
    return rows


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_bytes(path) -> bytes | None:
    """The bytes of ``path``, or ``None`` when it is no file."""
    p = Path(os.path.expanduser(str(path)))
    return p.read_bytes() if p.is_file() else None


def _jsonl_rows(blob: bytes) -> list[dict]:
    """The JSONL rows of ``blob`` (bytes already read, so the rows are exactly the bytes a digest was taken of), split
    on the JSONL record delimiter ``b"\\n"`` only: ``str.splitlines`` also breaks at U+2028 / U+2029 / U+0085, which
    a UTF-8 writer (``ensure_ascii=False``) leaves literal inside a string, and would split one record in two."""
    return [json.loads(line) for line in blob.split(b"\n") if line.strip()]


def _dir_stats(path: str) -> dict:
    """``{file: [size, mtime_ns]}`` of a local checkpoint's weights and config: cheap identity for a mutable path."""
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors")) + glob.glob(os.path.join(path, "*.json"))):
        st = os.stat(f)
        out[os.path.basename(f)] = [st.st_size, st.st_mtime_ns]
    if not out:
        raise SystemExit(f"{path}: no *.safetensors / *.json to identify the checkpoint by")
    return out


def model_identity(name: str, args) -> dict:
    """What a model name's weights are: its spec plus, for ``NAME=adapter:DIR``, the resolved base (with its files'
    sizes and mtimes for a ``--models mini=path:DIR`` override) and the bytes of the adapter's weights and config;
    for ``path:DIR``, its files' sizes and mtimes; for ``varloop``, the revision / path; for ``mini``, the snapshot."""
    specs = parse_models(args.models)
    spec = specs.get(name, name)
    entry: dict = {"spec": spec}
    if spec.startswith("adapter:"):
        adir = os.path.expanduser(spec[len("adapter:") :])
        weights = os.path.join(adir, "adapter_model.safetensors")
        if not os.path.exists(weights):
            raise SystemExit(f"{name}: no adapter_model.safetensors in {adir}")
        # an adapter loads over Mini: the resolved base, including a --models mini=path:DIR override
        entry["base"] = resolve_path(specs.get("mini", "mini"), args)
        if specs.get("mini", "mini").startswith("path:"):
            entry["base_files"] = _dir_stats(entry["base"])
        entry["files"] = {
            f: _sha256_file(os.path.join(adir, f))
            for f in ("adapter_config.json", "adapter_model.safetensors")
            if os.path.exists(os.path.join(adir, f))
        }
    elif spec == "varloop":
        entry.update(revision=args.varloop_rev, path=args.varloop_path)
    elif spec.startswith("path:"):  # a mutable local checkpoint: bind its files' sizes and mtimes
        entry["files"] = _dir_stats(os.path.expanduser(spec[len("path:") :]))
    elif spec == "mini":
        entry["path"] = mini_path()
    return entry


def run_fingerprint(args, arms: list[tuple[str, int]], data_sha256: str) -> dict:
    """Everything a saved eval record depends on besides its item: the data file's bytes (``data_sha256``: the digest
    of the bytes the run's items were parsed from, :func:`read_items`), the row window, decoding, the grader version,
    and per model :func:`model_identity`. :func:`check_fingerprint` refuses to resume into a directory whose saved
    fingerprint differs."""
    return {
        "data_sha256": data_sha256,
        "limit": args.limit,
        "start_idx": args.start_idx,
        "end_idx": args.end_idx,
        "effort": args.effort,
        "max_new_tokens": args.max_new_tokens,
        "merge_adapter": args.merge_adapter,
        "gpu_bank": args.gpu_bank,
        "experts": args.experts,  # re-checked after warm_experts (a backend fallback is refused on resume)
        "router": [args.router, args.routed_p2] + ([args.routed_p1] if args.router in ER.KINDS else []),
        **({"router_artifact_sha256": ER.sha256_file(router_artifact_path(args))} if args.router in ER.KINDS else {}),
        **({"routed_timing": ROUTED_TIMING_PROTOCOL} if args.router in ER.KINDS else {}),
        "tokenizer": mini_path(),
        "grader_version": E.GRADER_VERSION,
        "models": {name: model_identity(name, args) for name in sorted({m for m, _ in arms + serve_arms(args)})},
        # the serving / baseline split (only when given: a run without it keeps its fingerprint)
        **({"serve_arms": [f"{m}:{p}" for m, p in serve_arms(args)]} if serve_arms(args) else {}),
        **({"blind_outcomes": True} if getattr(args, "blind_outcomes", False) else {}),  # fresh probe A only
    }


def check_fingerprint(out: Path, fp: dict, records: list[dict], adopt_legacy: bool) -> None:
    """Resume only into an identical run. A saved ``fingerprint.json`` must match ``fp`` on every field and on every
    model both share (new models may be added). Records without a fingerprint (written before it existed) are adopted
    only with ``--adopt_legacy_records``. Every saved record must carry the current grader version (regrade older
    files with ``research/elastic_loop/regrade_records.py`` first), every capability record the current
    ``CAPABILITY_GRADER_VERSION`` (a fresh run: its scorers read saved segments and fields that file does not keep)
    and its grading target (``gold``, or the ``GOLD_FIELDS`` of its domain: a record the paired report cannot check is
    never counted done), and no (arm, id) may repeat."""
    keys = [(r["arm"], r["id"]) for r in records]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{out}/records.jsonl: repeated (arm, id) records")
    stale = sorted({str(r.get("grader_version")) for r in records} - {E.GRADER_VERSION})
    if stale:
        raise SystemExit(
            f"{out}/records.jsonl holds records graded by {stale}, not {E.GRADER_VERSION}: regrade them first"
        )
    cap = E.CE.CAPABILITY_GRADER_VERSION
    stale_cap = sorted(
        {str(r.get("capability_grader_version")) for r in records if r["domain"] in E.CAPABILITY_DOMAINS} - {cap}
    )
    if stale_cap:
        raise SystemExit(
            f"{out}/records.jsonl holds capability records graded by {stale_cap}, not {cap}: use a new --out"
        )
    untargeted = sorted(
        r["id"]
        for r in records
        if r["domain"] in E.CAPABILITY_DOMAINS
        and any(r.get(k) is None for k in GOLD_FIELDS.get(r["domain"], ("gold",)))
    )
    if untargeted:
        raise SystemExit(
            f"{out}/records.jsonl holds {len(untargeted)} capability records without their grading target (e.g. "
            f"{untargeted[:3]}): use a new --out"
        )
    path = out / "fingerprint.json"
    if path.exists():
        old = json.loads(path.read_text())
        diffs = [k for k in fp if k != "models" and old.get(k) != fp[k]]
        if "serve_arms" in old and "serve_arms" not in fp:  # a --serve_arms run is never resumed without it
            diffs.append("serve_arms")
        if "blind_outcomes" in old and "blind_outcomes" not in fp:  # nor a --blind_outcomes run without it
            diffs.append("blind_outcomes")
        shared = [n for n in fp["models"] if n in old.get("models", {})]
        diffs += [f"models.{n}" for n in shared if old["models"][n] != fp["models"][n]]
        if diffs:
            raise SystemExit(f"{out}: the saved run fingerprint differs in {diffs}; use a new --out")
        fp = {**fp, "models": {**old.get("models", {}), **fp["models"]}}
    elif records and not adopt_legacy:
        raise SystemExit(
            f"{out}: {len(records)} records but no fingerprint.json; pass --adopt_legacy_records only when this "
            "invocation is the one that wrote them"
        )
    unbound = sorted({r["model"] for r in records if r["arm"] != ROUTED_ARM} - set(fp["models"]))
    if unbound:
        raise SystemExit(f"{out}: saved records of models {unbound} have no recorded identity in this run")
    path.write_text(json.dumps(fp, indent=1))


ROUTED_DOMAINS = ("math", "gsm8k", "crux", "proc")  # NEON-router-final.md: the frozen domain router
ROUTED_ARM = "elastic_routed"


def route_depth(item: dict) -> int:
    """The frozen Elastic-Loop router (0 parameters): 2 passes (the 2-pass adapter) for math / code reasoning, the
    pristine 3-pass Mini for everything else."""
    return 2 if item["domain"] in ROUTED_DOMAINS else 3


def router_artifact_path(args) -> str:
    return os.path.expanduser(args.router_artifact)


def routed_arms_by_depth(args, arms: list[tuple[str, int]]) -> dict[int, tuple[str, int]]:
    """Depth -> the arm that serves it under ``--router`` (empty without one). Every serving arm must be available:
    in ``--arms`` or, with ``--serve_arms`` (:func:`serve_arms`), exactly the serve arms."""
    if args.router == "domain":
        by_depth = {2: (args.routed_p2, 2), 3: ("mini", 3)}
    elif args.router in ER.KINDS:
        by_depth = {1: (args.routed_p1, 1), 2: (args.routed_p2, 2), 3: ("mini", 3)}
    else:
        return {}
    serve = serve_arms(args)
    if serve and set(serve) != set(by_depth.values()):
        want = [f"{m}:{p}" for m, p in by_depth.values()]
        raise SystemExit(f"--serve_arms must be exactly the arms --router {args.router} serves: {want}")
    missing = [f"{m}:{p}" for m, p in by_depth.values() if (m, p) not in arms and (m, p) not in serve]
    if missing:
        raise SystemExit(f"--router {args.router} needs arms {missing}")
    return by_depth


def serve_arms(args) -> list[tuple[str, int]]:
    """``--serve_arms``: the arms a learned router may route to (loaded, never generated as baselines). With it,
    ``--arms`` lists only the baselines to generate (e.g. ``mini:3``), so a routed run does not decode every fixed
    depth arm; without it (``[]``) every serving arm is in ``--arms`` and generated, as before."""
    return parse_arms(args.serve_arms) if getattr(args, "serve_arms", None) else []


def load_router(args) -> ER.DepthRouter | None:
    """The frozen ``--router prelude|prompt`` artifact (sha256-pinned by ``--router_artifact_sha256`` when given),
    checked against this run's prompt rendering (effort) and, for the prelude probe, experts backend."""
    if args.router not in ER.KINDS:
        return None
    router = ER.load_artifact(router_artifact_path(args), args.router_artifact_sha256)
    if router.kind != args.router:
        raise SystemExit(f"--router {args.router}: {args.router_artifact} holds a {router.kind} router")
    check_router_settings(router, args)
    check_router_serving(router, args)
    log(f"router {router.kind} sha256 {router.sha256} lambda {router.lam:g}")
    return router


def check_router_serving(router: ER.DepthRouter, args) -> None:
    """Refuse to serve a router over other weights than it was fitted with: per depth, the artifact's ``serving``
    identity (research/elastic_loop/fit_router.py: the adapter files' sha256 and the base snapshot, from the
    calibration runs' fingerprints) must equal :func:`model_identity` of the model this run serves that depth with
    (``--routed_p1`` / ``--routed_p2`` / ``mini``)."""
    serving = router.meta.get("serving")
    if not serving:
        raise SystemExit("the router artifact records no serving weights (fitted before adapter binding): refit it")
    bad = []
    for d, name in ((1, args.routed_p1), (2, args.routed_p2), (3, "mini")):
        want = serving.get(str(d)) or {}
        have = {k: v for k, v in model_identity(name, args).items() if k != "spec"}
        if want.get("passes") != d or want.get("identity") != have:
            bad.append(f"depth {d}: run serves {name}, artifact fitted with {want.get('model')}")
    if bad:
        raise SystemExit(f"the router artifact was fitted with other weights ({'; '.join(bad)}): serve its own")


def check_router_settings(router: ER.DepthRouter, args) -> None:
    """Refuse a router fitted on labels or features made under other settings than this run's: the calibration run's
    prompt rendering (``effort``, the ``tokenizer`` snapshot), decoding cap (``max_new_tokens``: correctness and
    seconds, the router's labels, depend on it) and experts backend (the labels' timings), recorded in the artifact's
    ``provenance.run``; the evaluation budget (``effort``, ``max_new_tokens``) its ``feature_config`` pins (every
    kind; NEON-eval-budget.md); for a prelude router also the features' tokenizer and probe backend."""
    run = (router.meta.get("provenance") or {}).get("run") or {}
    if not run:
        raise SystemExit("the router artifact records no calibration run settings: refit it")
    have = {
        "effort": args.effort,
        "max_new_tokens": args.max_new_tokens,
        "tokenizer": mini_path(),
        "experts": args.experts,
    }
    bad = {k: (run.get(k), v) for k, v in have.items() if run.get(k) != v}
    fc = router.meta.get("feature_config") or {}
    pinned = ("effort", "max_new_tokens", *(("tokenizer", "experts") if router.needs_prelude else ()))
    bad.update({f"feature_config.{k}": (fc.get(k), have[k]) for k in pinned if fc.get(k) != have[k]})
    if bad:
        raise SystemExit(f"the router artifact was fitted under other settings (artifact, run): {bad}")


def prelude_probe(models: Models, p_ids: list[int]):
    """``(z_pre, seconds)``: the pooled pristine-prelude features of one prompt; the caller made the weights
    pristine. ``prelude_hidden`` returns host memory, so the timing covers the device work."""
    t0 = time.perf_counter()
    z = ER.pool_prelude(ER.prelude_hidden(models.R.lm, p_ids))
    return z, time.perf_counter() - t0


def canary_last_logits(R, p_ids: list[int]):
    """The stock forward's last-position logits on a fresh cache (host fp32)."""
    import torch  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    with torch.inference_mode():
        out = R.stock_forward(torch.tensor([p_ids], device=R.embed_device), DynamicCache(config=R.cfg), last=1)
    return out[-1].float().cpu()


def prelude_parity(R, p_ids: list[int]) -> float:
    """Max |difference| between :class:`ER.StopAfterPrelude` on the stock forward and the Runner's own prelude
    segment (``run_pre``) on one prompt: 0.0 or the probe is not the model's prelude."""
    import torch  # noqa: PLC0415

    hook = ER.prelude_hidden(R.lm, p_ids)
    with torch.inference_mode():
        emb = R.embed(p_ids)
        h, _ = R.run_pre(emb, R.ctx(emb, None, 0), None)
    return float(abs(hook - h[0].float().cpu().numpy()).max())


def experts_strict() -> bool:
    """``INKLING_EXPERTS_STRICT=1`` (the Modal timed runs): a failing experts backend aborts the run instead of falling
    back to eager, so no timed record or acceptance is ever made on a backend other than the requested one."""
    return os.environ.get("INKLING_EXPERTS_STRICT") == "1"


def warm_experts(models: Models, tok, sp, rule, args) -> None:
    probe = prompt_ids(tok, "Say hi.", args.effort, sp)
    try:
        greedy_one(models.R, probe, 4, rule)
    except Exception as e:  # noqa: BLE001
        if args.experts == "eager" or experts_strict():
            raise
        log(f"experts={args.experts} failed ({type(e).__name__}: {str(e)[:200]}); using eager")
        models.model.config.text_config._experts_implementation = "eager"
        args.experts = "eager"
        greedy_one(models.R, probe, 4, rule)


def capability_graders(items: list[dict]) -> dict:
    """The external grader packages the rows need, imported and checked now (IFEval: ``lm-eval[ifeval]`` and NLTK's
    ``punkt_tab``); ``{}`` when none is needed."""
    if any(it["domain"] == "ifeval" for it in items):
        return {"ifeval": E.CE.ifeval_backend()}
    return {}


INITIAL_ROUTED_STATE = ("mini", 3)  # a routed stream starts on the loaded model: pristine stock Mini, 3 passes
# the learned router's live timing protocol (bound in the run fingerprint: a resume never mixes protocols). v2: each
# routed span starts from the previous ROUTED request's state; a routed record and the static record of the chosen arm
# are ONE generation (same ``generation_sha256``; the routed ``generation_sec`` is the static ``total_sec``), written
# together, and an unpaired half is dropped on resume (:func:`drop_unpaired_routed`)
ROUTED_TIMING_PROTOCOL = ER.ROUTED_TIMING_PROTOCOL


def routed_stream_state(records: list[dict]) -> tuple[str, int]:
    """The weight state the previous ROUTED request left (model, passes): the last saved routed record's
    ``routed_to`` (records are appended in arrival order, so this also holds on resume), else
    :data:`INITIAL_ROUTED_STATE`."""
    for r in reversed(records):
        if r["arm"] == ROUTED_ARM and r.get("routed_to"):
            m, passes = str(r["routed_to"]).rsplit(":", 1)
            return m, int(passes)
    return INITIAL_ROUTED_STATE


def routed_generation(models: Models, router, routed_by_depth, tok, sp, item, p_ids, rule, args, prev=None):
    """One live routed request under a learned router: ``(routed record, static record of the chosen arm)``.

    The routed requests of a run form one stream in arrival (data) order, as a deployment would serve them: before
    the span, OUTSIDE the timer, the weights and pass count are set to ``prev``, the state the previous routed request
    left (:func:`routed_stream_state`; the static benchmark arms run in between are scaffolding a deployment never
    runs, so whatever they left resident must not decide whether this request pays a switch). Then one timed span
    (CUDA-synchronized at both ends): bank -> pristine and the prelude probe (prelude router, no tools), the router's
    decision, the bank / pass switch to the chosen depth, then greedy generation to its final sync. ``route_sec``
    covers everything before the depth switch (``probe_sec`` the probe alone), ``switch_sec`` the depth switch,
    ``total_sec`` / ``gpu_sec`` the whole span; ``weight_switches`` counts the weight-set changes inside the span
    (pristine restore for the probe, then the chosen depth's set), ``depth_changed`` whether the served
    (model, passes) differs from ``prev``. The span starts from rendered prompt ids (rendering precedes it). The static
    record is the same generation timed as every static arm (generation only)."""
    prev_m, prev_passes = prev or INITIAL_ROUTED_STATE
    models.use(prev_m)  # the previous routed request's state, outside the span
    set_passes(models.R, prev_passes)
    _cuda_sync()
    req = ER.RouterRequest.from_item(item, p_ids)  # prompt, tools and rendered ids only
    t_route = time.perf_counter()
    z, probe_s = None, 0.0
    resident, switches = prev_m, 0
    if router.needs_prelude and not req.has_tools:
        switches += resident != "mini"
        resident = "mini"
        models.use("mini")  # both adapters touch prelude attention: probe the pristine weights
        _cuda_sync()
        z, probe_s = prelude_probe(models, p_ids)
    dec = router.decide(req, z)
    m, passes = routed_by_depth[dec.depth]
    route_s = time.perf_counter() - t_route
    t_switch = time.perf_counter()
    switches += resident != m
    models.use(m)
    set_passes(models.R, passes)
    _cuda_sync()
    switch_s = time.perf_counter() - t_switch
    toks, pre, tot = greedy_one(models.R, p_ids, args.max_new_tokens, rule)
    span = time.perf_counter() - t_route
    r = make_record(tok, sp, item, m, passes, p_ids, toks, rule, pre, tot, args.effort, 1, tot)
    # the pair is one generation: the static record carries its digest, the routed record its digest and seconds
    r.update(route_sec=0.0, switch_sec=switch_s, generation_sha256=ER.prompt_ids_digest(toks), routed_pair=True)
    rr = dict(
        r,
        arm=ROUTED_ARM,
        model=ROUTED_ARM,
        total_sec=span,
        gpu_sec=span,
        generation_sec=r["total_sec"],
        timing_protocol=ROUTED_TIMING_PROTOCOL,
        route_sec=route_s,
        probe_sec=probe_s,
        routed_to=f"{m}:{passes}",
        routed_depth=dec.depth,
        prev_routed_to=f"{prev_m}:{prev_passes}",
        weight_switches=int(switches),
        depth_changed=(m, passes) != (prev_m, prev_passes),
        router=router.kind,
        router_sha256=router.sha256,
        router_lambda=router.lam,
        router_p=dec.p,
        router_s=dec.s,
        router_utility=dec.utility,
        router_guard=dec.guard,
    )
    rr.pop("routed_pair")
    return rr, r


def drop_unpaired_routed(records: list[dict]) -> tuple[list[dict], int]:
    """A learned router's routed record and the static record of the same generation (``routed_pair``) are written
    together (one write). A journal cut between them leaves half a pair: a routed record whose written static half is
    missing or of another generation (``generation_sha256``), or a ``routed_pair`` static record without its routed
    half. Both halves of such an item are dropped so the item is generated again as one pair (never a fresh routed
    generation joined to an old static one). Returns ``(kept records, number dropped)``."""
    routed = {r["id"]: r for r in records if r["arm"] == ROUTED_ARM and r.get("generation_sha256")}
    pairs = {(r["arm"], r["id"]): r for r in records if r.get("routed_pair")}
    drop: set[tuple[str, str]] = set()
    for i, rr in routed.items():
        st = pairs.get((rr.get("routed_to"), i))
        if rr.get("pair_written") and (st is None or st.get("generation_sha256") != rr["generation_sha256"]):
            drop.add((ROUTED_ARM, i))
    for (arm, i), st in pairs.items():
        rr = routed.get(i)
        if rr is None or (ROUTED_ARM, i) in drop or rr["generation_sha256"] != st.get("generation_sha256"):
            drop.add((arm, i))
    kept = [r for r in records if (r["arm"], r["id"]) not in drop]
    return kept, len(records) - len(kept)


def read_journal(path: Path) -> tuple[list[dict], bool]:
    """An eval's ``records.jsonl`` on resume: ``(records, torn)``. Records are split on ``b"\\n"`` (every write is
    whole ``json + "\\n"`` lines). The one tolerated defect is a torn FINAL line: bytes after the last newline (a write
    the interruption cut) that are no JSON object are dropped (``torn``; the item is generated again). An unterminated
    final line that is a whole object is kept, and ``torn`` still asks for a rewrite so the next append starts on a new
    line. A malformed line anywhere else (newline-terminated) fails loudly."""
    data = path.read_bytes() if path.exists() else b""
    lines = data.split(b"\n")
    tail = lines.pop()  # b"" when the journal ends with a newline
    records = []
    for k, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise SystemExit(
                f"{path}: line {k} is no JSON record ({e}); only a torn final line is recovered"
            ) from None
    torn = bool(tail)
    if tail.strip():
        try:
            last = json.loads(tail)
        except (json.JSONDecodeError, UnicodeDecodeError):  # a write cut inside a JSON token or a UTF-8 character
            last = None
        if isinstance(last, dict):
            records.append(last)
        else:
            log(
                f"resume: dropped a torn final journal line ({len(tail)} bytes, an interrupted write); regenerating it"
            )
    return records, torn


def repair_journal(rec_path: Path, records: list[dict], torn: bool, routed: bool) -> list[dict]:
    """Resume recovery (under ``records.lock``): after :func:`read_journal` dropped a torn final line, a learned
    router's half pairs are dropped (:func:`drop_unpaired_routed`); the journal is rewritten (temp file + replace) when
    either changed it, so appends continue on whole lines. Returns the kept records."""
    dropped = 0
    if routed:
        records, dropped = drop_unpaired_routed(records)
    if torn or dropped:
        tmp = rec_path.with_name(rec_path.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        os.replace(tmp, rec_path)
    if dropped:
        log(f"resume: dropped {dropped} records of interrupted routed/static pairs; regenerating them")
    return records


def cmd_eval(args) -> dict:
    from transformers import AutoTokenizer  # noqa: PLC0415

    items, data_sha256 = read_items(args.data, args.limit, args.start_idx, args.end_idx)  # one read: rows and digest
    arms, spec_arms = eval_arms(args)  # the arms generated for every item (with --serve_arms: the baselines only)
    names = list(dict.fromkeys(m for m, _ in arms + serve_arms(args)))  # every model loaded
    # speculative arms (spec<DRAFT>:K[:tau]): the draft adapter and the pristine Mini it is verified by
    spec_models = [(sa.draft, sa.draft_passes) for sa in spec_arms] + ([("mini", 3)] if spec_arms else [])
    names = list(dict.fromkeys(names + [m for m, _ in spec_models]))
    routed_by_depth = routed_arms_by_depth(args, arms)  # depth -> the arm that serves it
    domain_routed = args.router == "domain"
    router = load_router(args)  # --router prelude|prompt: the frozen learned router
    graders = capability_graders(items)  # before any model load: a missing grader package fails here
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    lock = open(out / "records.lock", "w")  # noqa: SIM115 - held for the whole run
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit(f"{out}: another eval holds records.lock") from None
    records, torn = read_journal(rec_path)  # a torn final line (interrupted write) is dropped, never a middle one
    fp = run_fingerprint(args, arms + spec_models, data_sha256)
    if spec_arms:  # a run without speculative arms keeps its fingerprint
        fp["spec_arms"] = [sa.arm for sa in spec_arms]
        fp["spec_protocol"] = SD.SPEC_PROTOCOL
    if any(it["domain"] in E.CAPABILITY_DOMAINS for it in items):  # math / Python / general keep their fingerprint
        fp["capability_grader_version"] = E.CE.CAPABILITY_GRADER_VERSION
    if graders:
        fp["capability_graders"] = graders
    check_fingerprint(out, fp, records, args.adopt_legacy_records)
    # rewrite the journal without a torn final line and the half pairs (under the lock), then regenerate those items
    records = repair_journal(rec_path, records, torn, routed=router is not None)
    done = {(r["arm"], r["id"]) for r in records}
    if records:
        log(f"resuming: {len(records)} records (fingerprint matches)")
    tok = AutoTokenizer.from_pretrained(mini_path(), local_files_only=True)
    sp = special_ids(tok)
    rule = StopRule(sp)
    tool_rule = StopRule(sp, stop_after_text=False)
    if any(it["domain"] in E.TOOL_DOMAINS for it in items):
        special_ids(tok, TOOL_SPECIAL)  # the tool-call tokens exist before any GPU time is spent
    models = Models(args, names)
    verify = {}

    def on_loaded(name, model, path, linfo):
        if name == "varloop" and args.verify_varloop:
            vtok = AutoTokenizer.from_pretrained(path, local_files_only=True)
            verify.update(verify_varloop(args, models.R, path, vtok, tok, linfo))
            (out / "verify_varloop.json").write_text(json.dumps(verify, indent=1))
            log(
                "verify_varloop",
                json.dumps({k: verify[k] for k in ("checks", "pass", "loop_runs", "nonfinite_logits")}),
            )
            if not verify["pass"] and not args.continue_on_verify_fail:
                raise SystemExit("verify_varloop FAILED (see verify_varloop.json)")

    models.load_all(first="varloop" if "varloop" in names else None, on_loaded=on_loaded)
    requested_experts = args.experts
    warm_experts(models, tok, sp, rule, args)
    if args.experts != requested_experts:  # the backend fell back: the run is no longer the fingerprinted one
        if records:
            raise SystemExit(
                f"{out}: experts backend fell back {requested_experts} -> {args.experts}; the saved records were "
                f"made with the requested backend. Resume with --experts {args.experts} into a new --out"
            )
        fp_path = out / "fingerprint.json"
        fp_saved = json.loads(fp_path.read_text())
        fp_saved["experts"] = args.experts
        fp_path.write_text(json.dumps(fp_saved, indent=1))
    if router is not None:
        check_router_settings(router, args)  # after a possible experts fallback
    for sa in spec_arms:  # one short speculative decode per arm: the draft's first forwards are not in item 0's time
        spec_one(models, sa, prompt_ids(tok, "Say hi.", args.effort, sp), 8, rule)
    config = {"args": vars(args), "info": models.info, "special_ids": sp, "n_items": len(items)}
    (out / "config.json").write_text(json.dumps(config, indent=1))
    with open(out / "config_history.jsonl", "a") as fh:
        fh.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **config}) + "\n")
    t_start = time.time()
    stopped = False
    blind = bool(getattr(args, "blind_outcomes", False))
    order = names[:]
    stream = routed_stream_state(records)  # the learned router's requests are one stream in arrival order
    with open(rec_path, "a") as f:
        for k, item in enumerate(items, start=args.start_idx):
            wanted = [f"{m}:{p}" for m, p in arms] + ([ROUTED_ARM] if routed_by_depth else [])
            wanted += [sa.arm for sa in spec_arms]
            if all((a, item["id"]) in done for a in wanted):
                continue
            if (time.time() - t_start) / 60 > args.time_budget_min:
                log(f"time budget reached before item {k}; stopping")
                stopped = True
                break
            stop_at = probe_stop(args)  # fresh probes: an absolute stop, re-read before every item
            if stop_at is not None and time.time() + args.item_reserve_sec > stop_at:
                log(f"probe stop: item {k} could not finish before the stop; stopping")
                stopped = True
                break
            p_ids = item_prompt_ids(tok, item, args.effort, sp)
            item_rule = tool_rule if item["domain"] in E.TOOL_DOMAINS else rule
            # start each item with the weights already resident
            if router is not None and (ROUTED_ARM, item["id"]) not in done:
                # the learned router's record first: one span from the decision (pristine switch + prelude probe +
                # model) through the depth switch to generation's final sync; the same generation is the chosen
                # static arm's record when that one is not saved yet
                rr, r = routed_generation(
                    models, router, routed_by_depth, tok, sp, item, p_ids, item_rule, args, prev=stream
                )
                stream = routed_stream_state([rr])
                # one write: the routed record, then (when not saved yet) the static record of the same generation;
                # with --serve_arms only a baseline's: a serve-only depth arm gets no static record (never decoded
                # as a baseline), and a routed choice of a baseline (mini:3) IS that baseline's generation
                rr["pair_written"] = (r["arm"], item["id"]) not in done and (r["model"], r["passes"]) in arms
                pair = [rr, r] if rr["pair_written"] else [rr]
                f.write("".join(json.dumps(rec, ensure_ascii=False) + "\n" for rec in pair))
                f.flush()
                for rec in pair:
                    done.add((rec["arm"], item["id"]))
                    records.append(rec)
                log(
                    f"item {k} {item['id']} [{item['domain']}] {ROUTED_ARM} -> {rr['routed_to']}"
                    f"{' (tools)' if rr['router_guard'] else ''}: correct={rr['correct']} route={rr['route_sec'] * 1e3:.1f}ms "
                    f"switch={rr['switch_sec'] * 1e3:.1f}ms ({rr['weight_switches']} weight switches from "
                    f"{rr['prev_routed_to']}) {rr['total_sec']:.1f}s"
                )
            if models.bank.current in order:
                order.remove(models.bank.current)
                order.insert(0, models.bank.current)
            for name in order:
                for m, passes in arms:
                    routed_here = domain_routed and routed_by_depth.get(route_depth(item)) == (m, passes)
                    missing_routed = routed_here and (ROUTED_ARM, item["id"]) not in done
                    if m != name or ((f"{m}:{passes}", item["id"]) in done and not missing_routed):
                        continue  # (a static row saved without its routed copy is generated again for the copy)
                    # one span from the routing decision through the weight switch to generation's final sync
                    t_route = time.perf_counter()
                    is_routed = domain_routed and routed_by_depth.get(route_depth(item)) == (m, passes)
                    route_s = time.perf_counter() - t_route
                    t_switch = time.perf_counter()
                    models.use(name)
                    set_passes(models.R, passes)
                    _cuda_sync()
                    switch_s = time.perf_counter() - t_switch
                    toks, pre, tot = greedy_one(models.R, p_ids, args.max_new_tokens, item_rule)
                    span = time.perf_counter() - t_route
                    r = make_record(tok, sp, item, m, passes, p_ids, toks, item_rule, pre, tot, args.effort, 1, tot)
                    r.update(route_sec=route_s, switch_sec=switch_s)
                    new_static = (f"{m}:{passes}", item["id"]) not in done
                    if blind:  # fresh probe A: no verdict leaves the evaluator before its sealed report
                        r = blind_record(r)
                    if new_static:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if is_routed and (ROUTED_ARM, item["id"]) not in done:
                        # the routed system's record: the same generation, timed over the whole routed span
                        rr = dict(r, arm=ROUTED_ARM, model=ROUTED_ARM, total_sec=span, gpu_sec=span)
                        rr["routed_to"] = f"{m}:{passes}"
                        f.write(json.dumps(rr, ensure_ascii=False) + "\n")
                        records.append(rr)
                    f.flush()
                    if new_static:
                        records.append(r)
                    if blind:
                        log(f"item {k} {r['arm']}: written ({len(records)} records)")
                        continue
                    log(
                        f"item {k} {item['id']} [{item['domain']}] {r['arm']}: correct={r['correct']} "
                        f"parse={r['parse_ok']} trunc={r['truncated']} think={r['thinking_tokens']} "
                        f"tok={r['total_tokens']} {tot:.1f}s ({r['ms_per_tok']:.1f} ms/tok)"
                    )
            for sa in spec_arms:  # after the static arms; each starts and ends on the pristine verifier
                if (sa.arm, item["id"]) in done:
                    continue
                cap = sa.cap(args.max_new_tokens)  # the arm's @CAP, else the run's
                res = spec_one(models, sa, p_ids, cap, item_rule)
                r = spec_record(tok, sp, item, sa, p_ids, res, item_rule, args.effort,
                                None if sa.max_new is None else cap)  # fmt: skip
                if blind:
                    r = blind_record(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                f.flush()
                done.add((sa.arm, item["id"]))
                records.append(r)
                st = res["stats"]
                if blind:
                    log(f"item {k} {sa.arm}: written ({len(records)} records)")
                    continue
                log(
                    f"item {k} {item['id']} [{item['domain']}] {sa.arm}: correct={r['correct']} "
                    f"trunc={r['truncated']} tok={r['total_tokens']} {res['total_s']:.1f}s "
                    f"({r['ms_per_tok']:.1f} ms/tok) rounds={st['rounds']} tok/round={st['tokens_per_round']:.2f} "
                    f"nonfinite={st['nonfinite_logits']}"
                )
    requested = {it["id"] for it in items}
    scored = [r for r in records if r["id"] in requested]
    arm_names = [f"{m}:{p}" for m, p in arms] + ([ROUTED_ARM] if routed_by_depth else [])
    arm_names += [sa.arm for sa in spec_arms]
    if blind:  # progress only: counts and coverage, never a verdict, score or per-item outcome
        summary = {"blind_outcomes": True, "records": len(scored), "complete": not stopped,
                   "coverage": {a: sum(1 for r in scored if r["arm"] == a) / max(1, len(requested))
                                for a in arm_names}}  # fmt: skip
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        txt = f"blind outcomes (fresh probe A, sealed report): {len(scored)} records, coverage {summary['coverage']}"
        (out / "summary.txt").write_text(txt + "\n")
        print(txt, flush=True)
        if any(c < 1.0 for c in summary["coverage"].values()):
            log("INCOMPLETE coverage; rerun to resume")
            raise SystemExit(3)
        return summary
    summary = summarize(scored, arm_names)
    summary.update(
        coverage={a: sum(1 for r in scored if r["arm"] == a) / max(1, len(requested)) for a in arm_names},
        records_outside_selection=len(records) - len(scored),
        complete=not stopped,
        data=args.data,
        verify_varloop=verify.get("checks"),
        swap_s=models.bank.swap_s,
        info=models.info,
    )
    if router is not None:
        routed = [r for r in scored if r["arm"] == ROUTED_ARM]
        summary["router"] = {
            "kind": router.kind,
            "sha256": router.sha256,
            "lambda": router.lam,
            "depth_counts": {str(d): sum(r.get("routed_depth") == d for r in routed) for d in ER.DEPTHS},
            "tool_guarded": sum(bool(r.get("router_guard")) for r in routed),
            "mean_route_sec": statistics.mean(r["route_sec"] for r in routed) if routed else 0.0,
            "mean_switch_sec": statistics.mean(r["switch_sec"] for r in routed) if routed else 0.0,
            # the stream's switches (each request starts from the previous routed request's state)
            "switch_counts": {
                "requests": len(routed),
                "depth_changes": sum(bool(r.get("depth_changed")) for r in routed),
                "weight_switches": sum(int(r.get("weight_switches", 0)) for r in routed),
            },
        }
    stages = sorted({str(it["probe_stage"]) for it in items if it.get("probe_stage")})
    if stages:  # fresh probe items: an exploratory diagnostic, labelled wherever the table goes
        summary["provenance"] = {"fresh_probe_stages": stages, "label": PROBE_LABEL}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    txt = table(summary)
    if stages:
        txt = f"{PROBE_LABEL}: fresh probe stage(s) {', '.join(stages)}\n{txt}"
    (out / "summary.txt").write_text(txt + "\n")
    print(txt, flush=True)
    short = {a: c for a, c in summary["coverage"].items() if c < 1.0}
    if short:  # fail loud: a partial run is never a result
        log(f"INCOMPLETE coverage {short}; rerun to resume")
        raise SystemExit(3)
    return summary


def git_commit() -> str | None:
    """The code's commit: ``CODE_COMMIT`` at the tree root in a ``git archive`` export (the Modal image), else
    ``git rev-parse HEAD`` (``None`` outside a git checkout)."""
    import subprocess  # noqa: PLC0415

    marker = ROOT / "CODE_COMMIT"
    if marker.is_file():
        return marker.read_text().strip() or None
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def cmd_router_features(args) -> dict:
    """Router features of rows ``[start, end)`` of --data, for ``research/elastic_loop/fit_router.py``: per row the
    12 prompt-only features, the 4 prelude scalars, ``has_tools``, the rendered prompt length and token-id sha256
    (``ER.prompt_ids_digest``: fit_router pairs rows with records by it) and (unless
    ``--prompt_features_only``) the pooled pristine-prelude states ``z_pre`` with the probe's seconds. Writes
    ``router_features.npz`` (deterministic bytes) and ``router_features.json`` (settings, data sha256, the npz sha256,
    the prelude parity check: the hook probe equals the Runner's own prelude segment exactly, else the run fails).

    The meta (in both files) binds the features to their weights and code: the tokenizer snapshot and its revision, the
    probed model (the stock Mini snapshot path), ``probe_weights: pristine`` with ``adapters: []`` (this mode loads no
    adapter), the experts backend, :data:`ER.FEATURE_VERSION`, :data:`ER.ROUTER_VERSION` and the git commit.
    ``fit_router.py`` refuses features whose snapshot, backend or tokenizer is not the calibration records' run's."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    if args.router_artifact or args.models or args.gpu_bank:
        raise SystemExit("--mode router_features probes stock Mini only (no --models / --gpu_bank / router)")
    items, data_sha256 = read_items(args.data, args.limit, args.start_idx, args.end_idx)  # one read: rows and digest
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(mini_path(), local_files_only=True)
    sp = special_ids(tok)
    meta = {
        "feature_version": ER.FEATURE_VERSION,
        "router_version": ER.ROUTER_VERSION,
        "code_version": git_commit(),
        "data": args.data,
        "data_sha256": data_sha256,
        "limit": args.limit,
        "start_idx": args.start_idx,
        "end_idx": args.end_idx,
        "effort": args.effort,
        "tokenizer": mini_path(),
        "snapshot_revision": Path(mini_path()).name,
        "prompt_features": list(ER.PROMPT_FEATURES),
        "prelude_scalars": list(ER.PRELUDE_SCALARS),
    }
    models = None
    if not args.prompt_features_only:
        models = Models(args, ["mini"])
        models.load_all()
        if set(models.info["models"]) != {"mini"}:
            raise SystemExit(
                f"the prelude probe must run on pristine Mini alone, loaded {sorted(models.info['models'])}"
            )
        warm_experts(models, tok, sp, StopRule(sp), args)
        lm = models.R.lm
        canary = prompt_ids(tok, "Say hi.", args.effort, sp)
        canary_logits = canary_last_logits(models.R, canary)
        parity = [prelude_parity(models.R, item_prompt_ids(tok, it, args.effort, sp)) for it in items[:2]]
        meta.update(
            experts=args.experts,
            model=models.info["models"]["mini"]["path"],
            probe_weights="pristine",
            adapters=[],
            prelude_layer=int(lm.config.loop_layer_index_start) - 1,
            hidden_size=int(lm.config.hidden_size),
            pooling="concat(l2norm(h[-1]), l2norm(mean_t h[t]))",
            prelude_parity_max_abs_diff=max(parity, default=0.0),
        )
        log(f"prelude parity (hook vs run_pre) max |diff| {meta['prelude_parity_max_abs_diff']}")
        if meta["prelude_parity_max_abs_diff"] != 0.0:
            raise SystemExit("prelude probe parity failed: the hook's states differ from the Runner's prelude")
        prelude_probe(models, canary)  # warm the probe's kernels
    rows = []
    for k, item in enumerate(items, start=args.start_idx):
        p_ids = item_prompt_ids(tok, item, args.effort, sp)
        req = ER.RouterRequest.from_item(item, p_ids)
        z, probe_s = (None, 0.0)
        if models is not None:
            _cuda_sync()
            z, probe_s = prelude_probe(models, p_ids)
        rows.append(
            {
                "id": item["id"],
                "z_pre": z,
                "prompt_features": ER.prompt_features(req),
                "prelude_scalars": ER.prelude_scalars(req),
                "has_tools": req.has_tools,
                "probe_sec": probe_s,
                "prompt_tokens": len(p_ids),
                "prompt_ids_sha256": ER.prompt_ids_digest(p_ids),
            }
        )
        if k % 50 == 0:
            log(f"features {k}: {len(p_ids)} prompt tokens, probe {probe_s * 1e3:.1f} ms")
    if not rows:
        raise SystemExit("no rows selected")
    if models is not None:  # the stopped forwards left no state behind: the full forward is unchanged
        meta["post_probe_logits_max_abs_diff"] = float(
            (canary_last_logits(models.R, canary) - canary_logits).abs().max()
        )
        if meta["post_probe_logits_max_abs_diff"] != 0.0:
            raise SystemExit(f"the full forward changed after the probes: {meta['post_probe_logits_max_abs_diff']}")
    sha = ER.save_features(out / "router_features.npz", rows, meta)
    probes = [r["probe_sec"] for r in rows]
    meta.update(
        n=len(rows),
        npz_sha256=sha,
        probe_sec_mean=statistics.mean(probes),
        probe_sec_p95=p95(probes),
    )
    (out / "router_features.json").write_text(json.dumps(meta, indent=1))
    log(f"wrote {len(rows)} rows to {out / 'router_features.npz'} (sha256 {sha})")
    return meta


# the fields of a judged attempt that :func:`trace_row` copies into the training row
TRACE_FIELDS = ("reasoning_content", "content", "thinking_tokens", "answer_tokens", "total_tokens")


def trace_row(item: dict, r: dict, effort: str | None, teacher: dict) -> dict:
    row = {
        "id": item["id"],
        "domain": item["domain"],
        "source": item.get("source"),
        "messages": [
            {"role": "user", "content": item["prompt"]},
            {"role": "assistant", "reasoning_content": r["reasoning_content"], "content": r["content"]},
        ],
        "teacher": teacher,
        "thinking_tokens": r["thinking_tokens"],
        "answer_tokens": r["answer_tokens"],
        "total_tokens": r["total_tokens"],
    }
    if effort is not None:
        row["reasoning_effort"] = effort
    return row


def reject_reasons(
    item: dict, r: dict, round_trip: bool, max_length: int, max_new_tokens: int | None = None
) -> list[str]:
    """Why a generated trace is not a verified training row (empty: verified). Graded domains: ``wrong`` /
    ``unparsed``; open-ended ones (``E.GENERAL_DOMAINS``, no gold): the grader's Neon checks 5-8. Every domain:
    ``truncated``, ``no_transition``, ``round_trip``, ``over_max_length`` (the rendered row would be dropped by a
    trainer at ``max_length``) and, with ``max_new_tokens`` (the teacher's generation budget), ``over_max_new_tokens``
    (more generated tokens than the teacher could produce: a replayed journal attempt the generator never wrote)."""
    if item["domain"] in E.GENERAL_DOMAINS:
        why = list(r["grade_fail_reasons"])
    else:
        why = [k for k, bad in (("wrong", not r["correct"]), ("unparsed", not r["parse_ok"])) if bad]
    checks = (
        ("truncated", r["truncated"]),
        ("no_transition", not r["natural_transition"]),
        ("round_trip", not round_trip),
        ("over_max_length", r["rendered_tokens"] > max_length),
        ("over_max_new_tokens", max_new_tokens is not None and r["total_tokens"] > max_new_tokens),
    )
    return why + [k for k, bad in checks if bad]


def judge(tok, sp, rule, item, p_ids, toks, *, arm, effort, max_length, teacher_id, timing=(0.0, 0.0, 1, 0.0)):
    """One attempt under the CURRENT acceptance policy: :func:`make_record` (the grader), the template round trip and
    :func:`reject_reasons`, with the generation budget ``teacher_id["max_new_tokens"]`` (the generator's
    ``--max_new_tokens``) bounding the generated tokens. ``arm`` is ``(model name, passes)``; ``timing`` ``(prefill,
    total, batch size, gpu s)``. Fresh attempts and resumed ones (:func:`reconcile`) both go through here."""
    prefill, total, batch_n, gpu_s = timing
    r = make_record(tok, sp, item, arm[0], arm[1], p_ids, toks, rule, prefill, total, effort, batch_n, gpu_s)
    parts = {"reasoning_content": r["reasoning_content"], "content": r["content"]}
    r["round_trip_ok"], r["round_trip"] = round_trip_ok(tok, item["prompt"], effort, p_ids, toks, parts, sp)
    r["teacher_id"] = teacher_id
    cap = teacher_id.get("max_new_tokens") if isinstance(teacher_id, dict) else None
    why = reject_reasons(item, r, r["round_trip_ok"], max_length, cap if isinstance(cap, int) else None)
    r["verified"], r["reject_reasons"] = not why, why
    return r


def rejudge_attempt(tok, sp, rule, item, a, *, arm, effort, max_length, teacher_id) -> dict | None:
    """:func:`judge` of journal attempt ``a``'s saved ``generated_token_ids`` on the CURRENT ``item`` (its prompt,
    domain and gold), or ``None`` when the attempt was not generated from the current prompt (its
    ``prompt_token_ids`` differ from the rendering of ``item["prompt"]``) or saved no tokens. The replay applies
    every generation-time check (:func:`judge`), including the teacher's ``max_new_tokens`` on the saved generated
    ids and ``max_length`` on the rendered row. Resume (:func:`reconcile`) and the expansion-row merge check
    (:func:`expansion_row_problems`) both replay through it."""
    p_ids = prompt_ids(tok, item["prompt"], effort, sp)
    if list(a.get("prompt_token_ids") or []) != p_ids or not a.get("generated_token_ids"):
        return None
    timing = (a.get("prefill_sec", 0.0), a.get("total_sec", 0.0), a.get("batch_size", 1), a.get("gpu_sec", 0.0))
    return judge(
        tok, sp, rule, item, p_ids, list(a["generated_token_ids"]), arm=arm, effort=effort, max_length=max_length,
        teacher_id=teacher_id, timing=timing,
    )  # fmt: skip


class VerifiedQuota:
    """The verified-trace budget of one generation shard: at most ``total`` rows and, with ``per_source``, at most
    ``per_source[item["source"]]`` of each source (an item of a source with no quota fails loud)."""

    def __init__(self, total: int, per_source: dict[str, int] | None = None):
        self.total, self.per_source = total, per_source
        self.counts: dict[str, int] = {}
        self.n = 0

    def room(self, item: dict) -> int:
        left = self.total - self.n
        if self.per_source is not None:
            src = item.get("source")
            if src not in self.per_source:
                raise SystemExit(f"{item['id']}: source {src!r} has no verified quota")
            left = min(left, self.per_source[src] - self.counts.get(src, 0))
        return max(0, left)

    def take(self, item: dict) -> bool:
        """Count a verified ``item`` if its source (and the total) has room; ``False``: it is over quota."""
        if self.room(item) <= 0:
            return False
        src = item.get("source")
        self.counts[src] = self.counts.get(src, 0) + 1
        self.n += 1
        return True

    def full(self) -> bool:
        if self.n >= self.total:
            return True
        return self.per_source is not None and all(self.counts.get(s, 0) >= q for s, q in self.per_source.items())

    def shortfall(self) -> dict[str, int]:
        return {s: q - self.counts.get(s, 0) for s, q in (self.per_source or {}).items() if self.counts.get(s, 0) < q}


def next_batch(pending: list[dict], quota: VerifiedQuota, batch_size: int) -> list[dict]:
    """Take up to ``batch_size`` items off ``pending``, in order, counting each against its source's room as if it
    verified (so a batch never holds more items of a source than it still needs, nor more than the total needs);
    items whose source is full leave ``pending`` unattempted."""
    batch, planned, keep = [], {}, []
    cap = min(batch_size, quota.total - quota.n)
    for it in pending:
        room = quota.room(it)
        src = it.get("source")
        if len(batch) < cap and room - planned.get(src, 0) > 0:
            batch.append(it)
            planned[src] = planned.get(src, 0) + 1
        elif room > 0:
            keep.append(it)
    pending[:] = keep
    return batch


def generate_loop(pending: list[dict], quota: VerifiedQuota, batch_size: int, run_batch, time_up) -> str:
    """Batches until the quota is full (``"target"``), ``time_up()`` (``"time"``) or no pending item of a source with
    room is left (``"exhausted"``). ``run_batch(chunk)`` generates and judges ``chunk`` and calls ``quota.take`` on
    each verified item (in order), so the shard never writes more than its quotas."""
    while True:
        if quota.full():
            return "target"
        if time_up():
            return "time"
        chunk = next_batch(pending, quota, batch_size)
        if not chunk:
            return "exhausted"
        run_batch(chunk)


def attempt_matches_policy(a: dict, *, arm: str, effort, teacher_id) -> bool:
    """Whether journal attempt ``a`` was made under a shard's teacher policy: the same arm (``"<model>:<passes>"``),
    reasoning effort and ``teacher_id`` (an absent one, from attempts written before it was recorded, never matches).
    Resume (:func:`reconcile`) and merge (:func:`general_row_problems`) both use it."""
    return a.get("arm") == arm and a.get("effort") == effort and a.get("teacher_id") == teacher_id


def reconcile(shard, attempts, rows, *, arm, effort, teacher_id, rejudge, make_row, quota) -> dict:
    """Rebuild a shard's verified traces from its attempt journal under the CURRENT prompt pool, teacher and
    acceptance policy, before resuming. An attempt counts only when its id is in this shard, it was made by this arm
    at this effort with this ``teacher_id`` (model bytes, ``max_new_tokens``, grader version), for the same domain and
    gold, and ``rejudge(item, attempt)`` (the current prompt's ids must equal the attempt's, then :func:`judge` reruns
    the grader and :func:`reject_reasons` on the saved tokens) returns a record; the latest counting attempt per id
    wins. The verified rows are ``make_row(item, record)`` of the counting attempts that verify now, in journal order,
    while ``quota`` has room. Saved ``rows`` that are not among them are excluded with a reason; ids with no counting
    attempt are not ``done`` and get generated again.

    Returns ``{"rows", "done", "stale" ({id: why} of attempts that do not count), "excluded" ([{id, reason}]),
    "restored" (verified ids that had no saved row)}``."""
    by_id = {it["id"]: it for it in shard}
    judged: dict[str, dict] = {}
    stale: dict[str, str] = {}
    for a in attempts:
        rid, it = a.get("id"), by_id.get(a.get("id"))
        r = None
        if it is None:
            why = "not_in_shard"
        elif not attempt_matches_policy(a, arm=arm, effort=effort, teacher_id=teacher_id):
            why = "teacher"
        elif a.get("domain") != it["domain"] or a.get("gold") != it.get("answer"):
            why = "item"
        else:
            r = rejudge(it, a)
            why = "prompt" if r is None else None
        if r is None:
            if rid not in judged:
                stale[rid] = why
            continue
        stale.pop(rid, None)
        judged.pop(rid, None)  # re-insert: the latest attempt's journal position
        judged[rid] = r
    new_rows = [make_row(by_id[rid], r) for rid, r in judged.items() if r["verified"] and quota.take(by_id[rid])]
    new_by_id = {row["id"]: row for row in new_rows}
    excluded, seen = [], set()
    for row in rows:
        rid = row.get("id")
        if rid in seen:
            reason = "duplicate"
        elif rid in new_by_id:
            reason = None if new_by_id[rid] == row else "rebuilt_from_attempt"
        elif rid in stale:
            reason = f"stale_{stale[rid]}"
        elif rid not in judged:
            reason = "no_attempt"
        elif not judged[rid]["verified"]:
            reason = "rejected_now:" + ",".join(judged[rid]["reject_reasons"])
        else:
            reason = "over_quota"
        seen.add(rid)
        if reason:
            excluded.append({"id": rid, "reason": reason})
    return {
        "rows": new_rows,
        "done": set(judged),
        "stale": stale,
        "excluded": excluded,
        "restored": [rid for rid in new_by_id if rid not in seen],
    }


MIXED_MANIFEST = "manifest_mixed.json"
MIXED_REPORT = "decontam_report_v2.json"


# the expansion plan of research/elastic_loop/NEON-adaptive-router-plan.md Section 3.1 (``prepare_mixed_workload_data``
# ``EXPANSION``, which must equal it): per verified-quota source, the verified rows wanted and the prompts drawn; and the
# Step-3 acceptance floor (the least a merge with --allow_shortfall accepts). Generation and merge check a build's
# quotas against THIS plan, so a build whose manifests were edited consistently is still refused.
EXPANSION_PLAN = {
    "gsm8k_train": {"target_verified": 200, "pool": 230},
    "math_train_l1_3": {"target_verified": 160, "pool": 200},
    "math_train_l4_5": {"target_verified": 60, "pool": 110},
    "proc_easy_train": {"target_verified": 150, "pool": 160},
}
EXPANSION_SHORTFALL_FLOOR = {
    "total": 500,
    "groups": {
        "gsm8k": {"sources": ["gsm8k_train"], "min": 170},
        "math": {"sources": ["math_train_l1_3", "math_train_l4_5"], "min": 180},
        "proc_easy": {"sources": ["proc_easy_train"], "min": 130},
    },
}
# research/elastic_loop/NEON-general-yield.md Section 4, the final merge gate of the general traces: a Stage-4+ corpus
# frozen with a mixed build holds at least 250 verified general rows, 15 per general domain and 10 per Tülu-3 source,
# and (NEON-adaptive-router-plan.md Step 1 kill/fallback) 60 gen_if rows, with or without --allow_shortfall
GENERAL_FLOOR = {"total": 250, "per_domain": 15, "per_source": 10, "gen_if": 60}
# the revision of the screening a mixed build ran (prepare_mixed_workload_data: the near-copy reading and rules, the
# procedural composition checks). BUMP IT whenever the semantics of that screening change: a build records it and the
# zero counts of MIXED_ZERO_CHECKS in its plan (bound into its build id), and generation and freeze refuse a build of
# another revision, so an older complete build, screened without a newer check, is rebuilt before use
# r7: nc-r5 line semantics (NEON-ambiguous-classification.md) and signed exponents after ^ (2 ^ (-3) is 2 ^ -3)
MIXED_SCREENING_POLICY = "nc-r7"
MIXED_ZERO_CHECKS = (
    "near_copy:training<-eval",  # training rows nearly copying an eval item
    "training_decontam_hits",  # the Neon rules over every training-side row
    "near_copy:cal&dev",
    "near_copy:cal&test",
    "near_copy:dev&test",
    "proc_train_pool_not_med_A",  # every Stage-1 train_proc_pool.jsonl row, by its code (decision B verified)
    "proc_med_eval_not_med_B",
    "proc_train_not_set_A",
    "proc_eval_not_set_B",
    "proc_signature:eval&train",
)


def mixed_build_id(
    files: dict[str, str],
    seed,
    num_shards,
    plan: dict | None = None,
    inputs: dict | None = None,
    *,
    cohort: dict | None = None,
    exclusions: dict | None = None,
) -> str:
    """The id of a ``prepare_mixed_workload_data.py`` build: a digest of its data files' sha256s (``{name: sha256}``:
    the three sealed splits and the expansion prompts), its seed, its generation shard count, its plan (``plan``:
    ``num_shards``, ``verified_quotas``, ``shard_counts``, ``shortfall_floor``, ``general_floor`` and ``screening``,
    the :data:`MIXED_SCREENING_POLICY` it was screened under with its :data:`MIXED_ZERO_CHECKS` counts), the
    digests of the inputs it was built from (``inputs``: the Stage-1 splits, pools and teacher mixes, the general prep
    run's manifest, prompt pool and capability sets, the frozen Stage-3 traces), its pre-registered VarLoop cohort
    (``cohort``: ``manifest_mixed.json["varloop_cohort"]`` whole, its ids, family counts, seed, subset file and its
    sha256) and its training exclusion pin (``exclusions``: :data:`EXCLUSION_PIN_KEYS`, the snapshot's sha256, the
    excluded ids, counts and content digests; ``None``, no list, leaves the digest exactly as without the argument).
    A rerun with the same bytes has the same id; any other split, prompt file, quota, input, cohort or exclusion list
    has another."""
    doc = {"files": files, "seed": seed, "num_shards": num_shards}
    if plan is not None or inputs is not None:
        doc.update(plan=plan, inputs=inputs)
    if cohort is not None:
        doc["varloop_cohort"] = cohort
    if exclusions is not None:  # no list: the id of a build without one, derived exactly as before lists existed
        doc[EXCLUSIONS_KEY] = exclusions
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]


# NEON-mixed-decontam-decisions.md C / NEON-real-build-exclusions.md Decisions 1-2: the human-reviewed training
# exclusion list. When a human confirms that training rows are genuine copies of eval items, the remediation is
# strictly training-side: the frozen Stage-3 file stays byte-immutable, the confirmed rows are named in this file (ids,
# rule names, matched eval ids / benchmarks and a justification: no prompt or eval text) and left out of every
# Stage-4+ training set. Only an explicit ``--training_exclusions <path>`` to the builder applies a list (the reviewed
# one lives at :data:`TRAINING_EXCLUSIONS`; it is never read implicitly). The builder publishes the bytes it read as
# :data:`EXCLUSIONS_FILE` inside the build, with their sha256 in ``input_digests`` and the pin
# (:data:`EXCLUSION_PIN_KEYS`) in both manifests and the report; the build loaders verify that snapshot
# (:func:`exclusion_snapshot_problems`) and the freeze applies it (:func:`freeze_exclusions`). The schema:
# :func:`training_exclusion_problems`.
TRAINING_EXCLUSIONS = ROOT / "research" / "elastic_loop" / "training_exclusions.json"
EXCLUSIONS_KEY = "training_exclusions"  # the pin's key in both manifests, the report and input_digests
EXCLUSIONS_FILE = "training_exclusions.json"  # the snapshot of the list's bytes inside a published build
# source_set -> the builder's training set it names (prepare_mixed_workload_data.training_universe)
EXCLUSION_SOURCE_SETS = {
    "s3_traces": "s3_traces",  # the frozen Stage-3 traces: dropped from the Stage-4+ corpus
    "general_pool": "general_pool",  # the general prompt pool: its verified rows are dropped from the corpus
    "train_math_pool": "train_math_pool.jsonl",  # the Stage-1 math pool (never trained): never an expansion candidate
}
EXCLUSION_DOC_KEYS = ("version", "reviewed_by", "decision", "rows")
EXCLUSION_ROW_KEYS = ("id", "source_set", "rules", "matched", "justification")
# a build's pin: the snapshot file, its sha256, the excluded ids and per set the raw / excluded / kept row counts (by
# source set), and the sha256s of each excluded row's task identities (task_key_digests, text-free)
EXCLUSION_PIN_KEYS = ("file", "sha256", "ids", "counts", "key_digests")


def training_exclusions_path(value: str | None) -> Path | None:
    """The exclusion list ``value`` (``--training_exclusions``) names: ``None`` (the flag omitted) or ``"none"`` ->
    no list; any other value a path that must exist. The reviewed list (:data:`TRAINING_EXCLUSIONS`) is never applied
    without being named."""
    if value is None or str(value).strip().lower() == "none":
        return None
    path = Path(os.path.expanduser(str(value)))
    if not path.is_file():
        raise SystemExit(f"--training_exclusions {value}: no such file")
    return path


def _unique_object(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError(f"repeated key in an object: {sorted(k for k in set(keys) if keys.count(k) > 1)}")
    return dict(pairs)


def training_exclusion_problems(doc) -> list[str]:
    """Why ``doc`` is not a valid exclusion list (the schema at :data:`TRAINING_EXCLUSIONS`): exactly the keys
    :data:`EXCLUSION_DOC_KEYS`, ``version`` the integer 1 (not ``1.0`` or ``true``), a non-empty ``reviewed_by`` and
    ``decision``, and a non-empty ``rows`` of objects with exactly :data:`EXCLUSION_ROW_KEYS`: a non-empty string
    ``id``, a ``source_set`` of :data:`EXCLUSION_SOURCE_SETS`, non-empty ``rules`` and ``matched`` lists of distinct
    non-empty strings and a non-empty ``justification``; no ``(source_set, id)`` twice. Every type is checked before a
    value is hashed, so any JSON value is a listed problem, never an exception. For example::

        {"version": 1, "reviewed_by": "<seat or person>", "decision": "research/elastic_loop/<decision doc>.md",
         "rows": [{"id": "<row id>", "source_set": "s3_traces", "rules": ["ngram13"],
                   "matched": ["math500", "elastic:test_math_404.jsonl"], "justification": "<why a genuine copy>"}]}
    """
    if not isinstance(doc, dict):
        return ["not a JSON object"]
    out = []
    if set(doc) != set(EXCLUSION_DOC_KEYS):
        out.append(f"keys {sorted(doc)} are not {sorted(EXCLUSION_DOC_KEYS)}")
    if type(doc.get("version")) is not int or doc["version"] != 1:
        out.append(f"version {doc.get('version')!r} is not the integer 1")
    for key in ("reviewed_by", "decision"):
        if not isinstance(doc.get(key), str) or not doc[key].strip():
            out.append(f"{key} is not a non-empty string")
    rows = doc.get("rows")
    if not isinstance(rows, list) or not rows:
        return [*out, "rows is not a non-empty list (no exclusions: omit --training_exclusions)"]
    seen = set()
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            out.append(f"rows[{i}] is not an object")
            continue
        why = [f"keys {sorted(r)} are not {sorted(EXCLUSION_ROW_KEYS)}"] if set(r) != set(EXCLUSION_ROW_KEYS) else []
        for key in ("id", "justification"):
            if not isinstance(r.get(key), str) or not r[key].strip():
                why.append(f"{key} is not a non-empty string")
        rid, source_set = r.get("id"), r.get("source_set")
        if not isinstance(source_set, str) or source_set not in EXCLUSION_SOURCE_SETS:
            why.append(f"source_set {source_set!r} is not one of {list(EXCLUSION_SOURCE_SETS)}")
        for key in ("rules", "matched"):
            v = r.get(key)
            if (
                not isinstance(v, list) or not v or not all(isinstance(x, str) and x.strip() for x in v)
                or len(set(v)) != len(v)
            ):  # fmt: skip
                why.append(f"{key} is not a non-empty list of distinct non-empty strings")
        if isinstance(rid, str) and isinstance(source_set, str):
            if (source_set, rid) in seen:
                why.append(f"{source_set} id {rid!r} is listed twice")
            seen.add((source_set, rid))
        out += [f"rows[{i}] ({rid!r}): {w}" for w in why]
    return out


def parse_training_exclusions(blob: bytes, where) -> dict:
    """The exclusion list ``blob`` (read from ``where``), validated strictly (:func:`training_exclusion_problems`; a
    repeated key in any object refuses too): ``{"path", "blob", "sha256" (of ``blob``), "doc", "ids" ({source_set:
    sorted ids}, every set present)}``."""
    try:
        doc = json.loads(blob, object_pairs_hook=_unique_object)
    except ValueError as e:
        raise SystemExit(f"{where}: not a training exclusion list: {e}") from None
    problems = training_exclusion_problems(doc)
    if problems:
        raise SystemExit(f"{where}: not a valid training exclusion list: {problems[:5]}")
    ids = {s: sorted(r["id"] for r in doc["rows"] if r["source_set"] == s) for s in EXCLUSION_SOURCE_SETS}
    return {"path": where, "blob": blob, "sha256": hashlib.sha256(blob).hexdigest(), "doc": doc, "ids": ids}


def read_training_exclusions(value: str | None) -> dict | None:
    """ONE read of the exclusion list ``value`` names (:func:`training_exclusions_path`; ``None`` for no list), parsed
    from the bytes read (:func:`parse_training_exclusions`)."""
    path = training_exclusions_path(value)
    return None if path is None else parse_training_exclusions(path.read_bytes(), path)


def excluded_ids(exclusions: dict | None, source_set: str | None = None) -> set[str]:
    """The ids ``exclusions`` excludes from ``source_set`` (``None``: from any set)."""
    ids = (exclusions or {}).get("ids", {})
    return {i for s, v in ids.items() if source_set in (None, s) for i in v}


def exclusion_report_rows(doc: dict) -> list[dict]:
    """The text-free record of a list's rows a build's report carries: ids, source sets, rules and matched evals."""
    return [{k: r[k] for k in ("id", "source_set", "rules", "matched")} for r in doc["rows"]]


def exclusion_snapshot_problems(m: dict, mixed: dict, report: dict, blobs: dict[str, bytes | None]) -> list[str]:
    """Why the training exclusion evidence of one build read (``blobs``: :func:`read_mixed_build`; expansion manifest
    ``m``, ``manifest_mixed.json`` ``mixed``, report ``report``) is not one consistent snapshot. With a pin
    (``training_exclusions``, :data:`EXCLUSION_PIN_KEYS`): the same pin in both manifests and the report; the bytes
    of :data:`EXCLUSIONS_FILE` in the build hash to its ``sha256`` and to ``input_digests["training_exclusions"]``
    and parse as a valid list (:func:`parse_training_exclusions`) whose ids are the pinned ids; the report records
    that list's reviewer, decision and rows (:func:`exclusion_report_rows`); every set's counts are its raw rows, the
    excluded ids and the rest kept; and every excluded id has its task digests. Without one: no pin in either
    manifest or the report, no ``input_digests`` entry and no snapshot file."""
    pin, out = m.get(EXCLUSIONS_KEY), []
    record = report.get(EXCLUSIONS_KEY)
    digest = (m.get("input_digests") or {}).get(EXCLUSIONS_KEY)
    blob = blobs.get(EXCLUSIONS_FILE)
    if pin is None:
        if mixed.get(EXCLUSIONS_KEY) is not None or record is not None or digest is not None or blob is not None:
            out.append(f"{EXCLUSIONS_KEY}: evidence of a list (manifest, report, input digest or {EXCLUSIONS_FILE}) "
                       "in a build that pins none")  # fmt: skip
        return out
    if not isinstance(pin, dict) or set(pin) != set(EXCLUSION_PIN_KEYS) or pin.get("file") != EXCLUSIONS_FILE:
        return [f"{EXCLUSIONS_KEY} {pin!r} is not a pin of an exclusion list ({', '.join(EXCLUSION_PIN_KEYS)})"]
    if canonical_json(mixed.get(EXCLUSIONS_KEY)) != canonical_json(pin):
        out.append(f"{EXCLUSIONS_KEY} differ from the mixed build's")
    applied = {k: record.get(k) for k in EXCLUSION_PIN_KEYS} if isinstance(record, dict) else record
    if canonical_json(applied) != canonical_json(pin):
        out.append(f"{MIXED_REPORT} records other {EXCLUSIONS_KEY} than the build's pin")
    if digest != pin["sha256"]:
        out.append(f"input_digests[{EXCLUSIONS_KEY!r}] {digest} is not the pinned list's sha256 {pin['sha256']}")
    if blob is None:
        return [*out, f"{EXCLUSIONS_FILE}: the build's snapshot of its exclusion list is missing"]
    if hashlib.sha256(blob).hexdigest() != pin["sha256"]:
        return [
            *out,
            f"{EXCLUSIONS_FILE}: sha256 {hashlib.sha256(blob).hexdigest()} is not the pinned {pin['sha256']}",
        ]
    try:
        snap = parse_training_exclusions(blob, EXCLUSIONS_FILE)
    except SystemExit as e:
        return [*out, str(e)]
    if canonical_json(snap["ids"]) != canonical_json(pin["ids"]):
        out.append(f"{EXCLUSIONS_KEY}: the pinned ids are not the ids of {EXCLUSIONS_FILE}")
    doc = snap["doc"]
    if not isinstance(record, dict) or canonical_json(
        [record.get("reviewed_by"), record.get("decision"), record.get("rows")]
    ) != canonical_json([doc["reviewed_by"], doc["decision"], exclusion_report_rows(doc)]):
        out.append(f"{MIXED_REPORT} does not record the rows, reviewer and decision of {EXCLUSIONS_FILE}")
    counts, keys = pin["counts"], pin["key_digests"]
    for s, ids in snap["ids"].items():
        c = counts.get(s) if isinstance(counts, dict) else None
        n = c.get("rows") if isinstance(c, dict) else None
        if type(n) is not int or c != {"rows": n, "excluded": len(ids), "kept": n - len(ids)} or n < len(ids):
            out.append(
                f"{EXCLUSIONS_KEY}: counts {c!r} of {s} are not its rows, {len(ids)} excluded and the rest kept"
            )
        k = keys.get(s) if isinstance(keys, dict) else None
        if (
            not isinstance(k, dict)
            or sorted(k) != ids
            or not all(
                isinstance(v, list)
                and v
                and v == sorted(set(v))
                and all(isinstance(d, str) and len(d) == 64 for d in v)
                for v in k.values()
            )
        ):
            out.append(f"{EXCLUSIONS_KEY}: key_digests of {s} are not the task digests of each excluded id")
    if isinstance(counts, dict) and set(counts) != set(EXCLUSION_SOURCE_SETS):
        out.append(f"{EXCLUSIONS_KEY}: counts are not by source set")
    if isinstance(keys, dict) and set(keys) != set(EXCLUSION_SOURCE_SETS):
        out.append(f"{EXCLUSIONS_KEY}: key_digests are not by source set")
    return out


def build_exclusions(manifest: str, m: dict, blobs: dict[str, bytes | None]) -> dict | None:
    """The exclusion list of a VERIFIED build read (:func:`mixed_build_problems` passed): parsed from its snapshot
    bytes (:data:`EXCLUSIONS_FILE`), with the pinned task digests (``key_digests``); ``None`` without a pin."""
    pin = m.get(EXCLUSIONS_KEY)
    if pin is None:
        return None
    where = Path(os.path.expanduser(manifest)).parent / EXCLUSIONS_FILE
    return {**parse_training_exclusions(blobs[EXCLUSIONS_FILE], where), "key_digests": pin["key_digests"]}


def freeze_exclusions(build: dict, value: str | None) -> dict | None:
    """The exclusion list a Stage-4+ freeze applies: the authenticated snapshot of the reviewed build ``build``
    (:func:`load_expansion_build` ``["exclusions"]``, ``None`` when it pins none). ``value`` (``--training_exclusions``)
    may be omitted; when given it must be a valid list (:func:`read_training_exclusions`) of exactly the snapshot's
    bytes (``"none"``: the build must pin none)."""
    snap = build["exclusions"]
    if value is None:
        return snap
    given = read_training_exclusions(value)
    if (given or {}).get("blob") != (snap or {}).get("blob"):
        where = f"{given['path']} (sha256 {given['sha256']})" if given else "no list"
        want = f"sha256 {snap['sha256']}" if snap else "no list"
        raise SystemExit(
            f"training exclusions: {where} is not the list the reviewed build pinned ({want}, build {build['build_id']})"
        )
    return snap


def task_key_digests(row: dict) -> list[str]:
    """The sorted sha256s of a row's task identities (:func:`task_keys`): text-free evidence of every representation
    of an excluded row's task, so the freeze can refuse a twin under another id without the text."""
    return sorted(hashlib.sha256(k.encode()).hexdigest() for k in task_keys(row))


def exclusion_twins(key_digests: dict, rows: list[dict]) -> list[str]:
    """The active corpus rows of ``rows`` sharing any task identity (:func:`task_key_digests`) with a reviewed
    exclusion (``key_digests``: ``{source_set: {excluded id: [digests]}}``), as ``"<id> (content of <excluded id>)"``:
    refused for a human to adjudicate, never silently added to the list."""
    banned = {d: rid for keys in key_digests.values() for rid, ds in keys.items() for d in ds}
    return sorted(
        {f"{r.get('id')} (content of {banned[d]})" for r in rows for d in task_key_digests(r) if d in banned}
    )


VARLOOP_KEY = "varloop_cohort"  # manifest_mixed.json's pin of the VarLoop cohort (prepare_mixed_workload_data)


def varloop_cohort_problems(mixed: dict, blobs: dict[str, bytes | None]) -> list[str]:
    """Why ``manifest_mixed.json``'s VarLoop pin (``mixed``, on the build bytes ``blobs``) is not the pre-registered
    cohort of its own test split (NEON-eval-budget.md Section 5.1): its ``ids`` must be the ones
    ``competition.elastic_router.varloop_cohort_ids`` deals from the split's rows under the build seed (so an id
    swapped for another test item, whatever ``by_family`` declares, is refused), its ``n`` / ``by_family`` / ``seed``
    those ids' actual values, and its subset file (``file``) must hold exactly the cohort's records of the split
    (``varloop_subset_bytes``) with the ``sha256`` the pin records."""
    vc = mixed.get(VARLOOP_KEY)
    if not isinstance(vc, dict):
        return [f"{MIXED_MANIFEST} pins no VarLoop cohort ({VARLOOP_KEY})"]
    split, name = vc.get("split"), vc.get("file")
    test = blobs.get(split) if split in (mixed.get("files") or {}) else None
    if test is None:
        return [f"the VarLoop cohort's split {split!r} is no data file of the build"]
    rows = _jsonl_rows(test)
    try:
        ids = ER.varloop_cohort_ids(rows, mixed.get("seed"))
    except (KeyError, TypeError, ValueError) as e:
        return [f"the VarLoop cohort of {split} cannot be recomputed: {e!r}"]
    family = {r["id"]: r["family"] for r in rows}
    got = Counter(family[i] for i in ids)
    out = []
    if vc.get("ids") != ids:
        out.append(f"the VarLoop cohort ids are not the deterministic cohort of {split} under the build seed")
    want = {"n": len(ids), "by_family": {f: got[f] for f in ER.VARLOOP_COUNTS}, "seed": f"{mixed.get('seed')}|varloop"}
    out += [f"the VarLoop cohort's {k} {vc.get(k)!r} is not its ids' {v!r}" for k, v in want.items() if vc.get(k) != v]
    if dict(got) != ER.VARLOOP_COUNTS:
        out.append(f"the VarLoop cohort's families {dict(got)} are not NEON-eval-budget.md 5.1's {ER.VARLOOP_COUNTS}")
    subset = blobs.get(name) if isinstance(name, str) and Path(name).name == name else None
    if subset is None or hashlib.sha256(subset).hexdigest() != vc.get("sha256"):
        out.append(f"the VarLoop subset file {name!r} is absent or not the sha256 the cohort pin records")
    elif subset != ER.varloop_subset_bytes(test, ids):
        out.append(f"the VarLoop subset file {name} is not the cohort's records of {split}")
    return out


PLAN_KEYS = ("num_shards", "verified_quotas", "shard_counts", "shortfall_floor", "general_floor", "screening")


def screening_problems(m: dict, mixed: dict, report: dict) -> list[str]:
    """Why a mixed build (expansion manifest ``m``, ``manifest_mixed.json`` ``mixed``, ``decontam_report_v2.json``
    ``report``) was not screened under this code's :data:`MIXED_SCREENING_POLICY`: its plan's ``screening`` must name
    that revision with a zero count for every check of :data:`MIXED_ZERO_CHECKS`, the report must record the same,
    and the build's own ``overlaps`` must hold each of those checks, every overlap 0. A build of an older revision
    (without a newer check, whatever it recorded) is refused: rebuild it with the current builder."""
    want = {"policy": MIXED_SCREENING_POLICY, "zero_checks": dict.fromkeys(MIXED_ZERO_CHECKS, 0)}
    out = []
    if canonical_json(m.get("screening")) != canonical_json(want):
        out.append(
            f"screening {m.get('screening')!r} is not this code's {want} (a build screened under another policy: "
            "rebuild it with prepare_mixed_workload_data.py)"
        )
    if canonical_json(report.get("screening")) != canonical_json(m.get("screening")):
        out.append(f"{MIXED_REPORT} records another screening than the build's plan")
    overlaps = mixed.get("overlaps") if isinstance(mixed.get("overlaps"), dict) else {}
    missing = [k for k in MIXED_ZERO_CHECKS if overlaps.get(k) != 0]
    if missing or any(v != 0 for v in overlaps.values()):
        out.append(f"{MIXED_MANIFEST} overlaps do not hold every check 0 (missing or nonzero: {missing})")
    return out


def expansion_plan_problems(m: dict) -> list[str]:
    """Why the quota plan of expansion manifest ``m`` is not :data:`EXPANSION_PLAN` split over its ``num_shards`` as
    the builder splits it (``prepare_general_traces_data.per_shard_counts``): the verified quotas by source and per
    shard, the prompts per shard (``shard_counts``), the acceptance floor and the general floor."""
    import prepare_general_traces_data as prep  # noqa: PLC0415 - beside this file; it imports this module lazily

    n = m.get("num_shards")
    if not isinstance(n, int) or n < 1:
        return [f"num_shards {n!r} is no shard count"]
    targets = {s: v["target_verified"] for s, v in EXPANSION_PLAN.items()}
    pools = {s: v["pool"] for s, v in EXPANSION_PLAN.items()}
    want = {
        "verified_quotas": {"by_source": targets, "per_shard": prep.per_shard_counts(targets, n)},
        "shard_counts": [{s: c for s, c in q.items() if c} for q in prep.per_shard_counts(pools, n)],
        "shortfall_floor": EXPANSION_SHORTFALL_FLOOR,
        "general_floor": GENERAL_FLOOR,
    }
    return [
        f"{key} {m.get(key)} is not the expansion plan's {value} (NEON-adaptive-router-plan.md Section 3.1)"
        for key, value in want.items()
        if canonical_json(m.get(key)) != canonical_json(value)
    ]


PUBLISH_LOCK = ".publish.lock"  # prepare_mixed_workload_data.publish holds it exclusively while it replaces a build


@contextlib.contextmanager
def publication_lock(directory, *, exclusive: bool, name: str = PUBLISH_LOCK):
    """``flock`` on ``<directory>/<name>`` (default ``.publish.lock``): exclusive for the publisher
    (``prepare_mixed_workload_data.publish``, which replaces the data files, report and manifests of a build), shared
    for every reader of a whole build (:func:`read_mixed_build`), so no reader ever sees part of one build and part of
    the next; :func:`cmd_merge` holds ``<merged>.lock`` while it publishes a corpus. A reader of a directory where the
    lock file cannot be opened (read-only, nothing publishes there) reads without it; the digests it verifies still
    refuse a build that changes under it."""
    path = Path(os.path.expanduser(str(directory))) / name
    try:
        f = open(path, "a")  # noqa: SIM115 - held for the with-block
    except OSError:
        if exclusive:
            raise
        f = None
    try:
        if f is not None:
            fcntl.flock(f, fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        yield
    finally:
        if f is not None:
            f.close()  # releases the lock


def read_mixed_build(manifest: str, *, lock: bool = True) -> dict[str, bytes | None]:
    """``{file name: bytes or None}`` of one mixed build, every file read ONCE, under the shared publication lock
    (``lock``; the publisher, which already holds it exclusively, reads with ``lock=False``): the expansion manifest
    ``manifest``, ``manifest_mixed.json``, ``decontam_report_v2.json``, the exclusion list snapshot
    (:data:`EXCLUSIONS_FILE`, ``None`` when absent) and every data file either manifest records.
    :func:`mixed_build_problems` verifies these bytes, and the readers (:func:`load_quota_manifest`,
    :func:`load_expansion_build`) parse their rows from the same bytes, so what they use is what was verified."""
    p = Path(os.path.expanduser(manifest))
    d = p.parent

    def doc(blob: bytes | None) -> dict:
        try:
            out = json.loads(blob) if blob else {}
        except ValueError:
            return {}
        return out if isinstance(out, dict) else {}

    with publication_lock(d, exclusive=False) if lock else contextlib.nullcontext():
        blobs = {
            name: _read_bytes(d / name)
            for name in dict.fromkeys((p.name, MIXED_MANIFEST, MIXED_REPORT, EXCLUSIONS_FILE))
        }
        m, mixed = doc(blobs[p.name]), doc(blobs[MIXED_MANIFEST])
        names = [*(mixed.get("files") or {}), *(m.get("files") or {}), *(m.get("eval_splits") or {})]
        vc = mixed.get(VARLOOP_KEY)
        if isinstance(vc, dict) and vc.get("file"):  # the VarLoop subset file, verified with the build
            names.append(vc["file"])
        for name in dict.fromkeys(str(n) for n in names):
            if name not in blobs:
                blobs[name] = _read_bytes(d / name) if Path(name).name == name else None
    return blobs


def mixed_build_problems(manifest: str, m: dict, blobs: dict[str, bytes | None] | None = None) -> list[str]:
    """Why expansion manifest ``m`` (at ``manifest``) is not bound to ONE complete mixed build beside it: its
    ``manifest_mixed.json`` and ``decontam_report_v2.json`` must be complete (every overlap check 0) and carry the
    same ``build_id``; every data file the mixed manifest records (the three sealed splits and the expansion prompts)
    must have its recorded sha256 now; ``m`` must record the same split and prompt sha256s, seed, shard count,
    quotas, shard counts, floors, screening and input digests; the quota plan must be :data:`EXPANSION_PLAN` over its
    shards (:func:`expansion_plan_problems`: a quota edited consistently in both manifests is refused); the build must
    have been screened under this code's :data:`MIXED_SCREENING_POLICY` with every :data:`MIXED_ZERO_CHECKS` count 0
    (:func:`screening_problems`: an older build is rebuilt); the training exclusion evidence (the pin in both
    manifests and the report, the snapshot :data:`EXCLUSIONS_FILE` and its ``input_digests`` entry; none of them
    without a list) must be one consistent snapshot (:func:`exclusion_snapshot_problems`); the build id
    must be the one the files, seed, plan, input digests, VarLoop cohort pin and exclusion pin derive
    (:func:`mixed_build_id`); the VarLoop
    cohort must be the deterministic one of the test split, with its subset file (:func:`varloop_cohort_problems`);
    and the prompt file's per-shard source counts and quotas must be the planned ones. A split, prompt file, manifest
    or report of another build, or a publication still in progress, fails. Everything is checked on ONE read of the
    build (``blobs``, default :func:`read_mixed_build` under the shared publication lock), and ``m`` must be the
    expansion manifest those bytes hold."""
    if blobs is None:
        blobs = read_mixed_build(manifest)

    def doc(name: str) -> dict:
        blob = blobs.get(name)
        try:
            out = json.loads(blob) if blob else {}
        except ValueError:
            return {}
        return out if isinstance(out, dict) else {}

    mixed, report = doc(MIXED_MANIFEST), doc(MIXED_REPORT)
    out = []
    if canonical_json(doc(Path(os.path.expanduser(manifest)).name)) != canonical_json(m):
        out.append("the expansion manifest is not the one read with the build (it changed while being read)")
    if mixed.get("complete") is not True or mixed.get("all_overlaps_zero") is not True:
        out.append(f"{MIXED_MANIFEST} is not a complete build with every overlap check 0")
    if report.get("complete") is not True:
        out.append(f"{MIXED_REPORT} is not complete")
    ids = {"expansion manifest": m.get("build_id"), MIXED_MANIFEST: mixed.get("build_id"),
           MIXED_REPORT: report.get("build_id")}  # fmt: skip
    if not m.get("build_id") or len(set(ids.values())) != 1:
        out.append(f"build ids differ: {ids}")
    files = {k: (v or {}).get("sha256") for k, v in (mixed.get("files") or {}).items()}
    for name, sha in files.items():
        blob = blobs.get(name)
        now = hashlib.sha256(blob).hexdigest() if blob is not None else None
        if now != sha:
            out.append(f"{name}: sha256 {now} is not the build's {sha}")
    splits = m.get("eval_splits") or {}
    prompts = {k: (v or {}).get("sha256") for k, v in (m.get("files") or {}).items()}
    if not splits or len(prompts) != 1 or {**splits, **prompts} != files:
        out.append("the split and prompt sha256s of the expansion manifest are not the mixed build's")
    plan = mixed.get("expansion") or {}
    for key in PLAN_KEYS:
        if canonical_json(plan.get(key)) != canonical_json(m.get(key)):
            out.append(f"{key} differs from the mixed build's")
    if canonical_json(mixed.get("input_digests")) != canonical_json(m.get("input_digests")):
        out.append("input_digests differ from the mixed build's")
    pin = m.get(EXCLUSIONS_KEY)
    out += exclusion_snapshot_problems(m, mixed, report, blobs)
    out += expansion_plan_problems(m)
    out += screening_problems(m, mixed, report)
    out += varloop_cohort_problems(mixed, blobs)
    derived = mixed_build_id(
        files, m.get("seed"), m.get("num_shards"), {k: m.get(k) for k in PLAN_KEYS}, m.get("input_digests"),
        cohort=mixed.get(VARLOOP_KEY), exclusions=pin,
    )  # fmt: skip
    if mixed.get("seed") != m.get("seed") or not m.get("input_digests") or m.get("build_id") != derived:
        out.append(
            "the build id is not the one the build's files, seed, quota plan and input digests (and VarLoop cohort "
            "and training exclusions) derive"
        )
    n, quotas = m.get("num_shards"), m.get("verified_quotas") or {}
    if not out and isinstance(n, int) and n > 0:
        rows = _jsonl_rows(blobs[next(iter(prompts))])
        counts = [dict(Counter(r.get("source") for r in rows[k::n])) for k in range(n)]
        if counts != m.get("shard_counts"):
            out.append(f"the prompt file's per-shard source counts {counts} are not the planned ones")
        per_shard = quotas.get("per_shard") or []
        totals = {s: sum(q.get(s, 0) for q in per_shard) for s in quotas.get("by_source") or {}}
        if (
            len(per_shard) != n
            or totals != quotas.get("by_source")
            or any(q.get(s, 0) > c.get(s, 0) for q, c in zip(per_shard, counts, strict=False) for s in q)
        ):
            out.append(f"the per-shard quotas {per_shard} do not split the source quotas over the shards' prompts")
    return out


EXPANSION_MANIFEST = "manifest_expansion.json"  # a mixed build's expansion manifest (prepare_mixed_workload_data.py)


def is_expansion_manifest(path: str, m: dict) -> bool:
    """Whether manifest ``m`` at ``path`` claims to be a mixed build's expansion manifest by ANY mark: its file name
    (:data:`EXPANSION_MANIFEST`), ``kind == "mixed_expansion"``, a ``build_id`` or ``eval_splits``. Such a manifest
    is held to the full build validation (:func:`mixed_build_problems`), so one missing some marks is refused, never
    read as a prep run's."""
    return (
        Path(str(path)).name == EXPANSION_MANIFEST or m.get("kind") == "mixed_expansion" or "build_id" in m
        or "eval_splits" in m
    )  # fmt: skip


def quota_manifest_doc(path: str) -> tuple[dict, dict[str, bytes | None] | None]:
    """``(manifest, build bytes)``: a prep run's manifest as read, or a mixed build's expansion manifest (any mark of
    one: :func:`is_expansion_manifest`) as held by ONE read of its whole build (:func:`read_mixed_build`, under the
    shared publication lock), with those bytes; ``None`` bytes for a prep run."""
    p = Path(os.path.expanduser(path))
    raw = _read_bytes(p)
    if raw is None:
        raise SystemExit(f"{path}: no manifest (a build not yet, or not completely, published)")
    m = json.loads(raw)
    if not isinstance(m, dict):
        raise SystemExit(f"{path}: not a manifest (a JSON object)")
    if not is_expansion_manifest(path, m):
        return m, None
    blobs = read_mixed_build(str(p))
    if blobs.get(p.name) is None:
        raise SystemExit(f"{path}: no manifest (a build not yet, or not completely, published)")
    return json.loads(blobs[p.name]), blobs


def verified_quota_plan(
    path: str,
    m: dict,
    blobs: dict[str, bytes | None] | None,
    data: str | None = None,
    num_shards: int | None = None,
    *,
    data_sha256: str | None = None,
) -> dict:
    """``verified_quotas`` of manifest ``m`` (:func:`quota_manifest_doc`), refused as :func:`load_quota_manifest`
    says. ``data_sha256``: the digest of the prompt bytes the caller actually parsed (else the file's, or the build
    read's when ``data`` sits beside the manifest)."""
    if m.get("complete") is not True:
        raise SystemExit(f"{path}: the prep run is not complete (missing {m.get('missing')}); fix it and re-run prep")
    if not isinstance(m.get("verified_quotas"), dict):
        raise SystemExit(f"{path}: no verified_quotas")
    if blobs is not None:
        problems = mixed_build_problems(path, m, blobs)
        if problems:
            raise SystemExit(f"{path}: not bound to one complete mixed build: {problems[:4]}")
    if data is not None:
        entry = m.get("files", {}).get(Path(data).name) or {}
        got = data_sha256
        if got is None:
            beside = Path(os.path.expanduser(data)).resolve().parent == Path(os.path.expanduser(path)).resolve().parent
            blob = (blobs or {}).get(Path(data).name) if beside else None
            got = hashlib.sha256(blob).hexdigest() if blob is not None else _sha256_file(os.path.expanduser(data))
        if entry.get("sha256") != got:
            raise SystemExit(f"{data}: not the prompt file {path} records (sha256 differs or the file is not listed)")
    if num_shards is not None and m.get("num_shards") != num_shards:
        raise SystemExit(f"{path}: prompts interleaved for {m.get('num_shards')} shards, this run has {num_shards}")
    return m["verified_quotas"]


def load_quota_manifest(
    path: str, data: str | None = None, num_shards: int | None = None, *, data_sha256: str | None = None
) -> dict:
    """``verified_quotas`` of a COMPLETE ``prepare_general_traces_data.py`` run (``manifest_general.json``) or mixed
    build (``manifest_expansion.json``, which must be bound to one complete build: :func:`mixed_build_problems`, on
    one read of the build under the shared publication lock). Refused when the run is not complete, when ``data`` is
    given and its bytes (``data_sha256``: the digest of the bytes the caller parsed, so a build published between
    the caller's read and this check is refused, never mixed) are not the prompt file the manifest records, or when
    the prompts were interleaved for another ``num_shards``."""
    m, blobs = quota_manifest_doc(path)
    return verified_quota_plan(path, m, blobs, data, num_shards, data_sha256=data_sha256)


def _write_rows(path: Path, rows: list[dict]) -> str:
    """``rows`` to ``path`` through a temporary file of this writer only, then an atomic replace; the sha256 of the
    bytes written (not of a re-read of ``path``, which another writer may have replaced since)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    h = hashlib.sha256()
    try:
        os.fchmod(fd, 0o644)
        with os.fdopen(fd, "wb") as f:
            for r in rows:
                line = (json.dumps(r, ensure_ascii=False) + "\n").encode()
                h.update(line)
                f.write(line)
        os.replace(tmp, path)
        return h.hexdigest()
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def make_teacher_id(name: str, teacher: dict, args) -> dict:
    """What produced an attempt: the base path or the adapter's weight bytes, decoding settings and the grader, plus
    for any teacher but the stock Mini snapshot its full :func:`model_identity` (an adapter's resolved base and config
    bytes, a local checkpoint's file sizes and mtimes), as eval resume binds it. A changed base, LoRA config or
    checkpoint at the same path therefore never restores an attempt; stock Mini journals keep their identity."""
    tid = {
        "path": teacher["path"],
        "adapter_sha256": _sha256_file(os.path.join(teacher["adapter"], "adapter_model.safetensors"))
        if teacher["adapter"]
        else None,
        "max_new_tokens": args.max_new_tokens,
        "grader_version": E.GRADER_VERSION,
    }
    ident = model_identity(name, args)
    if ident["spec"] != "mini":
        tid["model"] = ident
    return tid


JOB_ID = re.compile(r"[A-Za-z0-9_.-]{1,64}")


def persist_job_config(out: Path, tag: str, job_id: str, doc: dict) -> Path:
    """generate_traces ``--job_id``: the run's config (its batch-parity check and effective batch size) written ONCE
    as ``config_<tag>.<job_id>.json`` (create-only, fsynced, read-only) BEFORE the attempt journal is opened, so the
    evidence every attempt of this job rests on survives an interruption; a second writer of the same job id is
    refused. Returns its path."""
    if not JOB_ID.fullmatch(str(job_id)):
        raise SystemExit(f"--job_id {job_id!r}: not a job id")
    path = out / f"config_{tag}.{job_id}.json"
    if os.path.lexists(path):
        raise SystemExit(f"{path} exists: one config per job id (a resubmission has a new job id)")
    blob = json.dumps({**doc, "job_id": job_id}, indent=1).encode()
    # published atomically: the bytes go to a hidden temp file (never matched by config_<tag>.*.json), fsynced, then
    # renamed into place without clobbering (a hard link, then the temp name removed), so the config is either absent
    # or whole; an interrupted write leaves at most the temp file
    tmp = out / f".config_{tag}.{job_id}.json.{os.getpid()}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        view = memoryview(blob)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        os.link(tmp, path)
    except FileExistsError:
        raise SystemExit(f"{path} exists: one config per job id (a resubmission has a new job id)") from None
    finally:
        os.unlink(tmp)
    dfd = os.open(out, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)
    return path


def check_target(target: int, per_source: dict[str, int] | None, partial: bool) -> None:
    """Refuse a ``--target_verified`` below the shard's per-source quotas' sum (it would stop "full" with sources
    unfilled) unless ``--partial_target`` says a partial shard is intended."""
    need = sum((per_source or {}).values())
    if per_source is not None and target < need and not partial:
        raise SystemExit(
            f"--target_verified {target} < {need}, the sum of this shard's source quotas: the shard would stop with "
            "quotas unfilled (pass --partial_target for an intentionally partial run)"
        )


def cmd_generate(args) -> dict:
    # the prompt bytes are read ONCE: the rows generated are parsed from them and --quota_manifest is checked against
    # their digest, so a build published between the read and the check is refused, never half used
    blob = _read_bytes(args.data)
    if blob is None:
        raise SystemExit(f"{args.data}: no prompt file")
    items = check_items(_jsonl_rows(blob), args.data, args.limit)
    held_out = sorted({it["domain"] for it in items} & set(E.CAPABILITY_DOMAINS))
    if held_out:
        raise SystemExit(f"{args.data}: capability eval rows ({held_out}) are held out from trace generation")
    conflicting = {it["id"]: why for it in items if (why := prompt_field_problems(it))}
    if conflicting:  # the teacher renders ``prompt`` and trace_row trains on it: no other text may stand beside it
        raise SystemExit(f"{args.data}: {len(conflicting)} rows carry another text than their prompt, e.g. "
                         f"{list(conflicting.items())[:3]}")  # fmt: skip
    shard = [it for i, it in enumerate(items) if i % args.num_shards == args.shard_idx]
    per_source = None
    # an expansion run by its prompts: rows of the reserved expansion sources, or an expansion prompt file
    expansion = sorted({str(it.get("source")) for it in items if it.get("source") in EXPANSION_SOURCES})
    if Path(str(args.data)).name.startswith(EXPANSION_PROMPTS_PREFIX):
        expansion.append(Path(str(args.data)).name)
    if args.quota_manifest:
        sha = hashlib.sha256(blob).hexdigest()
        m, blobs = quota_manifest_doc(args.quota_manifest)
        if expansion and blobs is None:
            raise SystemExit(f"{args.data}: expansion prompts ({expansion}) need their mixed build's expansion "
                             f"manifest; {args.quota_manifest} is none")  # fmt: skip
        quotas = verified_quota_plan(args.quota_manifest, m, blobs, args.data, args.num_shards, data_sha256=sha)
        per_source = quotas["per_shard"][args.shard_idx]
    elif expansion:
        raise SystemExit(f"{args.data}: expansion prompts ({expansion}) need --quota_manifest (their mixed build's "
                         f"{EXPANSION_MANIFEST})")  # fmt: skip
    elif any(it["domain"] in E.GENERAL_DOMAINS for it in shard):
        raise SystemExit("general-domain prompts need --quota_manifest (the prep manifest's per-source quotas)")
    check_target(args.target_verified, per_source, args.partial_target)
    arms = parse_arms(args.arms)
    if len(arms) != 1:
        raise ValueError("generate_traces runs one teacher arm (e.g. mini:3)")
    name, passes = arms[0]
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    tag = args.shard_name or f"shard{args.shard_idx}"
    att_path = out / f"attempts_{tag}.jsonl"
    ver_path = out / f"verified_traces_{tag}.jsonl"
    attempts = read_jsonl(att_path) if att_path.exists() else []
    saved_rows = read_jsonl(ver_path) if ver_path.exists() else []
    log(f"{tag} ({args.shard_idx}/{args.num_shards}): {len(shard)} items, {len(attempts)} attempts, "
        f"{len(saved_rows)} saved verified rows, quotas {per_source or args.target_verified}")  # fmt: skip
    from transformers import AutoTokenizer  # noqa: PLC0415 - after the CPU-side refusals above

    tok = AutoTokenizer.from_pretrained(mini_path(), local_files_only=True)
    sp = special_ids(tok)
    rule = StopRule(sp)
    pad_id = sp["<|endoftext|>"]
    models = Models(args, [name])
    models.load_all()
    warm_experts(models, tok, sp, rule, args)
    set_passes(models.R, passes)
    minfo = models.info["models"].get(name, {})
    teacher = {
        "model": name,
        "passes": passes,
        "path": minfo.get("path"),
        "adapter": minfo.get("adapter"),
        "effort": args.effort,
        "max_new_tokens": args.max_new_tokens,
        "decoding": "greedy",
    }
    teacher_id = make_teacher_id(name, teacher, args)
    policy = {"arm": (name, passes), "effort": args.effort, "max_length": args.max_length, "teacher_id": teacher_id}

    def rejudge(it, a):
        return rejudge_attempt(tok, sp, rule, it, a, **policy)

    # Resume: the verified file is rebuilt from the attempt journal under the current pool, teacher and policy (a
    # trace accepted under a looser cap, a changed prompt or another teacher never comes back; ids whose attempts no
    # longer count are generated again); rows it drops are kept in excluded_<tag>.jsonl.
    quota = VerifiedQuota(args.target_verified, per_source)
    rec = reconcile(
        shard, attempts, saved_rows, arm=f"{name}:{passes}", effort=args.effort, teacher_id=teacher_id,
        rejudge=rejudge, make_row=lambda it, r: trace_row(it, r, args.effort, teacher), quota=quota,
    )  # fmt: skip
    if rec["rows"] != saved_rows:
        if rec["excluded"]:
            gone = {e["id"]: e["reason"] for e in rec["excluded"]}
            with open(out / f"excluded_{tag}.jsonl", "a") as fx:
                for row in saved_rows:
                    if row.get("id") in gone:
                        fx.write(json.dumps({**row, "excluded_reason": gone[row["id"]]}, ensure_ascii=False) + "\n")
        _write_rows(ver_path, rec["rows"])
        reasons_x: dict[str, int] = {}
        for e in rec["excluded"]:
            kind = e["reason"].split(":")[0]
            reasons_x[kind] = reasons_x.get(kind, 0) + 1
        log(f"reconciled {ver_path.name}: {len(rec['rows'])} rows; excluded {len(rec['excluded'])} {reasons_x}; "
            f"restored {len(rec['restored'])} verified attempts; e.g. excluded {rec['excluded'][:3]}")  # fmt: skip
    if rec["stale"]:
        log(f"{len(rec['stale'])} attempts do not count (prompt, teacher or item differs), will regenerate: "
            f"e.g. {list(rec['stale'].items())[:3]}")  # fmt: skip
    todo = [it for it in shard if it["id"] not in rec["done"]]
    batch_size = max(1, args.batch_size)
    check = None
    if batch_size > 1 and todo:
        probes = [prompt_ids(tok, it["prompt"], args.effort, sp) for it in todo[: args.batch_check]]
        try:
            check = batch_parity(models.R, probes, batch_size, args.batch_check_tokens, rule, pad_id)
            mismatch = check["mismatched_items"] > args.batch_mismatch_tol * max(1, check["items"])
            check["parity_ok"] = not mismatch
            # --no_parity_fallback: bf16 left-pad tie-breaks are tolerated (every trace is verified on its own);
            # only a batched forward that crashes (except branch below) still drops to batch 1.
            check["fallback"] = mismatch and not args.no_parity_fallback
        except Exception as e:  # noqa: BLE001
            check = {"fallback": True, "reason": f"batched forward failed: {type(e).__name__}: {str(e)[:300]}"}
        log("batch parity", check)
        if check["fallback"]:
            batch_size = 1
    run_config = {
        "args": vars(args),
        "info": models.info,
        "teacher": teacher,
        "teacher_id": teacher_id,
        "quotas": per_source,
        "reconcile": {k: rec[k] for k in ("stale", "excluded", "restored")},
        "batch_parity": check,
        "batch_size_effective": batch_size,
    }
    (out / f"config_{tag}.json").write_text(json.dumps(run_config, indent=1))
    job_id = getattr(args, "job_id", None)
    if job_id:  # before the journal opens: the parity evidence of every attempt below is on disk first
        persist_job_config(out, tag, job_id, run_config)
    t_start = time.time()
    stats = {"attempted": len(rec["done"]), "verified": len(rec["rows"]), "over_quota": 0}
    reasons: dict[str, int] = {}
    with open(att_path, "a") as fa, open(ver_path, "a") as fv:

        def run_batch(chunk):
            prompts = [prompt_ids(tok, it["prompt"], args.effort, sp) for it in chunk]
            if batch_size == 1:
                toks, pre, tot = greedy_one(models.R, prompts[0], args.max_new_tokens, rule)
                results = [(toks, tot)]
            else:
                results, pre, tot = greedy_batch(models.R, prompts, args.max_new_tokens, rule, pad_id)
            for it, p_ids, (toks, t_done) in zip(chunk, prompts, results, strict=True):
                r = judge(tok, sp, rule, it, p_ids, toks, timing=(pre, t_done, len(chunk), tot / len(chunk)), **policy)
                if job_id:
                    r["job_id"] = job_id  # the producing job: its config_<tag>.<job_id>.json holds the parity record
                for w in r["reject_reasons"]:
                    reasons[w] = reasons.get(w, 0) + 1
                accepted = r["verified"] and quota.take(it)  # trimmed to the source quota and the shard total
                r["over_quota"] = r["verified"] and not accepted
                stats["over_quota"] += r["over_quota"]
                fa.write(json.dumps(r, ensure_ascii=False) + "\n")
                stats["attempted"] += 1
                if accepted:
                    fv.write(json.dumps(trace_row(it, r, args.effort, teacher), ensure_ascii=False) + "\n")
                    stats["verified"] += 1
            fa.flush()
            fv.flush()
            log(
                f"{tag}: {stats['attempted']} attempted, {stats['verified']} verified "
                f"(batch {tot:.1f}s, {max(len(t) for t, _ in results)} tok max) rejects {reasons}"
            )

        pending = list(todo)
        stop = generate_loop(
            pending, quota, batch_size, run_batch, lambda: (time.time() - t_start) / 60 > args.time_budget_min
        )
    log({"target": "verified target reached", "time": "time budget reached; resubmit to continue",
         "exhausted": "no prompt left for an unfilled source"}[stop])  # fmt: skip
    if stop == "target" and quota.shortfall():  # only with --partial_target (check_target)
        log(
            f"PARTIAL: --target_verified {args.target_verified} reached with source quotas unfilled {quota.shortfall()}"
        )
    stats.update(
        reasons=reasons,
        minutes=(time.time() - t_start) / 60,
        batch_size=batch_size,
        stop=stop,
        per_source=dict(quota.counts) if per_source is not None else None,
        shortfall=quota.shortfall(),
        partial_target=bool(args.partial_target),
    )
    (out / f"stats_{tag}.json").write_text(json.dumps(stats, indent=1))
    log("done", stats)
    if stop == "exhausted" and stats["shortfall"]:  # fail loud: the shard's pool cannot meet its source quotas
        log(f"EXHAUSTED: per-source shortfall {stats['shortfall']} (stats_{tag}.json)")
        raise SystemExit(4)
    return stats


def cmd_verify_varloop(args) -> dict:
    from transformers import AutoTokenizer  # noqa: PLC0415

    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    path = args.varloop_path or snapshot(VARLOOP_REPO, args.varloop_rev)
    model, linfo, secs = load_checkpoint(path, args.experts)
    R = _spec().Runner(model)
    report = verify_varloop(
        args,
        R,
        path,
        AutoTokenizer.from_pretrained(path, local_files_only=True),
        AutoTokenizer.from_pretrained(mini_path(), local_files_only=True),
        linfo,
    )
    report["load_s"] = secs
    (out / "verify_varloop.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)
    if not report["pass"]:
        raise SystemExit("verify_varloop FAILED")
    return report


def cmd_self_test(args) -> dict:
    """Tokenizer-only checks: a synthetic native CoT generation round-trips through the chat template, the stop rule
    stops only at the answer's end, and parsing recovers the full texts."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(args.tokenizer_path or mini_path(), local_files_only=True)
    sp = special_ids(tok)
    rule = StopRule(sp)
    report = {}
    for effort in [args.effort, None]:
        prompt = "What is 2 + 3?" + E.MATH_SUFFIX
        p_ids = prompt_ids(tok, prompt, effort, sp)
        think, ans = "I add 2 and 3.\nThat gives 5.", "The answer is $\\boxed{5}$."
        full = render_ids(
            tok,
            [{"role": "user", "content": prompt}, {"role": "assistant", "reasoning_content": think, "content": ans}],
            effort,
        )
        if full[: len(p_ids)] != p_ids:
            raise SystemExit(f"self_test: the rendered conversation does not start with the prompt ids ({effort})")
        gen = full[len(p_ids) :]
        stop_at = next(i for i in range(1, len(gen) + 1) if rule.done(gen[:i]))
        parts = parse_generation(tok, gen[:stop_at], sp)
        ok, detail = round_trip_ok(tok, prompt, effort, p_ids, gen[:stop_at], parts, sp)
        report[str(effort)] = {
            "generated_tail": tok.decode(gen, skip_special_tokens=False),
            "stops_at": stop_at,
            "of": len(gen),
            "stop_token": tok.convert_ids_to_tokens(gen[stop_at - 1]),
            "parsed_ok": parts["reasoning_content"] == think and parts["content"] == ans,
            "natural_transition": parts["natural_transition"],
            "round_trip": detail,
            "round_trip_ok": ok,
            "grade": E.grade_item({"domain": "math", "answer": "5"}, parts["content"]),
            "prompt_tail": tok.decode(p_ids[-12:], skip_special_tokens=False),
        }
        if not (ok and report[str(effort)]["parsed_ok"] and parts["natural_transition"]):
            print(json.dumps(report, indent=1))
            raise SystemExit(f"self_test FAILED at effort {effort}")
    report["tool_call"] = self_test_tool_call(tok, sp, args.effort)
    if not report["tool_call"]["pass"]:
        raise SystemExit("self_test FAILED: tool call\n" + json.dumps(report["tool_call"], indent=1))
    print(json.dumps(report, indent=1), flush=True)
    return report


SELF_TEST_FUNCTION = {
    "name": "get_weather",
    "description": "Weather forecast of a city.",
    "parameters": {
        "type": "dict",
        "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
        "required": ["city"],
    },
}


def self_test_tool_call(tok, sp: dict, effort: str | None) -> dict:
    """A BFCL-shaped row through the template: the tools render into the prompt, a reply of a text message and then a
    tool call stops (tool stop rule) only at the turn's ``<|content_model_end_sampling|>``, the call is cut out of
    the generated ids and parsed, and the BFCL grade is correct."""
    item = {
        "id": "self-test-bfcl",
        "domain": "bfcl_simple",
        "prompt": "What is the weather in Paris for the next 3 days?",
        "function": [SELF_TEST_FUNCTION],
        "tools": [{"type": "function", "function": {**SELF_TEST_FUNCTION, "parameters": {
            **SELF_TEST_FUNCTION["parameters"], "type": "object"}}}],
        "possible_answer": [{"get_weather": {"city": ["Paris"], "days": [3, ""]}}],
    }  # fmt: skip
    p_ids = item_prompt_ids(tok, item, effort, sp)
    call = {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}
    assistant = {
        "role": "assistant",
        "reasoning_content": "The user wants a forecast; I call the tool.",
        "content": "Let me check.",
        "tool_calls": [call],
    }
    full = render_ids(tok, item_messages(item) + [assistant], effort, tools=item["tools"])
    gen = full[len(p_ids) :]
    tool_rule, text_rule = StopRule(sp, stop_after_text=False), StopRule(sp)
    stop_at = next((i for i in range(1, len(gen) + 1) if tool_rule.done(gen[:i])), None)
    text_stop = next((i for i in range(1, len(gen) + 1) if text_rule.done(gen[:i])), None)
    segments = tool_call_segments(tok, gen[: stop_at or len(gen)], sp, special_ids(tok, TOOL_SPECIAL))
    grade = E.grade_item(item, "", tool_segments=segments)
    out = {
        "prompt_has_tools": "tool_declare" in tok.decode(p_ids, skip_special_tokens=False),
        "prompt_prefix_ok": full[: len(p_ids)] == p_ids,
        "generated_tail": tok.decode(gen, skip_special_tokens=False),
        "tool_rule_stops_at": stop_at,
        "text_rule_stops_at": text_stop,
        "of": len(gen),
        "segments": segments,
        "grade": grade,
    }
    out["pass"] = bool(
        out["prompt_has_tools"]
        and out["prompt_prefix_ok"]
        and stop_at == len(gen)
        and gen[-1] == sp["<|content_model_end_sampling|>"]
        and grade["correct"]
    )
    return out


_FENCED_PY = re.compile(r"```python\n(.*?)\n```", re.S)


def user_text(row: dict) -> str:
    """The text a model is prompted with: the first user message, else ``prompt``."""
    msgs = row.get("messages") if isinstance(row.get("messages"), list) else []
    user = next((m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), None)
    return user if isinstance(user, str) else row.get("prompt") or ""


def content_key(row: dict) -> tuple[str, str]:
    """The identity of a row's task: Python rows by ``E.norm_code`` of their program (from ``code``, else the fenced
    block of the prompt), MMLU-Pro by its question, every other row by ``E.norm_text`` of its problem (the prompt
    without ``E.MATH_SUFFIX``)."""
    if row.get("domain") in E.PY_DOMAINS:
        code = row.get("code")
        if not code:
            m = _FENCED_PY.search(user_text(row))
            code = m.group(1) if m else user_text(row)
        return "code", E.norm_code(code)
    text = row.get("problem") if isinstance(row.get("problem"), str) else None
    text = text or (row.get("question") if isinstance(row.get("question"), str) else None)
    text = text or user_text(row)
    return "text", E.norm_text(text.removesuffix(E.MATH_SUFFIX))


_NORM_MATH_SUFFIX = E.norm_text(E.MATH_SUFFIX)


def task_text_key(text: str) -> str:
    """``E.norm_text`` of a task text without the math instruction, however it is spaced: the text stripped, then
    ``E.MATH_SUFFIX`` (stripped) removed before and its normalized form after normalizing."""
    norm = E.norm_text(text.strip().removesuffix(E.MATH_SUFFIX.strip()))
    return norm.removesuffix(_NORM_MATH_SUFFIX)


def task_keys(row: dict) -> set[str]:
    """Every normalized identity of a row's task, as ``"text:<key>"`` / ``"code:<key>"``: :func:`task_text_key` of
    each user-prompt text it carries (:func:`row_prompts`) and of its ``problem`` and ``question`` fields; for a
    Python row also ``E.norm_code`` of its ``code`` and of each prompt's fenced program; and :func:`content_key`.
    Two rows are the same task when their keys intersect, so neither a stale task field nor a respaced instruction
    hides a copy. The training exclusion checks use it; the selection and overlap checks keep :func:`content_key`, the
    sealed splits being dealt by it."""
    texts = [*row_prompts(row), row.get("problem"), row.get("question")]
    keys = {f"text:{k}" for t in texts if isinstance(t, str) and (k := task_text_key(t))}
    if row.get("domain") in E.PY_DOMAINS:
        codes = [row.get("code"), *(m.group(1) for p in row_prompts(row) if (m := _FENCED_PY.search(p)))]
        keys |= {f"code:{k}" for c in codes if isinstance(c, str) and (k := E.norm_code(c))}
    kind, key = content_key(row)
    return keys | ({f"{kind}:{key}"} if key else set())


def row_prompts(row: dict) -> list[str]:
    """Every user-prompt text a row carries: its ``prompt`` field and its first user message (the text a trainer
    trains on), distinct and non-empty. The eval-leak check screens all of them, so a decoy ``prompt`` field cannot
    hide the trained message."""
    msgs = row.get("messages") if isinstance(row.get("messages"), list) else []
    user = next((m.get("content") for m in msgs if isinstance(m, dict) and m.get("role") == "user"), None)
    out = []
    for text in (row.get("prompt"), user):
        if isinstance(text, str) and text and text not in out:
            out.append(text)
    return out


def prompt_field_problems(row: dict) -> list[str]:
    """Why a prompt row carries a model-facing text other than its ``prompt``, the text :func:`cmd_generate` renders
    and :func:`trace_row` trains on: ``messages`` that are not exactly one user turn of the prompt, a MATH / GSM8K
    ``problem`` whose rendering (``problem + E.MATH_SUFFIX``) is another text, or a procedural row whose ``code`` and
    ``call`` render (``PX.prompt_for``) to another prompt. A row with none of these screens exactly what the teacher
    reads when its ``prompt`` is screened."""
    prompt = row.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return ["no prompt"]
    out = []
    if "messages" in row and row["messages"] != [{"role": "user", "content": prompt}]:
        out.append("messages are not one user turn of the prompt")
    if row.get("domain") in E.MATH_DOMAINS and "problem" in row and f"{row['problem']}{E.MATH_SUFFIX}" != prompt:
        out.append("prompt is not problem + MATH_SUFFIX")
    if row.get("domain") == "proc" and PX.prompt_for(str(row.get("code")), str(row.get("call"))) != prompt:
        out.append("prompt is not the rendering of code and call")
    return out


def source_quota_report(rows: list[dict], by_source: dict[str, int]) -> dict:
    """``{source: {quota, rows, short, excess}}`` of the general (or expansion) rows; a row whose source has no quota
    fails loud."""
    have: dict = {}
    for r in rows:
        have[r.get("source")] = have.get(r.get("source"), 0) + 1
    unknown = sorted(str(s) for s in have if s not in by_source)
    if unknown:
        raise SystemExit(f"merge refused: rows of sources with no quota: {unknown}")
    return {
        src: {"quota": q, "rows": have.get(src, 0), "short": max(0, q - have.get(src, 0)),
              "excess": max(0, have.get(src, 0) - q)}
        for src, q in by_source.items()
    }  # fmt: skip


# --- Stage-4 corpus membership ----------------------------------------------------------------------------------------


def canonical_json(value) -> str:
    """``value`` as canonical JSON (sorted keys): equal exactly when two values serialize to the same training data,
    so ``1`` and ``1.0`` or ``1`` and ``true`` differ (Python ``==`` conflates them)."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def row_digest(row: dict) -> str:
    """sha256 of a training row's canonical JSON: its content identity, whatever the key order or file it sits in.
    It covers the WHOLE row, so every field a trainer can read (the conversation, a tools or reasoning-effort column,
    any template knob, ``halo/data/pipeline/text_rows.py``) is bound by it."""
    return hashlib.sha256(canonical_json(row).encode()).hexdigest()


def read_stage4_inputs(s3_traces: str | None, general_manifest: str | None) -> dict:
    """ONE read of the inputs a Stage-4+ freeze binds by digest: the frozen Stage-3 file and its ``.stats.json``
    (``s3_traces``), the general prep run's ``manifest_general.json`` and the one prompt pool it lists (either path
    ``None``: not read). Their digests (``digests``: ``s3_traces``, ``general_manifest``, ``general_pool``, ``None``
    for an absent file) are of these bytes, and :func:`bound_input_problems`, :func:`load_prompt_pool` and
    :func:`load_frozen_s3` given them check and parse THE SAME bytes, so a file replaced after the digest check is
    never what merge or the independent check uses. ``{"s3_path", "manifest_path", "manifest", "pools", "pool_name",
    "blobs", "digests"}``."""
    s3 = Path(os.path.expanduser(str(s3_traces))) if s3_traces else None
    mpath = Path(os.path.expanduser(str(general_manifest))) if general_manifest else None
    blobs = {
        "s3_traces": _read_bytes(s3) if s3 else None,
        "s3_stats": _read_bytes(Path(f"{s3}.stats.json")) if s3 else None,
        "general_manifest": _read_bytes(mpath) if mpath else None,
    }
    try:
        manifest = json.loads(blobs["general_manifest"]) if blobs["general_manifest"] else {}
    except ValueError:
        manifest = {}
    manifest = manifest if isinstance(manifest, dict) else {}
    pools = [str(n) for n in (manifest.get("files") or {}) if str(n).startswith("train_general_prompts_")]
    pool_name = pools[0] if len(pools) == 1 and Path(pools[0]).name == pools[0] else None
    blobs["general_pool"] = _read_bytes(mpath.parent / pool_name) if mpath and pool_name else None
    digests = {
        k: hashlib.sha256(blobs[k]).hexdigest() if blobs[k] is not None else None
        for k in ("s3_traces", "general_manifest", "general_pool")
    }
    return {"s3_path": s3, "manifest_path": mpath, "manifest": manifest, "pools": pools, "pool_name": pool_name,
            "blobs": blobs, "digests": digests}  # fmt: skip


def load_frozen_s3(path: str, inputs: dict | None = None) -> list[dict]:
    """The rows of the frozen Stage-3 training file. Its bytes must hash to the ``sha256`` its ``<path>.stats.json``
    records (written at the freeze), and the ``rows`` it records must equal the file's. The rows are parsed from the
    bytes hashed (``inputs``: :func:`read_stage4_inputs` of ``path``; default one read here)."""
    p = Path(os.path.expanduser(path))
    stats_path = Path(str(p) + ".stats.json")
    if inputs is None:
        inputs = read_stage4_inputs(path, None)
    if inputs["s3_path"] != p:
        raise SystemExit(f"{p}: not the Stage-3 file the inputs were read from ({inputs['s3_path']})")
    blob, stats_blob = inputs["blobs"]["s3_traces"], inputs["blobs"]["s3_stats"]
    if blob is None or stats_blob is None:
        raise SystemExit(f"{p}: the frozen Stage-3 file and its .stats.json are required")
    stats = json.loads(stats_blob)
    sha = hashlib.sha256(blob).hexdigest()
    if stats.get("sha256") != sha:
        raise SystemExit(f"{p}: sha256 {sha} is not the frozen {stats.get('sha256')} that {stats_path.name} records")
    rows = _jsonl_rows(blob)
    if stats.get("rows") is not None and stats["rows"] != len(rows):
        raise SystemExit(f"{p}: {len(rows)} rows, {stats_path.name} records {stats['rows']}")
    return rows


def load_prompt_pool(manifest: str, inputs: dict | None = None) -> tuple[dict[str, dict], dict]:
    """``({id: prompt row}, verified_quotas)`` of a COMPLETE prep run: the ``train_general_prompts_*.jsonl`` its
    ``manifest_general.json`` lists, read beside the manifest and checked against its recorded sha256. The manifest
    and pool are ONE read (``inputs``: :func:`read_stage4_inputs`; default one read here): the quotas, the digest
    check and the rows all come from those bytes. A pool repeating an id is refused."""
    if inputs is None:
        inputs = read_stage4_inputs(None, manifest)
    if inputs["manifest_path"] != Path(os.path.expanduser(manifest)):
        raise SystemExit(f"{manifest}: not the manifest the inputs were read from ({inputs['manifest_path']})")
    if inputs["blobs"]["general_manifest"] is None:
        raise SystemExit(f"{manifest}: no manifest (a build not yet, or not completely, published)")
    m, names = inputs["manifest"], inputs["pools"]
    if "eval_splits" in m or "build_id" in m:
        raise SystemExit(f"{manifest}: a mixed build's manifest, not a general prep run's")
    if len(names) != 1 or inputs["pool_name"] is None:
        raise SystemExit(f"{manifest}: lists {len(names)} general prompt pools, not 1")
    pool_path = inputs["manifest_path"].parent / inputs["pool_name"]
    blob = inputs["blobs"]["general_pool"]
    if blob is None:
        raise SystemExit(f"{pool_path}: the prompt pool {manifest} lists is absent")
    quotas = verified_quota_plan(manifest, m, None, str(pool_path), data_sha256=hashlib.sha256(blob).hexdigest())
    rows = _jsonl_rows(blob)
    repeated = sorted(str(i) for i, k in Counter(r.get("id") for r in rows).items() if k > 1)
    if repeated:  # one row per id: an id (a listed exclusion among them) names exactly one prompt
        raise SystemExit(f"{pool_path}: {len(repeated)} repeated ids, e.g. {repeated[:3]}")
    return {r["id"]: r for r in rows}, quotas


def message_problems(row: dict, *, need_reasoning: bool) -> list[str]:
    """Why a training row is not one user turn then one assistant turn with a non-empty ``content`` (and, with
    ``need_reasoning``, a non-empty ``reasoning_content``)."""
    msgs = row.get("messages")
    roles = [m.get("role") if isinstance(m, dict) else None for m in msgs] if isinstance(msgs, list) else None
    if roles != ["user", "assistant"]:
        return [f"messages are {roles}, not user + assistant"]
    out = [] if isinstance(msgs[0].get("content"), str) and msgs[0]["content"].strip() else ["empty user prompt"]
    for key in ("reasoning_content", "content") if need_reasoning else ("content",):
        value = msgs[1].get(key)
        if not (isinstance(value, str) and value.strip()):
            out.append(f"empty assistant {key}")
    return out


def shard_policy(cfg: dict) -> tuple[dict | None, str | None]:
    """``(policy, None)``: the teacher policy of a ``generate_traces`` shard from its ``config_<tag>.json``
    (``{"model", "passes", "effort", "adapter", "decoding", "max_new_tokens", "arm", "teacher_id"}``, as
    :func:`cmd_generate` judges and resumes under), else ``(None, why)`` when the config does not record it."""
    teacher, teacher_id = cfg.get("teacher"), cfg.get("teacher_id")
    if not isinstance(teacher, dict) or not teacher.get("model") or not isinstance(teacher.get("passes"), int):
        return None, f"config records no teacher model and passes ({teacher})"
    if "effort" not in teacher:
        return None, "config records no teacher effort"
    if not isinstance(teacher_id, dict) or teacher_id.get("grader_version") != E.GRADER_VERSION:
        return None, f"teacher_id {teacher_id} is not at grader {E.GRADER_VERSION}"
    policy = {k: teacher.get(k) for k in ("model", "passes", "effort", "adapter", "decoding", "max_new_tokens")}
    return {**policy, "arm": f"{policy['model']}:{policy['passes']}", "teacher_id": teacher_id}, None


# the teacher of every Stage-4 general row (research/elastic_loop/NEON-general-traces-r1.md Section 1): stock 3-pass
# Mini, no adapter, at the pinned snapshot, effort high, greedy, max_new_tokens 1536
PRODUCTION_TEACHER = {"passes": 3, "effort": "high", "max_new_tokens": 1536}


def production_policy(
    *, passes: int = 3, effort: str = "high", max_new_tokens: int = 1536, base: str | None = None
) -> dict:
    """The teacher policy a Stage-4 general row must come from, in :func:`shard_policy`'s form: stock Mini (no
    adapter; its ``teacher_id`` has no ``model`` entry, which :func:`make_teacher_id` adds for any other weights) at
    ``base`` (default: the pinned snapshot, :func:`mini_path`), ``passes``, ``effort``, greedy decoding,
    ``max_new_tokens`` and the current grader. Merge and the post-merge check take it from explicit arguments
    (``--teacher_*``, defaults :data:`PRODUCTION_TEACHER`), never from the shards they check."""
    teacher_id = {
        "path": os.path.expanduser(base) if base else mini_path(),
        "adapter_sha256": None,
        "max_new_tokens": max_new_tokens,
        "grader_version": E.GRADER_VERSION,
    }
    return {
        "model": "mini", "passes": passes, "effort": effort, "adapter": None, "decoding": "greedy",
        "max_new_tokens": max_new_tokens, "arm": f"mini:{passes}", "teacher_id": teacher_id,
    }  # fmt: skip


def policy_teacher(policy: dict) -> dict:
    """The ``teacher`` block :func:`cmd_generate` records in its config and stamps on every row (:func:`trace_row`)
    when it runs under ``policy`` (:func:`production_policy` / :func:`shard_policy`): the same seven keys, with the
    snapshot path its ``teacher_id`` records."""
    return {
        "model": policy["model"], "passes": policy["passes"], "path": policy["teacher_id"]["path"],
        "adapter": policy["adapter"], "effort": policy["effort"], "max_new_tokens": policy["max_new_tokens"],
        "decoding": policy["decoding"],
    }  # fmt: skip


def row_differences(row: dict, want: dict) -> list[str]:
    """Where training row ``row`` departs from ``want`` (the row :func:`trace_row` builds): extra, missing and
    differing top-level fields and, inside ``messages``, the message count and each message's extra, missing or
    differing keys (an assistant ``tool_calls`` shows as ``messages[1].tool_calls extra``)."""
    out = []
    for k in sorted(set(row) | set(want)):
        if k not in want:
            out.append(f"{k} extra")
        elif k not in row:
            out.append(f"{k} missing")
        elif k == "messages" and isinstance(row[k], list):
            got, exp = row[k], want[k]
            if len(got) != len(exp):
                out.append(f"{len(got)} messages, not {len(exp)}")
            for i, (m, w) in enumerate(zip(got, exp, strict=False)):
                if not isinstance(m, dict):
                    out.append(f"messages[{i}] is not an object")
                    continue
                out += [f"messages[{i}].{x} extra" for x in sorted(set(m) - set(w))]
                out += [
                    f"messages[{i}].{x} {'missing' if x not in m else 'differs'}"
                    for x in w
                    if x not in m or canonical_json(m[x]) != canonical_json(w[x])
                ]
        elif canonical_json(row[k]) != canonical_json(want[k]):
            out.append(f"{k} differs")
    return out


def args_teacher_policy(args) -> dict:
    """:func:`production_policy` of a CLI's ``--teacher_passes`` / ``--teacher_effort`` / ``--teacher_max_new_tokens``
    / ``--teacher_base``."""
    return production_policy(
        passes=args.teacher_passes,
        effort=args.teacher_effort,
        max_new_tokens=args.teacher_max_new_tokens,
        base=args.teacher_base,
    )


def teacher_tokenizer(tokenizer_path: str | None = None):
    """``(tokenizer, special ids)`` of Mini (``tokenizer_path``, default the pinned snapshot)."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    path = os.path.expanduser(tokenizer_path) if tokenizer_path else mini_path()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    return tok, special_ids(tok)


def prompt_renderer(tokenizer_path: str | None = None):
    """``render(prompt, effort) -> token ids``: :func:`prompt_ids` with Mini's tokenizer (:func:`teacher_tokenizer`),
    exactly as :func:`cmd_generate` renders a pool prompt."""
    tok, sp = teacher_tokenizer(tokenizer_path)
    return lambda prompt, effort: prompt_ids(tok, prompt, effort, sp)


def attempt_judge(tokenizer_path: str | None = None):
    """``judge_attempt(item, attempt, policy, max_length) -> record | None``: :func:`rejudge_attempt` with Mini's
    tokenizer (:func:`teacher_tokenizer`) under a teacher ``policy`` (:func:`production_policy`), exactly as resume
    replays a journal attempt."""
    tok, sp = teacher_tokenizer(tokenizer_path)
    rule = StopRule(sp)

    def judge_attempt(item: dict, a: dict, policy: dict, max_length: int) -> dict | None:
        arm = (policy["model"], policy["passes"])
        return rejudge_attempt(
            tok, sp, rule, item, a, arm=arm, effort=policy["effort"], max_length=max_length,
            teacher_id=policy["teacher_id"],
        )  # fmt: skip

    return judge_attempt


def row_token_counter(tokenizer_path: str | None = None):
    """``count(row) -> int``: the tokens of a training row as Mini's chat template renders its ``messages`` at its
    ``reasoning_effort`` (:func:`render_ids`), the length the p1 subset's token rule (:data:`P1_MAX_TOKENS`) reads."""
    tok, _ = teacher_tokenizer(tokenizer_path)
    return lambda row: len(render_ids(tok, row["messages"], row.get("reasoning_effort")))


def general_row_problems(
    row: dict, item: dict | None, attempts: list[dict], policy: dict, max_length: int, *, render
) -> list[str]:
    """Why a general row of a generation shard is not a verified completion of its prep-pool prompt ``item`` by the
    production teacher ``policy`` (:func:`production_policy`). The row must match the pool (id, domain, source),
    and its training user message (``messages[0]``, the text a trainer trains on) must be the pool prompt; a
    top-level ``prompt`` must equal that message too. It must be well formed (:func:`message_problems`), claim the
    policy's model, passes and effort (``teacher``, ``reasoning_effort``), pass the CURRENT Neon checks 5-8
    (``E.general_fail_reasons`` on its texts and token counts), and be backed by a journal attempt made under the
    policy (:func:`attempt_matches_policy`: arm, effort and ``teacher_id``, as resume binds them) with the same texts
    and token counts that passes the other checks now (not truncated, natural transition, exact round trip,
    ``rendered_tokens <= max_length``) and was generated from the CURRENT pool prompt: its ``prompt_token_ids`` equal
    ``render(item["prompt"], policy["effort"])`` (:func:`prompt_renderer`), as resume's ``rejudge`` requires. So the
    trained user message, the pool prompt and the prompt the completion answers are one text. As in
    :func:`reconcile`, the attempt's recorded verdict is not trusted either way: resume may restore an attempt
    rejected under an older policy or over quota at the time. Finally the row must be EXACTLY (:func:`row_digest`)
    the row :func:`trace_row` builds from such an attempt, the pool item and the policy's teacher block
    (:func:`policy_teacher`), as :func:`cmd_generate` writes it: the same fields, one user then one assistant
    message with no other key (no ``tool_calls``, ``name``, ...), the same token counts. The checks before it name
    the common departures; this one leaves the row nothing the journal does not back."""
    if row.get("domain") not in E.GENERAL_DOMAINS:
        return [f"domain {row.get('domain')!r} is not a general domain"]
    if item is None:
        return ["not in the prep prompt pool"]
    out = [f"{k} differs from the pool" for k in ("domain", "source") if row.get(k) != item.get(k)]
    out += message_problems(row, need_reasoning=True)
    msgs = row.get("messages")
    user = msgs[0].get("content") if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict) else None
    if user != item["prompt"]:
        out.append("training user message differs from the pool prompt")
    if "prompt" in row and row["prompt"] != user:
        out.append("prompt field differs from the training user message")
    teacher = row.get("teacher") if isinstance(row.get("teacher"), dict) else {}
    claimed = {"model": teacher.get("model"), "passes": teacher.get("passes"), "effort": teacher.get("effort")}
    want = {k: policy[k] for k in ("model", "passes", "effort")}
    if claimed != want or row.get("reasoning_effort") != policy["effort"]:
        out.append(
            f"row claims teacher {claimed} effort {row.get('reasoning_effort')!r}, the shard's policy is {want}"
        )
    if out:
        return out
    asst = row["messages"][1]
    why = E.general_fail_reasons(
        asst["content"],
        asst["reasoning_content"],
        answer_tokens=row.get("answer_tokens"),
        thinking_tokens=row.get("thinking_tokens"),
    )
    if why:
        return [f"fails the general checks now: {why}"]

    def has_completion(a):
        return (
            attempt_matches_policy(a, arm=policy["arm"], effort=policy["effort"], teacher_id=policy["teacher_id"])
            and a.get("truncated") is False and a.get("natural_transition") is True
            and a.get("round_trip_ok") is True and (a.get("rendered_tokens") or max_length + 1) <= max_length
            and a.get("reasoning_content") == asst["reasoning_content"] and a.get("content") == asst["content"]
            and a.get("thinking_tokens") == row.get("thinking_tokens")
            and a.get("answer_tokens") == row.get("answer_tokens")
        )  # fmt: skip

    candidates = [a for a in attempts if has_completion(a)]
    if not candidates:
        return ["no attempt under the production teacher policy has this completion"]
    current = render(item["prompt"], policy["effort"])
    fresh = [a for a in candidates if list(a.get("prompt_token_ids") or []) == current]
    if not fresh:
        return ["the attempt with this completion was generated from another prompt than the current pool prompt"]
    # the row must BE what the generator writes for that attempt: no extra field, message or message key (an
    # unjournaled assistant ``tool_calls`` changes the trained turn), the policy's teacher block, the token counts
    teacher = policy_teacher(policy)
    built = [trace_row(item, {k: a.get(k) for k in TRACE_FIELDS}, policy["effort"], teacher) for a in fresh]
    if any(row_digest(b) == row_digest(row) for b in built):
        return []
    return [f"not the row the generator builds from its journal attempt: {', '.join(row_differences(row, built[-1]))}"]


def verified_general_rows(
    shard_paths: list[str], pool: dict[str, dict], *, max_length: int, policy: dict, render
) -> tuple[dict, list]:
    """``({id: row}, problems)``: the general rows of ``generate_traces`` shard files (``verified_traces_<tag>.jsonl``)
    that :func:`general_row_problems` accepts against the prep ``pool``, the shard's attempt journal
    (``attempts_<tag>.jsonl`` beside it), the production teacher ``policy`` (:func:`production_policy`, pinned by
    the caller, not read from the shards) and ``render`` (:func:`prompt_renderer`). The policy of each shard's last
    run (:func:`shard_policy` of ``config_<tag>.json``) must BE that policy: a shard run consistently under another
    teacher (mini:2, low effort, an adapter, another snapshot or token budget) fails whole. An id may sit in one
    shard only."""
    rows: dict[str, dict] = {}
    problems: list[str] = []
    for path in shard_paths:
        p = Path(os.path.expanduser(path))
        tag = p.name.removeprefix("verified_traces_").removesuffix(".jsonl")
        att, cfg = p.parent / f"attempts_{tag}.jsonl", p.parent / f"config_{tag}.json"
        if not p.name.startswith("verified_traces_") or not att.exists() or not cfg.exists():
            problems.append(f"{p}: not a generate_traces shard (its attempts_{tag}.jsonl / config_{tag}.json missing)")
            continue
        ran, bad = shard_policy(json.loads(cfg.read_text()))
        if ran is None:
            problems.append(f"{p.name}: {bad}")
            continue
        if ran != policy:
            diff = {k: ran.get(k) for k in policy if ran.get(k) != policy[k]}
            want = {k: policy[k] for k in diff}
            problems.append(f"{p.name}: made under teacher policy {diff}, not the production policy {want}")
            continue
        attempts: dict[str, list[dict]] = {}
        for a in read_jsonl(att):
            attempts.setdefault(a.get("id"), []).append(a)
        for r in read_jsonl(p):
            rid = r.get("id")
            why = general_row_problems(r, pool.get(rid), attempts.get(rid, []), policy, max_length, render=render)
            if rid in rows:
                why.append("in two shard files")
            if why:
                problems.append(f"{p.name}: {rid}: {'; '.join(why)}")
            else:
                rows[rid] = r
    return rows, problems


def load_expansion_build(manifest: str) -> dict:
    """The authenticated expansion build of ``manifest`` (a mixed build's ``manifest_expansion.json``, bound to one
    complete build by :func:`load_quota_manifest`): ``{"manifest", "build_id", "exclusions" (its authenticated
    exclusion list snapshot, :func:`build_exclusions`), "quotas", "num_shards", "pool" ({id: prompt row}), "shard_of"
    ({id: the generation shard of its pool position, i % num_shards}), "eval_rows" ({sealed split name: rows})}``.
    The manifests, report, exclusion snapshot, prompt pool and splits are ONE read of the build
    (:func:`quota_manifest_doc`, under the shared publication lock), verified on those bytes and parsed from them, so
    the build id returned is the build of the pool and splits returned, whatever is published meanwhile."""
    m, blobs = quota_manifest_doc(manifest)
    if blobs is None or "build_id" not in m:
        raise SystemExit(f"{manifest}: not the expansion manifest of a mixed build (no build_id)")
    names = list(m.get("files") or {})
    if len(names) != 1:
        raise SystemExit(f"{manifest}: lists {len(names)} expansion prompt files, not 1")
    d = Path(os.path.expanduser(manifest)).parent
    quotas = verified_quota_plan(manifest, m, blobs, str(d / names[0]), m.get("num_shards"))
    rows, n = _jsonl_rows(blobs[names[0]]), m["num_shards"]
    return {
        "manifest": m,
        "build_id": m["build_id"],
        "exclusions": build_exclusions(manifest, m, blobs),
        "quotas": quotas,
        "num_shards": n,
        "pool": {r["id"]: r for r in rows},
        "shard_of": {r["id"]: i % n for i, r in enumerate(rows)},
        "eval_rows": {name: _jsonl_rows(blobs[name]) for name in m["eval_splits"]},
    }


def expansion_row_problems(
    row: dict, item: dict | None, attempts: list[dict], policy: dict, max_length: int, *, judge_attempt
) -> list[str]:
    """Why a row of an expansion generation shard is not a verified completion of its expansion-pool prompt ``item``
    by the production teacher ``policy`` (:func:`production_policy`). The row must match the pool (id, domain,
    source) in a graded math / code domain. Its journal attempts count as resume counts them (:func:`reconcile`): made
    under the policy (:func:`attempt_matches_policy`: arm, effort and ``teacher_id``, whose ``max_new_tokens`` is the
    teacher's generation budget), for the item's domain and gold, and generated from the CURRENT pool prompt
    (``judge_attempt``, :func:`attempt_judge`: its prompt ids must be the current prompt's, then :func:`judge` reruns
    every generation-time check on its saved token ids: the current grader, parse, natural transition, truncation,
    round trip, the rendered row's ``max_length`` and the generated tokens' ``max_new_tokens``). The LATEST counting
    attempt decides, as on resume: it must verify now (an older verified attempt followed by a rejected one is not the
    generator's row), and the row must be EXACTLY (:func:`row_digest`) the row :func:`trace_row` builds from it with
    the policy's teacher block. Neither the attempt's recorded verdict nor anything the row claims is trusted."""
    domain = row.get("domain")
    if domain not in E.MATH_DOMAINS + E.PY_DOMAINS:
        return [f"domain {domain!r} is not a graded math / code domain"]
    if item is None:
        return ["not in the expansion prompt pool"]
    out = [f"{k} differs from the pool" for k in ("domain", "source") if row.get(k) != item.get(k)]
    if out:
        return out
    arm, effort, teacher_id = policy["arm"], policy["effort"], policy["teacher_id"]
    ours = [a for a in attempts if attempt_matches_policy(a, arm=arm, effort=effort, teacher_id=teacher_id)]
    if not ours:
        return ["no attempt under the production teacher policy"]
    ours = [a for a in ours if a.get("domain") == item["domain"] and a.get("gold") == item.get("answer")]
    if not ours:
        return ["every attempt under the production teacher policy was made for another domain or gold"]
    replays = [r for r in (judge_attempt(item, a, policy, max_length) for a in ours) if r is not None]
    if not replays:
        return ["every attempt under the production teacher policy was generated from another prompt than the pool's"]
    latest = replays[-1]
    if not latest["verified"]:
        if not any(r["verified"] for r in replays):
            return [f"no attempt verifies now (grader {E.GRADER_VERSION}): {latest['reject_reasons']}"]
        return [f"its latest attempt does not verify now (grader {E.GRADER_VERSION}): {latest['reject_reasons']}; "
                "resume drops the row an earlier attempt verified"]  # fmt: skip
    built = trace_row(item, latest, effort, policy_teacher(policy))
    if row_digest(built) == row_digest(row):
        return []
    return [f"not the row the generator builds from its journal attempt: {', '.join(row_differences(row, built))}"]


def verified_expansion_rows(
    shard_paths: list[str], build: dict, *, max_length: int, policy: dict, judge_attempt
) -> tuple[dict, dict, list]:
    """``({id: row}, {id: shard index}, problems)``: the rows of the expansion ``generate_traces`` shard files
    (``verified_traces_<tag>.jsonl``, journal and config beside each) that :func:`expansion_row_problems` accepts
    against the authenticated ``build`` (:func:`load_expansion_build`). Each shard's last run must BE the production
    ``policy`` (:func:`shard_policy`, as :func:`verified_general_rows`) and record its ``--shard_idx`` / ``--num_shards``;
    the files must be exactly the build's ``num_shards`` partitions, one per index, and every row's id must sit at a
    pool position of its file's shard (``i % num_shards``). An id may sit in one shard file only. The policy must be
    the build's ``teacher_policy`` (arm, effort, ``max_new_tokens``, decoding). Each shard is also rebuilt as the
    generator rebuilds it on resume (:func:`reconcile` of its journal over the shard's pool prompts under the shard's
    per-source quotas, in journal order): a row the generator would not hold (over its source's quota at its journal
    position) fails, and every row it holds must be in the shard file (a lost or emptied shard file fails here,
    before :func:`expansion_quota_problems` could read it as a shortfall), so the accepted rows are exactly what the
    generator writes."""
    rows: dict[str, dict] = {}
    shard_of: dict[str, int] = {}
    problems: list[str] = []
    n, files_of = build["num_shards"], {}
    want = build["manifest"].get("teacher_policy") or {}
    ran = {"arms": policy["arm"], "effort": policy["effort"], "max_new_tokens": policy["max_new_tokens"],
           "decoding": policy["decoding"]}  # fmt: skip
    if canonical_json(want) != canonical_json(ran):
        return {}, {}, [f"the merge's teacher policy {ran} is not the expansion build's teacher_policy {want}"]
    teacher = policy_teacher(policy)
    for path in shard_paths:
        p = Path(os.path.expanduser(path))
        tag = p.name.removeprefix("verified_traces_").removesuffix(".jsonl")
        att, cfg = p.parent / f"attempts_{tag}.jsonl", p.parent / f"config_{tag}.json"
        if not p.name.startswith("verified_traces_") or not att.exists() or not cfg.exists():
            problems.append(f"{p}: not a generate_traces shard (its attempts_{tag}.jsonl / config_{tag}.json missing)")
            continue
        config = json.loads(cfg.read_text())
        ran, bad = shard_policy(config)
        if ran is None or ran != policy:
            diff = bad or {k: ran.get(k) for k in policy if ran.get(k) != policy[k]}
            problems.append(f"{p.name}: made under teacher policy {diff}, not the production policy")
            continue
        run = config.get("args") or {}
        k = run.get("shard_idx")
        if run.get("num_shards") != n or not isinstance(k, int) or not 0 <= k < n or k in files_of:
            problems.append(f"{p.name}: shard {k} of {run.get('num_shards')}, not a further one of the build's {n}")
            continue
        files_of[k] = p.name
        journal = read_jsonl(att)
        attempts: dict[str, list[dict]] = {}
        for a in journal:
            attempts.setdefault(a.get("id"), []).append(a)
        quota = build["quotas"]["per_shard"][k]  # one per shard index (mixed_build_problems)
        rebuilt = reconcile(
            [it for rid, it in build["pool"].items() if build["shard_of"][rid] == k], journal, [],
            arm=policy["arm"], effort=policy["effort"], teacher_id=policy["teacher_id"],
            rejudge=lambda it, a: judge_attempt(it, a, policy, max_length),
            make_row=lambda it, r: trace_row(it, r, policy["effort"], teacher),
            quota=VerifiedQuota(sum(quota.values()), quota),
        )  # fmt: skip
        generator = {row["id"]: row_digest(row) for row in rebuilt["rows"]}
        supplied = read_jsonl(p)
        # completeness BEFORE any quota or floor: the shard file must hold every row the journal replay holds (and no
        # other, below); a verified row lost from the file is a broken shard, never a generation shortfall
        lost = sorted(str(i) for i in set(generator) - {r.get("id") for r in supplied})
        if lost:
            problems.append(
                f"{p.name}: {len(lost)} verified rows the journal replay holds are missing from the shard file "
                f"(not a shortfall), e.g. {lost[:3]}"
            )
        for r in supplied:
            rid = r.get("id")
            why = expansion_row_problems(
                r, build["pool"].get(rid), attempts.get(rid, []), policy, max_length, judge_attempt=judge_attempt
            )
            if rid in build["shard_of"] and build["shard_of"][rid] != k:
                why.append(f"a prompt of shard {build['shard_of'][rid]}, not of shard {k}")
            elif not why and generator.get(rid) != row_digest(r):
                why.append("not a row the generator's journal replay holds (over its source's shard quota in journal "
                           "order)")  # fmt: skip
            if rid in rows:
                why.append("in two shard files")
            if why:
                problems.append(f"{p.name}: {rid}: {'; '.join(why)}")
            else:
                rows[rid], shard_of[rid] = r, k
    absent = sorted(set(range(n)) - set(files_of))
    if absent:
        problems.append(f"expansion shards {absent} of {n} are not among the shard files")
    return rows, shard_of, problems


# the verified-quota sources of a mixed build's expansion prompts (``prepare_mixed_workload_data.EXPANSION``): a row of
# one of them enters a corpus only as a replayed expansion row (--expansion_manifest / --expansion_shards)
EXPANSION_SOURCES = tuple(EXPANSION_PLAN)
EXPANSION_PROMPTS_PREFIX = "train_expansion_prompts_"
# the generator's expansion shard files (research/elastic_loop/jobs/halo-el-gen-expansion.sbatch: --shard_name
# expansion<N>): ``verified_traces_expansion<N>.jsonl`` beside ``config_expansion<N>.json``, exactly
EXPANSION_SHARD_FILE = re.compile(r"verified_traces_expansion\d+\.jsonl")


def expansion_input_problems(path: str, rows: list[dict], build: dict | None) -> list[str]:
    """Why trace file ``path`` (rows ``rows``), given as an ordinary merge input (``--traces_dir`` / ``--traces_files``),
    is expansion generation output, which enters a corpus only through the authenticated replay
    (:func:`verified_expansion_rows`): rows of a reserved expansion source (:data:`EXPANSION_SOURCES`) or, with a
    build, of its prompt pool; an expansion shard path (exactly :data:`EXPANSION_SHARD_FILE`, so a non-expansion
    shard whose tag merely contains "expansion", ``verified_traces_preexpansion_baseline.jsonl``, is not one); or a
    ``generate_traces`` config beside it
    whose ``--data`` is an expansion prompt file or whose ``--quota_manifest`` is a mixed build's expansion manifest
    (``kind`` / ``build_id`` / ``eval_splits``, or its file name)."""
    p = Path(os.path.expanduser(path))
    out = []
    sources = sorted({str(r.get("source")) for r in rows if r.get("source") in EXPANSION_SOURCES})
    if sources:
        out.append(f"rows of the reserved expansion sources {sources}")
    if build is not None:
        pooled = [str(r.get("id")) for r in rows if r.get("id") in build["pool"]]
        if pooled:
            out.append(f"{len(pooled)} rows of the expansion prompt pool, e.g. {pooled[:3]}")
    tag = p.name.removeprefix("verified_traces_").removesuffix(".jsonl")
    if EXPANSION_SHARD_FILE.fullmatch(p.name):
        out.append("an expansion shard file")
    cfg = p.parent / f"config_{tag}.json"
    if p.name.startswith("verified_traces_") and cfg.is_file():
        try:
            run = json.loads(cfg.read_text()).get("args") or {}
        except (OSError, ValueError, AttributeError):
            run = {}
        data, qm = run.get("data"), run.get("quota_manifest")
        if data and Path(str(data)).name.startswith(EXPANSION_PROMPTS_PREFIX):
            out.append(f"its config's --data is an expansion prompt file ({Path(str(data)).name})")
        if qm:
            try:
                doc = json.loads(Path(os.path.expanduser(str(qm))).read_text())
            except (OSError, ValueError):
                doc = {}
            doc = doc if isinstance(doc, dict) else {}
            if is_expansion_manifest(str(qm), doc):
                out.append("its config's --quota_manifest is a mixed build's expansion manifest")
    return out


def bound_input_problems(build: dict, s3_traces: str, general_manifest: str, inputs: dict | None = None) -> list[str]:
    """Why the frozen Stage-3 file ``s3_traces`` and the general prep run of ``general_manifest`` (its manifest and the
    prompt pool it records) are not the inputs the reviewed mixed build ``build`` (:func:`load_expansion_build`) was
    built and decontaminated against (its ``input_digests``, bound into its build id). The digests are of ``inputs``
    (:func:`read_stage4_inputs`, default one read here): the caller then uses those same bytes."""
    digests = build["manifest"].get("input_digests") or {}
    if inputs is None:
        inputs = read_stage4_inputs(s3_traces, general_manifest)
    now = inputs["digests"]
    return [
        f"{what} {now[what]} is not the reviewed mixed build's ({digests.get(what)}, build {build['build_id']})"
        for what in ("s3_traces", "general_manifest", "general_pool")
        if now[what] is None or now[what] != digests.get(what)
    ]


def general_floor_problems(rows: list[dict], by_source: dict[str, int]) -> list[str]:
    """Why the verified general rows ``rows`` of a Stage-4+ corpus miss :data:`GENERAL_FLOOR` (NEON-general-yield.md
    Section 4): at least 250 rows, 15 per general domain (``E.GENERAL_DOMAINS``), 60 ``gen_if`` rows
    (NEON-adaptive-router-plan.md Step 1) and 10 per source of the prep run's quotas ``by_source``. Applies with or
    without ``--allow_shortfall``."""
    floor, out = GENERAL_FLOOR, []
    domains = Counter(r.get("domain") for r in rows)
    sources = Counter(r.get("source") for r in rows)
    if len(rows) < floor["total"]:
        out.append(f"{len(rows)} verified general rows, below the general floor {floor['total']}")
    low = {d: domains.get(d, 0) for d in E.GENERAL_DOMAINS if domains.get(d, 0) < floor["per_domain"]}
    if low:
        out.append(f"general domains below the floor of {floor['per_domain']} rows: {low}")
    if domains.get("gen_if", 0) < floor["gen_if"]:
        out.append(f"{domains.get('gen_if', 0)} verified gen_if rows, below the gen_if floor {floor['gen_if']}")
    low = {s: sources.get(s, 0) for s in by_source if sources.get(s, 0) < floor["per_source"]}
    if low:
        out.append(f"general sources below the floor of {floor['per_source']} rows: {low}")
    return out


def expansion_quota_problems(rows: dict, shard_of: dict, build: dict, allow_shortfall: bool) -> tuple[dict, list]:
    """``(report, problems)`` of verified expansion rows (:func:`verified_expansion_rows`) against the build's quotas,
    by source and per generation shard (:func:`source_quota_report`; a source with no quota fails loud). An excess
    always fails; a shortfall fails unless ``allow_shortfall``, and even then the build's ``shortfall_floor`` (the
    plan's acceptance floor: a minimum total and per source group) must hold."""
    quotas = build["quotas"]
    by_source = source_quota_report(list(rows.values()), quotas["by_source"])
    per_shard = [
        source_quota_report([r for rid, r in rows.items() if shard_of[rid] == k], q)
        for k, q in enumerate(quotas["per_shard"])
    ]
    report = {"by_source": by_source, "per_shard": per_shard}
    problems = []
    for where, rep in [("total", by_source)] + [(f"shard {k}", r) for k, r in enumerate(per_shard)]:
        excess = {s: v["excess"] for s, v in rep.items() if v["excess"]}
        short = {s: v["short"] for s, v in rep.items() if v["short"]}
        if excess:
            problems.append(f"expansion sources over their quotas ({where}) {excess}")
        if short and not allow_shortfall:
            problems.append(f"expansion sources short of their quotas ({where}) {short} (--allow_shortfall)")
    floor = build["manifest"].get("shortfall_floor") or {}
    if allow_shortfall and floor:
        have = {s: v["rows"] for s, v in by_source.items()}
        if sum(have.values()) < floor["total"]:
            problems.append(f"{sum(have.values())} expansion rows, below the acceptance floor {floor['total']}")
        for group, g in floor["groups"].items():
            got = sum(have.get(s, 0) for s in g["sources"])
            if got < g["min"]:
                problems.append(f"expansion group {group}: {got} rows, below the acceptance floor {g['min']}")
    return report, problems


def corpus_membership(
    rows: list[dict],
    s3_rows: list[dict],
    general_rows: dict[str, dict],
    expansion_rows: dict[str, dict] | None = None,
    *,
    exclusions: dict | None = None,
) -> dict:
    """Whether a Stage-4 training file holds exactly the frozen Stage-3 rows ``s3_rows``, the verified general rows
    ``general_rows`` (:func:`verified_general_rows`) and, when given, the verified expansion rows ``expansion_rows``
    (:func:`verified_expansion_rows`), three disjoint sets compared by id and content (:func:`row_digest`): a general
    row is looked up among the general rows, any other row among the expansion rows when its id is one, else among
    the Stage-3 rows. A repeated id, an id in both the Stage-3 and the expansion set, a row of a reserved expansion
    source (:data:`EXPANSION_SOURCES`) that is no replayed expansion row, a row of no set (``extra``), a
    row whose content differs from its set's (``substituted``), a row of any set that is absent (``missing``) and a row
    that is not user + assistant with a non-empty answer (general rows: and reasoning) (``malformed``)
    each fail. With ``exclusions`` (the reviewed build's authenticated list, :func:`freeze_exclusions`) the excluded
    Stage-3 rows leave the frozen set and the excluded general rows the verified set (the intended removal of a
    verified row listed under ``general_pool``; ``general_rows`` are every verified row, before that removal); every
    other row stays required. Refused: a row of ANY kind whose id any set of the list excludes
    (``excluded["present"]``), an excluded Stage-3 or math-pool id among the verified general rows (even when the same
    id is also listed under ``general_pool``) or an excluded id among the verified expansion rows
    (``excluded["inputs"]``), a row sharing a task identity with an excluded row under another id
    (``excluded["twins"]``, :func:`exclusion_twins`: for a human to adjudicate), and an excluded Stage-3 id that is not
    exactly one row of the frozen file (a stale list, or a repeated id: the frozen file's ids are checked before
    anything is dropped). ``excluded`` also records the freeze evidence: the list's sha256, the excluded Stage-3 ids
    and the raw and retained Stage-3 row counts.
    ``{"stage3", "general", ["expansion",] "extra", "substituted", "malformed", "repeated", ["excluded",]
    "problems", "pass"}``."""
    banned = excluded_ids(exclusions)
    drop_s3 = excluded_ids(exclusions, "s3_traces")
    not_general = drop_s3 | excluded_ids(exclusions, "train_math_pool")  # never a general shard input, listed or not
    raw_ids = Counter(r.get("id") for r in s3_rows)  # the raw frozen file, before any exclusion
    stale = sorted(str(i) for i in drop_s3 if raw_ids[i] != 1)
    inputs = sorted(
        {str(i) for i in general_rows if i in not_general} | {str(i) for i in (expansion_rows or {}) if i in banned}
    )
    sets = {
        "stage3": {r.get("id"): row_digest(r) for r in s3_rows if r.get("id") not in drop_s3},
        "general": {rid: row_digest(r) for rid, r in general_rows.items() if rid not in banned},
        "expansion": {rid: row_digest(r) for rid, r in (expansion_rows or {}).items() if rid not in banned},
    }
    counts: dict = {}
    for r in rows:
        counts[r.get("id")] = counts.get(r.get("id"), 0) + 1
    repeated = sorted(str(i) for i, n in counts.items() if n > 1)
    extra, substituted, malformed, present, seen = [], [], [], [], set()
    for r in rows:
        rid = r.get("id")
        if r.get("domain") in E.GENERAL_DOMAINS:
            kind = "general"
        else:
            kind = "expansion" if rid in sets["expansion"] else "stage3"
        want = sets[kind].get(rid)
        if rid in banned:
            present.append(str(rid))
        elif want is None:
            extra.append(str(rid))
        else:
            seen.add((kind, rid))
            if row_digest(r) != want:
                substituted.append(str(rid))
        why = message_problems(r, need_reasoning=kind == "general")
        if why:
            malformed.append({"id": rid, "why": why})
    missing = {k: sorted(str(i) for i in ids if (k, i) not in seen) for k, ids in sets.items()}
    problems = ["the frozen Stage-3 file repeats an id"] if len(raw_ids) != len(s3_rows) else []
    twins = (
        exclusion_twins(exclusions["key_digests"], [r for r in rows if r.get("id") not in banned])
        if exclusions
        else []
    )
    shared = sorted(str(i) for i in set(sets["stage3"]) & set(sets["expansion"]))
    reserved = sorted(
        str(r.get("id")) for r in rows if r.get("source") in EXPANSION_SOURCES and r.get("id") not in sets["expansion"]
    )
    for what, ids in (
        ("repeated ids", repeated),
        ("ids both frozen Stage-3 and expansion rows", shared),
        ("rows of the reserved expansion sources that are no replayed expansion row (--expansion_manifest)", reserved),
        ("rows of no intended set (frozen Stage-3, verified general or verified expansion shards)", extra),
        ("rows whose content differs from their source's", substituted),
        ("rows the reviewed training exclusion list excludes (training_exclusions)", present),
        ("excluded ids among the verified general / expansion shard rows (training_exclusions)", inputs),
        ("rows sharing a reviewed exclusion's content under another id (adjudicate; the list is not extended)", twins),
        (
            "excluded Stage-3 ids that are not exactly one row of the frozen Stage-3 file (a stale exclusion list)",
            stale,
        ),
        ("frozen Stage-3 rows missing", missing["stage3"]),
        ("verified general rows missing", missing["general"]),
        ("verified expansion rows missing", missing["expansion"]),
    ):
        if ids:
            problems.append(f"{len(ids)} {what}, e.g. {ids[:3]}")
    if malformed:
        problems.append(f"{len(malformed)} malformed rows, e.g. {malformed[:3]}")
    out = {
        k: {"expected": len(ids), "present": len(ids) - len(missing[k]), "missing": missing[k]}
        for k, ids in sets.items()
        if k != "expansion" or expansion_rows is not None
    }
    if exclusions is not None:
        out["excluded"] = {
            "sha256": exclusions["sha256"],
            "ids": {k: sorted(v) for k, v in exclusions["ids"].items()},
            "excluded_s3_ids": sorted(drop_s3),
            "raw_s3_rows": len(s3_rows),
            "retained_s3_rows": sum(r.get("id") not in drop_s3 for r in s3_rows),
            "present": present,
            "inputs": inputs,
            "twins": twins,
        }
    return {
        **out,
        "extra": extra,
        "substituted": substituted,
        "malformed": malformed,
        "repeated": repeated,
        "problems": problems,
        "pass": not problems,
    }


# research/elastic_loop/NEON-adaptive-router-plan.md Section 3.1: p1r64_v2 trains on the rows of <= 1,024 rendered tokens
P1_MAX_TOKENS = 1024


def p1_subset(rows: list[dict], count_tokens, max_tokens: int = P1_MAX_TOKENS) -> list[dict]:
    """The p1 training subset of a validated Stage-4 corpus: its rows, in order, whose rendered length
    (``count_tokens``, :func:`row_token_counter`) is at most ``max_tokens``."""
    return [r for r in rows if count_tokens(r) <= max_tokens]


def p1_subset_problems(rows: list[dict], p1_rows: list[dict], count_tokens, max_tokens: int = P1_MAX_TOKENS) -> list:
    """Why ``p1_rows`` is not exactly :func:`p1_subset` of the corpus ``rows`` (same rows by :func:`row_digest`, same
    order): rows the token rule keeps that are missing, rows it drops or the corpus lacks (extra), or another order."""
    want = [row_digest(r) for r in p1_subset(rows, count_tokens, max_tokens)]
    got = [row_digest(r) for r in p1_rows]
    if got == want:
        return []
    missing, extra = len(set(want) - set(got)), len(set(got) - set(want))
    if missing or extra:
        return [f"the p1 file is not the <= {max_tokens}-token subset of the corpus: {missing} missing, {extra} extra"]
    return [f"the p1 file holds the <= {max_tokens}-token subset of the corpus in another order or with repeats"]


def cmd_merge(args) -> dict:
    """Verified trace files -> one training file: ``verified_traces_shard*.jsonl`` under ``--traces_dir``, the
    ``--traces_files`` list and the ``--expansion_shards``. A repeated id is dropped when its prompt and messages equal
    the first row's, refused otherwise. Refused when a row shares an id or a normalized prompt (``E.norm_text``) with
    any ``--eval_files`` row or, with ``--expansion_manifest``, any row of the mixed build's sealed splits.

    With general rows (``E.GENERAL_DOMAINS``), an input that is a frozen file (a ``<path>.stats.json`` beside it),
    ``--s3_traces``, ``--quota_manifest`` or ``--expansion_manifest`` (each needs the first two) the file is the
    Stage-4 corpus, even with no general rows, and must hold exactly (:func:`corpus_membership`) the frozen Stage-3
    rows of ``--s3_traces`` (:func:`load_frozen_s3`), the general rows of the ``generate_traces`` shard files among
    the inputs, each backed by its shard's journal and the prep pool of ``--quota_manifest``, generated from the
    current pool prompt (``--tokenizer_path``) by the production teacher (:func:`args_teacher_policy`)
    (:func:`verified_general_rows`), and with ``--expansion_manifest`` (a mixed build's ``manifest_expansion.json``,
    authenticated with its splits: :func:`load_expansion_build`) the rows of the ``--expansion_shards``, each replayed
    from its journal on the current pool prompt and gold through the current grader (:func:`verified_expansion_rows`).
    Expansion generation output given as an ordinary input (``--traces_dir`` / ``--traces_files``) is refused
    (:func:`expansion_input_problems`), with or without the build: it enters only through that replay.
    General sources must hold exactly their quotas, expansion sources theirs in total and per shard
    (:func:`expansion_quota_problems`); a shortfall fails unless ``--allow_shortfall`` (expansion: down to the build's
    acceptance floor), an excess, which the generator never writes, always fails. With ``--expansion_manifest`` (the
    Stage-4+ freeze) ``--s3_traces`` and the ``--quota_manifest`` run (manifest and prompt pool) must be the inputs
    the reviewed build was built against (:func:`bound_input_problems`), and the verified general rows must meet
    :data:`GENERAL_FLOOR` (:func:`general_floor_problems`), with or without ``--allow_shortfall``. The build's
    training exclusion list (NEON-mixed-decontam-decisions.md C) is the snapshot it published and authenticated
    (:func:`freeze_exclusions`; ``--training_exclusions``, when given, must be those bytes exactly, ``none``: the
    build pins none); the excluded rows of the frozen Stage-3 file (left byte-immutable) and the excluded verified
    general rows are dropped, and the corpus must then hold every other intended row, no row of any excluded id, no
    excluded id among the general or expansion shard rows and no row sharing an excluded row's content
    (:func:`corpus_membership`), the general floor counted without them. ``--shuffle_seed`` then shuffles
    deterministically and interleaves math/code with general rows by smooth weighted round robin, so every prefix
    holds both in proportion. ``--p1_out`` also writes the p1 subset of the validated corpus (:func:`p1_subset`,
    ``--p1_max_tokens``). The stats are returned and written beside the merged file (``<out>.stats.json``, with its
    ``rows`` and the ``sha256`` of the bytes written; one merge at a time publishes the corpus, p1 file and stats to
    one ``--out``, under ``<out>.lock``; with a list, ``training_exclusions``: the list's sha256, the excluded Stage-3
    ids and the raw and retained Stage-3 row counts of the authenticated frozen file)."""
    out = Path(os.path.expanduser(args.out))
    expansion_paths = [os.path.expanduser(p.strip()) for p in (args.expansion_shards or "").split(",") if p.strip()]
    if bool(args.expansion_manifest) != bool(expansion_paths):
        raise SystemExit("merge refused: --expansion_manifest and --expansion_shards go together")
    paths = []
    if args.traces_dir:
        paths += sorted(glob.glob(os.path.join(os.path.expanduser(args.traces_dir), "verified_traces_shard*.jsonl")))
    paths += [os.path.expanduser(p.strip()) for p in (args.traces_files or "").split(",") if p.strip()]
    paths += expansion_paths
    if not paths:
        raise SystemExit(
            "merge_traces: no trace files (--traces_dir with verified_traces_shard*.jsonl, --traces_files)"
        )
    if len(set(paths)) != len(paths):
        raise SystemExit(f"merge_traces: a trace file is listed twice: {paths}")
    build = load_expansion_build(args.expansion_manifest) if args.expansion_manifest else None
    # the reviewed build's training exclusion list (NEON-mixed-decontam-decisions.md C): its authenticated snapshot
    # (an explicit --training_exclusions must be those bytes); its excluded Stage-3 and general rows leave the corpus
    exclusions = None
    if build is not None:
        try:
            exclusions = freeze_exclusions(build, args.training_exclusions)
        except SystemExit as e:
            raise SystemExit(f"merge refused: {e}") from None
    elif args.training_exclusions is not None and training_exclusions_path(args.training_exclusions) is not None:
        raise SystemExit("merge refused: --training_exclusions binds to a mixed build (--expansion_manifest)")
    drop = {s: excluded_ids(exclusions, s) for s in ("s3_traces", "general_pool")}
    dropped = dict.fromkeys(drop, 0)
    # the inputs bound by digest (the Stage-3 file, the general manifest and pool) are read ONCE, here: the digest
    # check, the membership sets, the replay pool and the Stage-3 rows written are all parsed from these bytes
    stage4 = (
        read_stage4_inputs(args.s3_traces, args.quota_manifest) if args.s3_traces and args.quota_manifest else None
    )
    s3_input = stage4["s3_path"].resolve() if stage4 and stage4["blobs"]["s3_traces"] is not None else None
    rows, first, per_file, general_paths = [], {}, {}, []
    for path in paths:
        n0 = len(rows)
        if s3_input is not None and Path(path).resolve() == s3_input:
            file_rows = _jsonl_rows(stage4["blobs"]["s3_traces"])  # the frozen Stage-3 rows: the bytes verified
            kept = [r for r in file_rows if r.get("id") not in drop["s3_traces"]]  # the file itself stays as it is
            dropped["s3_traces"] += len(file_rows) - len(kept)
        else:
            file_rows = read_jsonl(path)
            kept = [
                r
                for r in file_rows
                if r.get("domain") not in E.GENERAL_DOMAINS or r.get("id") not in drop["general_pool"]
            ]
            dropped["general_pool"] += len(file_rows) - len(kept)
        # the kind of every row read: a general shard is replayed whole (verified_general_rows) even when the list
        # drops all of its rows, so an excluded Stage-3 / math-pool id it carries is still refused (corpus_membership)
        kinds = {r.get("domain") in E.GENERAL_DOMAINS for r in file_rows}
        file_rows = kept
        if path not in expansion_paths:  # expansion rows enter only through the authenticated, replayed shards
            why = expansion_input_problems(path, file_rows, build)
            if why:
                raise SystemExit(
                    f"merge refused: {path} is expansion generation output ({'; '.join(why)}); expansion rows enter "
                    "only through --expansion_manifest / --expansion_shards, which replay them from their journals"
                )
        for r in file_rows:
            if r["id"] not in first:
                first[r["id"]] = r
                rows.append(r)
            elif first[r["id"]].get("messages") != r.get("messages"):
                raise SystemExit(f"merge refused: id {r['id']} repeats in {path} with another prompt or trace")
        if kinds == {True, False}:
            raise SystemExit(f"merge refused: {path} mixes general and math/code rows")
        if kinds == {True}:
            general_paths.append(path)
        per_file[path] = len(rows) - n0
    seen = set(first)
    banned_ids, banned_text = set(), {}
    eval_rows = [r for path in (args.eval_files or "").split(",") if path.strip() for r in read_jsonl(path.strip())]
    eval_rows += [r for split in (build["eval_rows"] if build else {}).values() for r in split]
    for r in eval_rows:
        banned_ids.add(r["id"])
        for text in row_prompts(r):
            key = E.norm_text(text)
            if key:
                banned_text.setdefault(key, r["id"])
    leak = seen & banned_ids
    if leak:
        raise SystemExit(f"merge refused: {len(leak)} eval IDs among the traces, e.g. {sorted(leak)[:3]}")
    text_leak = [r["id"] for r in rows if any(E.norm_text(t) in banned_text for t in row_prompts(r))]
    if text_leak:
        raise SystemExit(
            f"merge refused: {len(text_leak)} traces whose normalized prompt is an eval prompt, e.g. {text_leak[:3]}"
        )
    general = [r for r in rows if r["domain"] in E.GENERAL_DOMAINS]
    quota_report, corpus, expansion = None, None, None
    frozen = [p for p in paths if Path(p + ".stats.json").exists()]
    if general or frozen or args.quota_manifest or args.s3_traces or build:
        # Stage 4: entered by any of its inputs (general rows, a frozen file with its .stats.json, either flag), not
        # only by the rows observed, so a corpus with no general rows still has its Stage-3 rows checked
        if not args.quota_manifest or not args.s3_traces:
            why = "general rows" if general else f"a frozen input {frozen[0]}" if frozen else "a Stage-4 merge"
            raise SystemExit(
                f"merge refused: {why}: need --quota_manifest (the prep run) and --s3_traces (the frozen Stage-3 file)"
            )
        if build is not None:  # the Stage-3 file and the general prep run the reviewed build was built against
            unbound = bound_input_problems(build, args.s3_traces, args.quota_manifest, stage4)
            if unbound:
                raise SystemExit(f"merge refused: the Stage-4+ inputs are not the reviewed build's: {unbound}")
        pool, quotas = load_prompt_pool(args.quota_manifest, stage4)
        quota_report = source_quota_report(general, quotas["by_source"])
        log("general rows per source", quota_report)
        excess = {s: v["excess"] for s, v in quota_report.items() if v["excess"]}
        if excess:
            raise SystemExit(f"merge refused: general sources over their quotas {excess} (shards of another run?)")
        short = {s: v["short"] for s, v in quota_report.items() if v["short"]}
        if short and not args.allow_shortfall:
            raise SystemExit(f"merge refused: general sources short of their quotas {short} (--allow_shortfall)")
        policy = args_teacher_policy(args)
        verified, problems = verified_general_rows(
            general_paths, pool, max_length=args.max_length, policy=policy, render=prompt_renderer(args.tokenizer_path)
        )
        kept_general = [r for rid, r in verified.items() if rid not in drop["general_pool"]]  # floors without them
        expansion_rows = None
        if build is not None:
            expansion_rows, shard_of, exp_problems = verified_expansion_rows(
                expansion_paths,
                build,
                max_length=args.max_length,
                policy=policy,
                judge_attempt=attempt_judge(args.tokenizer_path),
            )
            exp_quotas, quota_problems = expansion_quota_problems(
                expansion_rows, shard_of, build, args.allow_shortfall
            )
            problems += exp_problems + quota_problems
            # the general floor of the Stage-4+ freeze, whatever --allow_shortfall accepted above
            problems += general_floor_problems(kept_general, quotas["by_source"])
            expansion = {"build_id": build["build_id"], "quotas": exp_quotas}
            log("expansion rows per source", exp_quotas["by_source"])
        corpus = corpus_membership(  # every verified general row: the membership drops the excluded ones itself
            rows, load_frozen_s3(args.s3_traces, stage4), verified, expansion_rows, exclusions=exclusions
        )
        problems += corpus["problems"]
        if problems:
            raise SystemExit(f"merge refused: the Stage-4 corpus is not the intended one: {problems[:5]}")
    if args.p1_out and corpus is None:
        raise SystemExit("merge refused: --p1_out derives the p1 subset of a validated Stage-4 corpus only")
    if args.shuffle_seed is not None:
        import random  # noqa: PLC0415

        random.Random(args.shuffle_seed).shuffle(rows)
        pools = {
            "general": [r for r in rows if r["domain"] in E.GENERAL_DOMAINS],
            "math_code": [r for r in rows if r["domain"] not in E.GENERAL_DOMAINS],
        }
        rows = E.interleave_weighted(pools, {k: len(v) for k, v in pools.items() if v})
    p1_rows = p1_subset(rows, row_token_counter(args.tokenizer_path), args.p1_max_tokens) if args.p1_out else None
    out.parent.mkdir(parents=True, exist_ok=True)
    stats_path = Path(f"{out}.stats.json")
    domains = {d: sum(r["domain"] == d for r in rows) for d in E.DOMAINS}
    other = sum(r["domain"] not in E.DOMAINS for r in rows)
    stats = {
        "rows": len(rows),
        "domains": {**domains, **({"other": other} if other else {})},
        "general": sum(r["domain"] in E.GENERAL_DOMAINS for r in rows),
        "general_quotas": quota_report,
        "corpus": None if corpus is None else {k: corpus[k] for k in ("stage3", "general", "pass")},
        "files": per_file,
        "shuffle_seed": args.shuffle_seed,
        "eval_ids_checked": len(banned_ids),
        "sha256": None,  # of the bytes written, below
    }
    if expansion is not None:
        stats["corpus"]["expansion"] = corpus["expansion"]
        stats["expansion"] = expansion
    if exclusions is not None:  # the freeze evidence (NEON-real-build-exclusions.md Decision 2.3)
        record = {k: corpus["excluded"][k] for k in ("sha256", "excluded_s3_ids", "raw_s3_rows", "retained_s3_rows")}
        stats[EXCLUSIONS_KEY] = {**record, "ids": corpus["excluded"]["ids"], "dropped": dropped}
    # one merge at a time publishes to ``out`` (``<out>.lock``, held from the sidecar's removal to its replacement):
    # the corpus, the p1 file and the sidecar are one writer's, and each digest is of the bytes this writer wrote, so
    # the sidecar describes the files beside it whichever merge published last
    with publication_lock(out.parent, exclusive=True, name=f"{out.name}.lock"):
        stats_path.unlink(missing_ok=True)  # never beside rows it does not describe
        stats["sha256"] = _write_rows(out, rows)
        if p1_rows is not None:
            p1_path = Path(os.path.expanduser(args.p1_out))
            stats["p1"] = {
                "file": str(p1_path),
                "rows": len(p1_rows),
                "max_tokens": args.p1_max_tokens,
                "domains": dict(Counter(r["domain"] for r in p1_rows)),
                "sha256": _write_rows(p1_path, p1_rows),
            }
        fd, tmp = tempfile.mkstemp(prefix=f".{stats_path.name}.", suffix=".tmp", dir=out.parent)
        try:
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps(stats, indent=1))
            os.replace(tmp, stats_path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    log("merged", out, stats)
    return stats


BANK_PROMPTS = (
    "What is 17 * 23? Answer briefly." + E.MATH_SUFFIX,
    "What does this return?\n\ndef f(a):\n    b = a\n    b.append(len(a))\n    return a\n\nf([3, 1])",
)


def _cuda_mem() -> dict:
    import torch  # noqa: PLC0415

    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_gib": torch.cuda.memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.memory_reserved() / 2**30,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def _hook_census(model) -> dict:
    return {
        "lora_modules": sum(1 for n, _ in model.named_modules() if "lora_" in n),
        "accelerate_hooks": sum(1 for _, m in model.named_modules() if hasattr(m, "_hf_hook")),
        "forward_hooks": sum(len(m._forward_hooks) for m in model.modules()),
        "forward_pre_hooks": sum(len(m._forward_pre_hooks) for m in model.modules()),
    }


def _pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def cmd_benchmark_weight_bank(args) -> dict:
    """Astra's acceptance test of :class:`GpuDepthWeightBank` on one resident Mini: build (bytes, peak memory),
    standalone merged references, ``--bank_switches`` randomized timed switches per directed transition (6) and per
    same-depth no-op (3), then exact parity: pristine targets byte-equal to the load-time snapshot, P3 last-position
    logits max |diff| == 0 vs the pre-bank reference, greedy token IDs at P3 / P2 / P1 equal to the references, no
    PEFT module or new hook on the model. Writes weight_bank_acceptance.json; exits non-zero on any failed check."""
    import random as _random  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from transformers import AutoTokenizer, DynamicCache  # noqa: PLC0415

    if not (args.p2_adapter and args.p1_adapter):
        raise SystemExit("--benchmark_weight_bank needs --p2_adapter and --p1_adapter")
    out = Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(mini_path(), local_files_only=True)
    sp = special_ids(tok)
    rule = StopRule(sp)
    path = mini_path()
    model, linfo, load_s = load_checkpoint(path, args.experts)
    R = _spec().Runner(model)
    configs = loop_configs(model)
    report: dict = {
        "model": path,
        "load_s": round(load_s, 1),
        "p2_adapter": args.p2_adapter,
        "p1_adapter": args.p1_adapter,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    prompts = [prompt_ids(tok, p, args.effort, sp) for p in BANK_PROMPTS]
    n_tok = args.bank_tokens

    def decode_all(passes: int) -> list[dict]:
        _set_loop_passes(configs, passes)
        rows = []
        for ids in prompts:
            toks, pre, tot = greedy_one(R, ids, n_tok, rule)
            rows.append({"tokens": toks, "ms_per_tok": 1000.0 * (tot - pre) / max(1, len(toks) - 1)})
        return rows

    def last_logits(passes: int):
        _set_loop_passes(configs, passes)
        with torch.inference_mode():
            cache = DynamicCache(config=R.cfg)
            return R.stock_forward(torch.tensor([prompts[0]], device=R.embed_device), cache, last=1)[-1].float()

    # warm the experts path (grouped_mm -> eager fallback as in eval)
    try:
        greedy_one(R, prompts[0], 4, rule)
    except Exception as e:  # noqa: BLE001
        if args.experts == "eager" or experts_strict():
            raise
        log(f"experts={args.experts} failed ({type(e).__name__}); using eager")
        model.config.text_config._experts_implementation = args.experts = "eager"
    hooks_base = _hook_census(model)
    # pre-bank references at P3: logits + tokens, and a host snapshot of every 2-pass manifest target
    from halo.trainers.distillation.pass_distillation import text_tower_manifest  # noqa: PLC0415

    manifest, gates = text_tower_manifest(model, 2)
    params = dict(model.named_parameters())
    host_snapshot = {f"{m}.weight": params[f"{m}.weight"].detach().to("cpu", copy=True) for m in manifest}
    ref_logits_p3 = last_logits(3).cpu()
    ref_tokens = {3: decode_all(3)}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    mem_before = _cuda_mem()
    t0 = time.time()
    bank = GpuDepthWeightBank.build(model, os.path.expanduser(args.p2_adapter), os.path.expanduser(args.p1_adapter))
    report["build_s"] = round(time.time() - t0, 1)
    report["bank"] = bank.report()
    report["memory"] = {"before_bank": mem_before, "after_bank": _cuda_mem()}
    report["bank_extra_gib_measured"] = report["memory"]["after_bank"]["allocated_gib"] - mem_before["allocated_gib"]
    log(
        f"bank built in {report['build_s']}s: {bank.total_bytes()} bytes = {bank.total_bytes() / 2**30:.3f} GiB "
        f"({ {n: v['tensors'] for n, v in report['bank']['sets'].items()} }); allocated "
        f"+{report['bank_extra_gib_measured']:.3f} GiB"
    )
    # standalone merged references: the --merge_adapter path itself on the pristine base, then pristine restored
    standalone_equal = {}
    for depth, name, adir in ((2, "p2", args.p2_adapter), (1, "p1", args.p1_adapter)):
        bank.switch_to(3)
        _spec().merge_backbone_adapter(model, os.path.expanduser(adir))
        live = dict(model.named_parameters())
        standalone_equal[name] = all(torch.equal(live[n], t) for n, t in bank.sets[name].items())
        _set_loop_passes(configs, depth)
        ref_tokens[depth] = decode_all(depth)
        with torch.no_grad():
            for n, t in bank.sets[bank.PRISTINE].items():
                live[n].copy_(t)
        bank._params = {n: live[n] for n in bank._targets}
        bank.current, bank.depth = bank.PRISTINE, None
        _set_loop_passes(configs, 3)
    report["standalone_merge_equals_bank"] = standalone_equal
    # timed switches
    sync = _spec().sync_all
    for _ in range(args.bank_warmup):
        for d in (2, 1, 3, 1, 2, 3):
            bank.switch_to(d)
    sync()
    transitions = [(a, b) for a in (1, 2, 3) for b in (1, 2, 3)]
    plan = [t for t in transitions for _ in range(args.bank_switches)]
    _random.Random(args.bank_seed).shuffle(plan)
    timings: dict[str, dict] = {f"{a}->{b}": {"host_ms": [], "cuda_ms": [], "copies": set()} for a, b in transitions}
    use_events = torch.cuda.is_available()
    for a, b in plan:
        bank.switch_to(a)
        sync()
        if use_events:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
        h0 = time.perf_counter()
        n = bank.switch_to(b)
        if use_events:
            e1.record()
        sync()
        h1 = time.perf_counter()
        rec = timings[f"{a}->{b}"]
        rec["host_ms"].append(1000.0 * (h1 - h0))
        rec["cuda_ms"].append(e0.elapsed_time(e1) if use_events else 0.0)
        rec["copies"].add(n)
    report["switches"] = {
        k: {
            "n": len(v["host_ms"]),
            "copies": sorted(v["copies"]),
            "host_ms_p50": _pct(v["host_ms"], 0.5),
            "host_ms_p95": _pct(v["host_ms"], 0.95),
            "cuda_ms_p50": _pct(v["cuda_ms"], 0.5),
            "cuda_ms_p95": _pct(v["cuda_ms"], 0.95),
        }
        for k, v in timings.items()
    }
    log("switch timings", json.dumps(report["switches"]))
    # parity after the randomized switches
    checks: dict[str, bool] = {}
    bank.switch_to(3)
    live = dict(model.named_parameters())
    checks["pristine_equals_load_snapshot"] = all(
        torch.equal(live[n].detach().cpu(), t) for n, t in host_snapshot.items()
    )
    checks["pristine_equals_bank"] = bank.live_equals(bank.PRISTINE)["equal"]
    diff = float((last_logits(3).cpu() - ref_logits_p3).abs().max())
    report["p3_logits_max_abs_diff"] = diff
    checks["p3_logits_exact"] = diff == 0.0
    got = {3: decode_all(3)}
    bank.switch_to(2)
    checks["p2_weights_equal_bank"] = bank.live_equals("p2")["equal"]
    got[2] = decode_all(2)
    bank.switch_to(1)
    checks["p1_weights_equal_bank"] = bank.live_equals("p1")["equal"]
    checks["p1_gates_pristine"] = all(
        torch.equal(live[f"{g}.weight"], bank.sets[bank.PRISTINE][f"{g}.weight"]) for g in gates
    )
    got[1] = decode_all(1)
    bank.switch_to(3)
    for d in (3, 2, 1):
        checks[f"p{d}_tokens_match"] = all(
            x["tokens"] == y["tokens"] for x, y in zip(got[d], ref_tokens[d], strict=True)
        )
    checks["standalone_merge_equals_bank"] = all(standalone_equal.values())
    hooks_now = _hook_census(model)
    checks["no_peft_or_new_hooks"] = hooks_now["lora_modules"] == 0 and hooks_now == hooks_base
    checks["noop_zero_copies"] = all(report["switches"][f"{d}->{d}"]["copies"] == [0] for d in (1, 2, 3))
    report["hooks"] = {"before": hooks_base, "after": hooks_now}
    report["decode"] = {
        f"p{d}": {
            "ref_tokens": [len(x["tokens"]) for x in ref_tokens[d]],
            "ref_ms_per_tok": [round(x["ms_per_tok"], 2) for x in ref_tokens[d]],
            "bank_ms_per_tok": [round(x["ms_per_tok"], 2) for x in got[d]],
        }
        for d in (3, 2, 1)
    }
    report["memory"]["peak_after_switches"] = _cuda_mem()
    report["checks"] = checks
    report["experts"] = args.experts  # after the warm-up: the backend the switches and decodes actually ran on
    report["pass"] = all(checks.values())
    (out / "weight_bank_acceptance.json").write_text(json.dumps(report, indent=1, default=str))
    log("weight bank acceptance", json.dumps({"checks": checks, "pass": report["pass"]}))
    if not report["pass"]:
        raise SystemExit(f"weight bank acceptance FAILED: {[k for k, v in checks.items() if not v]}")
    return report


def add_teacher_policy_args(p: argparse.ArgumentParser, mode: str) -> None:
    """The ``--teacher_*`` arguments of :func:`args_teacher_policy` (the pinned production teacher) for ``mode``."""
    t = PRODUCTION_TEACHER
    p.add_argument("--teacher_passes", type=int, default=t["passes"], help=f"{mode}: the production teacher's passes")
    p.add_argument("--teacher_effort", default=t["effort"], help=f"{mode}: the production teacher's reasoning effort")
    p.add_argument(
        "--teacher_max_new_tokens",
        type=int,
        default=t["max_new_tokens"],
        help=f"{mode}: the production teacher's max_new_tokens",
    )
    p.add_argument(
        "--teacher_base", default=None, help=f"{mode}: stock Mini's snapshot directory (default: the pinned snapshot)"
    )


def add_expansion_args(p: argparse.ArgumentParser, mode: str) -> None:
    """The arguments that add a mixed build's expansion rows to a Stage-4 corpus (:func:`load_expansion_build`,
    :func:`verified_expansion_rows`) and bound its p1 subset (:func:`p1_subset`), for ``mode``."""
    p.add_argument(
        "--expansion_manifest",
        default=None,
        help=f"{mode}: manifest_expansion.json of a complete prepare_mixed_workload_data.py build (with "
        "--expansion_shards)",
    )
    p.add_argument(
        "--expansion_shards",
        default=None,
        help=f"{mode}: comma list of the expansion generate_traces shard files (verified_traces_<tag>.jsonl, their "
        "attempts_ / config_ files beside them), one per generation shard of the build",
    )
    p.add_argument(
        "--p1_max_tokens", type=int, default=P1_MAX_TOKENS, help=f"{mode}: the p1 subset's rendered-token limit"
    )
    p.add_argument(
        "--training_exclusions",
        default=None,
        help=f"{mode} with --expansion_manifest: optional; the build's own snapshot of its training exclusion list "
        "is applied, and a list given here must be those bytes exactly ('none': the build must pin no list)",
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--mode",
        choices=[
            "eval",
            "generate_traces",
            "verify_varloop",
            "self_test",
            "merge_traces",
            "benchmark_weight_bank",
            "router_features",
        ],
    )
    p.add_argument(
        "--benchmark_weight_bank", action="store_true", help="= --mode benchmark_weight_bank (GPU weight bank test)"
    )
    p.add_argument("--p2_adapter", default=None, help="benchmark_weight_bank: 2-pass text_tower adapter (264 modules)")
    p.add_argument("--p1_adapter", default=None, help="benchmark_weight_bank: 1-pass text_tower adapter (120 modules)")
    p.add_argument("--bank_switches", type=int, default=100, help="timed switches per directed transition")
    p.add_argument("--bank_warmup", type=int, default=5)
    p.add_argument("--bank_tokens", type=int, default=48, help="greedy tokens per parity prompt")
    p.add_argument("--bank_seed", type=int, default=0)
    p.add_argument(
        "--gpu_bank",
        action="store_true",
        help="eval: bank merged adapters' target tensors on the GPU (one Mini load) instead of full host state dicts",
    )
    p.add_argument("--data")
    p.add_argument("--out", default="results/elastic")
    p.add_argument("--arms", default="mini:3")
    p.add_argument("--models", default=None, help="extra NAME=adapter:DIR / NAME=path:DIR, comma list")
    p.add_argument("--merge_adapter", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--effort", default="high", help="reasoning_effort the prompt renders at ('omit': the template default)"
    )
    p.add_argument("--max_new_tokens", type=int, default=1536)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--start_idx", type=int, default=0, help="eval: first row (absolute index in --data, inclusive)")
    p.add_argument("--end_idx", type=int, default=None, help="eval: end row (absolute index in --data, exclusive)")
    p.add_argument("--time_budget_min", type=float, default=1e9)
    p.add_argument(
        "--job_id",
        default=argparse.SUPPRESS,  # absent: no job_id key, so config.json / config_history / config_<tag> keep their bytes
        help="generate_traces: the producing job's id; its config is persisted as config_<tag>.<job_id>.json before "
        "the first journal append and every attempt carries it",
    )
    p.add_argument("--experts", default="grouped_mm")
    p.add_argument("--varloop_rev", default=VARLOOP_REV)
    p.add_argument(
        "--router",
        choices=("none", "domain", *ER.KINDS),
        default="none",
        help="eval: add the routed-system arm (domain: the frozen domain gate; prelude / prompt: a fitted "
        "competition.elastic_router artifact, --router_artifact)",
    )
    p.add_argument("--routed_p2", default="p2r32", help="eval --router: the model that serves depth 2")
    p.add_argument("--routed_p1", default="p1r64_v2", help="eval --router prelude|prompt: the model of depth 1")
    p.add_argument(
        "--serve_arms",
        default=None,
        help="eval --router prelude|prompt: the arms the router may serve (exactly its depth arms, e.g. "
        "p1r64_v2:1,p2r32_v2:2,mini:3), loaded but generated only when routed to; --arms then lists only the "
        "baselines to generate (e.g. mini:3; a routed mini:3 choice is reused as that baseline). Omitted: every "
        "serving arm must be in --arms and is generated for every item",
    )
    p.add_argument(
        "--blind_outcomes",
        action="store_true",
        help="eval (fresh probe A): no verdict, decoded text or outcome field in the journal, summary or log "
        "(records keep their token ids, timing and target; the probe's sealed report regrades them)",
    )
    p.add_argument(
        "--stop_file",
        default=None,
        help="eval (fresh probes): a file holding an absolute stop (epoch seconds), re-read before every item: no "
        "item starts that could not finish (--item_reserve_sec) before it (exit 3)",
    )
    p.add_argument("--item_reserve_sec", type=float, default=0.0, help="eval --stop_file: one worst-case item")
    p.add_argument("--router_artifact", default=None, help="eval --router prelude|prompt: the fitted router .npz")
    p.add_argument(
        "--router_artifact_sha256", default=None, help="eval --router prelude|prompt: refuse another artifact"
    )
    p.add_argument(
        "--prompt_features_only",
        action="store_true",
        help="router_features: prompt-only features, no model load (no prelude states)",
    )
    p.add_argument(
        "--adopt_legacy_records",
        action="store_true",
        help="eval: resume into records written before fingerprint.json existed (only for the same invocation)",
    )
    p.add_argument("--varloop_path", default=None)
    p.add_argument("--verify_varloop", action="store_true", help="eval: verify VarLoop right after loading it")
    p.add_argument("--continue_on_verify_fail", action="store_true")
    p.add_argument("--expect_keys", type=int, default=1244)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--batch_check", type=int, default=4)
    p.add_argument("--batch_check_tokens", type=int, default=48)
    p.add_argument("--batch_mismatch_tol", type=float, default=0.25)
    p.add_argument(
        "--no_parity_fallback",
        action="store_true",
        help="generate_traces: keep --batch_size even if the startup batch-vs-batch-1 parity check mismatches",
    )
    p.add_argument("--shard_name", default=None, help="generate_traces: output file suffix (default shard<K>)")
    p.add_argument("--shard_idx", type=int, default=0)
    p.add_argument("--num_shards", type=int, default=1)
    p.add_argument("--target_verified", type=int, default=10**9)
    p.add_argument(
        "--partial_target",
        action="store_true",
        help="generate_traces: allow --target_verified below the shard's quota sum (sources may stay unfilled)",
    )
    p.add_argument("--tokenizer_path", default=None)
    p.add_argument("--traces_dir", default=None)
    p.add_argument("--traces_files", default=None, help="merge_traces: comma list of verified trace JSONLs to merge")
    p.add_argument(
        "--shuffle_seed",
        type=int,
        default=None,
        help="merge_traces: seeded shuffle, then math/code and general rows interleaved in proportion",
    )
    p.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="generate_traces: reject a trace whose rendered prompt + trace exceeds the trainer's max_length",
    )
    p.add_argument(
        "--eval_files",
        default=None,
        help="merge_traces: comma list of eval JSONLs whose IDs and normalized prompts are refused",
    )
    p.add_argument(
        "--quota_manifest",
        default=None,
        help="generate_traces / merge_traces: manifest_general.json of a complete prepare_general_traces_data.py run "
        "(per-source verified quotas; generate_traces also checks the --data sha256 and --num_shards against it)",
    )
    p.add_argument(
        "--allow_shortfall", action="store_true", help="merge_traces: accept general sources short of their quotas"
    )
    p.add_argument(
        "--s3_traces",
        default=None,
        help="merge_traces: the frozen Stage-3 file (sha256 in its .stats.json) a Stage-4 corpus must hold exactly "
        "(given, the merge is Stage-4 even with no general rows, and needs --quota_manifest)",
    )
    p.add_argument("--p1_out", default=None, help="merge_traces: also write the p1 subset of the Stage-4 corpus here")
    add_teacher_policy_args(p, "merge_traces")
    add_expansion_args(p, "merge_traces")
    args = p.parse_args(argv)
    if args.benchmark_weight_bank:
        if args.mode not in (None, "benchmark_weight_bank"):
            raise SystemExit("--benchmark_weight_bank is its own mode")
        args.mode = "benchmark_weight_bank"
    if args.mode is None:
        raise SystemExit("--mode is required")
    if args.gpu_bank and args.mode != "eval":
        raise SystemExit("--gpu_bank applies to --mode eval only")
    if args.effort.lower() == "omit":
        args.effort = None
    if args.mode == "eval" and args.batch_size != 1:
        raise SystemExit("--mode eval runs at batch_size 1")
    if args.mode != "generate_traces" and (args.no_parity_fallback or args.shard_name or args.partial_target):
        raise SystemExit("--no_parity_fallback / --shard_name / --partial_target apply to --mode generate_traces only")
    if args.mode != "generate_traces" and getattr(args, "job_id", None):
        raise SystemExit("--job_id applies to --mode generate_traces only")
    if args.mode != "merge_traces" and (
        args.traces_files or args.shuffle_seed is not None or args.allow_shortfall or args.s3_traces
        or args.expansion_manifest or args.expansion_shards or args.p1_out or args.training_exclusions
    ):  # fmt: skip
        raise SystemExit(
            "--traces_files / --shuffle_seed / --allow_shortfall / --s3_traces / --expansion_manifest / "
            "--expansion_shards / --p1_out / --training_exclusions apply to --mode merge_traces only"
        )
    if args.quota_manifest and args.mode not in ("generate_traces", "merge_traces"):
        raise SystemExit("--quota_manifest applies to --mode generate_traces / merge_traces only")
    if args.mode not in ("eval", "router_features") and (args.start_idx or args.end_idx is not None):
        raise SystemExit("--start_idx / --end_idx apply to --mode eval / router_features only")
    if args.router in ER.KINDS and (args.mode != "eval" or not args.router_artifact):
        raise SystemExit(f"--router {args.router} is an eval option and needs --router_artifact")
    if args.serve_arms and args.router not in ER.KINDS:
        raise SystemExit("--serve_arms applies to --router prelude|prompt only")
    if args.blind_outcomes and (args.mode != "eval" or args.router != "none"):
        raise SystemExit("--blind_outcomes applies to --mode eval without a router only (fresh probe A)")
    if (args.stop_file or args.item_reserve_sec) and (args.mode != "eval" or not args.stop_file):
        raise SystemExit("--stop_file / --item_reserve_sec apply to --mode eval only, together")
    if args.router not in ER.KINDS and (args.router_artifact or args.router_artifact_sha256):
        raise SystemExit("--router_artifact / --router_artifact_sha256 apply to --router prelude|prompt only")
    if args.prompt_features_only and args.mode != "router_features":
        raise SystemExit("--prompt_features_only applies to --mode router_features only")
    if args.start_idx < 0 or (args.end_idx is not None and args.end_idx <= args.start_idx):
        raise SystemExit("need 0 <= --start_idx < --end_idx")
    return {
        "eval": cmd_eval,
        "generate_traces": cmd_generate,
        "verify_varloop": cmd_verify_varloop,
        "self_test": cmd_self_test,
        "merge_traces": cmd_merge,
        "benchmark_weight_bank": cmd_benchmark_weight_bank,
        "router_features": cmd_router_features,
    }[args.mode](args)


if __name__ == "__main__":
    with contextlib.suppress(BrokenPipeError):
        main()
