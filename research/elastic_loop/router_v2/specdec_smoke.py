#!/usr/bin/env python3
"""Router v2, option A live pilot: serial stock Mini (``mini:3``) vs greedy self-speculative decoding (``specp1:K``,
p1 drafts at 1 pass, pristine Mini verifies at 3 passes) on cal items, in ONE process on ONE GPU.

One model load through the harness itself (``inkling2_elastic_eval.Models`` with ``--gpu_bank``: pristine Mini plus the
p1 adapter merged into the GPU bank; the experts warm-up), then per selected item, the arms in an order that rotates
with the item's position in the selection (item 0: serial first, item 1: speculative first, ...):

* serial   ``greedy_one`` at 3 passes on pristine weights (exactly the eval's ``mini:3`` decode);
* specp1:K ``spec_one`` (``inkling2_specdec.spec_decode``, timed mode), the live arm the eval runs; after it the live
  bank must equal pristine (``GpuDepthWeightBank.live_equals``).

Timing: both arms have the same outer timer (one CUDA sync and the clock start before the arm selection / verifier
switch, the cache construction and the prefill; one sync and the clock stop after the last token's stop check); the
timed speculative decode runs no per-phase sync and no non-finite scan. ``--diagnostics`` adds an UNTIMED
diagnostics-mode speculative pass per item (per-phase time split, non-finite counts, token parity with the timed run).

Both are graded by the harness's ``make_record`` (the item rows come from ``--data``, matched by id; the rendered
prompt ids must equal the cal record's ``prompt_token_ids``). Per item: token-id identity with the serial run, identity
of the serial run with the stored cal ``mini:3`` record, correctness and wall times. A divergent item gets an untimed
decision replay (:func:`divergence_decision`): the serial path token by token and the speculative path with its
ORIGINAL round boundaries, each capturing the serial and the speculative token's logits at its own decision point.

Summary: identical items, accuracy and paired discordance, the raw paired wall-time ratio sum(spec) / sum(serial) over
the observed items (item-bootstrap 95% interval) and the family-weighted estimate for the full cal population (each
family's totals weighted population / sample, paired items bootstrapped within families: 10,000 resamples, seed 0),
per family, tokens per round, the pooled accept histogram, non-finite logits (diagnostic passes / replays only).

Fresh-set mode (``--ids FILE`` with ``--data``): items with NO stored stock record (e.g. the 180 cal_mixed_360 ids
not in cal_a1_mini3: ``calB_ids.txt``). The pool is the ``--data`` rows of those ids (family-stratified selection as
above), prompts are rendered by the harness exactly as the eval renders them (``item_prompt_ids``: effort, tool
declarations), the family weights come from the id set, and every stored-record comparison is ``null``. With
``--records`` as well, an id that HAS a stored record is refused.

Arms: any ``spec<DRAFT>:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP]`` (``inkling2_specdec``) whose DRAFT is a loaded
draft adapter; ``@CAP`` is that arm's max_new_tokens (serial keeps ``--max_new_tokens``); every record carries
``max_new_tokens``. With 2+ spec arms the summary also compares each arm with the FIRST spec arm (``vs_first``: paired
time ratio, bootstrap and family-weighted intervals, accuracy and discordance, token identity). ``--decisions first`` /
``none`` limits the untimed divergence replays to the first spec arm / skips them (GPU time). The summary lists the
arms in the ``--arms`` order (``arm_order``), whatever order each item ran them in.

Draft adapters: ``--draft NAME=DIR`` (repeatable; ``--p1 DIR`` is ``--draft p1=DIR``). Every draft is merged into the
GPU bank as its own set (one Mini load) and drafts the arms ``spec<NAME>:...``. p1 is checked against its spec_gate
sha256 pin (unless ``--no_pin_check``); any other draft needs ``--draft_sha NAME=<adapter_model.safetensors
sha256>:<adapter_config.json sha256>``, verified before the tokenizer / model load. Every draft's digests go into the
fingerprint and meta.json (a resume with a different adapter is refused). Bank safety: every draft's path is warmed at
load; a switch check (every draft -> pristine verifier -> next draft -> verifier, each state compared tensor for
tensor) runs at warm-up and again per item (untimed); after every spec decode the bank must equal pristine.

Fresh-id freeze (``freeze``): N ids from an ids pool minus an exclusion (an ids file and/or the ids ``select_items``
picks for ``--n M`` on the same pool), chosen by ``select_items`` (family-stratified, sha256 order; families from
``--data``), written with a ``.sha256`` sidecar. Prints ids' families and digests only.

Outputs (``--out``): fingerprint.json (mode, ids file digest, arms, N, shard, selected ids, code commit,
max_new_tokens, per-arm caps, effort, protocol, draft adapters' digests: a resume with any difference is refused), pairs.jsonl (one row per item), records.jsonl (the harness's records WITHOUT
text: no reasoning / content / prediction / gold), summary.json, meta.json. A resume dedupes the journal by (id, arm)
and keeps an item only with a complete pair (serial + every arm); an item interrupted between its records and its pair
reruns. Exit 0 only when every selected id has exactly one complete pair; 3 incomplete; 2 non-finite logits seen.
Never prints or writes item text.

    python research/elastic_loop/router_v2/specdec_smoke.py --records cal_a1_mini3.jsonl --data cal_mixed_360.jsonl \
        --p1 DIR --arms specp1:5 --n 40 --out OUT [--shard 0/2] [--time_budget_min 300] [--diagnostics]
    python research/elastic_loop/router_v2/specdec_smoke.py --ids calB_ids.txt --data cal_mixed_360.jsonl --p1 DIR \
        --arms specp1:12:3.0,specp1:12:3.0:look2x15,specp1:12:3.0:look2x15@4608 --n 180 --shard 0/4 --out OUT
    python research/elastic_loop/router_v2/specdec_smoke.py merge --records cal_a1_mini3.jsonl --out MERGED SHARD_DIR...
    python research/elastic_loop/router_v2/specdec_smoke.py merge --ids calB_ids.txt --data cal_mixed_360.jsonl \
        --out MERGED SHARD_DIR...
    python research/elastic_loop/router_v2/specdec_smoke.py --ids calB_v4_ids.txt --data cal_mixed_360.jsonl \
        --p1 P1DIR --draft p1acc=ACCDIR --draft_sha p1acc=MODEL_SHA:CONFIG_SHA \
        --arms specp1:12:3.0:look2x15,specp1acc:12:3.0:look2x15 --n 30 --out OUT
    python research/elastic_loop/router_v2/specdec_smoke.py freeze --pool calB_rest_ids.txt --data cal_mixed_360.jsonl \
        --exclude_select 40 --n 30 --out calB_v4_ids.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (HERE, ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cal_records as CR  # noqa: E402
import inkling2_specdec as SD  # noqa: E402

TEXT_FIELDS = ("reasoning_content", "content", "pred", "gold", "grade_detail", "grade_fail_reasons")
SERIAL = "mini:3"


def log(*a) -> None:
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)  # noqa: T201


# --------------------------------------------------------------------------------------------------- pure helpers
def select_items(rows: list[dict], n: int | None) -> list[dict]:
    """Deterministic family-stratified selection: each family's rows ordered by sha256(id), then round-robin over the
    families (sorted) until ``n`` rows; ``n`` None or >= len(rows): every row (in that order)."""
    by_fam: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_fam[CR.family(str(r["domain"]))].append(r)
    for f in by_fam:
        by_fam[f].sort(key=lambda r: hashlib.sha256(str(r["id"]).encode()).hexdigest())
    out, fams = [], sorted(by_fam)
    while len(out) < (len(rows) if n is None else min(n, len(rows))):
        for f in fams:
            if by_fam[f] and len(out) < (len(rows) if n is None else n):
                out.append(by_fam[f].pop(0))
    return out


def parse_shard(s: str | None) -> tuple[int, int]:
    if not s:
        return 0, 1
    i, n = (int(x) for x in s.split("/"))
    if not (n >= 1 and 0 <= i < n):
        raise SystemExit(f"bad --shard {s} (I/N with 0 <= I < N)")
    return i, n


def rotation_index(rows: list[dict]) -> dict[str, int]:
    """Per id of the FULL selection (before sharding), the rotation index for :func:`arm_order`: its position within
    its family plus the family's rank, so every family sees every arm in every position (as evenly as its size
    allows) and the rotation does not depend on the sharding."""
    by: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by[CR.family(str(r["domain"]))].append(str(r["id"]))
    return {iid: k + rank for rank, f in enumerate(sorted(by)) for k, iid in enumerate(by[f])}


def arm_order(arms: list[str], idx: int) -> list[str]:
    """``[serial] + arms`` rotated by ``idx`` (alternating order for one speculative arm)."""
    seq = [SERIAL] + list(arms)
    r = idx % len(seq)
    return seq[r:] + seq[:r]


def strip_text(r: dict) -> dict:
    return {k: v for k, v in r.items() if k not in TEXT_FIELDS}


# ------------------------------------------------------------------------------------------------- draft adapters
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")
PINNED_DRAFT = "p1"  # the draft with a spec_gate sha256 pin
RESERVED_NAMES = {"mini", "varloop", "pristine", "serial"}
DRAFT_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")  # what SD.SPEC_ARM_RE accepts as a DRAFT
SHA_RE = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def adapter_digests(adir: str | Path) -> dict[str, str] | None:
    """sha256 of each of ``ADAPTER_FILES`` in ``adir``; ``None`` when any is missing."""
    if not all((Path(adir) / f).is_file() for f in ADAPTER_FILES):
        return None
    return {f: sha256_file(Path(adir) / f) for f in ADAPTER_FILES}


def parse_drafts(p1: str | None, drafts: list[str] | None) -> dict[str, str]:
    """``--p1 DIR`` + ``--draft NAME=DIR`` (repeatable) -> {name: dir} in the given order (p1 first)."""
    out: dict[str, str] = {}
    for spec in ([f"{PINNED_DRAFT}={p1}"] if p1 else []) + list(drafts or []):
        name, sep, adir = spec.partition("=")
        name, adir = name.strip(), adir.strip()
        if not sep or not name or not adir:
            raise SystemExit(f"FAILED: bad --draft {spec!r} (NAME=DIR)")
        if not DRAFT_NAME_RE.match(name) or name in RESERVED_NAMES:
            raise SystemExit(f"FAILED: bad draft name {name!r} ([A-Za-z0-9_.-]+, not one of {sorted(RESERVED_NAMES)})")
        if name in out:
            raise SystemExit(f"FAILED: draft {name} given twice (--p1 is --draft p1=DIR)")
        out[name] = adir
    if not out:
        raise SystemExit("FAILED: no draft adapter (give --p1 DIR and/or --draft NAME=DIR)")
    return out


def parse_draft_shas(specs: list[str] | None) -> dict[str, dict[str, str]]:
    """``--draft_sha NAME=<adapter_model.safetensors sha256>:<adapter_config.json sha256>`` -> {name: {file: sha}}."""
    out: dict[str, dict[str, str]] = {}
    for spec in specs or []:
        name, _, shas = spec.partition("=")
        parts = shas.strip().lower().split(":")
        if not name.strip() or len(parts) != 2 or not all(SHA_RE.match(x) for x in parts):
            raise SystemExit(f"FAILED: bad --draft_sha {spec!r} (NAME=<safetensors sha256>:<config sha256>)")
        if name.strip() in out:
            raise SystemExit(f"FAILED: --draft_sha {name.strip()} given twice")
        out[name.strip()] = dict(zip(ADAPTER_FILES, parts, strict=True))
    return out


def check_lora_only(name: str, adir: str | Path) -> None:
    """Refuse an adapter the GPU bank could not restore exactly: the bank snapshots and restores only the ``.weight``
    of LoRA-wrapped modules, so an adapter with ``modules_to_save`` (e.g. a replaced lm_head), trained biases, or any
    tensor that is not a lora_A / lora_B matrix could leak into the verifier. Also requires the safetensors file (a
    ``.bin`` adapter would leave the run fingerprint without a weights digest)."""
    import struct  # noqa: PLC0415

    cfg_p, w_p = Path(adir) / "adapter_config.json", Path(adir) / "adapter_model.safetensors"
    if not (cfg_p.is_file() and w_p.is_file()):
        raise SystemExit(f"FAILED: adapter {name}: needs adapter_config.json and adapter_model.safetensors in {adir}")
    cfg = json.loads(cfg_p.read_text())
    if cfg.get("modules_to_save") not in (None, []) or str(cfg.get("bias", "none")) != "none":
        raise SystemExit(f"FAILED: adapter {name}: modules_to_save={cfg.get('modules_to_save')!r} / "
                         f"bias={cfg.get('bias')!r}: only weight-only LoRA adapters are bank-safe")  # fmt: skip
    with open(w_p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        keys = [k for k in json.loads(f.read(n)) if k != "__metadata__"]
    bad = [k for k in keys if "lora_A" not in k and "lora_B" not in k]
    if bad or not keys:
        raise SystemExit(f"FAILED: adapter {name}: {len(bad)} non-LoRA tensors (e.g. {bad[:2]}) or no tensors")


def check_drafts(drafts: dict[str, str], shas: dict[str, dict[str, str]], no_pin_check: bool) -> dict:
    """Every draft's digests ({name: {file: sha256} or None}), verified BEFORE any model load: p1 against its
    spec_gate pin (``no_pin_check``: digests recorded when the files exist, not verified); every other draft against
    its ``--draft_sha`` (required, whatever ``no_pin_check``)."""
    extra = sorted(set(shas) - set(drafts))
    if extra:
        raise SystemExit(f"FAILED: --draft_sha for {extra}, which are not loaded drafts")
    if PINNED_DRAFT in shas:
        raise SystemExit(f"FAILED: {PINNED_DRAFT} is checked against its spec_gate pin; no --draft_sha for it")
    out: dict = {}
    for name, adir in drafts.items():
        check_lora_only(name, adir)
        if name == PINNED_DRAFT:
            if no_pin_check:
                out[name] = adapter_digests(adir)
            else:
                import spec_gate as SG  # noqa: PLC0415 - the p1 sha256 pins

                out[name] = SG.check_adapter(PINNED_DRAFT, adir)
            continue
        if name not in shas:
            raise SystemExit(f"FAILED: draft {name} has no --draft_sha {name}=<safetensors sha256>:<config sha256>")
        got = {}
        for f, want in shas[name].items():
            path = Path(adir) / f
            if not path.is_file():
                raise SystemExit(f"FAILED: adapter {name}: {path} is missing")
            got[f] = sha256_file(path)
            if got[f] != want:
                raise SystemExit(f"FAILED: adapter {name}: {f} has sha256 {got[f]}, --draft_sha gives {want}")
        out[name] = got
    return out


def bank_switch_check(models, drafts) -> dict:
    """Untimed: from the pristine verifier, each draft A in turn -> verifier -> next draft B -> verifier, the live
    targets compared tensor for tensor with the expected set after every switch; ends on the pristine verifier
    (``models.use("mini")``). Returns {"ok", "checked": [states], "failed": first failure or None}."""
    bank = models.gpu_bank
    seq = ["pristine"]
    for d in drafts:
        seq += [d, "pristine"]
    checked = []
    try:
        for name in seq:
            models.use("mini" if name == "pristine" else name)
            eq = bank.live_equals(name)
            checked.append(name)
            if not eq["equal"]:
                return {"ok": False, "checked": checked, "failed": {"state": name, **eq}}
    finally:
        models.use("mini")
    return {"ok": True, "checked": checked, "failed": None}


# ------------------------------------------------------------------------------------------------ fresh-id freeze
def freeze_ids(pool_ids: list[str], domains: dict[str, str], n: int, exclude: set[str] | list[str] = ()) -> list[str]:
    """``n`` ids of ``pool_ids`` minus ``exclude``, by :func:`select_items` (family-stratified, sha256 order); the
    families come from ``domains`` (id -> domain). Deterministic; every id must have a domain."""
    missing = sorted(set(pool_ids) - set(domains))
    if missing:
        raise SystemExit(f"FAILED: {len(missing)} pool ids have no domain in --data (e.g. {missing[:3]})")
    ex = set(exclude)
    rest = [{"id": i, "domain": domains[i]} for i in pool_ids if i not in ex]
    if n > len(rest):
        raise SystemExit(f"FAILED: --n {n} but only {len(rest)} pool ids remain after the exclusion")
    return [str(r["id"]) for r in select_items(rest, n)]


def freeze_main(argv) -> int:
    """``freeze --pool IDS --data ROWS --n N [--exclude IDS]... [--exclude_select M] --out FILE``."""
    p = argparse.ArgumentParser(prog="specdec_smoke.py freeze")
    p.add_argument("--pool", required=True, help="the ids pool (one id per line)")
    p.add_argument("--data", required=True, help="the item rows (id -> domain for the family stratification)")
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--exclude", action="append", default=[], help="an ids file to exclude (repeatable)")
    p.add_argument("--exclude_select", type=int, default=None,
                   help="also exclude the ids select_items picks for --n M on the same pool (an earlier run's)")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    pool, pool_sha = read_ids(a.pool)
    domains = {str(r["id"]): str(r["domain"]) for r in CR.read_jsonl(a.data)}
    ex: set[str] = set()
    for f in a.exclude:
        ex |= set(read_ids(f)[0])
    if a.exclude_select is not None:
        ex |= {str(r["id"]) for r in select_items([{"id": i, "domain": domains[i]} for i in pool], a.exclude_select)}
    ids = freeze_ids(pool, domains, a.n, ex)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"FAILED: {out} exists (a frozen set is never overwritten)")
    raw = "".join(i + "\n" for i in ids).encode()
    out.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    Path(str(out) + ".sha256").write_text(f"{sha}  {out.name}\n")
    fams = dict(sorted(Counter(CR.family(domains[i]) for i in ids).items()))
    log(f"froze {len(ids)} ids -> {out} sha256 {sha}; pool {len(pool)} ids (sha256 {pool_sha}), excluded "
        f"{len(ex & set(pool))}; families {fams}")  # fmt: skip
    return 0


BOOT_REPS, BOOT_SEED = 10_000, 0


def bootstrap_ratio(pairs: list[tuple[float, float]], reps: int = BOOT_REPS, seed: int = BOOT_SEED):
    """Item-bootstrap 95% interval of sum(b) / sum(a) over ``pairs`` of (a, b)."""
    if len(pairs) < 2:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        s = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        a = sum(x for x, _ in s)
        vals.append(sum(y for _, y in s) / a if a > 0 else float("nan"))
    vals.sort()
    return vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]


def family_weighted_ratio(rows: list[tuple[str, float, float]], population: dict[str, int], reps: int = BOOT_REPS,
                          seed: int = BOOT_SEED) -> dict:  # fmt: skip
    """The full-population wall ratio from a family-stratified sample: ``rows`` = (family, serial_s, spec_s) per
    observed item, ``population`` = items per family in the population (the cal file). Each family's serial and spec
    totals are weighted ``population[f] / sampled[f]``; ratio = sum_f w_f spec_f / sum_f w_f serial_f. 95% interval:
    paired items resampled with replacement WITHIN each family (``reps`` resamples, fixed ``seed``). Families of the
    population with no observed item are listed in ``families_missing`` (the estimate then covers the rest only)."""
    by_f: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for f, a, b in rows:
        by_f[f].append((a, b))
    extra = sorted(set(by_f) - set(population))
    if extra:
        raise ValueError(f"families {extra} are not in the population")
    if not by_f:
        return {"ratio": None, "ci95": None}
    fams = sorted(by_f)
    w = {f: population[f] / len(by_f[f]) for f in fams}

    def ratio(groups):
        num = sum(w[f] * sum(b for _, b in groups[f]) for f in fams)
        den = sum(w[f] * sum(a for a, _ in groups[f]) for f in fams)
        return num / den if den > 0 else float("nan")

    est = ratio(by_f)
    rng = random.Random(seed)
    vals = []
    for _ in range(reps):
        vals.append(ratio({f: [by_f[f][rng.randrange(len(by_f[f]))] for _ in by_f[f]] for f in fams}))
    vals.sort()
    ci = (vals[int(0.025 * reps)], vals[int(0.975 * reps) - 1]) if sum(len(v) for v in by_f.values()) >= 2 else None
    return {"ratio": est, "ci95": ci, "reps": reps, "seed": seed, "weights": w,
            "sampled": {f: len(by_f[f]) for f in fams}, "population": dict(sorted(population.items())),
            "families_missing": sorted(set(population) - set(by_f))}  # fmt: skip


def _lookup_summary(st: list[dict], rounds: int) -> dict | None:
    """Pooled lookup counters of a lookup arm's items (``None`` for a plain arm)."""
    lk = [s["lookup"] for s in st if s.get("lookup")]
    if not lk:
        return None
    tot = Counter()
    hist: Counter = Counter()
    hits: Counter = Counter()
    for x in lk:
        tot.update({k: x[k] for k in ("rounds", "proposed", "accepted", "draft_rounds", "plain_rounds",
                                      "catchup_rounds", "catchup_tokens", "catchup_forwards")})  # fmt: skip
        hist.update(dict(enumerate(x["accept_hist"])))
        hits.update(x["hits_by_n"])
    return {"min_n": lk[0]["min_n"], "max_n": lk[0]["max_n"], "L": lk[0]["L"], "catchup_chunk": lk[0]["catchup_chunk"],
            **dict(tot), "share_of_rounds": tot["rounds"] / max(1, rounds),
            "accepted_per_lookup_round": tot["accepted"] / max(1, tot["rounds"]),
            "accept_hist": [hist.get(i, 0) for i in range(max(hist) + 1)] if hist else [],
            "hits_by_n": dict(sorted(hits.items(), reverse=True)),
            "catchup_max": max(x["catchup_max"] for x in lk)}  # fmt: skip


def _discordance(rows: list[dict], get_a, get_b) -> dict:
    return {"only_a_correct": sum(bool(get_a(p)["correct"]) and not get_b(p)["correct"] for p in rows),
            "only_b_correct": sum(bool(get_b(p)["correct"]) and not get_a(p)["correct"] for p in rows)}  # fmt: skip


def vs_first(pairs: list[dict], arms: list[str], population: dict[str, int] | None = None) -> dict:
    """Each spec arm after the first against the FIRST spec arm, on the items that have both: paired time ratio
    sum(arm) / sum(first) with the item-bootstrap and the family-weighted (within-family bootstrap) intervals,
    accuracy, discordance, truncations, total tokens and token identity."""
    out: dict = {}
    if len(arms) < 2:
        return out
    first = arms[0]
    for a in arms[1:]:
        rows = [p for p in pairs if a in p["spec"] and first in p["spec"]]
        if not rows:
            continue
        A = [p["spec"][first] for p in rows]
        B = [p["spec"][a] for p in rows]
        tp = [(x["total_sec"], y["total_sec"]) for x, y in zip(A, B, strict=True)]
        d = _discordance(rows, lambda p: p["spec"][a], lambda p: p["spec"][first])
        out[a] = {
            "baseline": first,
            "items": len(rows),
            "time_ratio": sum(y for _, y in tp) / max(1e-9, sum(x for x, _ in tp)),
            "time_ratio_ci95": bootstrap_ratio(tp),
            "time_ratio_family_weighted": (family_weighted_ratio(
                [(p["family"], x, y) for p, (x, y) in zip(rows, tp, strict=True)], population)
                if population else None),  # fmt: skip
            "accuracy": sum(bool(y["correct"]) for y in B) / len(B),
            "baseline_accuracy": sum(bool(x["correct"]) for x in A) / len(A),
            "only_arm_correct": d["only_a_correct"],
            "only_baseline_correct": d["only_b_correct"],
            "truncated": sum(bool(y["truncated"]) for y in B),
            "baseline_truncated": sum(bool(x["truncated"]) for x in A),
            "total_tokens": sum(y["total_tokens"] for y in B),
            "baseline_total_tokens": sum(x["total_tokens"] for x in A),
            "token_identical": sum(x.get("generated_token_ids") == y.get("generated_token_ids") for x, y in zip(A, B, strict=True)),
        }
    return out


def summarize(pairs: list[dict], arms: list[str], population: dict[str, int] | None = None) -> dict:
    """Per arm vs serial on the items that have both; ``arms`` (the ``--arms`` order) fixes the order of
    ``out["arms"]`` and ``arm_order``, whatever order each item ran its arms in."""
    out: dict = {"items": len(pairs), "arm_order": [SERIAL, *arms], "arms": {}}
    if not pairs:
        return {"items": 0, "arms": {}}
    ser = [p["serial"] for p in pairs]
    stored = [p.get("serial_identical_to_stored") for p in pairs]
    out["serial"] = {
        "accuracy": sum(bool(s["correct"]) for s in ser) / len(ser),
        "total_sec": sum(s["total_sec"] for s in ser),
        "truncated": sum(bool(s["truncated"]) for s in ser),
        "total_tokens": sum(s.get("total_tokens", 0) for s in ser),
        "max_new_tokens": sorted({s.get("max_new_tokens") for s in ser} - {None}) or None,
        "sec_per_token": sum(s["total_sec"] for s in ser) / max(1, sum(s.get("total_tokens", 0) for s in ser)),
        # fresh-set items have no stored record: null
        "identical_to_stored_cal": None if all(x is None for x in stored) else sum(bool(x) for x in stored),
    }
    for a in arms:
        rows = [p for p in pairs if a in p["spec"]]
        if not rows:
            continue
        sp = [p["spec"][a] for p in rows]
        st = [s["spec"] for s in sp]
        ratio_pairs = [(p["serial"]["total_sec"], p["spec"][a]["total_sec"]) for p in rows]
        fam: dict[str, list] = defaultdict(list)
        for p in rows:
            fam[p["family"]].append(p)
        hist: Counter = Counter()
        tsum: Counter = Counter()
        dsum: Counter = Counter()
        for s, s_ in zip(st, sp, strict=True):
            hist.update(dict(enumerate(s["accept_hist"])))
            tsum.update(s["time_s"])
            dsum.update((s_.get("diagnostics") or {}).get("time_s") or {})
        rounds = sum(s["rounds"] for s in st)
        ident = [p for p in rows if p["identity"][a]["identical"]]
        nonfinite = sum((s["nonfinite_logits"] or 0) for s in st)
        nonfinite += sum((p["spec"][a].get("diagnostics") or {}).get("nonfinite_logits") or 0 for p in rows)
        nonfinite += sum((p["identity"][a].get("decision") or {}).get("nonfinite_logits") or 0 for p in rows)
        out["arms"][a] = {
            "items": len(rows),
            "identical": len(ident),
            "divergent": [{"id": p["id"], "first_divergence": p["identity"][a]["first_divergence"],
                           **_decision_brief(p["identity"][a].get("decision"))}
                          for p in rows if not p["identity"][a]["identical"]],  # fmt: skip
            "accuracy": sum(bool(s["correct"]) for s in sp) / len(sp),
            "serial_accuracy_same_items": sum(bool(p["serial"]["correct"]) for p in rows) / len(rows),
            "only_spec_correct": sum(bool(p["spec"][a]["correct"]) and not p["serial"]["correct"] for p in rows),
            "only_serial_correct": sum(bool(p["serial"]["correct"]) and not p["spec"][a]["correct"] for p in rows),
            "truncated": sum(bool(s["truncated"]) for s in sp),
            "total_sec": sum(s["total_sec"] for s in sp),
            "serial_total_sec_same_items": sum(a_ for a_, _ in ratio_pairs),
            "wall_ratio": sum(b for _, b in ratio_pairs) / max(1e-9, sum(a_ for a_, _ in ratio_pairs)),
            "wall_ratio_ci95": bootstrap_ratio(ratio_pairs),
            "wall_ratio_family_weighted": (family_weighted_ratio(
                [(p["family"], p["serial"]["total_sec"], p["spec"][a]["total_sec"]) for p in rows], population)
                if population else None),  # fmt: skip
            "wall_ratio_identical_items": (sum(p["spec"][a]["total_sec"] for p in ident)
                                           / max(1e-9, sum(p["serial"]["total_sec"] for p in ident))) if ident else None,  # fmt: skip
            "wall_ratio_by_family": {f: sum(p["spec"][a]["total_sec"] for p in ps)
                                     / max(1e-9, sum(p["serial"]["total_sec"] for p in ps))
                                     for f, ps in sorted(fam.items())},  # fmt: skip
            "items_by_family": {f: len(ps) for f, ps in sorted(fam.items())},
            "max_new_tokens": sorted({s_.get("max_new_tokens") for s_ in sp} - {None}) or None,
            "total_tokens": sum(s_.get("total_tokens", len(s_["generated_token_ids"])) for s_ in sp),
            "serial_total_tokens_same_items": sum(p["serial"].get("total_tokens", 0) for p in rows),
            "rounds": rounds,
            "draft_steps": sum(s.get("draft_steps", 0) for s in st),
            "lookup": _lookup_summary(st, rounds),
            "mean_tokens_per_round": sum(len(s_["generated_token_ids"]) - 1 for s_ in sp) / max(1, rounds),
            "mean_accepted": sum(sum(s["accepted"]) for s in st) / max(1, rounds),
            "accept_hist": [hist.get(i, 0) for i in range(max(hist) + 1)] if hist else [],
            "time_s": dict(tsum),
            "diagnostics_time_s": dict(dsum) or None,  # untimed diagnostics passes (--diagnostics) only
            "nonfinite_logits": nonfinite,  # diagnostics passes and divergence replays only
        }
        o = out["arms"][a]
        o["sec_per_token"] = o["total_sec"] / max(1, o["total_tokens"])
        o["serial_sec_per_token_same_items"] = o["serial_total_sec_same_items"] / max(1, o["serial_total_tokens_same_items"])
        decs = [p["identity"][a].get("decision") for p in rows if p["identity"][a].get("decision")]
        o["decision_verdicts"] = dict(sorted(Counter(d["verdict"] for d in decs).items()))
        o["partition_verdicts"] = dict(sorted(Counter(d["partition_check"]["verdict"] for d in decs
                                                      if d.get("partition_check")).items()))  # fmt: skip
        o["per_token_wall_ratio"] = ((o["total_sec"] / max(1, o["total_tokens"]))
                                     / max(1e-12, o["serial_total_sec_same_items"] / max(1, o["serial_total_tokens_same_items"])))  # fmt: skip
    vf = vs_first(pairs, arms, population)
    if vf:
        out["vs_first"] = vf
    return out


def _decision_brief(dec: dict | None) -> dict:
    if not dec:
        return {}
    out = {k: dec.get(k) for k in ("serial_margin", "spec_margin", "bf16_ulp", "near_tie", "reproduced", "verdict")}
    if dec.get("partition_check"):
        out["partition_verdict"] = dec["partition_check"]["verdict"]
    return out


def decision_at(logits, own: int, other: int) -> dict:
    """The two competing tokens' logits at one decision (``logits`` [V]): ``own`` is the path's emitted token."""
    lg = logits.float()
    top = lg.topk(2)
    lo, lt = float(lg[own]), float(lg[other])
    return {"own_token": own, "other_token": other, "own_logit": lo, "other_logit": lt, "margin": lo - lt,
            "argmax": int(top.indices[0]), "top2_ids": [int(x) for x in top.indices],
            "top2_logits": [float(x) for x in top.values]}  # fmt: skip


def bf16_ulp(x: float) -> float:
    """The bf16 spacing at magnitude ``x`` (8 significant bits)."""
    x = abs(x)
    return 2.0 ** (math.floor(math.log2(x)) - 7) if x > 0 else 2.0**-133


def judge_decision(serial_d: dict, spec_d: dict, ulps: float = 4.0) -> dict:
    """Combine the two paths' decisions. ``near_tie``: both margins within ``ulps`` bf16 ulps of the larger logit
    magnitude (block vs serial numerics can flip it); ``reproduced``: each replay emitted its path's original token.
    Verdict: ``near_tie`` / ``nondeterministic`` (a replay did not reproduce) / ``state_mismatch`` (a decisive margin
    on either path: the verifier saw different state; suspect rollback / caches)."""
    ulp = bf16_ulp(max(abs(serial_d["own_logit"]), abs(serial_d["other_logit"]), abs(spec_d["own_logit"]),
                       abs(spec_d["other_logit"])))  # fmt: skip
    reproduced = bool(serial_d["reproduced"] and spec_d["reproduced"])
    near = max(abs(serial_d["margin"]), abs(spec_d["margin"])) <= ulps * ulp
    verdict = "nondeterministic" if not reproduced else ("near_tie" if near else "state_mismatch")
    return {"serial_margin": serial_d["margin"], "spec_margin": spec_d["margin"], "bf16_ulp": ulp, "near_tie": near,
            "reproduced": reproduced, "verdict": verdict}  # fmt: skip


# ------------------------------------------------------------------------------------------------------- GPU side
def serial_replay(models, ids: list[int], serial_toks: list[int], d: int) -> tuple:
    """UNTIMED: the serial path token by token (``greedy_one``'s execution shape: prefill, then one token per forward)
    up to decision ``d``: ``(logits [V] that decide token d, reproduced prefix?, non-finite count)``."""
    import inkling2_elastic_eval as EV  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    models.use("mini")
    EV.set_passes(models.R, 3)
    R, bad, ok = models.R, 0, True
    cache = DynamicCache(config=R.cfg)
    with torch.inference_mode():
        lg = R.stock_forward(torch.tensor([ids], device=R.embed_device), cache, last=1)[-1]
        for i in range(d):
            bad += int((~torch.isfinite(lg)).sum())
            ok = ok and int(lg.argmax()) == serial_toks[i]
            lg = R.stock_forward(torch.tensor([[serial_toks[i]]], device=R.embed_device), cache)[-1]
        bad += int((~torch.isfinite(lg)).sum())
    return lg.float().clone(), ok, bad


def spec_replay(models, sa, ids: list[int], plan: list[list[int]], d: int, max_new: int, rule,
                kinds: str | None = None) -> tuple:  # fmt: skip
    """UNTIMED: the speculative path re-run with its ORIGINAL round plan (same proposals, widths, switches and
    rollbacks; same ``max_new``, so the same caps; a lookup arm's rounds keep their ``kinds``) until the round that
    emits token ``d``: ``(logits [V] of the verify
    row that decided token d, emitted tokens, {round, before, row, width}, non-finite count)``."""
    import inkling2_elastic_eval as EV  # noqa: PLC0415

    cap: dict = {}

    def on_verify(rnd, before, props, vl):
        if before <= d <= before + len(props):  # the last such round is the one that emitted token d
            cap.update(round=rnd, before=before, row=d - before, width=len(props) + 1,
                       props=[int(x) for x in props], logits=vl[d - before].float().clone())  # fmt: skip

    kw = {} if sa.lookup is None else {"plan_kinds": kinds}
    res = EV.spec_one(models, sa, ids, max_new, rule, done=lambda t: rule.done(t) or len(t) > d, plan=plan,
                      on_verify=on_verify, diagnostics=True, **kw)  # fmt: skip
    lg = cap.pop("logits")
    return lg, res["tokens"], cap, res["stats"]["nonfinite_logits"] or 0


def divergence_decision(models, sa, ids, serial_toks, spec_toks, plan, d, max_new, rule, kinds=None) -> dict:
    """Both paths' decision at the first divergence ``d`` (each path's own token vs the other's), judged."""
    s_tok, p_tok = serial_toks[d], spec_toks[d]
    lg_s, ok_s, bad_s = serial_replay(models, ids, serial_toks, d)
    sd = {**decision_at(lg_s, s_tok, p_tok), "path": "serial token-by-token"}
    sd["reproduced"] = bool(ok_s and sd["argmax"] == s_tok)
    lg_p, rep_toks, where, bad_p = spec_replay(models, sa, ids, plan, d, max_new, rule, kinds)
    pd = {**decision_at(lg_p, p_tok, s_tok), "path": "spec original rounds", **where}
    pd["reproduced"] = bool(rep_toks[: d + 1] == spec_toks[: d + 1] and pd["argmax"] == p_tok)
    return {**judge_decision(sd, pd), "serial": sd, "spec": pd, "nonfinite_logits": bad_s + bad_p}


# ------------------------------------------------------------------------------------- partition check (untimed)
PARTITION_MAX_W = 16  # the widest verify forward a lookup arm runs (L 15 + the last emitted token)


def random_widths(n: int, rng: random.Random, max_w: int = PARTITION_MAX_W) -> list[int]:
    """Chunk widths, each uniform in 1..max_w, covering ``n`` tokens exactly (the last chunk is cut to fit)."""
    out, left = [], n
    while left > 0:
        w = min(left, rng.randint(1, max_w))
        out.append(w)
        left -= w
    return out


def junk_lengths(widths: list[int], rng: random.Random, max_w: int = PARTITION_MAX_W) -> list[int]:
    """Per chunk, how many rejected tokens ride along before the crop: uniform in 0..max_w - width (the verify forward
    stays within max_w, as a real round's does)."""
    return [rng.randint(0, max(0, max_w - w)) for w in widths]


def judge_partitions(m_spec: float, clean: list[float], rollback: list[float]) -> str:
    """The partition check's verdict (PREREG_v3_calB.md addendum, fixed before any check ran). ``m`` = logit(spec
    token) - logit(serial token) at the divergence decision:
    ``numeric``            the speculative path's ``m`` lies within the range of ``m`` over the rollback-free valid
                           computations of the same committed prefix (other chunkings): no state defect is needed to
                           explain it;
    ``rollback_sensitive`` not numeric, but within the range of the valid computations with random rollbacks (crops of
                           rejected tokens): rollback numerics or a crop defect, unresolved;
    ``outside_valid``      outside both: the verifier saw a state no valid computation gives (a decoder defect suspect)."""
    if clean and min(clean) <= m_spec <= max(clean):
        return "numeric"
    if rollback and min(rollback) <= m_spec <= max(rollback):
        return "rollback_sensitive"
    return "outside_valid"


def _stats(xs: list[float]) -> dict:
    n = len(xs)
    mean = sum(xs) / n
    sd = (sum((x - mean) ** 2 for x in xs) / (n - 1)) ** 0.5 if n > 1 else 0.0
    return {"n": n, "min": min(xs), "max": max(xs), "mean": mean, "sd": sd, "spec_token_wins": sum(x > 0 for x in xs)}


def partition_check(models, ids: list[int], spec_toks: list[int], where: dict, spec_tok: int, serial_tok: int,
                    m_spec: float, m_serial: float, n_clean: int = 24, n_rollback: int = 12,
                    seed: int = 20261205) -> dict:  # fmt: skip
    """UNTIMED: the divergence decision recomputed by the verifier (pristine Mini, 3 passes) from caches built in
    other VALID ways over the same committed prefix, to tell bf16 numerics from a decoder-state defect.

    At the decision round the speculative verifier's cache holds prompt + ``spec_toks[:before - 1]`` (it never holds
    the last emitted token) and the round forwards ``[spec_toks[before - 1]] + proposals`` (width ``width``); row
    ``row`` decides token ``before + row``. The rows up to ``row`` see exactly ``spec_toks[before - 1 : before + row]``
    (the accepted proposals equal the emitted tokens), so this check forwards ``spec_toks[before - 1 : before - 1 +
    width]`` at the same width (later rows cannot affect row ``row`` but the kernel shape). Cache constructions, each
    a fresh ``DynamicCache`` with past recording on after the prompt prefill and a ``crop`` after every forward (the
    decoder's regime):
    - fixed: ``prefill_all`` (prompt + prefix in one prefill), ``one_chunk`` (prompt prefill, then the prefix in one
      forward), ``width1`` (then token by token);
    - ``clean``: ``n_clean`` random chunkings, widths uniform in 1..16, no rollback;
    - ``rollback``: ``n_rollback`` random chunkings whose forwards also carry 0..16 - width rejected tokens (drawn from
      the prefix), cropped after the forward (the speculative rounds' pattern).
    The verdict is :func:`judge_partitions` over the fixed + clean values and the rollback values."""
    before, row, width = int(where["before"]), int(where["row"]), int(where["width"])
    if before < 1:  # the prompt prefill decided the token: no generated prefix to chunk
        return {"verdict": "not_applicable_prefill", "m_spec": m_spec, "m_serial": m_serial, "before": before,
                "row": row, "width": width, "nonfinite_logits": 0}  # fmt: skip
    import inkling2_elastic_eval as EV  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from transformers import DynamicCache  # noqa: PLC0415

    SS = EV._spec()
    models.use("mini")
    EV.set_passes(models.R, 3)
    R = models.R
    if not 0 <= row < width:
        raise ValueError(f"partition_check: bad decision position {where}")
    prefix = list(spec_toks[: before - 1])
    if where.get("props") is not None:  # the captured round's own block: [last emitted token] + its proposals
        block = [int(spec_toks[before - 1])] + [int(x) for x in where["props"]]
    else:  # an older journal without the proposals: the emitted tokens stand in (rows > row differ)
        block = list(spec_toks[before - 1 : before - 1 + width])
        block += [block[-1]] * (width - len(block))
    if len(block) != width:
        raise ValueError(f"partition_check: block of {len(block)} tokens for width {width}")
    rng = random.Random(seed)
    pool = prefix or list(ids)
    bad = 0

    def fwd(t, cache, last):
        return R.stock_forward(torch.tensor([list(t)], device=R.embed_device), cache, last=last)

    def margin(widths: list[int] | None, junk: list[int] | None = None) -> float:
        nonlocal bad
        cache = DynamicCache(config=R.cfg)
        with torch.inference_mode():
            fwd(list(ids) + (prefix if widths is None else []), cache, 1)
            SS.activate_recording(cache.layers)
            i = 0
            for k, w in enumerate(widths or []):
                extra = [pool[rng.randrange(len(pool))] for _ in range(junk[k])] if junk else []
                fwd(prefix[i : i + w] + extra, cache, 1)
                SS.crop_layers(cache.layers, len(extra))
                i += w
            if i != (len(prefix) if widths is not None else 0):
                raise RuntimeError(f"partition_check: chunking covered {i} of {len(prefix)} tokens")
            lg = fwd(block, cache, None)[row].float()
            SS.crop_layers(cache.layers, 0)
        bad += int((~torch.isfinite(lg)).sum())
        return float(lg[spec_tok]) - float(lg[serial_tok])  # as decision_at computes a margin

    n = len(prefix)
    fixed = {"prefill_all": margin(None), "one_chunk": margin([n] if n else []), "width1": margin([1] * n)}
    clean = [margin(random_widths(n, rng)) for _ in range(n_clean)]
    rollback = []
    for _ in range(n_rollback):
        ws = random_widths(n, rng)
        rollback.append(margin(ws, junk_lengths(ws, rng)))
    valid = list(fixed.values()) + clean
    names = list(fixed) + [f"clean{i}" for i in range(len(clean))]
    return {"m_spec": m_spec, "m_serial": m_serial, "fixed": fixed, "clean": clean, "rollback": rollback,
            "clean_stats": _stats(valid), "rollback_stats": _stats(rollback) if rollback else None,
            "verdict": judge_partitions(m_spec, valid, rollback),
            # disclosure (not the verdict): which constructions set the clean range's ends, and the verdict without
            # the 3 fixed constructions (none of which is a production round at a long prefix)
            "valid_min_from": names[valid.index(min(valid))], "valid_max_from": names[valid.index(max(valid))],
            "verdict_random_only": judge_partitions(m_spec, clean, rollback),
            "block_from": "captured" if where.get("props") is not None else "emitted",
            "before": before, "row": row, "width": width,
            "n_clean": n_clean, "n_rollback": n_rollback, "max_w": PARTITION_MAX_W, "seed": seed,
            "nonfinite_logits": bad}  # fmt: skip


# ------------------------------------------------------------------------------------------------ journal / resume
def code_commit() -> str:
    """The code commit: $CODE_COMMIT, the staged tree's CODE_COMMIT file, ``git rev-parse HEAD``, else "unknown"."""
    import os  # noqa: PLC0415
    import subprocess  # noqa: PLC0415

    if os.environ.get("CODE_COMMIT"):
        return os.environ["CODE_COMMIT"].strip()
    f = ROOT / "CODE_COMMIT"
    if f.is_file():
        return f.read_text().strip()
    try:
        r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_fingerprint(arms: list[str], n: int, shard: tuple[int, int], selected: list[str], commit: str,
                    max_new_tokens: int, effort: str, mode: str = "records", ids_sha256: str | None = None,
                    arm_caps: dict[str, int] | None = None, decisions: str = "all",
                    partition_check: str = "none", adapters: dict | None = None) -> dict:  # fmt: skip
    """``adapters``: every draft adapter's name -> {file: sha256} (``None`` when unreadable under --no_pin_check)."""
    return {"mode": mode, "adapters": dict(adapters or {}), "ids_sha256": ids_sha256, "arms": list(arms), "n": int(n), "shard": f"{shard[0]}/{shard[1]}",
            "selected_ids": list(selected), "code_commit": commit, "max_new_tokens": int(max_new_tokens),
            "arm_caps": dict(arm_caps or {}), "effort": effort, "decisions": decisions,
            "partition_check": partition_check, "spec_protocol": SD.SPEC_PROTOCOL}  # fmt: skip


def read_ids(path: str | Path) -> tuple[list[str], str]:
    """``--ids``: one id per line (blank lines ignored), no duplicates -> (ids in file order, sha256 of the bytes)."""
    raw = Path(path).read_bytes()
    ids = [x.strip() for x in raw.decode().splitlines() if x.strip()]
    dup = sorted(i for i, c in Counter(ids).items() if c > 1)
    if dup:
        raise SystemExit(f"FAILED: {path}: duplicate ids (e.g. {dup[:3]})")
    if not ids:
        raise SystemExit(f"FAILED: {path} holds no ids")
    return ids, hashlib.sha256(raw).hexdigest()


def item_pool(records: str | None, ids_file: str | None, data_rows: dict[str, dict] | None) -> dict:
    """The selection pool of either mode: ``{"mode", "pool" (rows with id and domain), "recs" (id -> stored record;
    {} in fresh mode), "population" (family counts of the pool), "ids_sha256"}``. Records mode: the deduped stored
    ``mini:3`` records (every id must be in ``data_rows`` when given). Fresh mode: the ``data_rows`` of the ids file
    (every id must exist; with ``records`` too, no id may have a stored record)."""
    recs = {str(r["id"]): r for r in CR.merge_records([records], SERIAL)} if records else {}
    if ids_file is None:
        if not records:
            raise SystemExit("FAILED: give --records (stored-record mode) or --ids (fresh-set mode)")
        if data_rows is not None:
            missing = sorted(set(recs) - set(data_rows))
            if missing:
                raise SystemExit(f"FAILED: {len(missing)} cal ids are not in --data (e.g. {missing[:3]})")
        pool = list(recs.values())
        return {"mode": "records", "pool": pool, "recs": recs, "population": population_by_family(pool),
                "ids_sha256": None}  # fmt: skip
    ids, sha = read_ids(ids_file)
    if data_rows is None:
        raise SystemExit("FAILED: --ids needs --data")
    missing = sorted(set(ids) - set(data_rows))
    if missing:
        raise SystemExit(f"FAILED: {len(missing)} ids of {ids_file} are not in --data (e.g. {missing[:3]})")
    stored = sorted(set(ids) & set(recs))
    if stored:
        raise SystemExit(f"FAILED: {len(stored)} ids of {ids_file} have stored records: not a fresh set (e.g. {stored[:3]})")
    pool = [{"id": i, "domain": data_rows[i]["domain"]} for i in ids]
    return {"mode": "fresh", "pool": pool, "recs": {}, "population": population_by_family(pool), "ids_sha256": sha}


def check_fingerprint(out: Path, fp: dict) -> None:
    """Write ``fingerprint.json`` on a fresh ``out``; refuse (SystemExit) a resume whose fingerprint differs, and an
    ``out`` that holds results without one (an older run)."""
    path = out / "fingerprint.json"
    if path.exists():
        old = json.loads(path.read_text())
        diff = sorted(k for k in set(old) | set(fp) if old.get(k) != fp.get(k))
        if diff:
            raise SystemExit(f"FAILED: {out} holds a different run (fingerprint differs in {diff}); resume with the "
                             f"original settings or use a new --out")  # fmt: skip
        return
    if any((out / f).exists() and (out / f).stat().st_size for f in ("pairs.jsonl", "records.jsonl")):
        raise SystemExit(f"FAILED: {out} has results but no fingerprint.json (an older run); use a new --out")
    path.write_text(json.dumps(fp, indent=1) + "\n")


def complete_pair(p: dict, arms: list[str]) -> bool:
    return "serial" in p and all(a in p.get("spec", {}) and a in p.get("identity", {}) for a in arms)


def _read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def load_journal(out: Path, arms: list[str], selected: list[str], rewrite: bool = True) -> dict[str, dict]:
    """The complete pairs by id (the first complete pair of each selected id). With ``rewrite``, pairs.jsonl and
    records.jsonl are rewritten (atomically) to exactly those pairs and their records, deduped by (id, arm): rows of
    an item interrupted between its records and its pair are dropped (the item reruns), nothing counts twice."""
    sel = set(selected)
    pairs: dict[str, dict] = {}
    for p in _read_rows(out / "pairs.jsonl"):
        if p.get("id") in sel and p["id"] not in pairs and complete_pair(p, arms):
            pairs[p["id"]] = p
    if rewrite:
        recs, seen = [], set()
        for r in _read_rows(out / "records.jsonl"):
            key = (r.get("id"), r.get("arm"))
            if r.get("id") in pairs and key not in seen:
                seen.add(key)
                recs.append(r)
        for name, rows in (("pairs.jsonl", list(pairs.values())), ("records.jsonl", recs)):
            tmp = out / (name + ".tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            tmp.replace(out / name)
    return pairs


def population_by_family(recs) -> dict[str, int]:
    """Items per family in the cal population (every cal id, whatever was selected)."""
    return dict(sorted(Counter(CR.family(str(r["domain"])) for r in recs).items()))


def merge_main(argv) -> int:
    """``merge --records CAL --out MERGED DIR...``: the shards of one run (same fingerprint except shard / selected
    ids, disjoint shards covering 0..N-1) -> one deduped pairs.jsonl and summary.json (family-weighted over CAL)."""
    p = argparse.ArgumentParser(prog="specdec_smoke.py merge")
    p.add_argument("--records", default=None, help="stored-record mode: the cal records")
    p.add_argument("--ids", default=None, help="fresh-set mode: the ids file (with --data)")
    p.add_argument("--data", default=None, help="fresh-set mode: the item rows")
    p.add_argument("--out", required=True)
    p.add_argument("dirs", nargs="+")
    a = p.parse_args(argv)
    fps = [json.loads((Path(d) / "fingerprint.json").read_text()) for d in a.dirs]
    keys = ("mode", "ids_sha256", "arms", "n", "code_commit", "max_new_tokens", "arm_caps", "effort", "decisions",
            "spec_protocol", "adapters", "partition_check")  # fmt: skip
    if any(tuple(f.get(k) for k in keys) != tuple(fps[0].get(k) for k in keys) for f in fps):
        raise SystemExit(f"FAILED: the shards differ in {keys}")
    shards = sorted(f["shard"] for f in fps)
    nshard = int(shards[0].split("/")[1])
    if shards != [f"{i}/{nshard}" for i in range(nshard)]:
        raise SystemExit(f"FAILED: shards {shards} do not cover 0..{nshard - 1} exactly once")
    arms = fps[0]["arms"]
    pairs: dict[str, dict] = {}
    for d, f in zip(a.dirs, fps, strict=True):
        got = load_journal(Path(d), arms, f["selected_ids"], rewrite=False)
        missing = sorted(set(f["selected_ids"]) - set(got))
        if missing:
            raise SystemExit(f"FAILED: {d} is incomplete ({len(missing)} ids without a complete pair)")
        pairs.update(got)
    data_rows = None
    if a.ids is not None:
        if a.data is None:
            raise SystemExit("FAILED: merge --ids needs --data")
        data_rows = {str(r["id"]): r for r in CR.read_jsonl(a.data)}
    pool = item_pool(a.records if a.ids is None else None, a.ids, data_rows)
    if pool["mode"] != fps[0]["mode"] or pool["ids_sha256"] != fps[0]["ids_sha256"]:
        raise SystemExit(f"FAILED: the shards ran in mode {fps[0]['mode']} (ids {fps[0]['ids_sha256']}); merge was "
                         f"given {pool['mode']} (ids {pool['ids_sha256']})")  # fmt: skip
    sel = [str(r["id"]) for r in select_items(pool["pool"], fps[0]["n"] or None)]
    if sorted(pairs) != sorted(sel):
        raise SystemExit("FAILED: the merged ids are not the run's selection")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pairs.jsonl").write_text("".join(json.dumps(pairs[i]) + "\n" for i in sel))
    summary = summarize([pairs[i] for i in sel], arms, pool["population"])
    summary.update(complete=True, merged_from=[str(d) for d in a.dirs], fingerprint={k: fps[0].get(k) for k in keys})
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    _log_summary(summary)
    return 0


def _log_summary(summary: dict) -> None:
    for arm, s in summary.get("arms", {}).items():
        ci = s["wall_ratio_ci95"]
        fw = s.get("wall_ratio_family_weighted") or {}
        fci = fw.get("ci95")
        log(f"{arm}: {s['items']} items, identical {s['identical']}, acc {s['accuracy']:.3f} vs serial "
            f"{s['serial_accuracy_same_items']:.3f} (+{s['only_spec_correct']}/-{s['only_serial_correct']}), wall ratio "
            f"{s['wall_ratio']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
            + (f", family-weighted {fw['ratio']:.3f}" if fw.get("ratio") is not None else "")
            + (f" [{fci[0]:.3f}, {fci[1]:.3f}]" if fci else "")
            + f", tok/round {s['mean_tokens_per_round']:.2f}, trunc {s['truncated']}"
            + (f", lookup {s['lookup']['share_of_rounds']:.0%} of rounds ({s['lookup']['accepted_per_lookup_round']:.2f}"
               f" acc/round)" if s.get("lookup") else "")
            + f", nonfinite {s['nonfinite_logits']}")  # fmt: skip
    for arm, v in summary.get("vs_first", {}).items():
        ci = v["time_ratio_ci95"]
        fw = v.get("time_ratio_family_weighted") or {}
        log(f"{arm} vs {v['baseline']}: time ratio {v['time_ratio']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
            + (f", family-weighted {fw['ratio']:.3f}" if fw.get("ratio") is not None else "")
            + f", acc {v['accuracy']:.3f} vs {v['baseline_accuracy']:.3f} (+{v['only_arm_correct']}/"
              f"-{v['only_baseline_correct']}), trunc {v['truncated']} vs {v['baseline_truncated']}")  # fmt: skip


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["merge"]:
        return merge_main(argv[1:])
    if argv[:1] == ["freeze"]:
        return freeze_main(argv[1:])
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--records", default=None,
                   help="the deduped cal mini:3 records (cal_records.py): the pool and prompt check (records mode); "
                        "with --ids: only a guard (no id may have a stored record)")
    p.add_argument("--ids", default=None, help="fresh-set mode: one id per line (items without stored records)")
    p.add_argument("--data", required=True, help="the item rows (e.g. cal_mixed_360.jsonl), matched by id")
    p.add_argument("--p1", default=None, help="the p1 adapter dir (checked against its sha256 pin): --draft p1=DIR")
    p.add_argument("--draft", action="append", default=[],
                   help="NAME=DIR: another draft adapter merged into the GPU bank as set NAME (repeatable)")
    p.add_argument("--draft_sha", action="append", default=[],
                   help="NAME=<adapter_model.safetensors sha256>:<adapter_config.json sha256>: required for every "
                        "draft but p1, verified before the model load")
    p.add_argument("--arms", default="specp1:5",
                   help="comma list of spec<DRAFT>:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP] (DRAFT: a loaded draft)")
    p.add_argument("--decisions", choices=["all", "first", "none"], default="all",
                   help="untimed divergence decision replays: every spec arm, the first spec arm only, or none")
    p.add_argument("--n", type=int, default=40, help="items (family-stratified, deterministic); 0 = all")
    p.add_argument("--shard", default=None, help="I/N: this job runs selected items I, I+N, ...")
    p.add_argument("--out", required=True)
    p.add_argument("--effort", default="high")
    p.add_argument("--max_new_tokens", type=int, default=3072)
    p.add_argument("--experts", default="grouped_mm")
    p.add_argument("--time_budget_min", type=float, default=None,
                   help="start no item after this many minutes since the process started (model load included)")
    p.add_argument("--partition_check", choices=["none", "mismatch", "all"], default="none",
                   help="UNTIMED partition check (partition_check) after a divergence decision: none / only a "
                        "state_mismatch verdict / every decision")
    p.add_argument("--diagnostics", action="store_true",
                   help="an extra UNTIMED diagnostics-mode speculative pass per item (phase split, non-finite counts)")
    p.add_argument("--no_pin_check", action="store_true",
                   help="skip the p1 sha256 pin (a different adapter); other drafts still need --draft_sha")
    a = p.parse_args(argv)
    t_start = time.time()

    import inkling2_elastic_eval as EV  # noqa: PLC0415

    drafts = parse_drafts(a.p1, a.draft)
    draft_shas = parse_draft_shas(a.draft_sha)
    static, spec_arms = SD.split_arms(a.arms)
    if not spec_arms or static:
        raise SystemExit("--arms takes speculative arms only, e.g. specp1:5,specp1acc:12:3.0:look2x15")
    unknown = sorted({sa.draft for sa in spec_arms} - set(drafts))
    if unknown:
        raise SystemExit(f"FAILED: arms draft with {unknown}, not loaded (loaded: {sorted(drafts)}); add --draft NAME=DIR")
    arms = [sa.arm for sa in spec_arms]
    caps = {sa.arm: sa.cap(a.max_new_tokens) for sa in spec_arms}
    decide = set(arms if a.decisions == "all" else arms[:1] if a.decisions == "first" else [])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items_all = {str(r["id"]): r for r in EV.read_jsonl(a.data)}
    P = item_pool(a.records, a.ids, items_all)
    recs, population, mode = P["recs"], P["population"], P["mode"]
    sel = select_items(P["pool"], a.n or None)
    rot = rotation_index(sel)  # before sharding
    si, sn = parse_shard(a.shard)
    sel = sel[si::sn]
    sel_ids = [str(r["id"]) for r in sel]
    position = {iid: i for i, iid in enumerate(sel_ids)}
    adapters = check_drafts(drafts, draft_shas, a.no_pin_check)  # before the fingerprint and any model load
    unused = sorted(set(drafts) - {sa.draft for sa in spec_arms})
    if unused:
        log(f"note: drafts {unused} are loaded (bank, warm-up, switch check) but no arm uses them")
    fp = run_fingerprint(arms, a.n, (si, sn), sel_ids, code_commit(), a.max_new_tokens, a.effort, mode=mode,
                         ids_sha256=P["ids_sha256"], arm_caps=caps, decisions=a.decisions,
                         partition_check=a.partition_check, adapters=adapters)  # fmt: skip
    check_fingerprint(out, fp)
    done = load_journal(out, arms, sel_ids)  # deduped, orphan records of an interrupted item dropped
    todo = [r for r in sel if str(r["id"]) not in done]
    log(f"{mode} mode: {len(P['pool'])} ids in the pool; selected {len(sel)} (shard {si}/{sn}); {len(done)} done; "
        f"{len(todo)} to run; arms {arms} (caps {caps})")  # fmt: skip
    items = [items_all[str(r["id"])] for r in todo]
    graders = EV.capability_graders(items)  # before the model load: a missing grader package fails here

    from transformers import AutoTokenizer  # noqa: PLC0415

    tok = AutoTokenizer.from_pretrained(EV.mini_path(), local_files_only=True)
    sp = EV.special_ids(tok)
    rule, tool_rule = EV.StopRule(sp), EV.StopRule(sp, stop_after_text=False)
    margs = SimpleNamespace(models=",".join(f"{n}=adapter:{d}" for n, d in drafts.items()), gpu_bank=True,
                            merge_adapter=True, experts=a.experts, varloop_path=None, varloop_rev=None,
                            effort=a.effort)  # fmt: skip
    t_load = time.time()
    models = EV.Models(margs, ["mini", *drafts])  # every draft its own merged set in the GPU bank
    models.load_all()
    EV.warm_experts(models, tok, sp, rule, margs)
    if margs.experts != a.experts:
        raise SystemExit(f"FAILED: experts backend fell back {a.experts} -> {margs.experts}")
    probe = EV.prompt_ids(tok, "Say hi.", a.effort, sp)
    warm = [SD.SpecArm(d, 4) for d in drafts] + list(spec_arms)  # every draft's path, then every arm's
    for sa in warm:
        EV.spec_one(models, sa, probe, 8, rule)
        if not models.gpu_bank.live_equals("pristine")["equal"]:
            raise SystemExit(f"FAILED: the bank is not pristine after the {sa.arm} warm-up")
    switch_check = bank_switch_check(models, list(drafts))
    if not switch_check["ok"]:
        raise SystemExit(f"FAILED: the warm-up switch check over {list(drafts)} failed: {switch_check['failed']}")
    EV.set_passes(models.R, 3)
    load_s = time.time() - t_load
    log(f"model + bank + warm-up in {load_s:.0f}s; bank {models.gpu_bank.report()['total_gib']:.2f} GiB")
    meta = {"args": vars(a), "arms": arms, "drafts": drafts, "adapters": adapters,
            "adapter_sha256": adapters.get(PINNED_DRAFT), "switch_check_warmup": switch_check, "graders": graders, "load_s": round(load_s, 1),
            "spec_protocol": SD.SPEC_PROTOCOL, "experts": margs.experts, "mini_path": EV.mini_path(),
            "selected_ids": sel_ids, "fingerprint": fp, "population_by_family": population, "mode": mode,
            "arm_caps": caps}  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    def select_serial():  # the serial arm selection, inside greedy_one's timer (as the spec arm's verifier switch)
        models.use("mini")
        EV.set_passes(models.R, 3)

    stopped = False
    with open(out / "pairs.jsonl", "a") as fp_pairs, open(out / "records.jsonl", "a") as fr:
        for idx, crec in enumerate(todo):
            if a.time_budget_min is not None and (time.time() - t_start) / 60 > a.time_budget_min:
                log(f"time budget reached after {idx} items; stopping")
                stopped = True
                break
            iid = str(crec["id"])
            item = items_all[iid]
            p_ids = EV.item_prompt_ids(tok, item, a.effort, sp)  # the eval's rendering (effort, tool declarations)
            stored_rec = recs.get(iid)  # None in fresh-set mode
            if stored_rec is not None and p_ids != list(stored_rec["prompt_token_ids"]):
                raise SystemExit(f"FAILED: {iid}: the rendered prompt ids differ from the cal record's")
            item_rule = tool_rule if item["domain"] in EV.E.TOOL_DOMAINS else rule
            row: dict = {"id": iid, "domain": item["domain"], "family": CR.family(str(item["domain"])),
                         "order": arm_order(arms, rot[iid]), "spec": {}, "identity": {}}  # fmt: skip
            toks: dict[str, list[int]] = {}
            plans: dict[str, list[list[int]]] = {}
            kinds: dict[str, str | None] = {}
            item_recs = []
            for arm in row["order"]:  # the timed decodes, back to back (all diagnostics come after)
                if arm == SERIAL:
                    g, pre, tot = EV.greedy_one(models.R, p_ids, a.max_new_tokens, item_rule, setup=select_serial)
                    r = EV.make_record(tok, sp, item, "mini", 3, p_ids, g, item_rule, pre, tot, a.effort, 1, tot)
                    r.update(route_sec=0.0, switch_sec=None, max_new_tokens=a.max_new_tokens)  # selection inside total_sec
                    row["serial"] = {k: r[k] for k in ("correct", "truncated", "total_sec", "prefill_sec",
                                                       "total_tokens", "parse_ok", "max_new_tokens")}  # fmt: skip
                else:
                    sa = next(s for s in spec_arms if s.arm == arm)
                    res = EV.spec_one(models, sa, p_ids, caps[arm], item_rule)
                    eq = models.gpu_bank.live_equals("pristine")
                    if not eq["equal"]:
                        raise SystemExit(f"FAILED: {iid} {arm}: the bank is not pristine after the decode: {eq}")
                    r = EV.spec_record(tok, sp, item, sa, p_ids, res, item_rule, a.effort, caps[arm])
                    g = res["tokens"]
                    plans[arm] = res["plan"]
                    kinds[arm] = res.get("kinds")
                    row["spec"][arm] = {**{k: r[k] for k in ("correct", "truncated", "total_sec", "prefill_sec",
                                                             "total_tokens", "parse_ok", "max_new_tokens")},
                                        "generated_token_ids_sha256": hashlib.sha256(json.dumps(g).encode()).hexdigest(),
                                        "generated_token_ids": g, "spec": res["stats"]}  # fmt: skip
                toks[arm] = g
                item_recs.append(strip_text(r))
            # ---- untimed: diagnostics passes, identity, divergence decisions
            for arm in arms if a.diagnostics else []:
                sa = next(s for s in spec_arms if s.arm == arm)
                dres = EV.spec_one(models, sa, p_ids, caps[arm], item_rule, diagnostics=True)
                row["spec"][arm]["diagnostics"] = {"time_s": dres["stats"]["time_s"],
                                                   "nonfinite_logits": dres["stats"]["nonfinite_logits"],
                                                   "tokens_equal_timed": dres["tokens"] == toks[arm],
                                                   "plan_equal_timed": dres["plan"] == plans[arm]}  # fmt: skip
            if stored_rec is not None:
                stored = list(stored_rec["generated_token_ids"])
                row["serial_identical_to_stored"] = toks[SERIAL] == stored
                row["serial_first_divergence_vs_stored"] = SD.first_divergence(stored, toks[SERIAL])
            else:  # fresh-set mode: nothing stored to compare with
                row["serial_identical_to_stored"] = row["serial_first_divergence_vs_stored"] = None
            for arm in arms:
                d = SD.first_divergence(toks[SERIAL], toks[arm])
                ident: dict = {"identical": d is None, "first_divergence": d}
                if d is not None and d < min(len(toks[SERIAL]), len(toks[arm])):
                    ident["serial_token"], ident["spec_token"] = toks[SERIAL][d], toks[arm][d]
                    sa = next(s for s in spec_arms if s.arm == arm)
                    if arm in decide:
                        ident["decision"] = divergence_decision(models, sa, p_ids, toks[SERIAL], toks[arm], plans[arm],
                                                                d, caps[arm], item_rule, kinds[arm])  # fmt: skip
                        dec = ident["decision"]
                        if a.partition_check == "all" or (a.partition_check == "mismatch"
                                                          and dec["verdict"] == "state_mismatch"):  # fmt: skip
                            if dec["spec"]["reproduced"]:  # the replay's round and margin describe the timed path
                                dec["partition_check"] = partition_check(
                                    models, p_ids, toks[arm], dec["spec"], toks[arm][d], toks[SERIAL][d],
                                    m_spec=dec["spec"]["margin"], m_serial=-dec["serial"]["margin"])  # fmt: skip
                            else:  # another history: nothing to attribute
                                dec["partition_check"] = {"verdict": "unresolved_not_reproduced", "nonfinite_logits": 0}
                            dec["nonfinite_logits"] += dec["partition_check"]["nonfinite_logits"]
                row["identity"][arm] = ident
            if not models.gpu_bank.live_equals("pristine")["equal"]:
                raise SystemExit(f"FAILED: {iid}: the bank is not pristine after the untimed passes")
            sw = bank_switch_check(models, list(drafts))  # untimed: draft A -> verifier -> draft B -> verifier
            if not sw["ok"]:
                raise SystemExit(f"FAILED: {iid}: the bank switch check failed: {sw['failed']}")
            EV.set_passes(models.R, 3)
            row["switch_check"] = sw["checked"]
            for r in item_recs:  # records, then the pair: an interruption in between reruns the item on resume
                fr.write(json.dumps(r) + "\n")
            fr.flush()
            fp_pairs.write(json.dumps(row) + "\n")
            fp_pairs.flush()
            s = row["serial"]
            msg = " ".join(
                f"| {arm}: {row['spec'][arm]['total_sec']:.1f}s ({row['spec'][arm]['total_sec'] / s['total_sec']:.2f}x) "
                f"correct={row['spec'][arm]['correct']} ident={row['identity'][arm]['identical']}"
                f"{'' if row['identity'][arm]['identical'] else '@' + str(row['identity'][arm]['first_divergence'])}"
                f"{'' if 'decision' not in row['identity'][arm] else ' ' + row['identity'][arm]['decision']['verdict']}"
                f"{'' if 'partition_check' not in row['identity'][arm].get('decision', {}) else ' pc=' + row['identity'][arm]['decision']['partition_check']['verdict']} "
                f"tok/round={row['spec'][arm]['spec']['tokens_per_round']:.2f}"
                for arm in arms
            )
            log(f"item {position[iid]} {iid} [{row['family']}] serial {s['total_sec']:.1f}s correct={s['correct']} "
                f"tok={s['total_tokens']} stored_ident={row['serial_identical_to_stored']} {msg}")  # fmt: skip
    pairs = load_journal(out, arms, sel_ids, rewrite=False)
    complete = not stopped and sorted(pairs) == sorted(sel_ids)
    summary = summarize([pairs[i] for i in sel_ids if i in pairs], arms, population)
    summary.update(complete=complete, missing_ids=len(set(sel_ids) - set(pairs)), meta=meta)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    _log_summary(summary)
    if any(s["nonfinite_logits"] for s in summary.get("arms", {}).values()):
        log("WARNING: non-finite logits in a diagnostics pass / divergence replay")
        return 2
    if not complete:
        log(f"INCOMPLETE: {summary['missing_ids']} of {len(sel_ids)} selected ids without a complete pair")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
