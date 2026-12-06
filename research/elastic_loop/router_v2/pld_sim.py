"""Offline: prompt-lookup (n-gram) drafting + p1 hybrid on stock's 180 cal trajectories, same timing model as spec_sim.

Each round: when the last n tokens of prompt + output (n = 4 .. min_n, largest first) occurred earlier, propose up to
L of the tokens that followed the most recent occurrence (zero draft cost) and verify with stock 3-loop; otherwise an
adaptive draft round (Kmax, tau) priced from the draft's teacher-forced agreement and margin. Every token is stock's.

    python pld_sim.py                 # the lookup table (gate_result/pld_sim.md)
    python pld_sim.py --paired        # v3 (lookup + p1) vs v2 (p1 only): Astra's v3 gate
    python pld_sim.py --paired_adapters --npz TF.npz --records cal_a1_mini3.jsonl --timings timings.json \\
        --base p1 --cand p1acc        # v4 vs v3: BOTH with lookup (look2x15, K 12, tau 3.0), each adapter's own
                                      # per-position agreement and margin on identical cal-A token ids
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import spec_sim as S  # noqa: E402

H = 0.010  # host overhead per forward (s), as the gate
DEFAULT_DIR = str(HERE / "runs/specgate-full-4e6cb83487b7/specgate/w000-180/specgate") + "/"  # gitignored runs/
DEFAULT_RECORDS = str(Path.home() / "hfeval-private/cal_a1_mini3.jsonl")
V3 = {"min_n": 2, "max_n": 4, "L": 15, "kmax": 12, "tau": 3.0, "min_cont": 1}  # specp1:12:3.0:look2x15


class TF(S.Items):
    """spec_sim.Items plus every ``<cfg>_agree`` / ``<cfg>_margin`` pair in the npz (e.g. ``p1acc``) and ``y``."""

    def __init__(self, npz_path):
        super().__init__(npz_path)
        z = np.load(npz_path, allow_pickle=False)
        for k in z.files:
            if k.endswith("_agree"):
                c = k[: -len("_agree")]
                self.agree[c] = z[k].astype(bool)
                self.margin[c] = z[f"{c}_margin"].astype(np.float32)
        # per config: positions with non-finite logits (spec_gate's <cfg>_nonfinite_rows), when the npz records them
        self.nonfinite = {k[: -len("_nonfinite_rows")]: int(z[k].sum()) for k in z.files if k.endswith("_nonfinite_rows")}
        self.y = z["y"].astype(np.int64)


def load_prompts(path) -> dict[str, list[int]]:
    out = {}
    for line in Path(path).read_bytes().split(b"\n"):
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = list(r["prompt_token_ids"])
    return out


CATCHUP_CHUNK = 256  # inkling2_specdec.CATCHUP_CHUNK: the draft's catch-up after lookup rounds, in forwards of <= 256


def simulate_item(tm, prompt: list[int], y: list[int], ag, mg, *, use_pld: bool, min_n: int = 2, L: int = 15,
                  kmax: int = 12, tau: float = 3.0, min_cont: int = 1, max_n: int = 4, host: float = H,
                  after_mismatch: str = "latest", live_prefill: bool = False) -> tuple:  # fmt: skip
    """Seconds and round stats of one item: lookup rounds (``use_pld``) and adaptive draft rounds priced from the
    draft's per-position agreement ``ag`` and margin ``mg`` on stock's trajectory ``y``. A lookup hit needs at least
    ``min_cont`` committed tokens after the matched n-gram (1: any earlier occurrence, the decoder's rule).

    ``after_mismatch``: after the draft's first proposal that disagrees with stock, its later margins (on its own
    prefix) are unknown: ``latest`` charges through K (the old rule), ``earliest`` stops right after the mismatch; the
    live decoder lies between the two. ``live_prefill`` mirrors the live decoder's draft cache: no draft prefill until
    the first draft round (which ingests the whole context at once), catch-up after lookup rounds in forwards of <= 256,
    and one output slot always reserved for the verifier (room = CAP - t - 1; room 0 = a plain verify of width 1)."""
    if after_mismatch not in ("latest", "earliest"):
        raise ValueError(f"after_mismatch={after_mismatch!r}")
    P, T = len(prompt), len(y)
    ctx = list(prompt) + [y[0]]
    sec = tm.prompt_pre("stock3", P) + (host if live_prefill else tm.prompt_pre("p1", P) + 2 * host)
    draft_started = not live_prefill
    idx = {n: {} for n in range(min_n, max_n + 1)}
    upto = 0  # n-grams ending at e <= upto are indexed
    t, pending, bank = 1, 1, "stock"
    st = dict(pld_rounds=0, pld_acc=0, p1_rounds=0, p1_acc=0, p1_emitted=0, rounds=0, pld_sec=0.0, p1_sec=0.0)
    while t < T:
        c = len(ctx)  # == P + t
        sec0 = sec
        prop = None
        if use_pld:
            for e in range(upto + 1, c):  # index n-grams ending at e (exclusive end) for e < c
                for n in idx:
                    if e - n >= 0:
                        idx[n][tuple(ctx[e - n : e])] = e
            upto = max(upto, c - 1)
            for n in sorted(idx, reverse=True):
                if c - n < 0:
                    continue
                e = idx[n].get(tuple(ctx[c - n : c]))
                if e is not None and c - e >= min_cont:
                    prop = ctx[e : e + min(L, c - e)]
                    break
        room = (S.CAP - t - 1) if live_prefill else (S.CAP - t)
        if live_prefill and room <= 0:  # the verifier's own token only
            if bank != "stock":
                sec += tm.switch("p1")
                bank = "stock"
            sec += tm.ver(1, c) + host
            e_ = min(1, T - t)
            pending += e_
            ctx.extend(y[t : t + e_])
            t += e_
            st["rounds"] += 1
            continue
        if prop:
            k = min(len(prop), room)
            a = 0
            while a < k and t + a < T and prop[a] == y[t + a]:
                a += 1
            if bank != "stock":
                sec += tm.switch("p1")
                bank = "stock"
            sec += tm.ver(k + 1, c) + host
            if a < k:
                sec += tm.crop("verify", k - a, c + k + 1)
            e_ = min(a + 1, T - t)
            pending += e_
            st["pld_rounds"] += 1
            st["pld_acc"] += a
            st["pld_sec"] += sec - sec0
        else:
            if bank != "p1":
                sec += tm.switch("p1")
                bank = "p1"
            k, valid = 0, True
            while k < min(kmax, room):
                j = t + k
                if k > 0:
                    sec += tm.step("p1", c + k) + host
                elif not draft_started:  # the draft's very first forward: the whole context at once (prefill regime)
                    sec += tm.prompt_pre("p1", c) + host
                    draft_started = True
                else:  # catch-up of the committed tokens it has not ingested, in forwards of <= CATCHUP_CHUNK
                    rem = pending
                    while live_prefill and rem > CATCHUP_CHUNK:
                        sec += tm.pre("p1", CATCHUP_CHUNK, c - rem + CATCHUP_CHUNK) + host
                        rem -= CATCHUP_CHUNK
                    sec += tm.pre("p1", rem, c + k) + host
                k += 1
                if j < T:
                    stop = valid and mg[j] < tau
                    if not ag[j]:
                        valid = False
                        if after_mismatch == "earliest":
                            stop = True
                    if stop:
                        break
            a = 0
            while a < k and t + a < T and ag[t + a]:
                a += 1
            sec += tm.switch("p1") + tm.ver(k + 1, c) + host
            bank = "stock"
            if a < k:
                sec += tm.crop("verify", k - a, c + k + 1) + tm.crop("p1", max(0, k - 1 - a), c + k)
            e_ = min(a + 1, T - t)
            pending = 2 if a == k else 1
            st["p1_rounds"] += 1
            st["p1_acc"] += a
            st["p1_emitted"] += e_
            st["p1_sec"] += sec - sec0
        ctx.extend(y[t : t + e_])
        t += e_
        st["rounds"] += 1
    return sec, st


def stock_base(tm, P: int, T: int, host: float = H) -> float:
    s, f = S.stock_serial(tm, P, T)
    return s + host * f


def item_inputs(it: TF, prompts: dict, i: int, cfg: str):
    """``(prompt, y, agree, margin)`` of item ``i`` for draft config ``cfg``; the prompt must be the npz's length."""
    sl = it.sl(i)
    prompt = prompts[it.ids[i]]
    if len(prompt) != int(it.prompt_len[i]):
        raise ValueError(f"item {it.ids[i]}: prompt length {len(prompt)} vs the npz's {int(it.prompt_len[i])}")
    return prompt, it.y[sl].tolist(), it.agree[cfg][sl], it.margin[cfg][sl]


def simulate_all(it: TF, prompts: dict, tm, cfg: str, **kw) -> tuple[np.ndarray, list[dict]]:
    secs, stats = [], []
    for i in range(len(it)):
        s, st = simulate_item(tm, *item_inputs(it, prompts, i, cfg), **kw)
        secs.append(s)
        stats.append(st)
    return np.array(secs), stats


def paired_ratio(cand: np.ndarray, base: np.ndarray, strata: list[str], n_boot: int = S.N_BOOT,
                 seed: int = S.SEED) -> dict:  # fmt: skip
    """Total-time ratio cand / base with a family-stratified paired item bootstrap (the same resampled items in the
    numerator and the denominator): point, 2.5 % and 97.5 % quantiles, per family."""
    idx = S.boot_matrix(strata, n_boot, seed)
    bs = cand[idx].sum(1) / base[idx].sum(1)
    fam = np.array(strata)
    return {"ratio": float(cand.sum() / base.sum()), "lo95": float(np.quantile(bs, 0.025)),
            "hi95": float(np.quantile(bs, 0.975)), "n_boot": int(n_boot), "seed": int(seed),
            "by_family": {f: float(cand[fam == f].sum() / base[fam == f].sum()) for f in sorted(set(strata))}}  # fmt: skip


def round_summary(stats: list[dict]) -> dict:
    agg = {k: sum(s[k] for s in stats) for k in stats[0]} if stats else {}
    r, d = max(1, agg.get("rounds", 0)), max(1, agg.get("p1_rounds", 0))
    return {**{k: (round(v, 6) if isinstance(v, float) else v) for k, v in agg.items()},
            "lookup_round_share": agg.get("pld_rounds", 0) / r,
            "draft_acc_per_round": agg.get("p1_acc", 0) / d,
            "draft_emitted_per_round": agg.get("p1_emitted", 0) / d,
            "draft_sec_per_emitted": agg.get("p1_sec", 0.0) / max(1, agg.get("p1_emitted", 0))}  # fmt: skip


def paired_adapters(it: TF, prompts: dict, tm, base: str = "p1", cand: str = "p1acc", cfg: dict = V3,
                    n_boot: int = S.N_BOOT, seed: int = S.SEED, host: float = H) -> dict:  # fmt: skip
    """v4 (``cand``) vs v3 (``base``): BOTH with lookup (``cfg``, default look2x15 K 12 tau 3.0) on the same items and
    token ids, each with its own per-position agreement and margin. Returns the paired time ratio (bootstrap 95 %),
    each arm's savings vs stock serial, and round stats (lookup rounds, and draft rounds on their own)."""
    kw = dict(use_pld=True, min_n=cfg["min_n"], max_n=cfg["max_n"], L=cfg["L"], kmax=cfg["kmax"], tau=cfg["tau"],
              min_cont=cfg["min_cont"], host=host, live_prefill=True)  # fmt: skip
    stock = np.array([stock_base(tm, int(it.prompt_len[i]), int(it.y_len[i]), host) for i in range(len(it))])
    bounds, runs = {}, {}
    for am in ("latest", "earliest"):  # the live tau stop after a mismatch lies between these two
        runs[am] = (simulate_all(it, prompts, tm, base, after_mismatch=am, **kw),
                    simulate_all(it, prompts, tm, cand, after_mismatch=am, **kw))  # fmt: skip
        bounds[am] = paired_ratio(runs[am][1][0], runs[am][0][0], it.family, n_boot, seed)
    (sb, stb), (sc, stc) = runs["latest"]  # seconds and round stats reported under the "latest" rule
    worst = max(bounds.values(), key=lambda r: (r["ratio"], r["hi95"]))
    return {
        "base": base, "cand": cand, "config": dict(cfg), "items": len(it), "host_s": host,
        # the verdict uses the WORSE of the two after-mismatch bounds (ratio and hi95 each at their max)
        "time_ratio": {**worst, "ratio": max(r["ratio"] for r in bounds.values()),
                       "hi95": max(r["hi95"] for r in bounds.values())},
        "time_ratio_bounds": bounds,
        "savings_vs_stock": {base: float(1 - sb.sum() / stock.sum()), cand: float(1 - sc.sum() / stock.sum())},
        "rounds": {base: round_summary(stb), cand: round_summary(stc)},
        "seconds": {base: float(sb.sum()), cand: float(sc.sum()), "stock": float(stock.sum())},
    }  # fmt: skip


# --------------------------------------------------------------------------------------------- the original reports
def _table(it, prompts, tm):
    B = np.array([stock_base(tm, int(it.prompt_len[i]), int(it.y_len[i])) for i in range(len(it))])
    fam = np.array(it.family)
    idxm = S.boot_matrix(it.family, 2000)
    for use, mn, L in [(False, 2, 0), (True, 4, 15), (True, 3, 15), (True, 2, 15), (True, 3, 8), (True, 4, 8)]:
        secs, stats = simulate_all(it, prompts, tm, "p1", use_pld=use, min_n=mn, L=L)
        agg = {k: sum(s[k] for s in stats) for k in ("pld_rounds", "pld_acc", "p1_rounds", "rounds")}
        sav = 1 - secs.sum() / B.sum()
        bs = 1 - secs[idxm].sum(1) / B[idxm].sum(1)
        tok = int(it.y_len.sum() - len(it))
        fs = {f: round(1 - secs[fam == f].sum() / B[fam == f].sum(), 3) for f in sorted(set(it.family))}
        print(f"pld={use} min_n={mn} L={L}: savings {sav:.1%} [{np.quantile(bs,.025):.1%},{np.quantile(bs,.975):.1%}] tok/round {tok/agg['rounds']:.2f} "
              f"pld_rounds {agg['pld_rounds']/agg['rounds']:.1%} pld_acc/round {agg['pld_acc']/max(1,agg['pld_rounds']):.2f} | {fs}", flush=True)  # fmt: skip


def _paired_vs_v2(it, prompts, tm, cfgs, n_boot=10000):
    """Astra's v3 gate: v3 (lookup + p1) vs v2 (p1 only) time ratio with a family-stratified paired bootstrap."""
    B = np.array([stock_base(tm, int(it.prompt_len[i]), int(it.y_len[i])) for i in range(len(it))])
    v2, _ = simulate_all(it, prompts, tm, "p1", use_pld=False, min_n=2, L=0)
    idx = S.boot_matrix(it.family, n_boot)
    for mn, L, min_cont in cfgs:
        v3, _ = simulate_all(it, prompts, tm, "p1", use_pld=True, min_n=mn, L=L, min_cont=min_cont)
        r = v3.sum() / v2.sum()
        bs = v3[idx].sum(1) / v2[idx].sum(1)
        print(f"lookup n>={mn} L={L} min_cont={min_cont}: v3/v2 time {r:.3f} [{np.quantile(bs,.025):.3f}, {np.quantile(bs,.975):.3f}] "
              f"-> relative savings over v2 {1-r:.1%} (lower bound {1-np.quantile(bs,.975):.1%}); vs stock {1-v3.sum()/B.sum():.1%}")  # fmt: skip


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true", help="v3 (lookup + p1) vs v2 (p1 only)")
    mode.add_argument("--paired_adapters", action="store_true", help="v4 (--cand) vs v3 (--base), both with lookup")
    p.add_argument("--npz", default=DEFAULT_DIR + "teacher_forced.npz")
    p.add_argument("--timings", default=DEFAULT_DIR + "timings.json")
    p.add_argument("--records", default=DEFAULT_RECORDS)
    p.add_argument("--base", default="p1")
    p.add_argument("--cand", default="p1acc")
    p.add_argument("--n_boot", type=int, default=S.N_BOOT)
    p.add_argument("--out", default=None, help="--paired_adapters: write the JSON result here")
    a = p.parse_args(argv)
    it, tm, prompts = TF(a.npz), S.load_timings(a.timings), load_prompts(a.records)
    if a.paired:
        _paired_vs_v2(it, prompts, tm, [(2, 15, 1), (3, 15, 1), (4, 12, 4), (4, 15, 1)])
    elif a.paired_adapters:
        res = paired_adapters(it, prompts, tm, a.base, a.cand, n_boot=a.n_boot)
        txt = json.dumps(res, indent=1, sort_keys=True)
        if a.out:
            Path(a.out).write_text(txt + "\n")
        r = res["time_ratio"]
        print(f"{a.cand}/{a.base} time (both look2x15): {r['ratio']:.4f} [{r['lo95']:.4f}, {r['hi95']:.4f}]; "
              f"vs stock {res['savings_vs_stock'][a.base]:.1%} -> {res['savings_vs_stock'][a.cand]:.1%}")
    else:
        _table(it, prompts, tm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
