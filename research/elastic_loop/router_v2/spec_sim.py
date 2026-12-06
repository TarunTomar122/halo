#!/usr/bin/env python
"""Router v2 offline gate: simulate per-token depth policies on the 3-loop model's own calibration trajectories.

Inputs (from spec_gate.py, one GPU job):
- teacher_forced.npz: for each cal item and each config (stock3, p1, p2), the teacher-forced next-token argmax, top-1
  minus top-2 log-prob margin and entropy at every generated position of stock Mini's greedy continuation y, plus
  agree = (argmax == y_t);
- timings.json: decode step, full stock verify by width, catch-up prefill and bank switch latencies on the target GPU.

Policies:
- spec:<draft>:K     lossless greedy self-speculative decoding. The draft proposes K tokens, stock 3-loop verifies
                     K+1 positions in one forward, and a round emits the matched prefix plus one stock token (the
                     correction, or the bonus token when all K match). The output is stock Mini's greedy output.
- aspec:<draft>:Kmax:tau
                     the same, but the draft stops proposing early at the first proposal whose margin is below tau
                     (an adaptive block size: confident stretches get long blocks).
- gate:p2:tau        lossy per-token router: p2 decodes; a position whose p2 margin is below tau is escalated and
                     decided by stock 3 loops (catch-up prefill of the tokens since stock's last update plus one).
                     Under teacher forcing the trajectory stays on stock's path wherever the gate catches each p2/stock
                     disagreement; an uncaught disagreement ("miss") means the real run would leave stock's path.

Time model: the same timing model prices stock serial decoding and each policy, so the ratio is like for like. The
recorded stock seconds (other hardware) are reported only as a sanity column.

Gate (Astra, reviews/astra-router-v2-options.md): GO if one configuration predicts >= 25% savings and its
family-stratified paired item-bootstrap lower 95% bound is >= 20%; then a live cal pilot must measure >= 20%.
Never prints item text (the npz holds none).
"""

from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np

N_BOOT = 10_000
SEED = 20261205


# ---------------------------------------------------------------- timing model
def _interp(points: dict, x: float) -> float:
    """Piecewise-linear interpolation over {x: y}, flat beyond the ends."""
    xs = sorted(points)
    if x <= xs[0]:
        return points[xs[0]]
    if x >= xs[-1]:
        return points[xs[-1]]
    i = bisect_left(xs, x)
    x0, x1 = xs[i - 1], xs[i]
    w = (x - x0) / (x1 - x0)
    return points[x0] * (1 - w) + points[x1] * w


def _interp_lin(points: dict, x: float) -> float:
    """Like _interp, but extrapolates linearly beyond the largest x (e.g. verify width 17 from widths 12 and 16)."""
    xs = sorted(points)
    if x > xs[-1] and len(xs) >= 2:
        x0, x1 = xs[-2], xs[-1]
        return points[x1] + (points[x1] - points[x0]) * (x - x1) / (x1 - x0)
    return _interp(points, x)


DEPTH = {"stock3": 3, "p2": 2, "p1": 1}


class Timing:
    """Latencies in seconds: decode[cfg][ctx], verify[ctx][width], prefill[cfg][ctx][n] (catch-up of n tokens),
    switch_s (one bank switch; a float, or {draft: seconds}), prompt[cfg][prompt_len] (prompt prefill; optional,
    else catch-up scaled)."""

    def __init__(self, decode, verify, prefill, switch_s, prompt=None, rb_verify=None, rb_draft=None,
                 rollback_mode="crop"):  # fmt: skip
        self.decode, self.verify, self.prefill, self._switch, self.prompt = decode, verify, prefill, switch_s, prompt
        self.rb_verify, self.rb_draft, self.rollback_mode = rb_verify, rb_draft, rollback_mode
        self._memo: dict = {}

    def crop(self, who: str, n: int, ctx: float) -> float:
        """Rollback (cache crop) of n positions: who = "verify" (stock cache) or a draft config."""
        if n <= 0:
            return 0.0
        table = self.rb_verify if who == "verify" else (self.rb_draft or {}).get(who)
        if not table:
            return 0.0
        return _interp({c: _interp_lin(ns, n) for c, ns in table.items()}, ctx)

    def switch(self, draft: str) -> float:
        return float(self._switch[draft] if isinstance(self._switch, dict) else self._switch)

    def prompt_pre(self, cfg: str, P: int) -> float:
        if self.prompt and cfg in self.prompt:
            return _interp(self.prompt[cfg], P)
        return self.pre(cfg, P, 0)

    def step(self, cfg: str, ctx: float) -> float:
        key = ("s", cfg, int(ctx))
        if key not in self._memo:
            self._memo[key] = _interp(self.decode[cfg], ctx)
        return self._memo[key]

    def ver(self, width: int, ctx: float) -> float:
        key = ("v", width, int(ctx))
        if key not in self._memo:
            self._memo[key] = _interp({c: _interp_lin(ws, width) for c, ws in self.verify.items()}, ctx)
        return self._memo[key]

    def pre(self, cfg: str, n: int, ctx: float) -> float:
        if n <= 0:
            return 0.0
        if n == 1:
            return self.step(cfg, ctx)
        key = ("p", cfg, n, int(ctx))
        if key not in self._memo:
            by_ctx = {}
            for c, ns in self.prefill[cfg].items():
                hi = max(ns)
                pts = {1.0: _interp(self.decode[cfg], c), **ns}  # anchor n = 1 at the decode step
                # beyond the largest measured n, scale linearly in n (conservative: prefill is overhead-bound)
                by_ctx[c] = _interp(pts, n) if n <= hi else ns[hi] * n / hi
            self._memo[key] = _interp(by_ctx, ctx)
        return self._memo[key]


def _num_keys(d):
    return {float(k): (_num_keys(v) if isinstance(v, dict) else float(v)) for k, v in d.items()}


def load_timings(path) -> Timing:
    """Accepts spec_gate.py's timings.json (keys "contexts" and "bank_switch"), or the normalised schema {"decode_ms": {cfg: {ctx: ms}}, "verify_ms": {ctx: {width: ms}},
    "prefill_ms": {cfg: {ctx: {n: ms}}}, "switch_ms": ms or {"to_stock": ms, "to_draft": ms}} (milliseconds)."""
    t = json.loads(Path(path).read_text())
    if "contexts" in t:
        C = t["contexts"]
        med = lambda x: float(x["median_s"])  # noqa: E731
        decode = {c: {float(L): med(C[L][c]["decode_step"]) for L in C} for c in DEPTH}
        verify = {float(L): {float(w): med(v) for w, v in C[L]["stock3"]["verify"].items()} for L in C}
        prefill = {c: {float(L): {float(n): med(v) for n, v in C[L][c]["catchup"].items()} for L in C} for c in DEPTH}
        prompt = {c: {float(L): med(C[L][c]["prefill_ctx_s"]) for L in C} for c in DEPTH}
        sw = t["bank_switch"]
        switch = {d: (med(sw[f"3->{DEPTH[d]}"]) + med(sw[f"{DEPTH[d]}->3"])) / 2 for d in ("p1", "p2")}
        rmed = lambda x: float(x.get("rollback_median_s") or 0.0)  # noqa: E731
        rb_verify = {float(L): {float(w): rmed(v) for w, v in C[L]["stock3"]["verify"].items()} for L in C}
        rb_draft = {c: {float(L): {float(n): rmed(v) for n, v in C[L][c]["catchup"].items()} for L in C}
                    for c in ("p1", "p2")}  # fmt: skip
        modes = {C[L][c].get("rollback_mode", "crop") for L in C for c in DEPTH}
        mode = "crop" if modes <= {"crop"} else ",".join(sorted(map(str, modes)))
        return Timing(decode, verify, prefill, switch, prompt, rb_verify, rb_draft, mode)
    ms = lambda d: {k: (ms(v) if isinstance(v, dict) else v / 1000.0) for k, v in d.items()}  # noqa: E731
    sw = t["switch_ms"]
    sw = (sw["to_stock"] + sw["to_draft"]) / 2 if isinstance(sw, dict) else sw
    return Timing(
        decode={c: _num_keys(ms(v)) for c, v in t["decode_ms"].items()},
        verify=_num_keys(ms(t["verify_ms"])),
        prefill={c: _num_keys(ms(v)) for c, v in t["prefill_ms"].items()},
        switch_s=sw / 1000.0,
    )


# ---------------------------------------------------------------- data
class Items:
    def __init__(self, npz_path):
        z = np.load(npz_path, allow_pickle=False)
        self.ids = [str(x) for x in z["ids"]]
        self.family = [str(x) for x in z["family"]]
        self.off = z["offsets"].astype(np.int64)
        self.prompt_len = z["prompt_len"].astype(np.int64)
        self.y_len = z["y_len"].astype(np.int64)
        self.stock_total_sec = z["stock_total_sec"].astype(np.float64) if "stock_total_sec" in z else None
        self.agree = {c: z[f"{c}_agree"].astype(bool) for c in ("stock3", "p1", "p2") if f"{c}_agree" in z}
        self.margin = {c: z[f"{c}_margin"].astype(np.float32) for c in ("stock3", "p1", "p2") if f"{c}_margin" in z}
        self.nonfinite = {k: int(np.asarray(z[k]).sum()) for k in z.files if "nonfinite" in k}
        assert len(self.off) == len(self.ids) + 1 and int(self.off[-1]) == len(next(iter(self.agree.values())))
        assert np.all(np.diff(self.off) == self.y_len)

    def __len__(self):
        return len(self.ids)

    def sl(self, i):
        return slice(int(self.off[i]), int(self.off[i + 1]))


# ---------------------------------------------------------------- policies (per item -> seconds, stats)
CAP = 3072  # max_new_tokens: the only output length a decoder knows in advance


def stock_serial(tm: Timing, P: int, T: int) -> tuple[float, int]:
    """Stock prefill (emits y_0) + one stock step per remaining token. Returns (seconds, forwards)."""
    return tm.prompt_pre("stock3", P) + sum(tm.step("stock3", P + t) for t in range(1, T)), T


def spec(tm: Timing, P: int, agree: np.ndarray, margin: np.ndarray, draft: str, kmax: int, tau: float | None):
    """Greedy speculative decoding on stock's trajectory. Returns (seconds, rounds, emitted after y_0, forwards).

    Conservative choices (Astra review): the draft always proposes the full block (capped only by the known
    max_new_tokens), never by the recorded output length; an adaptive stop counts only where the draft's margin is
    observable, i.e. while every earlier proposal in the block matched stock (after a mismatch the draft runs on its
    own prefix, whose margins the stock trace does not show, so the block is charged through kmax); a rejected round
    pays the cache crops of both caches."""
    T = len(agree)
    sec = tm.prompt_pre("stock3", P) + tm.prompt_pre(draft, P)  # both caches prefilled; stock emits y_0
    fwd = 2
    t, rounds, pending = 1, 0, 1  # pending: tokens the draft has not yet processed (y_0 at start)
    while t < T:
        ctx = P + t
        k, valid = 0, True
        while k < min(kmax, CAP - t):
            j = t + k
            sec += tm.pre(draft, pending, ctx + k) if k == 0 else tm.step(draft, ctx + k)
            fwd += 1
            k += 1
            if j < T:
                stop_here = tau is not None and valid and margin[j] < tau
                if not agree[j]:
                    valid = False
                if stop_here:
                    break
        a = 0
        while a < k and t + a < T and agree[t + a]:
            a += 1
        sec += 2 * tm.switch(draft) + tm.ver(k + 1, ctx)
        fwd += 1
        if a < k:  # rejection: the verifier drops k - a inputs, the draft its k - 1 - a unconfirmed inputs
            sec += tm.crop("verify", k - a, ctx + k + 1) + tm.crop(draft, max(0, k - 1 - a), ctx + k)
        emitted = min(a + 1, T - t)
        # the draft has ingested its proposals except the last one; it next ingests the stock token, plus (on full
        # acceptance) its own last proposal, which it emitted but never fed back
        pending = 2 if a == k else 1
        t += emitted
        rounds += 1
    return sec, rounds, T - 1, fwd


def gate(tm: Timing, P: int, agree_p2: np.ndarray, margin_p2: np.ndarray, tau: float):
    """Lossy margin-gated p2/stock mixing. Returns (seconds, escalations, misses, disagreements)."""
    T = len(agree_p2)
    sec = tm.prompt_pre("p2", P) + tm.prompt_pre("stock3", P)  # y_0 from stock prefill; p2 prefilled to stay in sync
    fwd = 2
    last_stock = 1  # stock cache covers positions < last_stock (prompt + y_0)
    esc = misses = dis = 0
    for t in range(1, T):
        ctx = P + t
        sec += tm.step("p2", ctx)  # p2 always computes its prediction (and ingests the previous token)
        fwd += 1
        if not agree_p2[t]:
            dis += 1
        if margin_p2[t] < tau:
            esc += 1
            n = t - last_stock + 1  # catch-up of tokens since stock's last update, ending with this position
            sec += 2 * tm.switch("p2") + tm.pre("stock3", n, P + last_stock)  # priced at the cache's start length
            fwd += 1
            last_stock = t + 1
        elif not agree_p2[t]:
            misses += 1  # after the first miss a real run leaves stock's path: the timing describes this trace only
    return sec, esc, misses, dis, fwd


# ---------------------------------------------------------------- bootstrap
def boot_matrix(strata: list[str], n_boot=N_BOOT, seed=SEED) -> np.ndarray:
    """[n_boot, n] item indices, resampled with replacement within each stratum (family)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for k, s in enumerate(strata):
        by[s].append(k)
    cols = [np.asarray(ks)[rng.integers(0, len(ks), size=(n_boot, len(ks)))] for ks in by.values()]
    return np.concatenate(cols, axis=1)


def bootstrap(cand: np.ndarray, base: np.ndarray, idx: np.ndarray):
    """cand [C, n], base [n] seconds. Per config: point savings, marginal 95% CI, and a simultaneous lower bound over
    all C configs (max-deviation bootstrap), which accounts for picking the best of many configurations."""
    point = 1 - cand.sum(1) / base.sum()
    bs = 1 - cand[:, idx].sum(2) / base[idx].sum(1)[None, :]  # [C, n_boot]
    lo, hi = np.quantile(bs, 0.025, axis=1), np.quantile(bs, 0.975, axis=1)
    q = np.quantile((point[:, None] - bs).max(0), 0.95)
    return point, lo, hi, point - q


# ---------------------------------------------------------------- driver
def configs(items: Items):
    cfgs = []
    for d in ("p1", "p2"):
        if d not in items.agree:
            continue
        for k in range(1, 9 if d == "p1" else 17):
            cfgs.append(("spec", d, k, None))
        for kmax in (8, 12, 16):
            for tau in (0.5, 1.0, 2.0, 3.0):
                cfgs.append(("aspec", d, kmax, tau))
    if "p2" in items.agree:
        for tau in (0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            cfgs.append(("gate", "p2", None, tau))
    return cfgs


HOST_GRID_MS = (0.0, 5.0, 10.0, 20.0)


def run(items: Items, tm: Timing, n_boot=N_BOOT, host_ms=10.0, expect_items=180):
    """host_ms: host overhead charged per forward (serial step, draft step, verify, catch-up) on BOTH sides; the GO
    decision uses this value. Savings are also reported over HOST_GRID_MS."""
    n = len(items)
    h = host_ms / 1000.0
    b = [stock_serial(tm, int(items.prompt_len[i]), int(items.y_len[i])) for i in range(n)]
    base_s, base_f = np.array([x[0] for x in b]), np.array([x[1] for x in b], float)
    rows, cand_s, cand_f = [], [], []
    for kind, d, k, tau in configs(items):
        secs, fwds, stat = [], [], defaultdict(float)
        for i in range(n):
            s, P = items.sl(i), int(items.prompt_len[i])
            if kind == "gate":
                sec, esc, miss, dis, f = gate(tm, P, items.agree["p2"][s], items.margin["p2"][s], tau)
                stat["escalated"] += esc
                stat["misses"] += miss
                stat["disagree"] += dis
                stat["items_zero_miss"] += miss == 0
            else:
                sec, rounds, emitted, f = spec(tm, P, items.agree[d][s], items.margin[d][s], d, k,
                                               tau if kind == "aspec" else None)  # fmt: skip
                stat["rounds"] += rounds
                stat["emitted"] += emitted
            stat["tokens"] += int(items.y_len[i]) - 1
            secs.append(sec)
            fwds.append(f)
        name = f"{kind}:{d}" + (f":K{k}" if k else "") + (f":tau{tau}" if tau is not None else "")
        row = {"config": name, "lossless": kind != "gate"}
        if kind == "gate":
            row |= {"escalation_rate": stat["escalated"] / stat["tokens"],
                    "recall_of_disagreements": 1 - stat["misses"] / max(1, stat["disagree"]),
                    "items_on_stock_path": int(stat["items_zero_miss"])}  # fmt: skip
        else:
            row |= {"emitted_per_round": stat["emitted"] / stat["rounds"]}
        rows.append(row)
        cand_s.append(secs)
        cand_f.append(fwds)
    cand_s, cand_f = np.array(cand_s), np.array(cand_f, float)
    idx = boot_matrix(items.family, n_boot)
    point, lo, hi, simlo = bootstrap(cand_s + h * cand_f, base_s + h * base_f, idx)
    fam = sorted(set(items.family))
    fmask = {f: np.array([x == f for x in items.family]) for f in fam}
    for c, row in enumerate(rows):
        row |= {"savings": float(point[c]), "ci95": [float(lo[c]), float(hi[c])], "sim_lower95": float(simlo[c]),
                "savings_by_host_ms": {str(g): float(1 - (cand_s[c] + g / 1000 * cand_f[c]).sum()
                                                     / (base_s + g / 1000 * base_f).sum()) for g in HOST_GRID_MS},
                "family_savings": {f: float(1 - (cand_s[c][m] + h * cand_f[c][m]).sum()
                                            / (base_s[m] + h * base_f[m]).sum()) for f, m in fmask.items()}}  # fmt: skip
    # GO only over lossless configs; simultaneous bound computed over every config (conservative)
    checks = {"items_complete": n == expect_items, "no_nonfinite": all(v == 0 for v in items.nonfinite.values()),
              "rollback_crop": tm.rollback_mode == "crop"}  # fmt: skip
    go = [r for r in rows if r["lossless"] and r["savings"] >= 0.25 and r["sim_lower95"] >= 0.20]
    verdict = "GO" if go and all(checks.values()) else ("NO-GO" if all(checks.values()) else "INVALID")
    rows.sort(key=lambda r: (not r["lossless"], -r["sim_lower95"]))
    agree = {c: float(np.mean(a)) for c, a in items.agree.items()}
    fam_agree = {c: {f: float(np.mean(np.concatenate([a[items.sl(i)] for i in range(n) if items.family[i] == f])))
                     for f in fam} for c, a in items.agree.items()}  # fmt: skip
    return {"n_items": n, "tokens": int(items.y_len.sum()), "agreement": agree, "agreement_by_family": fam_agree,
            "nonfinite": items.nonfinite, "rollback_mode": tm.rollback_mode, "checks": checks, "host_ms": host_ms,
            "stock_model_sec_mean": float((base_s + h * base_f).mean()), "gate_verdict": verdict,
            "gate_rule": ("lossless config with savings >= 25% and simultaneous (all-config, family-stratified) "
                          "bootstrap lower 95% >= 20%, at host_ms per forward; 180 items, no non-finite logits, "
                          "crop rollback. A GO selects a config for the live pilot, which decides."),
            "go_configs": [r["config"] for r in go], "configs": rows}  # fmt: skip


def markdown(r: dict, top: int = 12) -> str:
    L = [f"# Router v2 offline gate: {r['gate_verdict']}", "",
         f"{r['n_items']} cal items, {r['tokens']} stock tokens; host overhead {r['host_ms']} ms per forward; checks "
         f"{r['checks']}. Teacher-forced agreement with stock's token: "
         + ", ".join(f"{c} {v:.1%}" for c, v in r["agreement"].items()), "",
         "| Config | Savings | 95% CI | Simultaneous lower | Savings at host 0/5/10/20 ms | Emitted/round or escalation |",
         "|---|---|---|---|---|---|"]  # fmt: skip
    for x in [x for x in r["configs"] if x["lossless"]][:top] + [x for x in r["configs"] if not x["lossless"]]:
        extra = (f"{x['emitted_per_round']:.2f}/round" if x["lossless"] else
                 f"LOSSY: esc {x['escalation_rate']:.1%}, recall {x['recall_of_disagreements']:.1%}, "
                 f"{x['items_on_stock_path']}/{r['n_items']} on stock path")  # fmt: skip
        hs = "/".join(f"{v:.0%}" for v in x["savings_by_host_ms"].values())
        L.append(f"| {x['config']} | {x['savings']:.1%} | [{x['ci95'][0]:.1%}, {x['ci95'][1]:.1%}] | "
                 f"{x['sim_lower95']:.1%} | {hs} | {extra} |")  # fmt: skip
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--timings", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=N_BOOT)
    ap.add_argument("--host_ms", type=float, default=10.0)
    ap.add_argument("--expect_items", type=int, default=180)
    a = ap.parse_args(argv)
    r = run(Items(a.npz), load_timings(a.timings), n_boot=a.n_boot, host_ms=a.host_ms, expect_items=a.expect_items)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "spec_sim.json").write_text(json.dumps(r, indent=2) + "\n")
    (out / "spec_sim.md").write_text(markdown(r))
    print(markdown(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
