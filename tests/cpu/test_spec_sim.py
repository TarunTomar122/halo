"""CPU tests for research/elastic_loop/router_v2/spec_sim.py (synthetic data only)."""

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("spec_sim", ROOT / "research/elastic_loop/router_v2/spec_sim.py")
sim = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sim)


def flat_timing(stock=1.0, p1=0.4, p2=0.7, verify=1.0, switch=0.0):
    ctx = {0.0: None, 4000.0: None}
    dec = {c: {k: v for k in ctx} for c, v in (("stock3", stock), ("p1", p1), ("p2", p2))}
    ver = {k: {1.0: verify, 16.0: verify} for k in ctx}
    pre = {c: {k: {2.0: v, 64.0: v} for k in ctx} for c, v in (("stock3", stock), ("p1", p1), ("p2", p2))}
    return sim.Timing(dec, ver, pre, switch)


def make_npz(tmp_path, agree_p1, agree_p2, margin_p2=None, prompt_len=10, family="gsm8k"):
    T = len(agree_p1)
    m2 = np.full(T, 5.0, np.float32) if margin_p2 is None else np.asarray(margin_p2, np.float32)
    z = dict(ids=np.array(["a"]), family=np.array([family]), offsets=np.array([0, T]), prompt_len=np.array([prompt_len]),
             y_len=np.array([T]), stock_total_sec=np.array([1.0]),
             stock3_agree=np.ones(T, bool), stock3_margin=np.full(T, 5.0, np.float16),
             p1_agree=np.asarray(agree_p1, bool), p1_margin=np.full(T, 5.0, np.float16),
             p2_agree=np.asarray(agree_p2, bool), p2_margin=m2.astype(np.float16))
    p = tmp_path / "tf.npz"
    np.savez(p, **z)
    return sim.Items(p)


@pytest.mark.parametrize("K", [1, 3, 4, 7])
def test_all_agree_emits_k_plus_one(tmp_path, K):
    T = 101
    it = make_npz(tmp_path, np.ones(T), np.ones(T))
    sec, rounds, emitted, _ = sim.spec(flat_timing(), 10, it.agree["p1"], it.margin["p1"], "p1", K, None)
    assert emitted == T - 1
    assert rounds == math.ceil((T - 1) / (K + 1))


def test_never_agree_emits_one_per_round(tmp_path):
    T = 50
    it = make_npz(tmp_path, np.zeros(T), np.zeros(T))
    sec, rounds, emitted, _ = sim.spec(flat_timing(), 10, it.agree["p1"], it.margin["p1"], "p1", 4, None)
    assert rounds == T - 1
    # each round: 4 draft steps (0.4) + verify (1.0) -> slower than stock (1.0/token)
    assert sec > sim.stock_serial(flat_timing(), 10, T)[0]


def test_spec_faster_than_stock_when_agreement_high(tmp_path):
    T = 400
    it = make_npz(tmp_path, np.ones(T), np.ones(T))
    tm = flat_timing()
    s, _, _, _ = sim.spec(tm, 10, it.agree["p1"], it.margin["p1"], "p1", 4, None)
    base = sim.stock_serial(tm, 10, T)[0]
    # per round: catch-up (pending 2 -> prefill cost 0.4) + 3 steps (1.2) + verify 1.0 = 2.6 for 5 tokens vs 5.0
    assert 0.45 < 1 - s / base < 0.53


def test_adaptive_block_stops_at_low_margin(tmp_path):
    T = 31
    it = make_npz(tmp_path, np.ones(T), np.ones(T))
    margin = np.full(T, 5.0, np.float32)
    margin[3] = 0.0  # proposal at position 3 is unsure -> first block covers positions 1..3
    _, rounds, _, _ = sim.spec(flat_timing(), 10, it.agree["p1"], margin, "p1", 16, 1.0)
    _, rounds_fixed, _, _ = sim.spec(flat_timing(), 10, it.agree["p1"], it.margin["p1"], "p1", 16, None)
    assert rounds == rounds_fixed + 1


def test_gate_recall_extremes(tmp_path):
    T = 60
    agree = np.ones(T, bool)
    agree[[5, 17, 40]] = False
    margin = np.full(T, 5.0)
    margin[[5, 17]] = 0.05  # two of the three disagreements are low-margin
    it = make_npz(tmp_path, np.ones(T), agree, margin)
    tm = flat_timing()
    _, esc, miss, dis, _ = sim.gate(tm, 10, it.agree["p2"], it.margin["p2"], 0.1)
    assert (esc, miss, dis) == (2, 1, 3)
    _, esc, miss, _, _ = sim.gate(tm, 10, it.agree["p2"], it.margin["p2"], 1e9)
    assert esc == T - 1 and miss == 0
    _, esc, miss, _, _ = sim.gate(tm, 10, it.agree["p2"], it.margin["p2"], -1e9)
    assert esc == 0 and miss == 3


def test_run_and_load_timings(tmp_path):
    T = 200
    it = make_npz(tmp_path, np.ones(T), np.ones(T))
    t = {"decode_ms": {"stock3": {"256": 120, "3000": 130}, "p1": {"256": 50, "3000": 55}, "p2": {"256": 90, "3000": 95}},
         "verify_ms": {"256": {"1": 120, "5": 126, "16": 140}, "3000": {"1": 130, "5": 136, "16": 150}},
         "prefill_ms": {c: {"256": {"4": 100, "64": 150}, "3000": {"4": 110, "64": 160}} for c in ("stock3", "p1", "p2")},
         "switch_ms": {"to_stock": 1.0, "to_draft": 1.0}}
    p = tmp_path / "t.json"
    p.write_text(json.dumps(t))
    tm = sim.load_timings(p)
    assert abs(tm.step("stock3", 1628) - 0.125) < 1e-9
    r = sim.run(it, tm, n_boot=200, expect_items=1)
    assert r["gate_verdict"] in ("GO", "NO-GO") and r["configs"]
    best = max(x["savings"] for x in r["configs"] if x["lossless"])
    assert best > 0.25  # perfect agreement must clear the bar


def test_load_spec_gate_schema(tmp_path):
    m = lambda v: {"median_s": v, "samples_s": [v]}  # noqa: E731
    C = {}
    for L, base in (("256", 0.12), ("3000", 0.13)):
        C[L] = {}
        for c, f in (("stock3", 1.0), ("p2", 0.7), ("p1", 0.4)):
            C[L][c] = {"decode_step": m(base * f), "prefill_ctx_s": m(0.3 * f),
                       "catchup": {"4": m(base * f), "64": m(base * f * 1.3)}}
        C[L]["stock3"]["verify"] = {"1": m(base), "5": m(base * 1.02), "16": m(base * 1.15)}
    t = {"contexts": C, "bank_switch": {k: m(0.001) for k in ("3->1", "1->3", "3->2", "2->3", "2->1", "1->2")}}
    p = tmp_path / "timings.json"
    p.write_text(json.dumps(t))
    tm = sim.load_timings(p)
    assert abs(tm.step("p1", 256) - 0.048) < 1e-9 and abs(tm.ver(5, 256) - 0.1224) < 1e-9
    assert tm.switch("p1") == 0.001 and abs(tm.prompt_pre("stock3", 100) - 0.3) < 1e-9
    it = make_npz(tmp_path, np.ones(300), np.ones(300))
    r = sim.run(it, tm, n_boot=100, expect_items=1)
    assert r["configs"][0]["savings"] > 0.3


def test_adaptive_stop_after_mismatch_is_not_observable(tmp_path):
    T = 40
    agree = np.ones(T, bool)
    agree[2] = False  # proposal 2 is wrong: margins after it are on the draft's own prefix
    margin = np.full(T, 5.0, np.float32)
    margin[4] = 0.0
    it = make_npz(tmp_path, agree, np.ones(T))
    tm = flat_timing()
    s_obs, _, _, f_obs = sim.spec(tm, 10, it.agree["p1"], margin, "p1", 8, 1.0)
    margin2 = margin.copy()
    margin2[4], margin2[1] = 5.0, 0.0  # low margin BEFORE the mismatch: observable, so the block stops early
    s_early, _, _, f_early = sim.spec(tm, 10, it.agree["p1"], margin2, "p1", 8, 1.0)
    assert f_early < f_obs


def test_rejection_pays_crop(tmp_path):
    T = 30
    it = make_npz(tmp_path, np.zeros(T), np.ones(T))
    tm = flat_timing()
    s0, *_ = sim.spec(tm, 10, it.agree["p1"], it.margin["p1"], "p1", 4, None)
    tm.rb_verify = {0.0: {1.0: 0.05, 16.0: 0.05}, 4000.0: {1.0: 0.05, 16.0: 0.05}}
    s1, *_ = sim.spec(tm, 10, it.agree["p1"], it.margin["p1"], "p1", 4, None)
    assert abs((s1 - s0) - 0.05 * (T - 1)) < 1e-6


def test_go_requires_complete_items(tmp_path):
    it = make_npz(tmp_path, np.ones(300), np.ones(300))
    r = sim.run(it, flat_timing(), n_boot=100, expect_items=180)
    assert r["gate_verdict"] == "INVALID" and not r["checks"]["items_complete"]
