"""Router v4 draft retrain (research/elastic_loop/v4, BRIEF-v4-draft-retrain.md): the paired lookup simulator (v4 vs v3,
BOTH with lookup; the refactored pld_sim matches spec_sim's lookup-free policy), the pre-registered gate verdict, the
row builder (the partial freeze before filtering, OP1's checks on the frozen subset, exclusions by family x
correctness, the stratified sha256-ordered 1:1 verified draw, disjointness, one row schema, determinism), OP1's 768
path unchanged, the v4 config check (OP1's check reused + v4's own) and the jobs' order of checks.

The simulator tests need numpy only; everything reading a recipe needs pyyaml (OP1's recipe module)."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
V4 = REPO / "research" / "elastic_loop" / "v4"
RV2 = REPO / "research" / "elastic_loop" / "router_v2"
for _p in (RV2, REPO / "scripts" / "benchmarks", REPO):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pld_sim as PS  # noqa: E402
import spec_gate as SG  # noqa: E402
import spec_sim as S  # noqa: E402


@pytest.fixture(scope="module")
def v4mods():
    """The yaml-dependent v4 modules (OP1's recipe module reads recipe.yaml with pyyaml)."""
    pytest.importorskip("yaml")
    if str(V4) not in sys.path:
        sys.path.insert(0, str(V4))
    import build_rows  # noqa: PLC0415
    import gate_verdict  # noqa: PLC0415
    import mask_audit_v4  # noqa: PLC0415
    import to_train_rows  # noqa: PLC0415
    import v4_checks  # noqa: PLC0415
    import v4_common  # noqa: PLC0415

    import recipe as rc  # noqa: PLC0415

    return type("M", (), dict(B=build_rows, G=gate_verdict, A=mask_audit_v4, TR=to_train_rows, C=v4_checks,
                              V=v4_common, rc=rc))  # fmt: skip


# --- the simulator: a toy timing model and teacher-forced items ------------------------------------------------------


def toy_timing() -> S.Timing:
    decode = {"stock3": {0.0: 0.030, 4096.0: 0.036}, "p1": {0.0: 0.012, 4096.0: 0.014}, "p2": {0.0: 0.02, 4096.0: 0.022}}
    verify = {0.0: {1.0: 0.031, 16.0: 0.040}, 4096.0: {1.0: 0.037, 16.0: 0.048}}
    prefill = {c: {0.0: {64.0: 2 * decode[c][0.0]}, 4096.0: {64.0: 2.5 * decode[c][4096.0]}} for c in decode}
    return S.Timing(decode, verify, prefill, 0.002)


def toy_rows(n: int = 6, seed: int = 0) -> list[dict]:
    """Cal-like records: a prompt and a repetitive continuation (so lookup hits), families round-robin."""
    rng = np.random.default_rng(seed)
    fams = ("gsm8k", "math", "proc_easy")
    rows = []
    for i in range(n):
        base = rng.integers(10, 50, size=7).tolist()
        y = (base * 12)[: 60 + 5 * i] + rng.integers(50, 90, size=10).tolist()
        rows.append({"id": f"c{i}", "domain": fams[i % 3], "prompt_token_ids": rng.integers(1, 9, size=20 + i).tolist(),
                     "generated_token_ids": y, "total_sec": 1.0, "decode_sec": 0.9, "prefill_sec": 0.1,
                     "correct": True, "truncated": False})  # fmt: skip
    return rows


def tf_stats(y, agree, margin) -> dict:
    agree = np.asarray(agree, bool)
    return {"argmax": np.where(agree, np.asarray(y), -1).astype(np.int32), "margin": np.asarray(margin, np.float16),
            "entropy": np.zeros(len(y), np.float16), "agree": agree, "nonfinite_rows": 0}  # fmt: skip


def toy_npz(tmp_path, rows, agree_fn) -> tuple[PS.TF, dict]:
    """gate_tf.py's npz schema (spec_gate.build_npz with configs stock3 / p1 / p1acc), loaded by pld_sim.TF."""
    rng = np.random.default_rng(1)
    res = {c: [] for c in ("stock3", "p1", "p1acc")}
    for r in rows:
        y = r["generated_token_ids"]
        res["stock3"].append(tf_stats(y, np.ones(len(y)), np.full(len(y), 9.0)))
        for c in ("p1", "p1acc"):
            ag, mg = agree_fn(c, len(y), rng)
            res[c].append(tf_stats(y, ag, mg))
    path = tmp_path / "tf.npz"
    SG.write_npz(path, SG.build_npz(rows, res))
    return PS.TF(path), {r["id"]: r["prompt_token_ids"] for r in rows}


def same_draft(c, T, rng):
    r = np.random.default_rng(T)  # identical for p1 and p1acc
    return r.random(T) < 0.85, r.uniform(0, 8, T)


def test_tf_loads_every_config_of_the_gate_npz_including_p1acc(tmp_path):
    it, _ = toy_npz(tmp_path, toy_rows(), same_draft)
    assert set(it.agree) == {"stock3", "p1", "p1acc"} and set(it.margin) == set(it.agree)
    assert it.y.shape == (int(it.off[-1]),) and it.margin["p1acc"].dtype == np.float32


def test_lookup_free_rounds_equal_spec_sims_adaptive_policy():
    """With lookup off and no host overhead, simulate_item is spec_sim.spec (aspec:p1:12:3.0, live-validated v2)."""
    tm, rng = toy_timing(), np.random.default_rng(3)
    for T in (5, 40, 200):
        ag, mg = rng.random(T) < 0.8, rng.uniform(0, 6, T)
        prompt = list(range(1, 31))
        got, st = PS.simulate_item(tm, prompt, list(range(T)), ag, mg, use_pld=False, host=0.0)
        want = S.spec(tm, len(prompt), ag, mg, "p1", 12, 3.0)
        assert got == pytest.approx(want[0], rel=1e-12) and st["rounds"] == want[1] and st["pld_rounds"] == 0


def test_paired_adapters_identical_drafts_give_exactly_one(tmp_path):
    it, prompts = toy_npz(tmp_path, toy_rows(), same_draft)
    res = PS.paired_adapters(it, prompts, toy_timing(), "p1", "p1acc", n_boot=500)
    r = res["time_ratio"]
    assert r["ratio"] == 1.0 and r["lo95"] == 1.0 and r["hi95"] == 1.0
    assert res["rounds"]["p1"]["pld_rounds"] > 0  # lookup rounds happen on the repetitive toy continuations


def test_paired_adapters_runs_both_arms_with_v3_lookup(tmp_path, monkeypatch):
    """v4 vs v3 BOTH WITH LOOKUP (look2x15, K 12, tau 3.0), not lookup vs p1-only (pld_sim --paired)."""
    it, prompts = toy_npz(tmp_path, toy_rows(), same_draft)
    seen = []
    real = PS.simulate_item

    def spy(tm, prompt, y, ag, mg, **kw):
        seen.append((kw, ag))
        return real(tm, prompt, y, ag, mg, **kw)

    monkeypatch.setattr(PS, "simulate_item", spy)
    PS.paired_adapters(it, prompts, toy_timing(), "p1", "p1acc", n_boot=100)
    assert len(seen) == 4 * len(it)  # both arms under both after-mismatch bounds
    assert all(kw["use_pld"] is True and kw["min_n"] == 2 and kw["max_n"] == 4 and kw["L"] == 15
               and kw["kmax"] == 12 and kw["tau"] == 3.0 and kw["min_cont"] == 1 for kw, _ in seen)  # fmt: skip
    assert PS.V3 == {"min_n": 2, "max_n": 4, "L": 15, "kmax": 12, "tau": 3.0, "min_cont": 1}


def test_paired_adapters_uses_each_drafts_own_agreement_and_margin(tmp_path):
    def better(c, T, rng):
        r = np.random.default_rng(T)
        ag, mg = r.random(T) < 0.7, r.uniform(0, 8, T)
        return (np.ones(T, bool), np.full(T, 9.0)) if c == "p1acc" else (ag, mg)

    it, prompts = toy_npz(tmp_path, toy_rows(), better)
    res = PS.paired_adapters(it, prompts, toy_timing(), "p1", "p1acc", n_boot=500)
    r = res["time_ratio"]
    assert r["ratio"] < 1 and r["hi95"] < 1 and r["lo95"] <= r["ratio"] <= r["hi95"]
    assert res["savings_vs_stock"]["p1acc"] > res["savings_vs_stock"]["p1"]
    assert res["rounds"]["p1acc"]["draft_acc_per_round"] > res["rounds"]["p1"]["draft_acc_per_round"]
    worse = PS.paired_adapters(it, prompts, toy_timing(), "p1acc", "p1", n_boot=500)["time_ratio"]
    assert worse["ratio"] > 1 and worse["lo95"] > 1


def test_paired_ratio_is_paired_and_family_stratified():
    base = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    fams = ["a", "a", "b", "b", "c", "c"]
    r = PS.paired_ratio(0.9 * base, base, fams, n_boot=300, seed=7)
    assert r["ratio"] == pytest.approx(0.9) and r["lo95"] == pytest.approx(0.9) and r["hi95"] == pytest.approx(0.9)
    idx = S.boot_matrix(fams, 50, 7)  # every resample keeps each family's item count
    for row in idx:
        assert sorted(np.array(fams)[row].tolist()) == sorted(fams)
    assert set(r["by_family"]) == {"a", "b", "c"}


def test_a_prompt_length_other_than_the_npzs_is_refused(tmp_path):
    rows = toy_rows(3)
    it, prompts = toy_npz(tmp_path, rows, same_draft)
    prompts["c1"] = prompts["c1"][:-1]
    with pytest.raises(ValueError, match="prompt length"):
        PS.paired_adapters(it, prompts, toy_timing(), n_boot=10)


# --- the gate verdict ---------------------------------------------------------------------------------------------------


def test_the_preregistered_gate_values(v4mods):
    g, s = v4mods.V.RECIPE["gate"], v4mods.V.RECIPE["sim"]
    assert (g["min_agreement"], g["max_family_decline"], g["max_time_ratio"], g["ratio_upper_below"]) == (
        0.910, 0.010, 0.95, 1.0)  # fmt: skip
    assert (s["kmax"], s["tau"], s["lookup"]) == (12, 3.0, {"min_n": 2, "max_n": 4, "L": 15, "min_cont": 1})
    assert {**s["lookup"], "kmax": s["kmax"], "tau": s["tau"]} == PS.V3
    assert v4mods.V.sha256_file(REPO / s["timings"]) == s["timings_sha256"]


@pytest.mark.parametrize(
    ("agree", "deltas", "ratio", "hi", "verdict"),
    [
        (0.910, {"a": -0.010, "b": 0.02}, 0.95, 0.999, "GO"),  # every bar met exactly
        (0.9099, {"a": 0.0}, 0.90, 0.95, "NO-GO"),  # agreement below 91.0
        (0.93, {"a": -0.0101, "b": 0.03}, 0.90, 0.95, "NO-GO"),  # one family down more than 1 point
        (0.93, {"a": 0.0}, 0.9501, 0.97, "NO-GO"),  # ratio above 0.95
        (0.93, {"a": 0.0}, 0.94, 1.0, "NO-GO"),  # upper bound not below 1
    ],
)
def test_decide(v4mods, agree, deltas, ratio, hi, verdict):
    out = v4mods.G.decide(agree, deltas, ratio, hi)
    assert out["verdict"] == verdict
    assert set(out["checks"]) == {"agreement", "family_decline", "time_ratio"}


def _gate_inputs(tmp_path, monkeypatch, v4mods, agree_fn):
    rows = toy_rows(6)
    it, _ = toy_npz(tmp_path, rows, agree_fn)
    rec = tmp_path / "cal.jsonl"
    rec.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    tim = tmp_path / "timings.json"
    tim.write_text(json.dumps({"decode_ms": {"stock3": {"0": 30, "4096": 36}, "p1": {"0": 12, "4096": 14}},
                               "verify_ms": {"0": {"1": 31, "16": 40}, "4096": {"1": 37, "16": 48}},
                               "prefill_ms": {"stock3": {"0": {"64": 60}}, "p1": {"0": {"64": 24}}},
                               "switch_ms": 2}))  # fmt: skip
    monkeypatch.setitem(v4mods.V.RECIPE["data"], "cal_records_sha256", v4mods.V.sha256_file(rec))
    monkeypatch.setitem(v4mods.V.RECIPE["data"], "cal_records_n", len(rows))
    monkeypatch.setitem(v4mods.G.SIM, "timings_sha256", v4mods.V.sha256_file(tim))
    monkeypatch.setitem(v4mods.G.G, "n_boot", 200)
    return tmp_path / "tf.npz", rec, tim, rows


def test_gate_run_end_to_end_on_a_toy_npz(tmp_path, monkeypatch, v4mods):
    def better(c, T, rng):
        r = np.random.default_rng(T)
        return (np.ones(T, bool), np.full(T, 9.0)) if c == "p1acc" else (r.random(T) < 0.5, r.uniform(0, 8, T))

    npz, rec, tim, _ = _gate_inputs(tmp_path, monkeypatch, v4mods, better)
    doc = v4mods.G.run(str(npz), str(rec), str(tim))
    b = doc["simulation"]["time_ratio_bounds"]  # the verdict takes the worse after-mismatch bound
    assert set(b) == {"latest", "earliest"} and doc["checks"]["time_ratio"]["hi95"] == max(x["hi95"] for x in b.values())
    assert doc["verdict"] == "GO" and doc["agreement"]["p1acc"]["agree"] == 1.0
    assert set(doc["agreement"]["p1"]["by_family"]) == {"gsm8k", "math", "proc"}  # cal_records.family
    assert {"margin_mean", "confident_share", "agree_when_confident"} <= set(doc["agreement"]["p1acc"])
    assert doc["simulation"]["config"]["L"] == 15 and doc["simulation"]["time_ratio"]["hi95"] < 1


def test_gate_refuses_an_npz_whose_tokens_are_not_the_records(tmp_path, monkeypatch, v4mods):
    npz, rec, tim, rows = _gate_inputs(tmp_path, monkeypatch, v4mods, same_draft)
    rows[2]["generated_token_ids"] = rows[2]["generated_token_ids"][:-1] + [999]
    rec.write_bytes(b"".join(json.dumps(r).encode() + b"\n" for r in rows))
    monkeypatch.setitem(v4mods.V.RECIPE["data"], "cal_records_sha256", v4mods.V.sha256_file(rec))
    with pytest.raises(SystemExit, match="record's token ids"):
        v4mods.G.run(str(npz), str(rec), str(tim))
    monkeypatch.setitem(v4mods.V.RECIPE["data"], "cal_records_n", 180)
    with pytest.raises(SystemExit, match="not the 6 cal records|holds 6 items"):
        v4mods.G.run(str(npz), str(rec), str(tim))


# --- the row builder: a toy world -----------------------------------------------------------------------------------


def _items(n=8):
    out = []
    for i in range(n):
        g = i % 2 == 0
        out.append({"id": f"{'g' if g else 'proc'}-{i}", "domain": "gsm8k" if g else "proc", "answer": str(i),
                    "prompt": f"prompt {i}", "source": "x", "op1_family": "gsm8k" if g else "proc_easy"})  # fmt: skip
    return out


def _attempt(rc, item, *, gen=3, round_trip=True, correct=True, job="4242") -> dict:
    return {"arm": rc.RECIPE["rollout"]["arm"], "model": "p1anneal", "passes": 1, "id": item["id"],
            "domain": item["domain"], "source": "x", "gold": item["answer"], "correct": correct, "parse_ok": True,
            "truncated": False, "natural_transition": True, "round_trip_ok": round_trip,
            "reasoning_content": "think", "content": "answer", "thinking_tokens": 2, "answer_tokens": 1,
            "total_tokens": gen, "rendered_tokens": 40, "prompt_token_ids": [1, 2, 3, int(item["id"].split("-")[1])],
            "generated_token_ids": [5] * gen, "batch_size": 1, "effort": "high",
            "teacher_id": {"adapter_sha256": rc.RECIPE["training"]["parent_adapter_sha256"], "max_new_tokens": 1024},
            "job_id": job}  # fmt: skip


def _trace(i, domain, **over) -> dict:
    v = {"id": f"t-{domain}-{i}", "domain": domain, "source": "s",
         "messages": [{"role": "user", "content": f"q {domain} {i}"},
                      {"role": "assistant", "reasoning_content": "r", "content": "c"}],
         "teacher": {"model": "mini", "passes": 3}, "thinking_tokens": 3, "answer_tokens": 2, "total_tokens": 5,
         "reasoning_effort": "high"}  # fmt: skip
    v.update(over)
    return v


@pytest.fixture()
def world(tmp_path, monkeypatch, v4mods):
    rc, B = v4mods.rc, v4mods.B
    from competition import elastic_router as ER  # noqa: PLC0415

    items = _items()
    sets = tmp_path / "sets"
    sets.mkdir()
    rblob = rc.jsonl_bytes(items)
    (sets / "op1_R_768.jsonl").write_bytes(rblob)
    pins = [{"id": it["id"], "rendered_prompt_sha256": ER.prompt_ids_digest([1, 2, 3, int(it["id"].split("-")[1])])}
            for it in items]  # fmt: skip
    mblob = json.dumps({"sets": {"R": {"file": "op1_R_768.jsonl", "sha256": rc.sha256_bytes(rblob), "items": pins,
                                       "n": len(items), "ids": [it["id"] for it in items]}}}).encode()  # fmt: skip
    (sets / "manifest.json").write_bytes(mblob)
    roll = tmp_path / "rollouts"
    roll.mkdir()
    att = [_attempt(rc, items[0]), _attempt(rc, items[1], correct=False), _attempt(rc, items[2]),
           _attempt(rc, items[3]), _attempt(rc, items[4], gen=1024, correct=False),  # capped
           _attempt(rc, items[5], round_trip=False)]  # malformed  # fmt: skip
    (roll / "attempts_op1R.jsonl").write_bytes(rc.jsonl_bytes(att))
    (roll / "config_op1R.4242.json").write_text(json.dumps({"job_id": "4242", "batch_size_effective": 1,
                                                            "batch_parity": None}))  # fmt: skip
    traces = ([_trace(i, "crux") for i in range(5)] + [_trace(i, "math") for i in range(4)]
              + [_trace(i, "gen_chat") for i in range(3)]
              + [_trace(9, "math", total_tokens=1024), _trace(8, "crux", messages=[{"role": "user", "content": "x"}])])
    vpath = tmp_path / "verified.jsonl"
    vpath.write_bytes(rc.jsonl_bytes(traces))
    cal = [{"id": f"cal-{i}", "domain": "math", "prompt_token_ids": [9, 9, i], "generated_token_ids": [1]}
           for i in range(3)]  # fmt: skip
    cpath = tmp_path / "cal.jsonl"
    cpath.write_bytes(rc.jsonl_bytes(cal))
    D = B.D
    for k, v in {"sets_manifest_sha256": rc.sha256_bytes(mblob), "attempts_n": 6,
                 "attempts_sha256": rc.sha256_file(roll / "attempts_op1R.jsonl"),
                 "verified_traces_sha256": rc.sha256_file(vpath), "cal_records_sha256": rc.sha256_file(cpath),
                 "cal_records_n": 3,
                 "rollout_job_configs_sha256": {"4242": rc.sha256_file(roll / "config_op1R.4242.json")}}.items():  # fmt: skip
        monkeypatch.setitem(D, k, v)
    out = tmp_path / "rows"
    common = ["--sets", str(sets), "--attempts", str(roll / "attempts_op1R.jsonl")]
    return {"items": items, "att": att, "traces": traces, "cal": cal, "sets": sets, "roll": roll, "vpath": vpath,
            "cpath": cpath, "out": out, "common": common}  # fmt: skip


def _freeze_and_build(B, w, capsys):
    B.main(["freeze", *w["common"], "--out", str(w["out"])])
    sha = re.search(r"EXPECTED_V4_PARTIAL_SHA256=(\w+)", capsys.readouterr().out).group(1)
    args = [*w["common"], "--partial", str(w["out"] / B.D["partial_file"]), "--expected_partial_sha", sha,
            "--verified", str(w["vpath"]), "--cal", str(w["cpath"])]  # fmt: skip
    doc = B.main(["build", *args, "--out", str(w["out"])])
    return sha, args, doc


def test_build_end_to_end(world, v4mods, capsys):
    B, rc = v4mods.B, v4mods.rc
    sha, args, doc = _freeze_and_build(B, world, capsys)
    partial = json.loads((world["out"] / B.D["partial_file"]).read_bytes())
    assert partial["n"] == 6 and partial["of_r"] == 8 and partial["ids"] == sorted(a["id"] for a in world["att"])
    rows = rc.read_jsonl(world["out"] / B.D["rows_file"])
    r = doc["rollouts"]
    assert r["attempts"] == 6 and r["eligible_rows"] == 4
    assert r["excluded_by_family_correctness_reason"] == {"gsm8k|wrong|capped": 1,
                                                          "proc_easy|correct|malformed_round_trip": 1}  # fmt: skip
    assert r["kept_by_family_correctness"] == {"gsm8k|correct": 2, "proc_easy|correct": 1, "proc_easy|wrong": 1}
    v = doc["verified"]
    assert v["pool"] == 14 and v["eligible"] == 12 and v["drawn"] == 4
    assert v["excluded_by_family_correctness_reason"] == {"crux|verified|malformed": 1, "math|verified|capped": 1}
    assert v["allocation_by_domain"] == {"crux": 2, "gen_chat": 1, "math": 1}  # 5:3:4 of 12 -> 1.67 / 1.0 / 1.33
    src = [x["v4_source"] for x in rows]
    assert src.count("op1_rollout") == src.count("verified_trace") == 4  # 1:1
    assert len({tuple(sorted(x)) for x in rows}) == 1  # one schema
    assert len({x["id"] for x in rows}) == len(rows)
    picked = [x["id"] for x in rows if x["v4_source"] == "verified_trace" and x["domain"] == "crux"]
    pool = sorted((t["id"] for t in world["traces"] if t["domain"] == "crux" and "messages" in t
                   and len(t["messages"]) == 2), key=lambda i: hashlib.sha256(i.encode()).hexdigest())  # fmt: skip
    assert picked == pool[:2]  # ascending sha256(id) within the stratum
    assert all(x["messages"][1]["content"] == "answer" for x in rows if x["v4_source"] == "op1_rollout")  # never gold
    assert doc["tokens"]["by_source"] == {"op1_rollout": {"rows": 4, "tokens": 12},
                                          "verified_trace": {"rows": 4, "tokens": 20}}  # fmt: skip
    assert doc["cal_coverage"]["uncovered"] == ["bfcl", "ifeval", "mmlu_pro"]
    assert doc["rows_sha256"] == rc.sha256_file(world["out"] / B.D["rows_file"])
    # verify: the same bytes rebuilt (determinism); another pin refused
    B.main(["verify", *args, "--expected_rows_sha", doc["rows_sha256"]])
    with pytest.raises(SystemExit, match="not the pinned"):
        B.main(["verify", *args, "--expected_rows_sha", "0" * 64])


def test_the_freeze_comes_first_and_binds_the_journal(world, v4mods, capsys):
    B, rc = v4mods.B, v4mods.rc
    sha, args, _ = _freeze_and_build(B, world, capsys)
    # a journal changed after the freeze (one attempt edited, journal pin moved with it) is refused
    att = copy.deepcopy(world["att"])
    att[0]["correct"] = False
    path = world["roll"] / "attempts_op1R.jsonl"
    path.chmod(0o644)
    path.write_bytes(rc.jsonl_bytes(att))
    B.D["attempts_sha256"] = rc.sha256_file(path)
    with pytest.raises(SystemExit, match="frozen partial rollout"):
        B.main(["verify", *args, "--expected_rows_sha", "0" * 64])
    with pytest.raises(SystemExit, match="pinned partial manifest"):
        B.main(["verify", *args[:-6], "--expected_partial_sha", "1" * 64, *args[-4:], "--expected_rows_sha", "0" * 64])


def test_freeze_refuses_repeated_foreign_or_other_arm_attempts(v4mods, tmp_path):
    TR, rc = v4mods.TR, v4mods.rc
    items = _items()
    base = [_attempt(rc, it) for it in items[:3]]
    for bad in (base + [base[0]], base + [{**base[0], "id": "nope"}], base[:2] + [{**base[2], "arm": "mini:3"}], []):
        p = tmp_path / "attempts_x.jsonl"
        p.write_bytes(rc.jsonl_bytes(bad))
        with pytest.raises(SystemExit, match="no partial rollout"):
            TR.freeze_partial(p, items, "s", rc.RECIPE["rollout"]["arm"])


def test_op1_768_path_is_unchanged_a_partial_journal_needs_the_frozen_ids(v4mods):
    TR, rc = v4mods.TR, v4mods.rc
    from competition import elastic_router as ER  # noqa: PLC0415

    items = _items()
    pins = {it["id"]: {"rendered_prompt_sha256": ER.prompt_ids_digest([1, 2, 3, int(it["id"].split("-")[1])])}
            for it in items}  # fmt: skip
    att = [_attempt(rc, it) for it in items[:5]]
    arm, parent = rc.RECIPE["rollout"]["arm"], rc.RECIPE["training"]["parent_adapter_sha256"]
    with pytest.raises(SystemExit, match="3 R items without an attempt"):
        TR.check_attempts(att, items, pins, arm, parent)  # the default (OP1) path: every R item
    got = TR.check_attempts(att, items, pins, arm, parent, ids={a["id"] for a in att})
    assert sorted(got) == sorted(a["id"] for a in att)
    with pytest.raises(SystemExit, match="outside R"):
        TR.check_attempts(att, items, pins, arm, parent, ids={"zzz"})
    with pytest.raises(SystemExit, match="1 R items without an attempt"):
        TR.check_attempts(att[:4], items, pins, arm, parent, ids={a["id"] for a in att})


def test_sources_must_be_disjoint(world, v4mods, capsys, monkeypatch):
    B, rc = v4mods.B, v4mods.rc
    traces = world["traces"] + [_trace(0, "gsm8k", id=world["items"][0]["id"])]  # a rollout id in the verified pool
    world["vpath"].write_bytes(rc.jsonl_bytes(traces))
    monkeypatch.setitem(B.D, "verified_traces_sha256", rc.sha256_file(world["vpath"]))
    with pytest.raises(SystemExit, match="not disjoint"):
        _freeze_and_build(B, world, capsys)


def test_allocation_is_proportional_and_deterministic(v4mods):
    B = v4mods.B
    sizes = {"math": 293, "gsm8k": 268, "proc": 253, "crux": 181, "gen_knowledge": 83, "gen_chat": 67, "gen_if": 51,
             "gen_safety": 27, "gen_structured": 14}  # the s4p_p1 pool's domains
    q = B.allocate(sizes, 472)
    assert sum(q.values()) == 472 and all(abs(q[s] - 472 * k / 1237) < 1 for s, k in sizes.items())
    assert q == B.allocate(dict(reversed(list(sizes.items()))), 472)
    with pytest.raises(SystemExit):
        B.allocate({"a": 2}, 3)


def test_verified_structural_exclusions(v4mods):
    B = v4mods.B
    assert B.verified_reasons(_trace(0, "math")) == []
    assert B.verified_reasons(_trace(0, "math", total_tokens=1024)) == ["capped"]
    assert B.verified_reasons(_trace(0, "math", total_tokens=1023)) == []
    assert B.verified_reasons(_trace(0, "math", reasoning_effort="low")) == ["malformed"]
    assert B.verified_reasons(_trace(0, "math", teacher={"model": "p1", "passes": 1})) == ["malformed"]
    bad = _trace(0, "math")
    bad["messages"][1]["content"] = " "
    assert B.verified_reasons(bad) == ["malformed"]
    assert B.verified_reasons(_trace(0, "math", answer_tokens=0)) == ["empty_span"]
    with pytest.raises(SystemExit, match="repeat"):
        B.verified_pool([_trace(0, "math"), _trace(0, "math")])


def test_private_outputs_never_land_in_the_repository(v4mods, tmp_path):
    V = v4mods.V
    with pytest.raises(SystemExit, match="inside the repository"):
        V.write_once(REPO / "research" / "elastic_loop" / "v4" / "rows.jsonl", b"x")
    assert V.write_once(tmp_path / "a" / "x.json", b"1") is True
    assert V.write_once(tmp_path / "a" / "x.json", b"1") is False
    with pytest.raises(SystemExit, match="never rewritten"):
        V.write_once(tmp_path / "a" / "x.json", b"2")


REAL = Path.home() / "elastic-loop-data/v4"


@pytest.mark.skipif(not (REAL / "rows" / "v4_rows_manifest.json").is_file(), reason="private v4 data not here")
def test_the_real_rows_manifest_counts(v4mods):
    """The built private rows (counts only, no text): 472 eligible rollouts + 472 verified, 1:1."""
    d = json.loads((REAL / "rows" / "v4_rows_manifest.json").read_bytes())
    assert d["rows"] == 944 and d["rollouts"]["eligible_rows"] == 472 and d["verified"]["drawn"] == 472
    assert d["rows_sha256"] == v4mods.V.sha256_file(REAL / "rows" / "v4_train_rows.jsonl")
    assert not any(d["disjointness"].values())


# --- the config check ---------------------------------------------------------------------------------------------------


def test_v4_config_passes_op1s_check_and_v4s(v4mods):
    C, V = v4mods.C, v4mods.V
    got = C.train_config(REPO / V.RECIPE["training"]["config"])
    assert got["distill_alpha"] == 1.0 and got["apply_hard_labels"] is False and got["learning_rate"] == 3e-5
    assert got["lora_r"] == 64 and got["lora_alpha"] == 128 and got["seed"] == 42 and got["test_size"] == 0.03
    assert got["gradient_accumulation_steps"] * got["per_device_train_batch_size"] == 8


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("distill_alpha", 0.5, "anneal recipe|fixed loss"),  # OP1's own check (alpha 1.0)
        ("lora_r", 32, "anneal recipe|fixed loss"),
        ("output_dir", "/home/x/checkpoints/op1-pass1-r64-onpolicy", "not a v4 dir"),
        ("dataset", ["/inputs/op1_train_rows.jsonl"], "not the v4 rows"),
        ("logging_steps", 5, "anneal recipe|OP1's config"),
    ],
)
def test_v4_config_check_refuses(v4mods, tmp_path, key, value, match):
    import yaml  # noqa: PLC0415

    C, V = v4mods.C, v4mods.V
    doc = yaml.safe_load((REPO / V.RECIPE["training"]["config"]).read_text())
    doc[key] = value
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(doc))
    with pytest.raises(SystemExit, match=match):
        C.train_config(p)


def test_private_config_sets_only_dataset_and_a_fresh_output_dir(v4mods, tmp_path):
    import yaml  # noqa: PLC0415

    C, V = v4mods.C, v4mods.V
    cfg = REPO / V.RECIPE["training"]["config"]
    rows = tmp_path / "v4_train_rows.jsonl"
    rows.write_text("{}\n")
    ck = tmp_path / V.RECIPE["training"]["output_dir_name"]
    C.private_config(cfg, rows, ck, tmp_path / "train_config.yaml")
    got, want = yaml.safe_load((tmp_path / "train_config.yaml").read_text()), yaml.safe_load(cfg.read_text())
    assert {k for k in got if got[k] != want.get(k)} == {"dataset", "output_dir"}
    ck.mkdir()
    with pytest.raises(SystemExit, match="FRESH"):
        C.private_config(cfg, rows, ck, tmp_path / "other.yaml")
    with pytest.raises(SystemExit, match="named"):
        C.private_config(cfg, rows, tmp_path / "op1-x", tmp_path / "other2.yaml")


def test_recipe_v4_is_op1s_training_and_the_v3_draft(v4mods):
    V, rc = v4mods.V, v4mods.rc
    t, o = V.RECIPE["training"], rc.RECIPE["training"]
    assert t["parent_adapter_sha256"] == o["parent_adapter_sha256"] == SG.ADAPTER_PINS["p1"]["adapter_model.safetensors"]
    assert t["parent_adapter_config_sha256"] == o["parent_adapter_config_sha256"] == SG.ADAPTER_PINS["p1"][
        "adapter_config.json"]  # fmt: skip
    assert t["op1_config"] == o["config"] and V.RECIPE["mini"] == rc.RECIPE["mini"]
    assert o["overrides"] == {"distill_alpha": 1.0, "apply_hard_labels": False, "learning_rate": 3e-5,
                              "num_train_epochs": 1.0}  # fmt: skip
    assert V.RECIPE["data"]["verified_traces_sha256"] == rc.RECIPE["sources"]["training_sha256"]["s4p_p1"]
    assert V.RECIPE["data"]["mix"]["ratio"] == 1.0 and t["output_dir_name"] != Path(o["parent_checkpoint"]).name


def test_tree_digest_is_order_free_and_sees_every_byte(v4mods, tmp_path):
    C = v4mods.C
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x.py").write_text("1")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref")
    d1 = C.tree_digest(tmp_path)
    (tmp_path / ".git" / "HEAD").write_text("other")  # .git is not part of the tree
    assert C.tree_digest(tmp_path) == d1 and d1["files"] == 1
    (tmp_path / "a" / "x.py").write_text("2")
    assert C.tree_digest(tmp_path) != d1


def test_mask_audit_sums_supervised_tokens_by_source_and_family(v4mods):
    def fake_check(rows, collator, tokenizer, **kw):
        return {"rows": [{"row": i, "tokens": 10, "supervised": 4 + i} for i in range(len(rows))], "reasoning_rows": 3}

    rows = [{"v4_source": "op1_rollout", "v4_family": "gsm8k"}, {"v4_source": "op1_rollout", "v4_family": "gsm8k"},
            {"input_ids": [1]}]  # fmt: skip
    rep = v4mods.A.with_sources(fake_check)(rows, None, None, min_reasoning_rows=3)
    assert rep["v4_supervised_by_source_family"] == {"?|?": {"rows": 1, "supervised": 6, "tokens": 10},
                                                     "op1_rollout|gsm8k": {"rows": 2, "supervised": 9, "tokens": 20}}  # fmt: skip


# --- the jobs ---------------------------------------------------------------------------------------------------------


def _order(text: str, *needles: str) -> list[int]:
    """Positions of ``needles`` in the job's CODE (comment lines dropped: the header names every step first)."""
    text = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    pos = [text.find(n) for n in needles]
    assert all(p >= 0 for p in pos), [n for n, p in zip(needles, pos) if p < 0]
    return pos


def test_train_job_checks_everything_before_training():
    job = (V4 / "job_train.sh").read_text()
    pos = _order(job, "tree-digest", "nvidia-smi -L", '"$CHK" snapshot', 'pin "$IN/op1/sets/manifest.json"',
                 "build_rows.py verify", "copy-parent", "train-config", "mask_audit_v4.py",
                 "inkling2_pass_distill.py", "Teacher parity after step 1", "final-record")  # fmt: skip
    assert pos == sorted(pos)
    assert "--verify_teacher_parity=true" in job and "--init_adapter_from=" in job and "--mini_tokenizer" in job
    assert "set -euo pipefail" in job and "halo:hopper-1.3.0@sha256:aaeab65bf047" in job
    assert "op1" not in re.sub(r"op1/|op1R|OP1|op1_R|config_op1R|attempts_op1R", "", job)  # writes no OP1 output


def test_gate_job_runs_teacher_forcing_then_the_verdict():
    job = (V4 / "job_gate.sh").read_text()
    pos = _order(job, "tree-digest", "verify-file", "final_adapter.json", "gate_tf.py", "gate_verdict.py")
    assert pos == sorted(pos) and "set -euo pipefail" in job


def test_gate_refuses_nonfinite_margins(tmp_path, monkeypatch, v4mods):
    def nan_margins(c, T, rng):
        m = np.full(T, 9.0)
        if c == "p1acc":
            m[0] = np.nan
        return np.ones(T, bool), m

    npz, rec, tim, _ = _gate_inputs(tmp_path, monkeypatch, v4mods, nan_margins)
    with pytest.raises(SystemExit, match="non-finite"):
        v4mods.G.run(str(npz), str(rec), str(tim))


def test_lora_only_check(tmp_path, v4mods):
    import struct  # noqa: PLC0415

    def write(d, cfg, keys):
        d.mkdir()
        hdr = json.dumps({k: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]} for k in keys}).encode()
        (d / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + bytes(4))
        (d / "adapter_config.json").write_text(json.dumps(cfg))

    write(tmp_path / "ok", {"r": 64, "bias": "none"}, ["m.q_proj.lora_A.weight"])
    v4mods.C.lora_only(tmp_path / "ok")
    write(tmp_path / "mts", {"r": 64, "modules_to_save": ["lm_head"]}, ["m.q_proj.lora_A.weight"])
    write(tmp_path / "head", {"r": 64}, ["m.q_proj.lora_A.weight", "lm_head.weight"])
    for bad in ("mts", "head"):
        with pytest.raises(SystemExit):
            v4mods.C.lora_only(tmp_path / bad)
