"""skip_bridge_eval.py's arm parsing and analyze_skip_bridge.py's paired analysis / declared verdict (no model)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LT = ROOT / "research" / "elastic_loop" / "loopthink"
for _p in (LT, LT.parent / "router_v2", ROOT / "scripts" / "benchmarks", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import analyze_skip_bridge as AN  # noqa: E402
import skip_bridge_eval as SE  # noqa: E402


def test_parse_arms():
    arms = SE.parse_arms(SE.DEFAULT_ARMS)
    assert [(n, k) for n, k, _ in arms] == [("mini:3", "stock"), ("skippld:1.96:look2x15", "skip"),
                                            ("skippld_bridge:1.96:look2x15", "bridge")]  # fmt: skip
    assert arms[2][2].draft == "p1" and arms[2][2].T == 1.96
    for bad in ("skippld:1.96", "mini:3,mini:3", "mini:3,skippldp1acc:1.0", "mini:3,foo"):
        with pytest.raises(SystemExit):
            SE.parse_arms(bad)
    assert SE.rotate(["a", "b", "c"], 4) == ["b", "c", "a"]


def _row(set_, iid, arm, correct, sec, tok=100, **kw):
    return {"set": set_, "id": iid, "arm": arm, "correct": correct, "total_sec": sec, "total_tokens": tok,
            "stop_reason": "eos", "nonfinite": 0, **kw}  # fmt: skip


def _journal(tmp_path, rows, name="j"):
    d = tmp_path / name
    d.mkdir()
    (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    items = sorted({(r["set"], r["id"]) for r in rows})
    (d / "items.jsonl").write_text("".join(json.dumps({"set": s, "id": i}) + "\n" for s, i in items))
    return str(d)


def test_analysis_paired_mcnemar_and_verdict(tmp_path):
    br = {"bridge_forwards": 2, "bridge_tokens": 10, "verify_tokens_3loop": 30, "loop_slots_saved": 240}
    rows = []
    for k in range(50):
        s = "calA" if k < 25 else "fresh"
        rows += [_row(s, str(k), AN.STOCK, True, 100.0),
                 _row(s, str(k), AN.SKIP, k != 0, 50.0, unverified_tokens=60),
                 _row(s, str(k), AN.BRIDGE, k not in (0, 1), 45.0, unverified_tokens=60, bridge=br)]  # fmt: skip
    res = AN.analyze(AN.load([_journal(tmp_path, rows)]))
    pooled = res["pooled"]
    p = pooled["paired"][f"{AN.BRIDGE}_vs_{AN.SKIP}"]
    assert p["n_paired"] == 50 and p["delta_pp"] == -2.0 and p["mcnemar"] == {
        "arm_only_right": 0, "ref_only_right": 1, "p_exact": 1.0}
    assert p["wall_ratio_sum"] == 0.9
    assert pooled["paired"][f"{AN.BRIDGE}_vs_{AN.STOCK}"]["mcnemar"]["ref_only_right"] == 2
    assert pooled["arms"][AN.BRIDGE]["unverified_share_pooled"] == 0.6
    assert pooled["arms"][AN.BRIDGE]["bridge"]["bridged_share_of_catchup_tokens"] == 0.25
    assert res["verdict"]["useful"] is True and set(res["per_set"]) == {"calA", "fresh"}
    rows[-1]["total_sec"] = 400.0  # bridge wall now above skip's
    res = AN.analyze(rows)
    assert res["verdict"]["wall_ok"] is False and res["verdict"]["useful"] is False
    assert AN.mcnemar_p(0, 6) == pytest.approx(2 / 64)
    # raw sums decide: 100.01 s vs 100.04 s rounds to equal but is lower
    for r in rows:
        if r["arm"] in (AN.SKIP, AN.BRIDGE):
            r["total_sec"] = 2.0
    rows[-1]["total_sec"] = 2.01  # bridge total 100.01 (49 x 2.0 + 2.01)
    next(r for r in reversed(rows) if r["arm"] == AN.SKIP)["total_sec"] = 2.04
    res = AN.analyze(rows)
    assert res["verdict"]["wall_ok"] is True and res["verdict"]["useful"] is True
    # a partial cohort gives no verdict
    part = [r for r in rows if not (r["id"] == "49" and r["arm"] == AN.BRIDGE)]
    v = AN.analyze(part)["verdict"]
    assert v["useful"] is None and v["items_with_all_arms"] == 49
    assert AN.analyze(rows, 60)["verdict"]["useful"] is None
    assert "_arms_by_item" not in json.dumps(res)


def test_analysis_refuses_an_item_in_two_journals(tmp_path):
    rows = [_row("calA", "1", AN.STOCK, True, 1.0)]
    a, b = _journal(tmp_path, rows, "a"), _journal(tmp_path, rows, "b")
    with pytest.raises(SystemExit):
        AN.load([a, b])


def test_resume_reader_drops_torn_lines_and_incomplete_items(tmp_path):
    rows = [_row("calA", "1", a, True, 1.0) for a in (AN.STOCK, AN.SKIP, AN.BRIDGE)]
    rows += [_row("calA", "2", a, True, 1.0) for a in (AN.STOCK, AN.SKIP)]  # marked but one arm short
    d = Path(_journal(tmp_path, rows))
    with open(d / "records.jsonl", "a") as f:
        f.write('{"set": "calA", "id": "3", "ar')  # torn final line
    done, kept = SE.read_journal(d, 3)
    assert done == {("calA", "1")} and len(kept) == 3
    (d / "records.jsonl").write_text('{"x": \n' + json.dumps(rows[0]) + "\n")
    with pytest.raises(SystemExit):
        SE.read_journal(d, 3)
    SE.write_atomic(d / "items.jsonl", [{"set": "calA", "id": "1"}])
    assert json.loads((d / "items.jsonl").read_text()) == {"set": "calA", "id": "1"}

if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
