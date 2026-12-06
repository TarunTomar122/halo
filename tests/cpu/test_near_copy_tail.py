"""research/elastic_loop/near_copy_tail.py: the text-free similarity tail of a real mixed build."""

import importlib
import json
import sys
from pathlib import Path

RESEARCH = Path(__file__).resolve().parents[2] / "research" / "elastic_loop"


def _tail():
    if str(RESEARCH) not in sys.path:
        sys.path.insert(0, str(RESEARCH))
    return importlib.import_module("near_copy_tail")


def _w(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


SEALED = "A farmer has 17 sheep and buys 9 more at the spring market near the river bend. How many sheep now?"


def _world(tmp_path: Path) -> list[str]:
    mixed, el, gen = tmp_path / "mixed", tmp_path / "el", tmp_path / "gen"
    _w(mixed / "test_mixed_680.jsonl", [
        {"id": "gsm8k-test-1", "domain": "gsm8k", "prompt": SEALED},
        {"id": "crux-1", "domain": "crux", "prompt": "def f(x):\n    return x + 1\nassert f(3) == ??"},
    ])  # fmt: skip
    _w(mixed / "cal_mixed_360.jsonl", [{"id": "gsm8k-cal-1", "domain": "gsm8k", "prompt": "Totally unrelated."}])
    _w(mixed / "dev_mixed_160.jsonl", [])
    _w(el / "test_math_404.jsonl", [{"id": "gsm8k-test-1", "domain": "gsm8k", "prompt": SEALED}])  # reused row
    _w(gen / "general_eval_ifeval_100.jsonl", [{"id": "ifeval-1", "domain": "ifeval", "prompt": "Write a poem."}])
    # training side: a partial overlap (below any copy rule), an unrelated row, a Python template sibling
    near = "Yesterday a farmer has 17 sheep and buys 9 more at the spring fair. Count the goats instead."
    _w(mixed / "train_expansion_prompts_700.jsonl", [{"id": "gsm8k-train-5", "domain": "gsm8k", "prompt": near}])
    _w(gen / "train_general_prompts_650.jsonl", [{"id": "tulu-1", "domain": "gen_chat", "prompt": "Plan a trip."}])
    _w(tmp_path / "s3.jsonl", [{"id": "s3-1", "domain": "crux", "messages": [
        {"role": "user", "content": "def f(x):\n    return x + 1\nassert f(4) == ??"}, {"role": "assistant", "content": "5"},
    ]}])  # fmt: skip
    return ["--mixed_dir", str(mixed), "--elastic_dir", str(el), "--general_dir", str(gen),
            "--s3_traces", str(tmp_path / "s3.jsonl"), "--out", str(tmp_path / "tail.json")]  # fmt: skip


def test_tail_ranks_the_planted_pair_and_writes_no_text(tmp_path, capsys):
    tail = _tail()
    argv = _world(tmp_path)
    assert tail.main([*argv, "--show_text"]) == 0
    raw = (tmp_path / "tail.json").read_text()
    res = json.loads(raw)
    top_text = res["top"]["text"][0]
    assert (top_text["training_id"], top_text["source_set"], top_text["eval_id"]) == (
        "gsm8k-train-5", "expansion", "gsm8k-test-1"
    )  # fmt: skip
    assert sorted(top_text["eval_files"]) == ["test_math_404.jsonl", "test_mixed_680.jsonl"]  # one row per eval id
    assert 0 < top_text["jaccard"] < top_text["containment"] < 1
    top_py = res["top"]["python"][0]
    assert (top_py["training_id"], top_py["source_set"], top_py["eval_id"]) == ("s3-1", "s3_traces", "crux-1")
    assert res["training_rows"] == 3 and res["eval_rows"] == 4
    # text-free file: no prompt words beyond ids; --show_text prints the texts to stdout only
    for phrase in ("farmer", "sheep", "return x", "Plan a trip"):
        assert phrase not in raw
    assert "farmer has 17 sheep" in capsys.readouterr().out


def test_tail_splits_jsonl_on_newline_only(tmp_path):
    tail = _tail()
    p = tmp_path / "r.jsonl"
    p.write_text(
        json.dumps({"id": "a", "prompt": "x\u2028y"}, ensure_ascii=False) + "\n" + json.dumps({"id": "b"}) + "\n"
    )
    assert "\u2028" in p.read_text()  # a raw U+2028 inside the row
    assert [r["id"] for r in tail.read_jsonl(p)] == ["a", "b"]


def test_tail_nominates_pairs_through_common_shingles(tmp_path):
    """Bounded confirm finding 5: 201 eval rows opening with the same five words as a training prompt (every shared
    shingle carried by more than 200 eval rows) were never nominated, so the tail was empty. Every pair sharing any
    shingle is ranked now."""
    tail = _tail()
    opening = "Read the following short practice problem"
    training = [{"id": "t1", "domain": "gsm8k", "prompt": f"{opening} about apples.", "_source_set": "expansion"}]
    evals = [{"id": f"e{i}", "domain": "gsm8k", "prompt": f"{opening} number {i} on topic {i}.", "_files": ["x"]}
             for i in range(201)]  # fmt: skip
    res = tail.tail(training, evals, 20)
    assert res["candidate_pairs"] == 201 and len(res["top"]["text"]) == 20
    assert res["text_containment_at_least"]["0.3"] == 201
    assert all(p["shared_shingles"] == 4 for p in res["top"]["text"])
    histogram_only = tail.tail(training, evals, 0)  # --top 0: counts and the histogram, no pairs
    assert histogram_only["top"]["text"] == [] and histogram_only["text_containment_at_least"]["0.3"] == 201
