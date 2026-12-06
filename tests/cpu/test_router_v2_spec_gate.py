"""research/elastic_loop/router_v2: the speculative gate's CPU-checkable parts and its HF Jobs mode, without a GPU.

* cal_records.py: dedupe of cumulative checkpoints (latest file wins per (arm, id)), field reduction (no text),
  LF-only splitting, family mapping, determinism.
* spec_gate.py: teacher-forcing alignment on a tiny causal fake model (the logit at position len(prompt) - 1 + t
  predicts y_t), per-position stats, the npz schema and offsets, the summary, the adapter pins.
* hfeval specgate mode: launch-args, the state check, launch.sh (dry run, stub hf), upload_inputs.sh KIND=specgate
  refusals, and the job (job_entry.sh -> job_specgate.sh) end to end with a stub spec_gate.py and a stub Hub.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")  # spec_gate.py needs it; run with `--with numpy --with torch` (RUNBOOK.md)

from tests.cpu.test_hfeval import (  # noqa: F401 - fixtures are used by name
    FAKE_TOKEN,
    STUB_HUB,
    H,
    hf_calls,
    run,
    sandbox,
    sha,
    write,
)

ROOT = Path(__file__).resolve().parents[2]
RV2 = ROOT / "research" / "elastic_loop" / "router_v2"
HFEVAL = ROOT / "research" / "elastic_loop" / "hfeval"


def _load(name, path):
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CR = _load("cal_records_under_test", RV2 / "cal_records.py")
SG = _load("spec_gate_under_test", RV2 / "spec_gate.py")


def rec(arm, i, domain="math", total=1.0, **kw):
    return {"arm": arm, "id": i, "domain": domain, "prompt_token_ids": [1, 2, 3], "generated_token_ids": [4, 5],
            "total_sec": total, "prefill_sec": 0.1, "decode_sec": total - 0.1, "correct": True,
            "reasoning_content": "SECRET-TEXT", "content": "SECRET-ANSWER", "pred": "x", **kw}  # fmt: skip


def jsonl(rows) -> bytes:
    return b"".join(json.dumps(r).encode() + b"\n" for r in rows)


# ------------------------------------------------------------------------------------------------- cal_records
def test_merge_keeps_the_latest_checkpoint_per_arm_and_id(tmp_path):
    cal = tmp_path / "cal_a1"
    write(cal / "s0/ckpt-000009-aaaa/records.jsonl", jsonl([rec("mini:3", "a", total=1.0), rec("p1:1", "a")]))
    write(cal / "s0/ckpt-000010-bbbb/records.jsonl",
          jsonl([rec("mini:3", "a", total=2.0), rec("mini:3", "b", "proc_sort"), rec("p1:1", "a")]))  # fmt: skip
    # a lexically earlier but numerically later checkpoint, and a second shard
    write(cal / "s1/ckpt-000100-cccc/records.jsonl", jsonl([rec("mini:3", "c", "bfcl_simple", total=5.0)]))
    write(cal / "s1/ckpt-000099-dddd/records.jsonl", jsonl([rec("mini:3", "c", "bfcl_simple", total=4.0)]))
    rows = CR.merge_records(str(cal / "s*/ckpt-*/records.jsonl"), "mini:3")
    assert [r["id"] for r in rows] == ["a", "b", "c"]
    assert [r["total_sec"] for r in rows] == [2.0, 1.0, 5.0]
    assert all(set(r) <= set(CR.KEEP_FIELDS) for r in rows)
    assert b"SECRET" not in CR.dumps_rows(rows)
    assert [CR.family(r["domain"]) for r in rows] == ["math", "proc", "bfcl"]
    assert CR.family("procedural_x") == "procedural_x" and CR.family("proc") == "proc"


def test_merge_splits_on_lf_only_and_refuses_bad_rows(tmp_path):
    r = rec("mini:3", "x")
    r["reasoning_content"] = "a b\rc"  # not line breaks for JSONL
    p = write(tmp_path / "s0/ckpt-000001-a/records.jsonl", json.dumps(r, ensure_ascii=False).encode() + b"\n")
    assert [x["id"] for x in CR.merge_records(str(p), "mini:3")] == ["x"]
    bad = rec("mini:3", "y")
    del bad["generated_token_ids"]
    write(tmp_path / "s0/ckpt-000002-b/records.jsonl", jsonl([bad]))
    with pytest.raises(SystemExit, match="lacks"):
        CR.merge_records(str(tmp_path / "s0/*/records.jsonl"), "mini:3")


def test_cli_is_deterministic_and_checks_the_count(tmp_path, capsys):
    write(tmp_path / "s0/ckpt-000001-a/records.jsonl", jsonl([rec("mini:3", f"i{k}") for k in (3, 1, 2)]))
    glob_ = str(tmp_path / "s*/ckpt-*/records.jsonl")
    CR.main(["--records", glob_, "--out", str(tmp_path / "a.jsonl"), "--expect", "3"])
    CR.main(["--records", glob_, "--out", str(tmp_path / "b.jsonl")])
    a = (tmp_path / "a.jsonl").read_bytes()
    assert a == (tmp_path / "b.jsonl").read_bytes()
    assert hashlib.sha256(a).hexdigest() in capsys.readouterr().out
    assert "SECRET" not in a.decode()
    with pytest.raises(SystemExit, match="expected 4"):
        CR.main(["--records", glob_, "--out", str(tmp_path / "c.jsonl"), "--expect", "4"])


# --------------------------------------------------------------------------------------------- teacher forcing
V = 11


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def fake_forward_last(ids, k):
    """A causal toy LM: the logit row at position i peaks at (ids[i] + 1) % V (second best ids[i] + 2) and depends
    on ids[:i + 1] only. Returns the last k rows, as Runner.stock_forward(..., last=k) does."""
    import torch  # noqa: PLC0415

    x = torch.tensor(ids)
    logits = torch.full((len(ids), V), -5.0)
    logits[torch.arange(len(ids)), (x + 1) % V] = 3.0
    logits[torch.arange(len(ids)), (x + 2) % V] = 1.0
    return logits[-k:]


def test_teacher_forcing_aligns_the_logit_at_len_prompt_minus_1_plus_t_with_y_t(torch):
    prompt = [3, 9, 4]
    y = [5, 6, 7, 1, 9, 10]  # the toy predicts prev + 1: 5 (after 4), 6, 7, then 8 != 1, 2 != 9, 10 (after 9)
    s = SG.teacher_force_item(fake_forward_last, prompt, y)
    assert s["argmax"].tolist() == [5, 6, 7, 8, 2, 10] and s["argmax"].dtype == np.int32
    assert s["agree"].tolist() == [True, True, True, False, False, True]
    assert s["margin"].dtype == np.float16 and np.allclose(s["margin"], 2.0)
    p = torch.softmax(torch.tensor([3.0, 1.0] + [-5.0] * (V - 2)), 0)
    assert np.allclose(s["entropy"], float(-(p * p.log()).sum()), atol=1e-3) and s["entropy"].dtype == np.float16
    assert s["nonfinite_rows"] == 0
    # an off-by-one forward (k + 1 rows, or rows shifted) is refused or disagrees
    with pytest.raises(RuntimeError):
        SG.teacher_force_item(lambda ids, k: fake_forward_last(ids, k + 1), prompt, y)
    shifted = SG.teacher_force_item(lambda ids, k: fake_forward_last(ids[:-1], k), prompt, y)
    assert shifted["agree"].tolist() != s["agree"].tolist()


def test_tf_stats_chunks_and_counts_nonfinite_rows(torch):
    logits = torch.randn(37, V)
    logits[5, 2] = float("nan")
    y = torch.randint(0, V, (37,))
    a, b = SG.tf_stats(logits, y, chunk=4), SG.tf_stats(logits, y, chunk=512)
    assert a["nonfinite_rows"] == b["nonfinite_rows"] == 1
    keep = np.ones(37, bool)
    keep[5] = False
    for k in ("argmax", "agree"):
        assert (a[k] == b[k]).all()
    assert np.array_equal(a["margin"][keep], b["margin"][keep])
    with pytest.raises(ValueError):
        SG.tf_stats(logits, y[:-1])


def test_npz_schema_offsets_and_summary(tmp_path, torch):
    rows = []
    for i, (dom, ylen) in enumerate([("proc_sort", 3), ("math", 1), ("bfcl_simple", 4)]):
        rows.append({"id": f"id{i}", "domain": dom, "prompt_token_ids": [1 + i, 2, 3], "correct": i != 1,
                     "generated_token_ids": [(3 + k + 1) % V for k in range(ylen)],
                     "total_sec": 10.0 + i, "decode_sec": 9.0 + i, "prefill_sec": 1.0})  # fmt: skip
    results = {c: [SG.teacher_force_item(fake_forward_last, r["prompt_token_ids"], r["generated_token_ids"])
                   for r in rows] for c in SG.CONFIGS}  # fmt: skip
    arrays = SG.build_npz(rows, results)
    sha_ = SG.write_npz(tmp_path / "teacher_forced.npz", arrays)
    assert sha_ == hashlib.sha256((tmp_path / "teacher_forced.npz").read_bytes()).hexdigest()
    z = np.load(tmp_path / "teacher_forced.npz", allow_pickle=False)  # strings stored as unicode, no pickle
    assert z["ids"].tolist() == ["id0", "id1", "id2"] and z["family"].tolist() == ["proc", "math", "bfcl"]
    assert z["offsets"].tolist() == [0, 3, 4, 8] and z["offsets"].dtype == np.int64
    assert z["y_len"].tolist() == [3, 1, 4] and z["prompt_len"].tolist() == [3, 3, 3]
    assert z["stock_total_sec"].tolist() == [10.0, 11.0, 12.0] and z["correct"].tolist() == [True, False, True]
    for c in SG.CONFIGS:
        for k, dt in (("argmax", np.int32), ("margin", np.float16), ("entropy", np.float16), ("agree", np.bool_)):
            assert z[f"{c}_{k}"].shape == (8,) and z[f"{c}_{k}"].dtype == dt
    # item i's slice holds item i's positions: y[off[i] + t] is item i's y_t
    for i, r in enumerate(rows):
        assert z["y"][z["offsets"][i] : z["offsets"][i + 1]].tolist() == r["generated_token_ids"]
        sl = slice(z["offsets"][i], z["offsets"][i + 1])
        assert z["stock3_argmax"][sl].tolist() == results["stock3"][i]["argmax"].tolist()
    # item 0: y = [4, 5, 6] after prompt [1, 2, 3] -> toy predicts 4, 5, 6: all agree; item 1: y=[4] after [2,2,3]
    s = SG.summarize(arrays, SG.CONFIGS)
    assert s["items"] == 3 and s["positions"] == 8
    assert s["configs"]["p1"]["by_family"]["proc"] == {"items": 1, "positions": 3, "agree": 1.0}
    assert s["configs"]["p1"]["agree"] == pytest.approx(float(arrays["p1_agree"].mean()))
    with pytest.raises(ValueError):
        SG.build_npz(rows[:2], results)


class FakeLayer:
    def __init__(self):
        self.toks, self.recording = [], False

    def crop(self, n):
        assert n < 0 and self.recording
        del self.toks[n:]

    def activate_past_recording(self):
        self.recording = True


class FakeCache:
    def __init__(self, n_layers):
        self.layers = [FakeLayer() for _ in range(n_layers)]

    def get_seq_length(self):
        return len(self.layers[0].toks)


class FakeGate:
    """The Gate surface spec_gate's loops use, over the toy LM and a croppable fake cache (no GPU)."""

    def __init__(self, torch):
        self.torch, self.depth, self.switches = torch, 3, []
        self.R = SimpleNamespace(passes=3)
        self.spec = SimpleNamespace(activate_recording=lambda layers: [x.activate_past_recording() for x in layers],
                                    crop_layers=lambda layers, n: [x.crop(-n) for x in layers])  # fmt: skip

    def sync(self):
        pass

    def switch(self, depth):
        if depth != self.depth:
            self.switches.append((self.depth, depth))
        self.depth = self.R.passes = depth

    def new_cache(self):
        return FakeCache(24 + 12 * (self.depth - 1))

    def forward(self, ids, cache, last=None):
        for layer in cache.layers:
            layer.toks += list(ids)
        hist = cache.layers[0].toks
        lg = fake_forward_last(hist, len(hist))[-len(ids):] + 0.01 * self.depth
        return lg if last is None else lg[-last:]

    def forward_last(self, ids, k):
        return self.forward(ids, self.new_cache(), last=k)


def cal_rows(n, ylen=40):
    return [{"id": f"r{i}", "domain": ["proc_a", "math"][i % 2], "prompt_token_ids": [1 + i, 2, 3],
             "generated_token_ids": [(3 + k + 1) % V for k in range(ylen + i)], "correct": True,
             "total_sec": 5.0, "decode_sec": 4.5, "prefill_sec": 0.5} for i in range(n)]  # fmt: skip


def test_teacher_forcing_loop_writes_the_npz_item_major(tmp_path, torch):
    g = FakeGate(torch)
    rows = cal_rows(3)
    s = SG.run_teacher_forcing(g, rows, tmp_path, budget_min=None)
    z = np.load(tmp_path / "teacher_forced.npz", allow_pickle=False)
    assert s["complete"] and s["items"] == 3 and z["offsets"].tolist() == [0, 40, 81, 123]
    assert all(s["configs"][c]["agree"] == 1.0 for c in SG.CONFIGS)
    assert g.depth == 3 and g.switches[:3] == [(3, 2), (2, 1), (1, 3)]  # item-major: 3 switches per item
    s0 = SG.run_teacher_forcing(g, rows, tmp_path, budget_min=-1.0)  # budget spent: no item, still a valid npz
    assert s0["items"] == 0 and not s0["complete"]


def test_timing_loop_measures_every_config_width_and_switch(torch, monkeypatch):
    monkeypatch.setattr(SG, "CONTEXTS", (16, 40))
    g = FakeGate(torch)
    t = SG.run_timing(g, cal_rows(2), reps=7, warmup=1)
    assert set(t["contexts"]) == {"16", "40"}
    for L, per in t["contexts"].items():
        assert set(per) == set(SG.CONFIGS)
        st = per["stock3"]
        assert set(st["verify"]) == {str(w) for w in SG.VERIFY_WIDTHS}
        assert all(len(v["samples_s"]) == 7 and v["median_s"] is not None for v in st["verify"].values())
        assert st["rollback_mode"] == "crop" and st["rollback_parity_max_abs_diff"] == 0.0
        assert st["rollback_parity_argmax_equal"]
        for c in SG.CONFIGS:
            assert set(per[c]["catchup"]) == {str(n) for n in SG.CATCHUP_N}
            assert len(per[c]["decode_step"]["samples_s"]) == 7
            assert "verify" not in per[c] or c == "stock3"
    assert set(t["bank_switch"]) == {"3->1", "1->3", "3->2", "2->3", "2->1", "1->2"}
    assert g.depth == 3


def test_adapter_pins_match_hfeval_and_the_weights_readme(tmp_path):
    assert SG.ADAPTER_PINS["p1"] == H.P1_FILES and SG.ADAPTER_PINS["p2"] == H.ADAPTER_FILES
    readme = Path.home() / "elastic-loop-weights/README.md"
    if readme.is_file():
        t = readme.read_text()
        for d, name in (("loop1_p1r64_v2_anneal", "p1"), ("loop2_p2r32_v2_g20", "p2")):
            for f, s in SG.ADAPTER_PINS[name].items():
                assert f"{s}  {d}/{f}" in t
    write(tmp_path / "adapter_config.json", b"{}")
    write(tmp_path / "adapter_model.safetensors", b"x")
    with pytest.raises(SystemExit, match="pinned"):
        SG.check_adapter("p1", str(tmp_path))


def test_check_adapter_accepts_the_published_p1_config_and_nothing_else(tmp_path, monkeypatch):
    """The published p1 config (Hub base id + revision) passes beside the training config; the weights pin, and p2,
    take no alternative."""
    weights, train_cfg, pub_cfg = b"w", b'{"base": "local"}', b'{"base": "hub"}'
    monkeypatch.setitem(SG.ADAPTER_PINS, "p1", {"adapter_model.safetensors": sha(weights),
                                                "adapter_config.json": sha(train_cfg)})
    monkeypatch.setitem(SG.PUBLISHED_CONFIG_PINS, "p1", sha(pub_cfg))
    for cfg in (train_cfg, pub_cfg):
        write(tmp_path / "adapter_config.json", cfg)
        write(tmp_path / "adapter_model.safetensors", weights)
        assert SG.check_adapter("p1", str(tmp_path))["adapter_config.json"] == sha(cfg)
    write(tmp_path / "adapter_config.json", b"{}")
    with pytest.raises(SystemExit, match="pinned"):
        SG.check_adapter("p1", str(tmp_path))
    write(tmp_path / "adapter_config.json", pub_cfg)
    write(tmp_path / "adapter_model.safetensors", pub_cfg)  # the alternative never stands in for the weights
    with pytest.raises(SystemExit, match="adapter_model.safetensors"):
        SG.check_adapter("p1", str(tmp_path))
    assert set(SG.PUBLISHED_CONFIG_PINS) == {"p1"}


def test_cli_rejects_too_few_reps_and_both_timing_flags(tmp_path):
    with pytest.raises(SystemExit):
        SG.main(["--records", "x", "--out", str(tmp_path), "--skip_timing", "--timing_only"])
    with pytest.raises(SystemExit, match="reps"):
        SG.main(["--records", "x", "--out", str(tmp_path), "--reps", "3"])


# ------------------------------------------------------------------------------------------- hfeval specgate mode
def test_launch_args_specgate(capsys):
    H.main(["launch-args", "specgate", "full"])
    env = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert env["ARM"] == "specgate" and env["MODE"] == "specgate-full" and env["END"] == "180"
    assert env["PLAN_TIMEOUT_MIN"] == "90" and env["WINDOW"] == "w000-180" and env["RF"] == "0"
    H.main(["launch-args", "specgate", "smoke"])
    env = dict(line.split("=", 1) for line in capsys.readouterr().out.splitlines())
    assert env["END"] == "4" and env["WINDOW"] == "w000-004"
    for bad in (["specgate", "pilot"], ["specgate", "full", "0", "10"], ["specgate"]):
        with pytest.raises(SystemExit):
            H.main(["launch-args", *bad])
    H.main(["launch-args", "mini", "pilot"])  # the eval modes are unchanged
    assert "MODE=pilot" in capsys.readouterr().out


def test_cal_pin_is_the_merge_of_the_local_cal_records():
    src = str(Path.home() / "elastic-loop-data/cal_a1/s*/ckpt-*/records.jsonl")
    if not list(Path.home().glob("elastic-loop-data/cal_a1/s*/ckpt-*/records.jsonl")):
        pytest.skip("no local cal records")
    rows = CR.merge_records(src, "mini:3")
    assert len(rows) == H.CAL_N
    assert hashlib.sha256(CR.dumps_rows(rows)).hexdigest() == H.CAL_SHA256


def sandbox_pins(sb) -> dict:
    """The specgate pins of the sandbox's hfeval.py (its p2 pins are patched to the sandbox's fake adapter)."""
    pins = H.specgate_pins()
    pins.update({f"adapter/p2r32_v2/{f}": sha((sb.adir / f).read_bytes()) for f in H.ADAPTER_FILES})
    return pins


def spec_state(sb, **over):
    files = sandbox_pins(sb)
    s = {"inputs_repo": "me/inputs", "inputs_revision": "d" * 40, "tree_commit": sb.commit, "tree_sha256": "e" * 64,
         "files": files, **over}  # fmt: skip
    return write(sb.dir / "state" / "inputs_specgate.json", json.dumps(s))


PRIV = json.dumps({"me/inputs": True, "me/out": True})


def test_launch_specgate_submits_one_private_job(sandbox):  # noqa: F811
    spec_state(sandbox)
    r = run(sandbox, "launch.sh", "specgate", "full", OUT_BUCKET="me/out", DRY_RUN="1", STUB_PRIVATE=PRIV)
    assert r.returncode == 0, r.stderr
    calls = hf_calls(sandbox)
    assert [c[:2] for c in calls] == [["jobs", "ls"], ["jobs", "ls"], ["jobs", "run"]]
    a = calls[-1]
    flag = lambda f: [a[i + 1] for i, x in enumerate(a) if x == f]  # noqa: E731
    env = dict(e.split("=", 1) for e in flag("-e"))
    assert flag("--flavor") == ["h200"] and flag("--timeout") == ["90m"] and flag("--secrets") == ["HF_TOKEN"]
    assert env["ARM"] == "specgate" and env["MODE"] == "specgate-full" and env["END"] == "180"
    assert env["RUN_ID"] == f"specgate-full-{sandbox.commit[:12]}" and env["INPUTS_KIND"] == "specgate"
    assert f"hfeval_key={env['RUN_ID']}_specgate_w000-180" in flag("--label")
    assert FAKE_TOKEN not in r.stdout + r.stderr + sandbox.calls.read_text()


def test_launch_specgate_refusals(sandbox):  # noqa: F811
    r = run(sandbox, "launch.sh", "specgate", "full", OUT_BUCKET="me/out", DRY_RUN="1", STUB_PRIVATE=PRIV)
    assert r.returncode == 1 and "inputs_specgate.json" in r.stderr  # no specgate upload yet
    files = sandbox_pins(sandbox)
    files.pop("adapter/p1r64_v2/adapter_model.safetensors")
    spec_state(sandbox, files=files)
    r = run(sandbox, "launch.sh", "specgate", "smoke", OUT_BUCKET="me/out", DRY_RUN="1", STUB_PRIVATE=PRIV)
    assert r.returncode == 1 and "p1r64_v2/adapter_model.safetensors is not the pinned one" in r.stderr
    spec_state(sandbox)
    r = run(sandbox, "launch.sh", "specgate", "smoke", OUT_BUCKET="me/out", DRY_RUN="1", STUB_PRIVATE=PRIV,
            RUN_ID="other")  # fmt: skip
    assert r.returncode == 1 and "starts with specgate-" in r.stderr
    r = run(sandbox, "launch.sh", "specgate", "pilot", OUT_BUCKET="me/out", DRY_RUN="1", STUB_PRIVATE=PRIV)
    assert r.returncode == 1 and "smoke | full" in r.stderr
    assert hf_calls(sandbox) == []


def test_eval_launch_refuses_a_specgate_run_id(sandbox):  # noqa: F811
    from tests.cpu.test_hfeval import state_file  # noqa: PLC0415

    state_file(sandbox)
    r = run(sandbox, "launch.sh", "mini", "pilot", OUT_BUCKET="me/out", DRY_RUN="1", STUB_PRIVATE=PRIV,
            RUN_ID="specgate-x")  # fmt: skip
    assert r.returncode == 1 and "reserved" in r.stderr and hf_calls(sandbox) == []


def test_upload_specgate_refusals(sandbox, tmp_path):  # noqa: F811
    cal = write(tmp_path / "cal.jsonl", b'{"id": "a"}\n')
    p1 = tmp_path / "p1"
    write(p1 / "adapter_model.safetensors", b"w")
    write(p1 / "adapter_config.json", b"{}")
    r = run(sandbox, "upload_inputs.sh", KIND="specgate", INPUTS_REPO="me/inputs", TEST_FILE=str(sandbox.test),
            CAL_FILE=str(cal), P1_DIR=str(p1), ADAPTER_DIR=str(sandbox.adir), STUB_PRIVATE=PRIV)  # fmt: skip
    assert r.returncode == 1 and "uploads no test file" in r.stderr
    r = run(sandbox, "upload_inputs.sh", KIND="specgate", INPUTS_REPO="me/inputs", CAL_FILE=str(cal),
            P1_DIR=str(p1), ADAPTER_DIR=str(sandbox.adir), STUB_PRIVATE=PRIV)  # fmt: skip
    assert r.returncode == 1 and "adapter p1r64_v2" in r.stderr  # the fake p1 is not the pinned bytes
    assert hf_calls(sandbox) == []


# --------------------------------------------------------------------------------- the job, end to end, stubbed
STUB_GATE = '''
import argparse, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
for k in ("--records", "--arm", "--expect", "--max_items", "--p1", "--p2", "--experts", "--time_budget_min", "--out"):
    p.add_argument(k)
a = p.parse_args()
assert os.environ.get("HF_HUB_OFFLINE") == "1" and "HF_TOKEN" not in os.environ
for d in (a.p1, a.p2):
    assert (Path(d) / "adapter_model.safetensors").is_file(), d
rows = [json.loads(x) for x in Path(a.records).read_bytes().split(b"\\n") if x.strip()]
assert len(rows) == int(a.expect)
n = min(int(a.max_items), len(rows))
out = Path(a.out)
(out / "teacher_forced.npz").write_bytes(b"NPZ" + str(n).encode())
(out / "timings.json").write_text(json.dumps({"gpu": "stub"}))
(out / "summary.json").write_text(json.dumps({"teacher_forcing": {"items": n, "configs": {"p1": {"agree": 0.9}}}}))
print("teacher forcing", n, "items; agree p1=0.9")
sys.exit(int(os.environ.get("STUB_GATE_EXIT", "0")))
'''


@pytest.fixture
def specbox(tmp_path):
    tree = tmp_path / "tree"
    shutil.copytree(HFEVAL, tree / "research/elastic_loop/hfeval",
                    ignore=shutil.ignore_patterns("runs", "state", "__pycache__"))  # fmt: skip
    write(tree / "halo/__init__.py", "")
    write(tree / "competition/__init__.py", "")
    write(tree / "competition/elastic_loop.py", "")
    write(tree / "research/elastic_loop/router_v2/spec_gate.py", STUB_GATE)
    w2, c2, w1, c1 = b"W2", b"{2}", b"W1", b"{1}"
    cal = b"".join(json.dumps({"id": f"c{i}", "prompt_token_ids": [1], "note": "CAL-ROW-TEXT"}).encode() + b"\n"
                   for i in range(180))  # fmt: skip
    hp = tree / "research/elastic_loop/hfeval/hfeval.py"
    src = hp.read_text()
    for old, new in ((H.ADAPTER_FILES["adapter_model.safetensors"], sha(w2)),
                     (H.ADAPTER_FILES["adapter_config.json"], sha(c2)),
                     (H.P1_FILES["adapter_model.safetensors"], sha(w1)),
                     (H.P1_FILES["adapter_config.json"], sha(c1)), (H.CAL_SHA256, sha(cal))):  # fmt: skip
        src = src.replace(old, new)
    hp.write_text(src)
    fx = tmp_path / "fixtures"
    write(fx / "inputs/adapter/p2r32_v2/adapter_model.safetensors", w2)
    write(fx / "inputs/adapter/p2r32_v2/adapter_config.json", c2)
    write(fx / "inputs/adapter/p1r64_v2/adapter_model.safetensors", w1)
    write(fx / "inputs/adapter/p1r64_v2/adapter_config.json", c1)
    write(fx / "inputs/data/cal_a1_mini3.jsonl", cal)
    write(fx / "inputs/data/test_300.jsonl", b'{"id": "SEALED"}\n')  # in the repo, never fetched by specgate
    write(fx / "model/config.json", b"{}")
    j = tmp_path / "job"
    (j / "boot").mkdir(parents=True)
    subprocess.run(["tar", "-cf", str(j / "boot/tree.tar"), "-C", str(tree), "."], check=True)
    write(tmp_path / "stubs/huggingface_hub/__init__.py", STUB_HUB)
    py = write(tmp_path / "bin/python3", textwrap.dedent(f"""\
        #!/bin/sh
        PYTHONPATH={tmp_path / 'stubs'}${{PYTHONPATH:+:$PYTHONPATH}} exec {sys.executable} "$@"
        """))
    py.chmod(0o755)
    import os  # noqa: PLC0415

    env = {"PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}", "HOME": str(tmp_path), "HF_TOKEN": FAKE_TOKEN,
           "STUB_FIXTURES": str(fx), "HFEVAL_JOB_ROOT": str(j), "OUT_ROOT": str(tmp_path / "outputs/hfeval"),
           "SYNC_SEC": "1", "ARM": "specgate", "MODE": "specgate-smoke", "START": "0", "END": "4",
           "RUN_ID": "specgate-smoke-abc", "ARMS_ARG": "stock3,p2,p1", "RF": "0", "INPUTS_REPO": "me/inputs",
           "INPUTS_REV": "d" * 40, "TREE_COMMIT": "a" * 40, "INKLING_REV": H.MINI_REVISION, "JOB_TIMEOUT_MIN": "90",
           "INPUTS_KIND": "specgate"}  # fmt: skip
    return SimpleNamespace(j=j, env=env, out=tmp_path / "outputs/hfeval", tmp=tmp_path)


def run_spec_job(sb, **env):
    r = subprocess.run(["bash", str(HFEVAL / "job_entry.sh")], env={**sb.env, **env}, capture_output=True, text=True,
                       timeout=120)  # fmt: skip
    return SimpleNamespace(returncode=r.returncode, out=r.stdout + r.stderr)


def test_specgate_job_end_to_end(specbox):
    r = run_spec_job(specbox)
    assert r.returncode == 0, r.out
    dest = specbox.out / "specgate-smoke-abc/specgate/w000-004"
    assert (dest / "specgate/teacher_forced.npz").read_bytes() == b"NPZ4"
    assert "teacher forcing 4 items" in (dest / "specgate/spec_gate.log").read_text()
    st = json.loads((dest / "status.json").read_text())
    assert st["eval_exit"] == 0 and st["arm"] == "specgate" and st["window"] == [0, 4]
    inputs = json.loads((dest / "inputs.json").read_text())
    assert "data/test_300.jsonl" not in inputs["files"] and "adapter/p1r64_v2/adapter_model.safetensors" in inputs["files"]
    assert not (specbox.j / "inputs/data/test_300.jsonl").exists()
    rep = H.verify_specgate_run(specbox.out / "specgate-smoke-abc")
    assert rep["complete"] and rep["windows"]["w000-004"]["items"] == 4
    logs = r.out + "".join(p.read_text() for p in dest.glob("job-*.log"))
    assert "CAL-ROW-TEXT" not in logs and FAKE_TOKEN not in logs
    for p in specbox.out.rglob("*"):
        assert not p.is_file() or FAKE_TOKEN.encode() not in p.read_bytes(), p
    # tampering after the job is caught by the manifest
    write(dest / "specgate/timings.json", "{}")
    with pytest.raises(SystemExit, match="differ from outputs.json"):
        H.verify_specgate_run(specbox.out / "specgate-smoke-abc")


def test_specgate_job_reports_an_incomplete_gate_and_bad_inputs(specbox):
    r = run_spec_job(specbox, STUB_GATE_EXIT="3", RUN_ID="specgate-x")
    assert r.returncode == 3, r.out
    rep = H.verify_specgate_run(specbox.out / "specgate-x")
    assert not rep["complete"] and rep["windows"]["w000-004"]["exit"] == 3
    write(specbox.tmp / "fixtures/inputs/data/cal_a1_mini3.jsonl", b'{"id": "x"}\n')
    r = run_spec_job(specbox, RUN_ID="specgate-y")
    assert r.returncode == 1 and "cal_a1_mini3.jsonl" in r.out
    assert not (specbox.out / "specgate-y/specgate/w000-004/specgate/teacher_forced.npz").exists()
