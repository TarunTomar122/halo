"""research/elastic_loop/hfeval: the HF Jobs launcher of the sealed test_300 evaluation, without the network.

Covers the pins (against the build's subset manifest and s4_checks.py), the digest checks (local pins, the Hub's sha256 /
git blob ids, output manifests), window splitting and the fetched run's merge, the refusal of a non-private repo or
bucket (in hfeval.py and in the shell scripts, against a stub hf CLI and a stub huggingface_hub: nothing is uploaded or
submitted after a refusal), and that no script reads, echoes or passes on the token by value. The shell tests run the
real scripts with the system bash (3.2 on macOS is enough) and git; no torch, no GPU, no network.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
HFEVAL = ROOT / "research" / "elastic_loop" / "hfeval"
SCRIPTS = ["common.sh", "upload_inputs.sh", "launch.sh", "fetch.sh", "job_entry.sh"]
FAKE_TOKEN = "hf_" + "NOTAREALTOKEN" * 3  # built at runtime: no token-shaped literal in the repo


def _load():
    spec = importlib.util.spec_from_file_location("hfeval_under_test", HFEVAL / "hfeval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


H = _load()


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def write(p: Path, data: bytes | str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode() if isinstance(data, str) else data)
    return p


def rows(ids) -> bytes:
    return b"".join(json.dumps({"id": i, "prompt": "x", "domain": "math"}).encode() + b"\n" for i in ids)


# ------------------------------------------------------------------------------------------------------------- pins
def test_pins_match_the_build_and_the_project():
    subsets = json.loads((ROOT / "research/elastic_loop/cloud/tier_subsets_v2_b45c170aa2e0a881.json").read_text())
    t = subsets["subsets"]["tier1_5/test_300.jsonl"]
    assert subsets["build_id"] == H.BUILD_ID
    assert t["sha256"] == H.TEST_SHA256 and t["n"] == H.TEST_N
    s4 = (ROOT / "research/elastic_loop/jobs/s4_checks.py").read_text()
    assert f'MINI_REVISION = "{H.MINI_REVISION}"' in s4
    assert H.ADAPTER_FILES == {
        "adapter_model.safetensors": "7de52b568501d139351fc2c2611029186bac4f0a1ff4e7ff4a81f9903f3a99ff",
        "adapter_config.json": "c9e1983ed90382dfdb2d7da10f09be51be47231858f9779378450fa9c01778f8",
    }
    assert H.FLAVOR == "h200"
    assert re.fullmatch(r"public\.ecr\.aws/whitecircle/halo:hopper-1\.3\.0@sha256:[0-9a-f]{64}", H.IMAGE)
    assert H.ARMS == {"p2r32_v2": {"arms": "p2r32_v2:2", "router_features": False},
                      "mini": {"arms": "mini:3", "router_features": True}}  # fmt: skip


def test_job_uses_only_flags_the_harness_has():
    harness = (ROOT / "scripts/benchmarks/inkling2_elastic_eval.py").read_text()
    have = set(re.findall(r'"(--[a-z_0-9]+)"', harness))
    entry = (HFEVAL / "job_entry.sh").read_text()
    used = set(re.findall(r"(?<![\w-])(--[a-z][a-z_0-9]+)", entry.split("== 6.", 1)[1]))
    used -= {"--expected"}  # hfeval.py records-progress
    assert {"--mode", "--data", "--start_idx", "--end_idx", "--arms", "--models", "--time_budget_min"} <= used
    assert used <= have, sorted(used - have)
    for want in ("--effort high", "--max_new_tokens 3072", "--experts grouped_mm", "--batch_size 1", "--merge_adapter"):
        assert want in entry


# ---------------------------------------------------------------------------------------------------------- digests
def test_check_file_accepts_the_pinned_bytes_and_refuses_others(tmp_path):
    f = write(tmp_path / "a.bin", b"abc")
    assert H.check_file(f, sha(b"abc"), "a") == sha(b"abc")
    with pytest.raises(SystemExit, match="has sha256"):
        H.check_file(f, sha(b"abd"), "a")
    with pytest.raises(SystemExit, match="missing"):
        H.check_file(tmp_path / "nope", sha(b"abc"), "a")
    with pytest.raises(SystemExit, match="not 64 hex"):
        H.check_file(f, "abc", "a")


def test_adapter_and_test_file_checks(tmp_path, monkeypatch):
    a = tmp_path / "adapter"
    write(a / "adapter_model.safetensors", b"W")
    write(a / "adapter_config.json", b"{}")
    monkeypatch.setattr(H, "ADAPTER_FILES", {"adapter_model.safetensors": sha(b"W"), "adapter_config.json": sha(b"{}")})
    assert set(H.check_adapter_dir(a)) == {"adapter_model.safetensors", "adapter_config.json"}
    write(a / "adapter_config.json", b'{"r": 64}')
    with pytest.raises(SystemExit, match="adapter adapter_config.json"):
        H.check_adapter_dir(a)

    data = rows([f"id{i}" for i in range(5)])
    t = write(tmp_path / "test.jsonl", data)
    monkeypatch.setattr(H, "TEST_SHA256", sha(data))
    monkeypatch.setattr(H, "TEST_N", 5)
    assert H.check_test_file(t) == sha(data)
    monkeypatch.setattr(H, "TEST_N", 6)
    with pytest.raises(SystemExit, match="5 rows, expected 6"):
        H.check_test_file(t)
    dup = rows(["a", "a"])
    write(t, dup)
    monkeypatch.setattr(H, "TEST_SHA256", sha(dup))
    monkeypatch.setattr(H, "TEST_N", 2)
    with pytest.raises(SystemExit, match="repeated ids"):
        H.check_test_file(t)


def test_git_blob_sha1_is_gits(tmp_path):
    f = write(tmp_path / "x.json", b'{"a": 1}\n')
    if shutil.which("git"):
        want = subprocess.run(["git", "hash-object", str(f)], capture_output=True, text=True, check=True).stdout.strip()
        assert H.git_blob_sha1(f) == want
    assert H.git_blob_sha1(f) == hashlib.sha1(b"blob 9\0" + b'{"a": 1}\n').hexdigest()


def test_verify_against_remote_uses_sha256_or_git_blob_id(tmp_path):
    write(tmp_path / "big.safetensors", b"weights")
    write(tmp_path / "small.json", b"{}")
    remote = {"big.safetensors": {"sha256": sha(b"weights"), "size": 7},
              "small.json": {"git_sha1": H.git_blob_sha1(tmp_path / "small.json"), "size": 2}}  # fmt: skip
    got = H.verify_against_remote(tmp_path, remote)
    assert got == {"big.safetensors": sha(b"weights"), "small.json": sha(b"{}")}
    write(tmp_path / "big.safetensors", b"weightz")
    with pytest.raises(SystemExit, match="differ from the Hub"):
        H.verify_against_remote(tmp_path, remote)
    with pytest.raises(SystemExit, match="not in the remote listing"):
        H.verify_against_remote(tmp_path, remote, ["other.bin"])
    (tmp_path / "small.json").unlink()
    with pytest.raises(SystemExit, match="differ from the Hub"):
        H.verify_against_remote(tmp_path, {"small.json": remote["small.json"]})


def test_remote_digests_reads_lfs_and_git_entries():
    lfs = SimpleNamespace(path="m.safetensors", size=3, blob_id="b1", lfs=SimpleNamespace(sha256="s" * 64))
    git = SimpleNamespace(path="config.json", size=2, blob_id="b2", lfs=None)
    folder = SimpleNamespace(path="sub", tree_id="t")
    api = SimpleNamespace(list_repo_tree=lambda *a, **k: [lfs, git, folder])
    assert H.remote_digests("o/r", "c" * 40, "model", api) == {
        "m.safetensors": {"size": 3, "sha256": "s" * 64}, "config.json": {"size": 2, "git_sha1": "b2"}}


def test_manifest_and_compare(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    write(src / "records.jsonl", b"1\n")
    write(src / "sub" / "f.json", b"{}")
    shutil.copytree(src, dst)
    H.main(["compare-dirs", str(src), str(dst)])
    write(dst / "records.jsonl", b"1\n2\n")
    with pytest.raises(SystemExit, match="differs"):
        H.main(["compare-dirs", str(src), str(dst)])
    H.main(["write-manifest", str(src)])
    m = json.loads((src / "outputs.json").read_text())["files"]
    assert set(m) == {"records.jsonl", "sub/f.json"} and H.verify_manifest(src, m) == []


# ----------------------------------------------------------------------------------------------- windows and merge
@pytest.mark.parametrize("n,k", [(300, 3), (300, 7), (4, 4), (10, 3), (1, 1), (299, 2)])
def test_windows_cover_exactly(n, k):
    w = H.windows(n, k)
    assert len(w) == k and w[0][0] == 0 and w[-1][1] == n
    assert all(a[1] == b[0] for a, b in zip(w, w[1:]))
    sizes = [e - s for s, e in w]
    assert max(sizes) - min(sizes) <= 1 and min(sizes) >= 1


def test_windows_and_launch_args_refuse_bad_input(capsys):
    assert H.windows(300, 3) == [(0, 100), (100, 200), (200, 300)]
    for n, k in ((3, 4), (0, 1), (5, 0)):
        with pytest.raises(SystemExit):
            H.windows(n, k)
    H.main(["launch-args", "mini", "pilot"])
    out = dict(line.split("=", 1) for line in capsys.readouterr().out.split())
    assert (out["START"], out["END"], out["ARMS_ARG"], out["RF"], out["WINDOW"]) == ("0", "4", "mini:3", "1", "w000-004")
    H.main(["launch-args", "p2r32_v2", "full"])
    out = dict(line.split("=", 1) for line in capsys.readouterr().out.split())
    assert (out["START"], out["END"], out["ARMS_ARG"], out["RF"]) == ("0", "300", "p2r32_v2:2", "0")
    for bad in (["varloop", "full"], ["mini", "full", "0", "301"], ["mini", "full", "5", "5"], ["mini", "pilot", "0", "4"],
                ["mini", "smoke"], ["mini", "full", "200"]):  # fmt: skip
        with pytest.raises(SystemExit):
            H.main(["launch-args", *bad])


def test_plan_timeout_covers_the_uncalibrated_worst_case():
    for arm, sec in H.CALIB_SEC_PER_ITEM.items():
        for s, e in [(0, 4), (0, 100), (100, 200), (0, 300)]:
            p = H.plan(arm, s, e)
            assert p["timeout_min"] >= H.MIN_TIMEOUT_MIN and p["timeout_min"] % 15 == 0
            assert p["timeout_min"] * 60 >= (e - s) * sec + (H.SETUP_MIN + H.RESERVE_MIN) * 60
            lo, hi = p["expected_decode_h"]
            assert lo < hi < (e - s) * sec / 3600 + 0.01


def make_window(run: Path, arm: str, s: int, e: int, ids, mode="full", eval_exit=0, rf=True):
    d = run / arm / H.window_dir(s, e)
    recs = [{"arm": H.ARMS[arm]["arms"], "id": i, "total_sec": 1.0} for i in ids]
    write(d / "eval" / "records.jsonl", "".join(json.dumps(r) + "\n" for r in recs))
    write(d / "eval" / "fingerprint.json", "{}")
    if H.ARMS[arm]["router_features"] and rf:
        write(d / "router_features" / "router_features.npz", b"npz")
    write(d / "status.json", json.dumps({"mode": mode, "eval_exit": eval_exit, "attempt": "a1"}))
    H.main(["write-manifest", str(d)])
    return d


def test_merge_joins_windows_in_row_order(tmp_path, monkeypatch, capsys):
    run = tmp_path / "full-abc"
    ids = [f"r{i}" for i in range(6)]
    for arm in ("mini", "p2r32_v2"):
        make_window(run, arm, 3, 6, ids[3:6])  # written out of order: merged in row order
        make_window(run, arm, 0, 3, ids[0:3])
    data = rows(ids)
    t = write(tmp_path / "test.jsonl", data)
    monkeypatch.setattr(H, "TEST_SHA256", sha(data))
    monkeypatch.setattr(H, "TEST_N", 6)
    rep = H.merge_run(run, str(t), n=6)
    assert rep["complete"]
    for arm in ("mini", "p2r32_v2"):
        got = [json.loads(x)["id"] for x in (run / "merged" / f"{arm}.records.jsonl").read_text().splitlines()]
        assert got == ids and rep["arms"][arm]["gaps"] == []
    assert rep["arms"]["mini"]["windows"][0]["router_features_sha256"] == sha(b"npz")
    assert json.loads((run / "merged" / "merge.json").read_text())["complete"]
    assert "prompt" not in capsys.readouterr().out  # counts only, never a row


def test_merge_reports_gaps_and_incomplete_windows(tmp_path):
    run = tmp_path / "r"
    make_window(run, "p2r32_v2", 0, 3, ["a", "b", "c"])
    make_window(run, "p2r32_v2", 4, 6, ["e"], eval_exit=3)  # resumable: 1 of 2 rows, harness exit 3
    rep = H.merge_run(run, n=6)
    a = rep["arms"]["p2r32_v2"]
    assert a["gaps"] == [[3, 4]] and not a["complete"] and not rep["complete"]
    assert [w["complete"] for w in a["windows"]] == [True, False]
    with pytest.raises(SystemExit) as e:
        H.main(["merge", str(run), "--n", "6"])
    assert e.value.code == 3


def test_merge_pilot_and_missing_router_features(tmp_path):
    run = tmp_path / "pilot-x"
    make_window(run, "mini", 0, 4, ["a", "b", "c", "d"], mode="pilot", rf=False)
    rep = H.merge_run(run)
    m = rep["arms"]["mini"]
    assert m["rows"] == 4 and m["gaps"] == [] and m["windows"][0]["router_features"] is None and not m["complete"]


def test_merge_refuses_overlap_repeats_tampering_and_wrong_ids(tmp_path, monkeypatch):
    run = tmp_path / "a"
    make_window(run, "p2r32_v2", 0, 3, ["a", "b", "c"])
    make_window(run, "p2r32_v2", 2, 4, ["c", "d"])
    with pytest.raises(SystemExit, match="overlap"):
        H.merge_run(run)
    run = tmp_path / "b"
    make_window(run, "p2r32_v2", 0, 2, ["a", "b"])
    make_window(run, "p2r32_v2", 2, 4, ["b", "d"])
    with pytest.raises(SystemExit, match="repeated record"):
        H.merge_run(run)
    run = tmp_path / "c"
    d = make_window(run, "p2r32_v2", 0, 2, ["a", "b"])
    with open(d / "eval" / "records.jsonl", "a") as f:
        f.write(json.dumps({"arm": "p2r32_v2:2", "id": "z"}) + "\n")
    with pytest.raises(SystemExit, match="differ from outputs.json"):
        H.merge_run(run)
    run = tmp_path / "d"
    d = make_window(run, "p2r32_v2", 0, 2, ["a", "b"])
    (d / "outputs.json").unlink()
    with pytest.raises(SystemExit, match="no outputs.json"):
        H.merge_run(run)
    run = tmp_path / "e"
    make_window(run, "p2r32_v2", 0, 2, ["b", "a"])
    data = rows(["a", "b"])
    t = write(tmp_path / "t.jsonl", data)
    monkeypatch.setattr(H, "TEST_SHA256", sha(data))
    monkeypatch.setattr(H, "TEST_N", 2)
    with pytest.raises(SystemExit, match="not the window's rows in order"):
        H.merge_run(run, str(t), n=2)


# ------------------------------------------------------------------------------------------------------- privacy
class StubApi:
    def __init__(self, private):
        self.private = private

    def _info(self, ident):
        p = self.private.get(ident, "missing")
        if p == "missing":
            raise FileNotFoundError(ident)
        return SimpleNamespace(private=p)

    def repo_info(self, ident, repo_type=None):
        assert repo_type == "dataset"
        return self._info(ident)

    def bucket_info(self, ident):
        return self._info(ident)


def test_check_private_fails_closed():
    api = StubApi({"me/in": True, "me/out": True, "me/pub": False, "me/unknown": None})
    H.check_private(["dataset:me/in", "bucket:me/out"], api)
    for bad in ("dataset:me/pub", "bucket:me/pub", "dataset:me/unknown", "dataset:me/missing", "bucket:me/jobs-artifacts",
                "model:me/in", "dataset:noslash"):  # fmt: skip
        with pytest.raises(SystemExit, match="not private|jobs-artifacts|unknown destination|expected dataset"):
            H.check_private(["dataset:me/in", bad], api)


# ------------------------------------------------------------------------------------ the shell scripts, with stubs
@pytest.fixture
def sandbox(tmp_path):
    """A git repo holding the launcher (pins patched to small fake inputs), a stub `hf` that logs its argv, a stub
    huggingface_hub (visibility from STUB_PRIVATE), a fake saved token in HOME, and the fake inputs."""
    repo = tmp_path / "repo"
    dst = repo / "research/elastic_loop/hfeval"
    shutil.copytree(HFEVAL, dst, ignore=shutil.ignore_patterns("runs", "state", "__pycache__"))
    weights, cfg = b"fake adapter weights", b'{"r": 32}'
    data = rows([f"t{i}" for i in range(300)])
    src = (dst / "hfeval.py").read_text()
    src = src.replace(H.ADAPTER_FILES["adapter_model.safetensors"], sha(weights))
    src = src.replace(H.ADAPTER_FILES["adapter_config.json"], sha(cfg)).replace(H.TEST_SHA256, sha(data))
    (dst / "hfeval.py").write_text(src)
    git = ["git", "-C", str(repo)]
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "t"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    adir = tmp_path / "adapter"
    write(adir / "adapter_model.safetensors", weights)
    write(adir / "adapter_config.json", cfg)
    test = write(tmp_path / "test_300.jsonl", data)

    home = tmp_path / "home"
    write(home / ".cache/huggingface/token", FAKE_TOKEN)
    calls = tmp_path / "hf_calls.jsonl"
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    hf = bin_ / "hf"
    hf.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        with open({str(calls)!r}, "a") as f:
            f.write(json.dumps(sys.argv[1:]) + "\\n")
        """))
    stub = tmp_path / "stubs" / "huggingface_hub"
    write(stub / "__init__.py", textwrap.dedent("""\
        import json, os
        from types import SimpleNamespace
        class HfApi:
            def _p(self, ident):
                return json.loads(os.environ.get("STUB_PRIVATE", "{}")).get(ident, None)
            def repo_info(self, ident, repo_type=None):
                return SimpleNamespace(private=self._p(ident), sha="c" * 40)
            def bucket_info(self, ident):
                return SimpleNamespace(private=self._p(ident))
            def list_repo_tree(self, *a, **k):
                raise RuntimeError("the stub never lists")
        """))
    hub_py = bin_ / "hub-python"
    hub_py.write_text(f"#!/bin/sh\nPYTHONPATH={tmp_path / 'stubs'} exec {sys.executable} \"$@\"\n")
    for p in (hf, hub_py):
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "HF_BIN": str(hf), "HFEVAL_PY": sys.executable,
           "HFEVAL_HUB_PY": str(hub_py), "TMPDIR": str(tmp_path), "HF_TOKEN": FAKE_TOKEN}  # fmt: skip
    return SimpleNamespace(repo=repo, dir=dst, commit=commit, adir=adir, test=test, calls=calls, env=env)


def run(sb, script, *args, **env):
    return subprocess.run(["bash", str(sb.dir / script), *args], cwd=sb.repo, env={**sb.env, **env},
                          capture_output=True, text=True, timeout=120)  # fmt: skip


def hf_calls(sb):
    return [json.loads(x) for x in sb.calls.read_text().splitlines()] if sb.calls.exists() else []


def test_upload_refuses_a_repo_that_is_not_private(sandbox):
    r = run(sandbox, "upload_inputs.sh", INPUTS_REPO="me/inputs", TEST_FILE=str(sandbox.test),
            ADAPTER_DIR=str(sandbox.adir), STUB_PRIVATE=json.dumps({"me/inputs": False}))  # fmt: skip
    assert r.returncode == 1 and "not private (refusing): dataset:me/inputs" in r.stderr, r.stderr
    calls = hf_calls(sandbox)
    assert calls == [["repos", "create", "me/inputs", "--repo-type", "dataset", "--private", "--exist-ok"]]
    assert FAKE_TOKEN not in r.stdout + r.stderr


def test_upload_refuses_inputs_that_are_not_the_pinned_bytes(sandbox):
    write(sandbox.adir / "adapter_config.json", b'{"r": 64}')
    r = run(sandbox, "upload_inputs.sh", INPUTS_REPO="me/inputs", TEST_FILE=str(sandbox.test),
            ADAPTER_DIR=str(sandbox.adir), STUB_PRIVATE=json.dumps({"me/inputs": True}))  # fmt: skip
    assert r.returncode == 1 and "adapter adapter_config.json" in r.stderr and hf_calls(sandbox) == []


def state_file(sb, **over):
    files = {f"adapter/p2r32_v2/{f}": sha((sb.adir / f).read_bytes()) for f in H.ADAPTER_FILES}
    files["data/test_300.jsonl"] = sha(sb.test.read_bytes())
    s = {"inputs_repo": "me/inputs", "inputs_revision": "d" * 40, "tree_commit": sb.commit, "tree_sha256": "e" * 64,
         "files": files, **over}  # fmt: skip
    p = write(sb.dir / "state" / "inputs.json", json.dumps(s))
    return p


def test_launch_refuses_a_bucket_that_is_not_private(sandbox):
    state_file(sandbox)
    for vis in ({"me/inputs": True, "me/out": False}, {"me/inputs": False, "me/out": True}, {"me/inputs": True}):
        sandbox.calls.unlink(missing_ok=True)
        r = run(sandbox, "launch.sh", "mini", "pilot", OUT_BUCKET="me/out", STUB_PRIVATE=json.dumps(vis))
        assert r.returncode == 1 and "not private (refusing)" in r.stderr, r.stderr
        assert hf_calls(sandbox) == []  # neither the job listing nor a submission
    r = run(sandbox, "launch.sh", "mini", "pilot", OUT_BUCKET="me/jobs-artifacts",
            STUB_PRIVATE=json.dumps({"me/inputs": True, "me/jobs-artifacts": True}))  # fmt: skip
    assert r.returncode == 1 and "jobs-artifacts" in r.stderr and hf_calls(sandbox) == []


def test_launch_refuses_a_state_with_other_inputs(sandbox):
    state_file(sandbox, files={})
    r = run(sandbox, "launch.sh", "mini", "pilot", OUT_BUCKET="me/out",
            STUB_PRIVATE=json.dumps({"me/inputs": True, "me/out": True}))  # fmt: skip
    assert r.returncode == 1 and "not the pinned one" in r.stderr and hf_calls(sandbox) == []


@pytest.mark.parametrize("args,window,rf,timeout", [
    (["mini", "pilot"], "w000-004", "1", "90m"),
    (["p2r32_v2", "full", "100", "200"], "w100-200", "0", "195m"),
])  # fmt: skip
def test_launch_submits_one_private_job_and_never_the_token(sandbox, args, window, rf, timeout):
    state_file(sandbox)
    r = run(sandbox, "launch.sh", *args, OUT_BUCKET="me/out", DRY_RUN="1",
            STUB_PRIVATE=json.dumps({"me/inputs": True, "me/out": True}))  # fmt: skip
    assert r.returncode == 0, r.stderr
    calls = hf_calls(sandbox)
    assert [c[:2] for c in calls] == [["jobs", "ls"], ["jobs", "ls"], ["jobs", "run"]]
    run_args = calls[-1]
    assert run_args[2] == "--dry-run"
    flag = lambda f: [run_args[i + 1] for i, a in enumerate(run_args) if a == f]  # noqa: E731
    env = dict(e.split("=", 1) for e in flag("-e"))
    assert flag("--flavor") == ["h200"] and flag("--timeout") == [timeout] and flag("--secrets") == ["HF_TOKEN"]
    assert flag("-v") == ["hf://buckets/me/out:/outputs"] and H.IMAGE in run_args
    assert env["ARM"] == args[0] and env["RF"] == rf and env["INKLING_REV"] == H.MINI_REVISION
    assert env["RUN_ID"] == f"{args[1]}-{sandbox.commit[:12]}" and env["JOB_TIMEOUT_MIN"] == timeout[:-1]
    assert env["INPUTS_REV"] == "d" * 40 and env["TREE_SHA256"] == "e" * 64
    assert any(f"hfeval_key={env['RUN_ID']}_{args[0]}_{window}" == x for x in flag("--label"))
    assert not any("TOKEN" in k for k in env)
    everything = r.stdout + r.stderr + sandbox.calls.read_text()
    assert FAKE_TOKEN not in everything


def test_launch_refuses_when_the_window_is_already_running(sandbox):
    state_file(sandbox)
    hf = Path(sandbox.env["HF_BIN"])
    hf.write_text(hf.read_text() + 'if sys.argv[1:3] == ["jobs", "ls"] and "RUNNING" in sys.argv:\n    print("job123")\n')
    r = run(sandbox, "launch.sh", "mini", "pilot", OUT_BUCKET="me/out", DRY_RUN="1",
            STUB_PRIVATE=json.dumps({"me/inputs": True, "me/out": True}))  # fmt: skip
    assert r.returncode == 1 and "is RUNNING (job123)" in r.stderr
    assert [c[:2] for c in hf_calls(sandbox)] == [["jobs", "ls"]]


def test_fetch_refuses_a_bucket_that_is_not_private(sandbox):
    r = run(sandbox, "fetch.sh", "full-abc", OUT_BUCKET="me/out", STUB_PRIVATE=json.dumps({"me/out": False}))
    assert r.returncode == 1 and "not private" in r.stderr and hf_calls(sandbox) == []


# ---------------------------------------------------------------------------------------------------------- token
def test_scripts_parse():
    for s in SCRIPTS:
        r = subprocess.run(["bash", "-n", str(HFEVAL / s)], capture_output=True, text=True)
        assert r.returncode == 0, (s, r.stderr)


def test_no_script_reads_echoes_or_passes_the_token_by_value():
    texts = {p.name: p.read_text() for p in sorted(HFEVAL.iterdir()) if p.suffix in (".sh", ".py", ".md")}
    for name, t in texts.items():
        code = "\n".join(line for line in t.splitlines() if not line.lstrip().startswith("#"))
        assert not re.search(r"\$\{?HF_TOKEN", code), f"{name} expands $HF_TOKEN"
        assert not re.search(r"(echo|printf|print|log)\b[^\n]*HF_TOKEN", code, re.I) or name.endswith(".md"), name
        assert "huggingface/token" not in code.replace("~/.cache/huggingface/token", ""), f"{name} reads the token file"
        assert not re.search(r"get_token|HfFolder|\.token\b", code), f"{name} reads the token"
        assert not re.search(r"--secrets[ =]+HF_TOKEN=", code) and "--secrets-file" not in code, name
        assert not re.search(r"^\s*set\s+-[a-z]*x", code, re.M) and "xtrace" not in code, f"{name} traces commands"
        assert not re.search(r"\b(printenv|env)\s*(\||$|>)", code, re.M), f"{name} dumps the environment"
        assert not re.search(r"hf_[A-Za-z0-9]{30,}", t), f"{name} holds a token-shaped string"
    assert "--secrets HF_TOKEN" in texts["launch.sh"]
    assert "unset HF_TOKEN" in texts["job_entry.sh"]


# ------------------------------------------------------------------------------------ the job, end to end, stubbed
STUB_HARNESS = '''
import argparse, hashlib, json, os, sys
from pathlib import Path
p = argparse.ArgumentParser()
for a in ("--mode", "--data", "--start_idx", "--end_idx", "--out", "--arms", "--models", "--effort", "--experts",
          "--max_new_tokens", "--batch_size", "--time_budget_min"):
    p.add_argument(a)
p.add_argument("--merge_adapter", action="store_true")
a = p.parse_args()
rows = [json.loads(x) for x in Path(a.data).read_text().splitlines()][int(a.start_idx):int(a.end_idx)]
out = Path(a.out)
if a.mode == "router_features":
    npz = b"features" + json.dumps([r["id"] for r in rows]).encode()
    (out / "router_features.npz").write_bytes(npz)
    (out / "router_features.json").write_text(json.dumps({"start_idx": int(a.start_idx), "end_idx": int(a.end_idx),
        "n": len(rows), "npz_sha256": hashlib.sha256(npz).hexdigest()}))
    sys.exit(0)
assert os.environ.get("HF_HUB_OFFLINE") == "1" and "HF_TOKEN" not in os.environ
rec = out / "records.jsonl"
done = [json.loads(x)["id"] for x in rec.read_text().splitlines()] if rec.exists() else []
(out / "fingerprint.json").write_text(json.dumps({"arms": a.arms, "models": a.models}))
(out / "records.lock").write_text("")
budget = int(os.environ["STUB_MAX_NEW"])
with open(rec, "a") as f:
    for r in rows:
        if r["id"] in done:
            continue
        if budget == 0:
            sys.exit(3)
        budget -= 1
        print("item", r["id"], r["prompt"], "correct=True")  # per-item lines: eval_stdout.log only
        f.write(json.dumps({"arm": a.arms, "id": r["id"], "total_sec": 2.0}) + "\\n")
sys.exit(0)
'''

STUB_HUB = '''
import hashlib, json, os, shutil
from pathlib import Path
from types import SimpleNamespace
FIX = Path(os.environ["STUB_FIXTURES"])
def _src(repo_type):
    return FIX / ("inputs" if repo_type == "dataset" else "model")
def snapshot_download(repo, repo_type=None, revision=None, local_dir=None, allow_patterns=None):
    src = _src(repo_type)
    dst = Path(local_dir) if local_dir else Path(os.environ["HF_HOME"]) / "hub" / "snapshots" / revision
    for f in src.rglob("*"):
        rel = f.relative_to(src).as_posix()
        if f.is_file() and (allow_patterns is None or rel in allow_patterns):
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst / rel)
    return str(dst)
class HfApi:
    def repo_info(self, ident, repo_type=None):
        return SimpleNamespace(private=True, sha="c" * 40)
    def list_repo_tree(self, repo, revision=None, repo_type=None, recursive=True, expand=True):
        src = _src(repo_type)
        return [SimpleNamespace(path=f.relative_to(src).as_posix(), size=f.stat().st_size, blob_id="x",
                                lfs=SimpleNamespace(sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
                for f in src.rglob("*") if f.is_file()]
'''


@pytest.fixture
def jobbox(tmp_path):
    """A stub tree (stub halo / competition / harness, the real hfeval), packed as the job's tree.tar; fixtures for
    the inputs and the model; a python3 on PATH that no-ops pip / nltk and sees the stub huggingface_hub."""
    tree = tmp_path / "tree"
    shutil.copytree(HFEVAL, tree / "research/elastic_loop/hfeval", ignore=shutil.ignore_patterns("runs", "state", "__pycache__"))
    write(tree / "halo/__init__.py", "")
    write(tree / "competition/__init__.py", "")
    write(tree / "competition/elastic_loop.py", "from types import SimpleNamespace\nGRADER_VERSION = 'v6'\n"
          "CE = SimpleNamespace(CAPABILITY_GRADER_VERSION='cap6')\n"
          "def sympy_equal(a, b):\n    return b.endswith('12}')\n")  # fmt: skip
    write(tree / "scripts/benchmarks/inkling2_elastic_eval.py", STUB_HARNESS)
    weights, cfg = b"W", b"{}"
    data = b"".join(json.dumps({"id": f"t{i}", "prompt": f"SEALED-PROMPT-{i}"}).encode() + b"\n" for i in range(300))
    src = (tree / "research/elastic_loop/hfeval/hfeval.py").read_text()
    src = src.replace(H.ADAPTER_FILES["adapter_model.safetensors"], sha(weights))
    src = src.replace(H.ADAPTER_FILES["adapter_config.json"], sha(cfg)).replace(H.TEST_SHA256, sha(data))
    (tree / "research/elastic_loop/hfeval/hfeval.py").write_text(src)
    fx = tmp_path / "fixtures"
    write(fx / "inputs/adapter/p2r32_v2/adapter_model.safetensors", weights)
    write(fx / "inputs/adapter/p2r32_v2/adapter_config.json", cfg)
    write(fx / "inputs/data/test_300.jsonl", data)
    write(fx / "model/config.json", b'{"model_type": "inkling2_loop"}')
    write(fx / "model/model.safetensors", b"mini weights")
    j = tmp_path / "job"
    (j / "boot").mkdir(parents=True)
    subprocess.run(["tar", "-cf", str(j / "boot/tree.tar"), "-C", str(tree), "."], check=True)
    write(tmp_path / "stubs/huggingface_hub/__init__.py", STUB_HUB)
    bin_ = tmp_path / "bin"
    py = write(bin_ / "python3", textwrap.dedent(f"""\
        #!/bin/sh
        if [ "$1" = -m ] && {{ [ "$2" = pip ] || [ "$2" = nltk.downloader ]; }}; then exit 0; fi
        PYTHONPATH={tmp_path / 'stubs'}${{PYTHONPATH:+:$PYTHONPATH}} exec {sys.executable} "$@"
        """))
    py.chmod(0o755)
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp_path), "HF_TOKEN": FAKE_TOKEN,
           "STUB_FIXTURES": str(fx), "HFEVAL_JOB_ROOT": str(j), "OUT_ROOT": str(tmp_path / "outputs/hfeval"),
           "SYNC_SEC": "1", "ARM": "mini", "MODE": "pilot", "START": "0", "END": "4", "RUN_ID": "pilot-abc",
           "ARMS_ARG": "mini:3", "RF": "1", "INPUTS_REPO": "me/inputs", "INPUTS_REV": "d" * 40,
           "TREE_COMMIT": "a" * 40, "INKLING_REV": H.MINI_REVISION, "JOB_TIMEOUT_MIN": "120"}  # fmt: skip
    return SimpleNamespace(j=j, env=env, out=tmp_path / "outputs/hfeval", tmp=tmp_path)


def run_job(jb, **env):
    """One attempt on a fresh container disk (all but the boot tar); the entry logs stdout and stderr together."""
    for d in ("tree", "inputs", "hf", "out", "tmp", "nltk_data"):
        if (jb.j / d).exists():
            subprocess.run(["chmod", "-R", "u+w", str(jb.j / d)], check=True)
            shutil.rmtree(jb.j / d)
    r = subprocess.run(["bash", str(HFEVAL / "job_entry.sh")], env={**jb.env, **env}, capture_output=True,
                       text=True, timeout=120)  # fmt: skip
    return SimpleNamespace(returncode=r.returncode, out=r.stdout + r.stderr)


def test_job_resumes_from_its_journal_and_keeps_the_sealed_text_out_of_its_log(jobbox):
    dest = jobbox.out / "pilot-abc" / "mini" / "w000-004"
    r1 = run_job(jobbox, STUB_MAX_NEW="2")
    assert r1.returncode == 3, r1.out
    st = json.loads((dest / "status.json").read_text())
    assert st["eval_exit"] == 3 and st["router_features_exit"] == 0 and st["timing"]["records"] == 2
    assert not (dest / "lease.json").exists() and not (dest / "eval/records.lock").exists()
    assert H.verify_window(dest)["status"]["eval_exit"] == 3

    r2 = run_job(jobbox, STUB_MAX_NEW="10")
    assert r2.returncode == 0, r2.out
    assert "restored" in r2.out and "verified, kept" in r2.out
    ids = [json.loads(x)["id"] for x in (dest / "eval/records.jsonl").read_text().splitlines()]
    assert ids == ["t0", "t1", "t2", "t3"]
    assert len((dest / "attempts.jsonl").read_text().splitlines()) == 2
    rep = H.merge_run(jobbox.out / "pilot-abc")
    assert rep["complete"] and rep["arms"]["mini"]["rows"] == 4

    logs = r1.out + r2.out
    logs += "".join(p.read_text() for p in dest.glob("job-*.log"))
    assert "SEALED-PROMPT" not in logs and FAKE_TOKEN not in logs
    assert "SEALED-PROMPT" in (dest / "eval/eval_stdout.log").read_text()  # the per-item lines stay in the bucket
    for p in jobbox.out.rglob("*"):
        assert not p.is_file() or FAKE_TOKEN.encode() not in p.read_bytes(), p


def test_job_refuses_a_window_another_job_holds(jobbox):
    dest = jobbox.out / "pilot-abc" / "mini" / "w000-004"
    write(dest / "lease.json", '{"attempt": "other"}')
    r = run_job(jobbox, STUB_MAX_NEW="10")
    assert r.returncode == 1 and "another job holds this window" in r.out
    assert json.loads((dest / "lease.json").read_text())["attempt"] == "other"  # left to its holder
    r = run_job(jobbox, STUB_MAX_NEW="10", LEASE_STALE_SEC="0")
    assert r.returncode == 0 and "taking over a stale lease" in r.out, r.out


def test_job_refuses_inputs_that_are_not_the_pins(jobbox):
    write(jobbox.tmp / "fixtures/inputs/data/test_300.jsonl", b'{"id": "x"}\n')
    r = run_job(jobbox, STUB_MAX_NEW="10")
    assert r.returncode == 1 and "test_300.jsonl" in r.out
    assert not (jobbox.out / "pilot-abc/mini/w000-004/eval").exists()


def test_usage_sums_every_attempt_and_projects_the_full_run(tmp_path):
    run = tmp_path / "pilot-x"
    for arm, sec in (("mini", 60.0), ("p2r32_v2", 40.0)):
        d = make_window(run, arm, 0, 4, ["a", "b", "c", "d"], mode="pilot")
        recs = [{"arm": H.ARMS[arm]["arms"], "id": i, "total_sec": sec} for i in "abcd"]
        write(d / "eval/records.jsonl", "".join(json.dumps(r) + "\n" for r in recs))
        att = [{"timing": {"wall_s": 1800, "setup_s": 900}}, {"timing": {"wall_s": 1800, "setup_s": 600}}]
        write(d / "attempts.jsonl", "".join(json.dumps(a) + "\n" for a in att))
    u = H.usage(run, 5.0, windows_per_arm=3)
    assert u["wall_h"] == 2.0 and u["cost"] == 10.0
    m = u["arms"]["mini"]
    assert (m["attempts"], m["items"], m["mean_sec_per_item"], m["mean_setup_s"]) == (2, 4, 60.0, 750)
    assert m["projected_300_h"] == round((3 * 750 + 300 * 60) / 3600, 2)


# ------------------------------------------------------------------------------------------ specdec (router v3)
ARMS3 = "specp1:12:3.0,specp1:12:3.0:look2x15,specp1:12:3.0:look2x15@4608"


def test_specdec_pins_and_calb_file(tmp_path):
    assert H.specdec_pins()[H.CALB_IN_REPO] == H.CALB_SHA256 and H.CALB_IN_REPO == "data/calB_ids.txt"
    local = Path.home() / "hfeval-private/calB_ids.txt"
    if local.is_file():  # the pinned file itself (ids only)
        assert H.check_calb_file(local) == H.CALB_SHA256
    p = write(tmp_path / "calB_ids.txt", "".join(f"x{i}\n" for i in range(180)))
    with pytest.raises(SystemExit, match="calB_ids.txt"):
        H.check_calb_file(p)


def test_specdec_launch_args(capsys, monkeypatch):
    def args(*a, **env):
        for k in ("SPEC_ARMS", "SPEC_DECISIONS"):
            monkeypatch.delenv(k, raising=False)
        for k, v in env.items():
            monkeypatch.setenv(k, v)
        H.main(["launch-args", "specdec", *a])
        return dict(line.split("=", 1) for line in capsys.readouterr().out.split())

    out = args("calB-n180", "0", "4", SPEC_ARMS=ARMS3)
    assert (out["MODE"], out["ARMS_ARG"], out["WINDOW"], out["DECISIONS"]) == ("specdec-calB-n180", ARMS3, "s00of04", "all")
    out = args("n40", "1", "2")
    assert (out["MODE"], out["ARMS_ARG"]) == ("specdec-n40", "specp1:12:3.0")
    assert args("calB-n12", "0", "1", SPEC_DECISIONS="first")["DECISIONS"] == "first"
    for ok in ("specp1:5", "specp1:12:3.0@4608", "specp1:8:look3-5x8", "specp1:12:look2x15"):
        assert args("n4", "0", "1", SPEC_ARMS=ok)["ARMS_ARG"] == ok
    for bad_mode in ("calB-n181", "n181", "calA-n4", "calB-n0"):
        with pytest.raises(SystemExit):
            args(bad_mode, "0", "1")
    for bad_arms in ("specp1:12:3.0#x", "specp1:12:3.0 ,specp1:5", "specp2:5", "specp1:12:look2x15:3.0",
                     "specp1:5,specp1:5", "specp1:12@"):  # fmt: skip
        with pytest.raises(SystemExit):
            args("n4", "0", "1", SPEC_ARMS=bad_arms)
    with pytest.raises(SystemExit):
        args("n4", "0", "1", SPEC_DECISIONS="some")


STUB_SMOKE = '''
import json, sys
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
(out / "argv.json").write_text(json.dumps(a))
val = lambda k: a[a.index(k) + 1]
fp = {"mode": "fresh" if "--ids" in a else "records", "ids_sha256": None, "arms": val("--arms").split(","),
      "n": int(val("--n")), "code_commit": "c", "max_new_tokens": 3072, "arm_caps": {}, "effort": "high",
      "decisions": val("--decisions"), "spec_protocol": "specdec-v3", "shard": val("--shard"), "selected_ids": ["x", "y"]}
(out / "fingerprint.json").write_text(json.dumps(fp))
(out / "pairs.jsonl").write_text('{"id": "x"}\\n{"id": "y"}\\n')
(out / "summary.json").write_text(json.dumps({"complete": True}))
for k in ("--records", "--ids", "--data"):
    if k in a:
        assert Path(a[a.index(k) + 1]).is_file(), k
print("stub smoke ran")
sys.exit(0)
'''


@pytest.fixture
def specdec_box(tmp_path):
    """job_entry.sh -> job_specdec.sh on stubs: the real hfeval (pins patched to small fixtures), a stub
    specdec_smoke.py that records its argv; inputs and model fixtures served by the stub huggingface_hub."""
    tree = tmp_path / "tree"
    shutil.copytree(HFEVAL, tree / "research/elastic_loop/hfeval", ignore=shutil.ignore_patterns("runs", "state", "__pycache__"))
    write(tree / "halo/__init__.py", "")
    write(tree / "competition/__init__.py", "")
    write(tree / "competition/elastic_loop.py", "")
    write(tree / "research/elastic_loop/router_v2/specdec_smoke.py", STUB_SMOKE)
    fx = tmp_path / "fixtures"
    files = {"adapter/p2r32_v2/adapter_model.safetensors": b"W2", "adapter/p2r32_v2/adapter_config.json": b"{2}",
             "adapter/p1r64_v2/adapter_model.safetensors": b"W1", "adapter/p1r64_v2/adapter_config.json": b"{1}",
             "data/cal_a1_mini3.jsonl": rows([f"a{i}" for i in range(180)]),
             "data/cal_mixed_360.jsonl": rows([f"a{i}" for i in range(180)] + [f"b{i}" for i in range(180)]),
             "data/calB_ids.txt": "".join(f"b{i}\n" for i in range(180)).encode()}  # fmt: skip
    for rel, b in files.items():
        write(fx / "inputs" / rel, b)
    src = (tree / "research/elastic_loop/hfeval/hfeval.py").read_text()
    for real, rel in ((H.ADAPTER_FILES["adapter_model.safetensors"], "adapter/p2r32_v2/adapter_model.safetensors"),
                      (H.ADAPTER_FILES["adapter_config.json"], "adapter/p2r32_v2/adapter_config.json"),
                      (H.P1_FILES["adapter_model.safetensors"], "adapter/p1r64_v2/adapter_model.safetensors"),
                      (H.P1_FILES["adapter_config.json"], "adapter/p1r64_v2/adapter_config.json"),
                      (H.CAL_SHA256, "data/cal_a1_mini3.jsonl"), (H.CALDATA_SHA256, "data/cal_mixed_360.jsonl"),
                      (H.CALB_SHA256, "data/calB_ids.txt")):  # fmt: skip
        assert real in src
        src = src.replace(real, sha(files[rel]))
    (tree / "research/elastic_loop/hfeval/hfeval.py").write_text(src)
    write(fx / "model/config.json", b'{"model_type": "inkling2_loop"}')
    j = tmp_path / "job"
    (j / "boot").mkdir(parents=True)
    subprocess.run(["tar", "-cf", str(j / "boot/tree.tar"), "-C", str(tree), "."], check=True)
    write(tmp_path / "stubs/huggingface_hub/__init__.py", STUB_HUB)
    bin_ = tmp_path / "bin"
    py = write(bin_ / "python3", textwrap.dedent(f"""\
        #!/bin/sh
        if [ "$1" = -m ] && {{ [ "$2" = pip ] || [ "$2" = nltk.downloader ]; }}; then exit 0; fi
        PYTHONPATH={tmp_path / 'stubs'}${{PYTHONPATH:+:$PYTHONPATH}} exec {sys.executable} "$@"
        """))
    py.chmod(0o755)
    env = {"PATH": f"{bin_}:{os.environ['PATH']}", "HOME": str(tmp_path), "HF_TOKEN": FAKE_TOKEN,
           "STUB_FIXTURES": str(fx), "HFEVAL_JOB_ROOT": str(j), "OUT_ROOT": str(tmp_path / "outputs/hfeval"),
           "SYNC_SEC": "1", "ARM": "specdec", "START": "1", "END": "4", "RUN_ID": "specdec-v3test",
           "ARMS_ARG": ARMS3, "RF": "0", "INPUTS_REPO": "me/inputs", "INPUTS_REV": "d" * 40,
           "TREE_COMMIT": "a" * 40, "INKLING_REV": H.MINI_REVISION, "JOB_TIMEOUT_MIN": "240"}  # fmt: skip
    return SimpleNamespace(j=j, env=env, out=tmp_path / "outputs/hfeval", tmp=tmp_path, fx=fx)


@pytest.mark.parametrize("mode,fresh", [("specdec-calB-n180", True), ("specdec-n40", False)])
def test_specdec_job_passes_the_fresh_set_and_the_arms(specdec_box, mode, fresh):
    r = run_job(specdec_box, MODE=mode, DECISIONS="first")
    assert r.returncode == 0, r.out
    dest = specdec_box.out / "specdec-v3test" / "specdec" / "s01of04"
    argv = json.loads((dest / "specdec" / "argv.json").read_text())
    val = lambda k: argv[argv.index(k) + 1]  # noqa: E731
    assert val("--arms") == ARMS3 and val("--n") == mode.rsplit("n", 1)[1] and val("--shard") == "1/4"
    assert val("--decisions") == "first" and val("--max_new_tokens") == "3072"
    assert val("--records").endswith("data/cal_a1_mini3.jsonl")  # stored-record mode: the pool; fresh: the guard
    assert ("--ids" in argv) == fresh and (not fresh or val("--ids").endswith("data/calB_ids.txt"))
    inputs = json.loads((dest / "inputs.json").read_text())["files"]
    assert inputs["data/calB_ids.txt"] == sha((specdec_box.fx / "inputs/data/calB_ids.txt").read_bytes())
    st = json.loads((dest / "status.json").read_text())
    assert st["eval_exit"] == 0 and st["mode"] == mode
    assert FAKE_TOKEN not in r.out


def test_specdec_job_refuses_an_unpinned_ids_file_and_bad_settings(specdec_box):
    r = run_job(specdec_box, MODE="specdec-calB-n180", DECISIONS="sometimes")
    assert r.returncode == 1 and "DECISIONS" in r.out
    r = run_job(specdec_box, MODE="specdec-calA-n180")
    assert r.returncode == 1 and "MODE" in r.out
    write(specdec_box.fx / "inputs/data/calB_ids.txt", b"b0\n")
    r = run_job(specdec_box, MODE="specdec-calB-n180")
    assert r.returncode == 1 and "calB_ids.txt" in r.out


def test_specdec_fetched_run_is_verified_per_shard(specdec_box):
    for i in range(2):
        r = run_job(specdec_box, MODE="specdec-calB-n4", START=str(i), END="2")
        assert r.returncode == 0, r.out
    run = specdec_box.out / "specdec-v3test"
    rep = H.verify_specdec_run(run)
    assert rep["complete"] and set(rep["shards"]) == {"s00of02", "s01of02"} and rep["fingerprint"]["mode"] == "fresh"
    assert all(v["pairs"] == 2 and v["exit"] == 0 for v in rep["shards"].values())
    shutil.rmtree(run / "specdec" / "s01of02")
    assert not H.verify_specdec_run(run)["complete"]  # a missing shard
    p = run / "specdec" / "s00of02" / "specdec" / "pairs.jsonl"
    p.write_text(p.read_text() + '{"id": "z"}\n')
    with pytest.raises(SystemExit, match="differ from outputs.json"):
        H.verify_specdec_run(run)
