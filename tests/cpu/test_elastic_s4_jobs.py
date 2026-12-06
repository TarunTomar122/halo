"""Elastic-Loop Stage 4+ training-side jobs (research/elastic_loop/jobs: s4_common.sh, s4_checks.py,
halo-el-s4-freeze.sbatch, halo-el-s4-train.sbatch, hfjobs_train*.sh), against Astra's review of 469bb7d2 (findings 1-5,
9 and the training side of 12) and its confirmation at a45616ff (findings 1-7): the shell files parse; the tree is
exactly the inventory of the pinned commit (manifest from git archive, outside the tree, digest pinned); the freeze
publishes freeze_ok.json only when every evidence check holds and the training preflight accepts only the record whose
digest the operator pinned, with the complete check set, consistent post-merge / stats digests and one Mini base; the
trainer reads a job-private snapshot of the verified bytes; the selection is re-validated in full on every read; the
HF launcher names only approved private buckets and the job writes each execution to a fresh, verified run directory.
The conditional p1 anneal authenticates its parent before warm-starting from a private copy of it, and is cluster-only.
The shell-level tests run the real jobs over a stub tree (stub halo / competition / trainer / hf) and need bash >= 4.4,
flock and GNU tools; they skip elsewhere. No torch, no GPU, no network."""

from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
JOBS = ROOT / "research" / "elastic_loop" / "jobs"
CONFIGS = ROOT / "research" / "elastic_loop" / "configs"
LIST = ROOT / "research" / "elastic_loop" / "training_exclusions.json"
REVIEWED_BUILD = "b45c170aa2e0a881"
REVIEWED_LIST_SHA = "877940717d9bab6d07c4a682122bb72ee1bc5e617ffa7ec473ea854bd2682a6b"
TREE_C = "a" * 40
MINI_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # the project's Mini (PLAN.md section 1)
OFF_PLAN_REV = "c" * 40  # confirm 2f11765a finding 5: the review's synthetic full revision
MINI_ID = {"repo": "thinkingmachines/Inkling-2-Mini", "revision": MINI_REV,
           "config_sha256": hashlib.sha256(b"{}").hexdigest(), "index_sha256": None}  # fmt: skip
SHELL_FILES = ["s4_common.sh", "halo-el-s4-freeze.sbatch", "halo-el-s4-train.sbatch", "hfjobs_train.sh",
               "hfjobs_train_entry.sh"]  # fmt: skip


def _load_checks():
    spec = importlib.util.spec_from_file_location("s4_checks", JOBS / "s4_checks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s4 = _load_checks()


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write_ro(path: Path, data: bytes | str) -> Path:
    if path.exists():
        path.chmod(0o644)
    path.write_bytes(data.encode() if isinstance(data, str) else data)
    path.chmod(0o444)
    return path


def jsonl(rows) -> bytes:
    return b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows)


# --- static ----------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SHELL_FILES)
def test_shell_files_parse(name):
    r = subprocess.run(["bash", "-n", str(JOBS / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_shellcheck_if_available():
    if not shutil.which("shellcheck"):
        pytest.skip("shellcheck not installed")
    r = subprocess.run(["shellcheck", "-S", "error", "-s", "bash", *(str(JOBS / n) for n in SHELL_FILES)],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stdout


def test_jobs_run_strict_and_check_env_sh():
    """Finding 4: every training-side job turns on -euo pipefail (after env.sh, which is not written for -u) and
    stops when env.sh fails; no job pipes a listing into head."""
    for name in ("halo-el-s4-freeze.sbatch", "halo-el-s4-train.sbatch", "hfjobs_train.sh", "hfjobs_train_entry.sh"):
        text = (JOBS / name).read_text()
        assert "set -euo pipefail" in text, name
        assert "| head" not in text and "ls -d" not in text, name
    for name in ("halo-el-s4-freeze.sbatch", "halo-el-s4-train.sbatch"):
        assert 'source "$H/setup/env.sh" || {' in (JOBS / name).read_text()


def test_reviewed_pins_are_recorded():
    """Finding 1: the reviewed build is a constant of s4_common.sh and of the runbook, never read from a manifest."""
    common = (JOBS / "s4_common.sh").read_text()
    assert f"S4_REVIEWED_BUILD_ID={REVIEWED_BUILD}" in common and "EXPECTED_TREE_COMMIT" in common
    runbook = (JOBS / "STAGE4_RUNBOOK.md").read_text()
    assert f"EXPECTED_BUILD_ID={REVIEWED_BUILD}" in runbook and "manifest_mixed.json'))['build_id']" not in runbook
    assert sha(LIST) == REVIEWED_LIST_SHA


# --- JSONL (finding 9) -----------------------------------------------------------------------------------------------


def test_jsonl_rows_split_on_lf_bytes_only():
    rows = [{"id": "a", "prompt": "one two three\x85four"}, {"id": "b", "prompt": "plain"}]
    blob = jsonl(rows)
    assert len(blob.decode().splitlines()) > 2  # what the old reader counted
    assert s4.jsonl_rows(blob) == rows and len(s4.jsonl_records(blob)) == 2
    with pytest.raises(SystemExit, match="blank JSONL record"):
        s4.jsonl_records(blob + b"\n" + blob)
    with pytest.raises(SystemExit, match="does not parse"):
        s4.jsonl_rows(b'{"id": "a"}\n{"id": \n')


def test_build_check_pins_the_build_independently(monkeypatch, tmp_path):
    """Finding 1 + 9: a consistent build under another id is refused against the reviewed pin; the split's rows are
    counted on LF bytes (a U+2028 prompt is one row)."""
    rows = [{"id": f"cal-{i}", "prompt": f"p{i} x"} for i in range(3)]
    (tmp_path / "cal.jsonl").write_bytes(jsonl(rows))

    def build(bid):
        (tmp_path / "manifest_mixed.json").write_text(json.dumps(
            {"build_id": bid, "files": {"cal.jsonl": {"sha256": sha(tmp_path / "cal.jsonl"), "n": 3}}}))  # fmt: skip
        monkeypatch.setattr(
            s4, "_bench", lambda: types.SimpleNamespace(load_expansion_build=lambda p: {"build_id": bid})
        )

    build(REVIEWED_BUILD)
    assert s4.check_build(str(tmp_path), "cal.jsonl", 3, REVIEWED_BUILD)["rows"] == 3
    build("058cf79f00000000")  # a superseded build: same split bytes, internally consistent
    with pytest.raises(SystemExit, match="is not the reviewed"):
        s4.check_build(str(tmp_path), "cal.jsonl", 3, REVIEWED_BUILD)
    with pytest.raises(SystemExit, match="not 16 hex"):
        s4.check_build(str(tmp_path), "cal.jsonl", 3, "")


# --- the freeze world -------------------------------------------------------------------------------------------------


def listed_ids() -> list[str]:
    return s4.listed_s3_ids(LIST)


def freeze_world(traces: Path, report_dir: Path, build_id: str = REVIEWED_BUILD) -> dict:
    """A consistent Step-3 output: corpus (incl. a U+2028 row and general rows), p1 subset, merge stats, post_merge."""
    traces.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"id": f"s3-{i}", "domain": "math", "source": "s3", "messages": [{"role": "user", "content": f"q{i} "}]}
            for i in range(30)]  # fmt: skip
    rows += [{"id": f"g-{i}", "domain": ("gen_if", "gen_chat")[i % 2], "source": ("ifeval_like", "chat_pool")[i % 2],
              "messages": [{"role": "user", "content": f"g{i}"}]} for i in range(14)]  # fmt: skip
    corpus, p1 = traces / "verified_traces_s4p_all.jsonl", traces / "verified_traces_s4p_p1.jsonl"
    corpus.write_bytes(jsonl(rows))
    p1.write_bytes(jsonl(rows[::2]))
    ex = {"sha256": REVIEWED_LIST_SHA, "excluded_s3_ids": listed_ids(), "raw_s3_rows": 541, "retained_s3_rows": 536}
    stats = {"rows": len(rows), "domains": {"math": 30}, "general": 14, "sha256": sha(corpus),
             "corpus": {"pass": True}, "expansion": {"build_id": build_id, "quotas": {}},
             "p1": {"file": str(p1), "rows": len(rows[::2]), "max_tokens": 1024, "sha256": sha(p1)},
             "training_exclusions": {**ex, "ids": [], "dropped": 5}}  # fmt: skip
    (traces / "verified_traces_s4p_all.jsonl.stats.json").write_text(json.dumps(stats))
    pm = {"pass": True, "problems": [], "hits": 0, "file": str(corpus), "rows": len(rows), "sha256": sha(corpus),
          "p1": {"sha256": sha(p1), "max_tokens": 1024}, "expansion": {"build_id": build_id},
          "training_exclusions": dict(ex)}  # fmt: skip
    report = report_dir / "decontam_report.json"
    report.write_text(json.dumps({"post_merge": pm}))
    return {"corpus": corpus, "p1": p1, "stats": traces / "verified_traces_s4p_all.jsonl.stats.json", "report": report,
            "freeze_ok": traces / "freeze_ok.json"}  # fmt: skip


def run_freeze(w: dict, build_id: str = REVIEWED_BUILD, tree: str = TREE_C, mini: dict = MINI_ID) -> None:
    s4.main(["freeze-evidence", "--corpus", str(w["corpus"]), "--p1", str(w["p1"]), "--report", str(w["report"]),
             "--out", str(w["freeze_ok"]), "--list", str(LIST), "--list_sha", REVIEWED_LIST_SHA, "--build_id", build_id,
             "--tree", tree, "--raw", "541", "--kept", "536", "--mini", json.dumps(mini)])  # fmt: skip


def verify(w: dict, key: str = "all", **kw) -> dict:
    """The preflight; ``expected_sha`` defaults to the record's CURRENT digest (a re-pinned tampered record), so each
    deeper check is exercised; test_a_tampered_record_fails_the_original_pin covers the operator's real pin."""
    args = {"freeze_ok": str(w["freeze_ok"]), "key": key, "corpus": str(w["corpus" if key == "all" else "p1"]),
            "list_path": str(LIST), "want_list_sha": REVIEWED_LIST_SHA, "build_id": REVIEWED_BUILD,
            "tree_commit": TREE_C, "raw": 541, "kept": 536, "stats": str(w["stats"]), "mini": MINI_ID, **kw}  # fmt: skip
    args.setdefault("expected_sha", sha(w["freeze_ok"]) if w["freeze_ok"].exists() else "0" * 64)
    return s4.verify_freeze(**args)


def frozen(tmp_path) -> dict:
    w = freeze_world(tmp_path / "traces", tmp_path / "general")
    for k in ("corpus", "p1", "stats"):
        w[k].chmod(0o444)
    run_freeze(w)
    return w


def test_freeze_publishes_one_read_only_record_after_every_check(tmp_path, capsys):
    w = frozen(tmp_path)
    rec = json.loads(w["freeze_ok"].read_text())
    assert s4.read_only(w["freeze_ok"]) and all(v is True for v in rec["checks"].values())
    assert rec["build_id"] == REVIEWED_BUILD and rec["tree_commit"] == TREE_C
    assert rec["training_exclusions"] == {"sha256": REVIEWED_LIST_SHA, "excluded_s3_ids": listed_ids(),
                                          "raw_s3_rows": 541, "retained_s3_rows": 536}  # fmt: skip
    assert rec["corpus"]["sha256"] == sha(w["corpus"]) and rec["corpus"]["rows"] == 44
    assert rec["p1"]["sha256"] == sha(w["p1"]) and rec["post_merge"]["pass"] is True
    assert verify(w)["corpus_rows"] == 44 and verify(w, "p1")["corpus_rows"] == 22


FREEZE_MUTATIONS = {  # the review's probes: each failed freeze; none may leave a record
    "build id in both sidecars": lambda st, pm: (st["expansion"].update(build_id="058cf79f00000000"),
                                                 pm["expansion"].update(build_id="058cf79f00000000")),
    "list digest": lambda st, pm: (st["training_exclusions"].update(sha256="0" * 64),
                                   pm["training_exclusions"].update(sha256="0" * 64)),
    "excluded ids": lambda st, pm: (st["training_exclusions"].update(excluded_s3_ids=["x"]),
                                    pm["training_exclusions"].update(excluded_s3_ids=["x"])),
    "raw count": lambda st, pm: (st["training_exclusions"].update(raw_s3_rows=540),
                                 pm["training_exclusions"].update(raw_s3_rows=540)),
    "retained count": lambda st, pm: (st["training_exclusions"].update(retained_s3_rows=537),
                                      pm["training_exclusions"].update(retained_s3_rows=537)),
    "corpus sha": lambda st, pm: (st.update(sha256="0" * 64), pm.update(sha256="0" * 64)),
    "p1 sha": lambda st, pm: (st["p1"].update(sha256="0" * 64), pm["p1"].update(sha256="0" * 64)),
    "p1 limit": lambda st, pm: (st["p1"].update(max_tokens=2048), pm["p1"].update(max_tokens=2048)),
    "post_merge pass": lambda st, pm: pm.update({"pass": False}),
    "post_merge hits": lambda st, pm: pm.update(hits=1),
    "merge corpus pass": lambda st, pm: st["corpus"].update({"pass": False}),
    "rows": lambda st, pm: st.update(rows=43),
}  # fmt: skip


@pytest.mark.parametrize("probe", sorted(FREEZE_MUTATIONS))
def test_a_failed_freeze_publishes_nothing_and_training_refuses(tmp_path, probe):
    """Finding 2: freeze_ok.json is written only after the last check; training then has nothing to accept."""
    w = freeze_world(tmp_path / "traces", tmp_path / "general")
    st, rep = json.loads(w["stats"].read_text()), json.loads(w["report"].read_text())
    FREEZE_MUTATIONS[probe](st, rep["post_merge"])
    w["stats"].write_text(json.dumps(st))
    w["report"].write_text(json.dumps(rep))
    with pytest.raises(SystemExit, match="freeze evidence"):
        run_freeze(w)
    assert not w["freeze_ok"].exists() and not list(w["freeze_ok"].parent.glob(".freeze_ok*"))
    with pytest.raises(SystemExit, match="no freeze record"):
        verify(w)


def test_the_freeze_refuses_another_tree_or_build_pin(tmp_path):
    w = freeze_world(tmp_path / "traces", tmp_path / "general", build_id="058cf79f00000000")
    with pytest.raises(SystemExit, match="expansion build id"):
        run_freeze(w)
    assert not w["freeze_ok"].exists()


def _rewrite_record(w, fn):
    rec = json.loads(w["freeze_ok"].read_text())
    fn(rec)
    write_ro(w["freeze_ok"], json.dumps(rec))


PREFLIGHT_PROBES = {
    "record writable": (lambda w: w["freeze_ok"].chmod(0o644), "is writable: not a published freeze record"),
    "failed check in the record": (lambda w: _rewrite_record(w, lambda r: r["checks"].update({"list sha256": False})),
                                   "failed checks"),
    "post_merge not passed": (lambda w: _rewrite_record(w, lambda r: r["post_merge"].update({"pass": False})),
                              "post_merge did not pass"),
    "another build": (lambda w: _rewrite_record(w, lambda r: r.update(build_id="058cf79f00000000")), "not the pinned"),
    "another tree": (lambda w: _rewrite_record(w, lambda r: r.update(tree_commit="b" * 40)), "frozen by tree"),
    "list digest": (lambda w: _rewrite_record(w, lambda r: r["training_exclusions"].update(sha256="0" * 64)),
                    "exclusion list"),
    "excluded ids": (lambda w: _rewrite_record(w, lambda r: r["training_exclusions"].update(excluded_s3_ids=[])),
                     "excluded ids are not the list's"),
    "raw count": (lambda w: _rewrite_record(w, lambda r: r["training_exclusions"].update(raw_s3_rows=540)),
                  "Stage-3 rows"),
    "retained count": (lambda w: _rewrite_record(w, lambda r: r["training_exclusions"].update(retained_s3_rows=537)),
                       "Stage-3 rows"),
    "corpus writable": (lambda w: w["corpus"].chmod(0o644), "is writable: not the frozen file"),
    "corpus bytes": (lambda w: write_ro(w["corpus"], w["corpus"].read_bytes().replace(b"q1", b"q9")), "sha256"),
    "corpus rows in the record": (lambda w: _rewrite_record(w, lambda r: r["corpus"].update(rows=45)),
                                  "disagrees with"),
    "schema": (lambda w: _rewrite_record(w, lambda r: r.update(schema="old")), "schema"),
    # confirm review a45616ff finding 2: the check set is complete and exact; digests agree with post_merge and stats
    "one check only": (lambda w: _rewrite_record(w, lambda r: r.update(checks={"post_merge.pass": True})), "missing"),
    "an unknown check": (lambda w: _rewrite_record(w, lambda r: r["checks"].update(extra=True)), "unknown"),
    "post_merge hits": (lambda w: _rewrite_record(w, lambda r: r["post_merge"].update(hits=8)), "8 hits"),
    "post_merge digest": (lambda w: _rewrite_record(w, lambda r: r["post_merge"].update(sha256="0" * 64)),
                          "post_merge digests"),
    "stats pin": (lambda w: _rewrite_record(w, lambda r: r.update(stats_sha256="0" * 64)), "is not the merge stats"),
    "stats writable": (lambda w: w["stats"].chmod(0o644), "is writable: not the frozen merge stats"),
    "stats bytes": (lambda w: write_ro(w["stats"], w["stats"].read_bytes() + b" "), "is not the merge stats"),
    "no Mini base": (lambda w: _rewrite_record(w, lambda r: r.pop("mini")), "no pinned Mini base"),
    "another Mini revision": (lambda w: _rewrite_record(w, lambda r: r["mini"].update(revision="d" * 40)),
                              "no pinned Mini base"),  # confirm 2f11765a finding 5: only the project's revision
    "symlinked corpus": (lambda w: _symlink_to_copy(w["corpus"]), "is a symlink"),
    "symlinked record": (lambda w: _symlink_to_copy(w["freeze_ok"]), "is a symlink"),
}  # fmt: skip


def _symlink_to_copy(path: Path) -> None:
    """``path`` becomes a symlink to a read-only copy of itself (same bytes: only the link is wrong)."""
    other = path.with_name(path.name + ".real")
    other.write_bytes(path.read_bytes())
    other.chmod(0o444)
    path.unlink()
    path.symlink_to(other)


@pytest.mark.parametrize("probe", sorted(PREFLIGHT_PROBES))
def test_the_training_preflight_refuses_each_tampered_freeze(tmp_path, probe):
    """Finding 2: training verifies the record's fields against the pins, the tree's list and the corpus bytes."""
    w = frozen(tmp_path)
    verify(w)
    mutate, msg = PREFLIGHT_PROBES[probe]
    mutate(w)
    with pytest.raises(SystemExit, match=msg):
        verify(w)


def test_a_tampered_record_fails_the_original_pin(tmp_path):
    """Confirm finding 2, the review's probe: a one-row corpus with only its digest / count updated in the record, the
    check set cut to one entry, the old post-merge digest and eight hits, all files 0444. Under the digest the
    successful freeze printed, it is refused; re-pinned to its own digest, the record's contents refuse it too."""
    w = frozen(tmp_path)
    pin = sha(w["freeze_ok"])
    one = jsonl([{"id": "x", "domain": "math", "messages": []}])
    write_ro(w["corpus"], one)
    _rewrite_record(
        w,
        lambda r: (
            r["corpus"].update(sha256=hashlib.sha256(one).hexdigest(), rows=1),
            r.update(checks={"post_merge.pass": True}),
            r["post_merge"].update(hits=8),
        ),
    )
    with pytest.raises(SystemExit, match="is not the pinned EXPECTED_FREEZE_OK_SHA256"):
        verify(w, expected_sha=pin)
    with pytest.raises(SystemExit, match="failed checks"):
        verify(w)
    with pytest.raises(SystemExit, match="not a 64-hex"):
        verify(w, expected_sha="")


def test_a_failed_directory_fsync_withdraws_the_record(tmp_path, monkeypatch):
    """Confirm finding 2: publication raises AND leaves no usable record when the directory fsync fails."""
    w = freeze_world(tmp_path / "traces", tmp_path / "general")
    for k in ("corpus", "p1", "stats"):
        w[k].chmod(0o444)
    real = os.fsync

    def fsync(fd):
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(5, "injected directory fsync error")
        return real(fd)

    monkeypatch.setattr(s4.os, "fsync", fsync)
    with pytest.raises(OSError, match="injected"):
        run_freeze(w)
    assert not w["freeze_ok"].exists() and not list(w["freeze_ok"].parent.glob(".freeze_ok*"))


def test_the_preflight_snapshots_exactly_the_verified_bytes(tmp_path):
    """Confirm finding 3: the trainer's private copy is written from the bytes just verified, never over an existing
    file; a replaced or rewritten snapshot is refused afterwards."""
    w = frozen(tmp_path)
    priv = tmp_path / "private"
    priv.mkdir(mode=0o700)
    out = verify(w, snapshot=str(priv / "corpus.jsonl"))
    snap = Path(out["train_corpus"])
    assert snap.read_bytes() == w["corpus"].read_bytes() and s4.read_only(snap)
    assert out["train_corpus_sha256"] == out["corpus_sha256"] == sha(w["corpus"])
    s4.verify_snapshot(str(snap), out["train_corpus_sha256"], out["train_corpus_id"])
    with pytest.raises(FileExistsError):
        verify(w, snapshot=str(snap))
    other = snap.with_name("other")
    write_ro(other, snap.read_bytes())
    os.replace(other, snap)  # same bytes, another file (a rename-replacement)
    with pytest.raises(SystemExit, match="was replaced"):
        s4.verify_snapshot(str(snap), out["train_corpus_sha256"], out["train_corpus_id"])


def test_a_rooted_snapshot_check_refuses_a_linked_ancestor(tmp_path):
    """Astra confirm 634cb1e1 finding 3 (residual): the post-train and resume checks open the private snapshot beneath
    the job's root, so a directory link below the root is refused even when it leads to the same inode and bytes."""
    w = frozen(tmp_path)
    root = tmp_path / "root"
    priv = root / "out" / "input"
    priv.mkdir(parents=True, mode=0o700)
    out = verify(w, snapshot=str(priv / "corpus.jsonl"))
    snap, want, ident = out["train_corpus"], out["train_corpus_sha256"], out["train_corpus_id"]
    assert s4.verify_snapshot(snap, want, ident, str(root))["sha256"] == want
    assert s4.sha_beneath(str(root), snap) == want
    (root / "real").mkdir()
    os.replace(root / "out", root / "real" / "out")
    (root / "out").symlink_to(root / "real" / "out", target_is_directory=True)  # same files through a link
    assert s4.verify_snapshot(snap, want, ident)["sha256"] == want  # the unrooted reader resolves the link
    with pytest.raises(SystemExit, match="is a symlink"):
        s4.verify_snapshot(snap, want, ident, str(root))
    with pytest.raises(SystemExit, match="is a symlink"):
        s4.sha_beneath(str(root), snap)
    with pytest.raises(SystemExit, match="is not beneath"):
        s4.verify_snapshot(str(tmp_path / "elsewhere.jsonl"), want, ident, str(root))


def test_the_preflight_refuses_pins_other_than_the_record(tmp_path):
    w = frozen(tmp_path)
    with pytest.raises(SystemExit, match="exclusion list"):
        verify(w, want_list_sha="1" * 64)
    with pytest.raises(SystemExit, match="Stage-3 rows"):
        verify(w, kept=535)
    other = tmp_path / "list.json"
    other.write_bytes(LIST.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="exclusion list"):
        verify(w, list_path=str(other))
    with pytest.raises(SystemExit, match="is not the freeze's"):  # confirm finding 5: this job's Mini, in full
        verify(w, mini={**MINI_ID, "config_sha256": "e" * 64})
    with pytest.raises(SystemExit, match="is not the freeze's"):
        verify(w, mini={**MINI_ID, "revision": "d" * 40})
    with pytest.raises(SystemExit, match="is not the project's Mini"):  # confirm 2f11765a finding 5
        verify(w, mini=None, mini_revision="d" * 40)
    assert verify(w, mini=None, mini_revision=MINI_REV)["mini"] == MINI_ID


# --- conditional fallbacks (finding 12) -------------------------------------------------------------------------------


def test_general_share_subset_is_twenty_percent_by_source_in_order():
    gen = {"gen_if", "gen_chat"}
    rows = [{"id": f"m{i}", "domain": "math"} for i in range(800)]
    rows += [{"id": f"i{i}", "domain": "gen_if", "source": "ifeval_like"} for i in range(150)]
    rows += [{"id": f"c{i}", "domain": "gen_chat", "source": "chat_pool"} for i in range(100)]
    rows = [rows[(i * 11) % len(rows)] for i in range(len(rows))]  # interleaved (11 is coprime to 1,050)
    out, rep = s4.general_share_subset(rows, gen)
    general = [r for r in out if r["domain"] in gen]
    assert len(general) == 200 and len(out) == 1000 and len(general) / len(out) == 0.2
    assert rep["per_source"] == {"ifeval_like": 120, "chat_pool": 80}
    assert [r["id"] for r in out] == [r["id"] for r in rows if r in out]  # corpus order kept
    assert s4.general_share_subset(rows, gen) == (out, rep)  # deterministic
    with pytest.raises(SystemExit, match="nothing to downweight"):
        s4.general_share_subset(out, gen, share=0.5)


def test_concise_subset_keeps_short_rows_in_order():
    rows = [{"id": str(i), "n": n} for i, n in enumerate([100, 600, 512, 513, 5])]
    assert [r["id"] for r in s4.concise_subset(rows, lambda r: r["n"])] == ["0", "2", "4"]


def _pins_args(build=REVIEWED_BUILD, tree=TREE_C, w=None):
    out = ["--list", str(LIST), "--list_sha", REVIEWED_LIST_SHA, "--build_id", build, "--tree", tree,
           "--raw", "541", "--kept", "536"]  # fmt: skip
    if w is not None:
        out += ["--expected_sha", sha(w["freeze_ok"]), "--stats", str(w["stats"]), "--mini", json.dumps(MINI_ID)]
    return out


def test_derive_general20_binds_the_freeze_and_verifies(tmp_path, monkeypatch):
    w = frozen(tmp_path)
    from competition import elastic_loop as E  # noqa: PLC0415

    out = tmp_path / "traces" / "verified_traces_s4p_all_g20.jsonl"
    s4.main(["derive", "general20", "--freeze_ok", str(w["freeze_ok"]), "--corpus", str(w["corpus"]),
             "--out", str(out), *_pins_args(w=w)])  # fmt: skip
    rec = json.loads(Path(f"{out}.select.json").read_text())
    rows = s4.jsonl_rows(out.read_bytes())
    general = [r for r in rows if r["domain"] in E.GENERAL_DOMAINS]
    assert rec["conditional"] is True and rec["rows"] == len(rows) and len(general) == round(30 / 4)
    fsha, csha, src = sha(w["freeze_ok"]), sha(w["corpus"]), str(w["corpus"])
    assert s4.verify_derived(str(out), fsha, csha, "general20", src)["corpus_rows"] == len(rows)
    with pytest.raises(SystemExit, match="another freeze record"):
        s4.verify_derived(str(out), "0" * 64, csha, "general20", src)
    with pytest.raises(SystemExit, match="not a concise"):
        s4.verify_derived(str(out), fsha, csha, "concise", src)
    with pytest.raises(SystemExit, match="reproduces the derivation from --source"):
        s4.verify_derived(str(out), fsha, csha, "general20")
    write_ro(out, out.read_bytes()[:-1] + b" \n")
    with pytest.raises(SystemExit, match="sha256"):
        s4.verify_derived(str(out), fsha, csha, "general20", src)
    with pytest.raises(SystemExit, match="written once"):
        s4.main(["derive", "general20", "--freeze_ok", str(w["freeze_ok"]), "--corpus", str(w["corpus"]),
                 "--out", str(out), *_pins_args(w=w)])  # fmt: skip
    with pytest.raises(SystemExit, match="not the pinned"):  # never derived from an unpinned freeze
        s4.main(["derive", "general20", "--freeze_ok", str(w["freeze_ok"]), "--corpus", str(w["corpus"]),
                 "--out", str(tmp_path / "x.jsonl"), *_pins_args(build="058cf79f00000000", w=w)])  # fmt: skip


class _RuamelShim:
    """ruamel.yaml's safe loader, as the job uses it, over PyYAML (the CPU test env has no ruamel)."""

    def __init__(self, typ="safe"):
        assert typ == "safe"

    def load(self, f):
        import yaml  # noqa: PLC0415

        return yaml.safe_load(f)


@pytest.fixture
def ruamel_shim(monkeypatch):
    pytest.importorskip("yaml")
    mod = types.ModuleType("ruamel.yaml")
    mod.YAML = _RuamelShim
    pkg = types.ModuleType("ruamel")
    pkg.yaml = mod
    monkeypatch.setitem(sys.modules, "ruamel", pkg)
    monkeypatch.setitem(sys.modules, "ruamel.yaml", mod)


RECIPES = {  # config: (corpus file, checkpoint dir, passes, rank, lr, epochs)
    "s4_pass2_r32_v2.yaml": ("verified_traces_s4p_all.jsonl", "elastic-s4-pass2-r32-v2", 2, 32, 1e-4, 3),
    "s4_pass1_r64_v2.yaml": ("verified_traces_s4p_p1.jsonl", "elastic-s4-pass1-r64-v2", 1, 64, 1e-4, 3),
    "s4_pass2_r32_v2_g20.yaml": ("verified_traces_s4p_all_g20.jsonl", "elastic-s4-pass2-r32-v2-g20", 2, 32, 1e-4, 3),
    "s4_pass1_r64_v2_anneal.yaml": ("verified_traces_s4p_p1_concise512.jsonl", "elastic-s4-pass1-r64-v2-anneal", 1, 64,
                                    3e-5, 1),
}  # fmt: skip


@pytest.mark.parametrize("cfg", sorted(RECIPES))
def test_the_configs_are_their_recipes(cfg, ruamel_shim, monkeypatch):
    corpus, ck, passes, rank, lr, epochs = RECIPES[cfg]
    monkeypatch.chdir(ROOT)
    out = s4.check_train_config(str(CONFIGS / cfg), f"../data/elastic_loop/traces/{corpus}", f"/x/{ck}", passes, rank,
                                lr, epochs)  # fmt: skip
    assert out["config_sha256"] == sha(CONFIGS / cfg)
    with pytest.raises(SystemExit, match="is not the recipe"):
        s4.check_train_config(str(CONFIGS / cfg), f"../data/elastic_loop/traces/{corpus}", f"/x/{ck}", passes, rank,
                              lr * 2, epochs)  # fmt: skip


@pytest.mark.parametrize(("fallback", "base", "changed"), [
    ("s4_pass2_r32_v2_g20.yaml", "s4_pass2_r32_v2.yaml", {"dataset", "output_dir"}),
    ("s4_pass1_r64_v2_anneal.yaml", "s4_pass1_r64_v2.yaml",
     {"dataset", "output_dir", "learning_rate", "num_train_epochs", "save_total_limit"}),
])  # fmt: skip
def test_the_fallback_configs_change_only_what_the_plan_names(fallback, base, changed):
    yaml = pytest.importorskip("yaml")
    a, b = (yaml.safe_load((CONFIGS / n).read_text()) for n in (fallback, base))
    assert {k for k in a.keys() | b.keys() if a.get(k) != b.get(k)} == changed
    assert (CONFIGS / fallback).read_text().startswith("# CONDITIONAL")


# --- the base (finding 3) --------------------------------------------------------------------------------------------


def test_the_base_is_mini_path_at_a_pinned_revision(tmp_path, monkeypatch):
    pytest.importorskip("huggingface_hub")
    snap = tmp_path / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots" / MINI_REV
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "inkling2_loop"}')
    from huggingface_hub import constants  # noqa: PLC0415

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))  # read at call time
    monkeypatch.setenv("INKLING_REV", MINI_REV)
    monkeypatch.delenv("INKLING_REPO", raising=False)
    monkeypatch.delenv("INKLING_SNAPSHOT", raising=False)
    rec = s4.mini_record(MINI_REV, None)
    assert rec["path"] == str(snap) and rec["config_sha256"] == sha(snap / "config.json")
    for rev, repo, msg in ((MINI_REV[:12], None, "40-hex"), (MINI_REV, "someone/Other-Mini", "is not"),
                           (OFF_PLAN_REV, None, "is not the project's Mini")):  # fmt: skip
        with pytest.raises(SystemExit, match=msg):
            s4.mini_record(rev, repo)
    monkeypatch.setenv("INKLING_SNAPSHOT", str(tmp_path))
    with pytest.raises(SystemExit, match="INKLING_SNAPSHOT"):
        s4.cmd_mini(None)


# --- selection (finding 5) -------------------------------------------------------------------------------------------


def fake_checkpoints(ckdir: Path, epochs: int = 3, losses=(0.05, 0.04, 0.045)) -> None:
    log = []
    for e in range(1, epochs + 1):
        d = ckdir / f"checkpoint-{e * 10}"
        d.mkdir(parents=True)
        (d / "adapter_model.safetensors").write_bytes(os.urandom(64))
        (d / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 64}))
        log.append({"epoch": float(e), "step": e * 10, "eval_loss": 1.0, "eval_distillation_loss": losses[e - 1],
                    "eval_sft_loss": 0.2})  # fmt: skip
        (d / "trainer_state.json").write_text(json.dumps({"log_history": list(log)}))


SEL_BIND = {"corpus_sha256": "c" * 64, "freeze_ok_sha256": "f" * 64, "provenance_sha256": "p" * 64,
            "train_corpus_sha256": "c" * 64, "mini": MINI_ID}  # fmt: skip


def test_the_selection_is_written_once_and_reverified(tmp_path):
    ck = tmp_path / "ck"
    fake_checkpoints(ck)
    bind = dict(SEL_BIND)
    out = tmp_path / "selection.json"
    sel = s4.select_epoch(str(ck), str(out), 3, bind)
    assert sel["selected_epoch"] == 2 and s4.read_only(out)
    assert s4.select_epoch(str(ck), str(out), 3, bind) == sel
    with pytest.raises(SystemExit, match="other inputs"):
        s4.select_epoch(str(ck), str(out), 3, {**bind, "corpus_sha256": "d" * 64})
    (ck / "checkpoint-20" / "adapter_config.json").write_text(json.dumps({"r": 32, "lora_alpha": 128}))
    with pytest.raises(SystemExit, match="differ from the selection"):
        s4.select_epoch(str(ck), str(out), 3, bind)


def _edit_selection(out: Path, fn) -> None:
    doc = json.loads(out.read_text())
    fn(doc)
    write_ro(out, json.dumps(doc, indent=1, sort_keys=True) + "\n")


def _winner_epoch1(doc):
    e1 = doc["epochs"][0]
    doc.update(
        selected=e1["checkpoint"],
        selected_epoch=1,
        selected_sha256=e1["adapter_sha256"],
        selected_config_sha256=e1["adapter_config_sha256"],
    )


SELECTION_PROBES = {  # confirm review a45616ff finding 4: each tampered, incomplete or inconsistent document is refused
    "winner moved to epoch 1 with matching digests": (_winner_epoch1, "not the rule's winner"),
    "winner fields deleted": (lambda d: [d.pop(k) for k in ("selected", "selected_epoch", "selected_sha256",
                                                             "selected_config_sha256")], "keys missing"),
    "an unknown key": (lambda d: d.update(note="x"), "unknown"),
    "an epoch's KL edited": (lambda d: d["epochs"][1].update(eval_distillation_loss=0.01), "differ from the selection"),
    "an epoch dropped": (lambda d: d["epochs"].pop(), "differ from the selection"),
    "the rule": (lambda d: d.update(rule="highest KL"), "schema / rule"),
    "the Mini binding": (lambda d: d["mini"].update(revision="d" * 40), "other inputs"),
    "the freeze binding": (lambda d: d.update(freeze_ok_sha256="0" * 64), "other inputs"),
    "the snapshot binding": (lambda d: d.pop("train_corpus_sha256"), "keys missing"),
}  # fmt: skip


@pytest.mark.parametrize("probe", sorted(SELECTION_PROBES))
def test_every_read_revalidates_the_whole_selection(tmp_path, probe):
    ck, out = tmp_path / "ck", tmp_path / "selection.json"
    fake_checkpoints(ck)
    s4.select_epoch(str(ck), str(out), 3, dict(SEL_BIND))
    fn, msg = SELECTION_PROBES[probe]
    _edit_selection(out, fn)
    before = out.read_bytes()
    with pytest.raises(SystemExit, match=msg):
        s4.select_epoch(str(ck), str(out), 3, dict(SEL_BIND))
    assert out.read_bytes() == before  # the disagreeing file is kept, never rewritten


def test_a_torn_selection_is_refused(tmp_path):
    ck, out = tmp_path / "ck", tmp_path / "selection.json"
    fake_checkpoints(ck)
    s4.select_epoch(str(ck), str(out), 3, dict(SEL_BIND))
    write_ro(out, out.read_bytes()[:-20])
    with pytest.raises(SystemExit, match="selection"):
        s4.select_epoch(str(ck), str(out), 3, dict(SEL_BIND))


@pytest.mark.parametrize(
    ("losses", "msg"), [((0.05, float("nan"), 0.045), "not a finite"), ((0.05, float("inf"), 0.045), "not a finite")]
)
def test_nonfinite_kl_is_refused(tmp_path, losses, msg):
    fake_checkpoints(tmp_path / "ck", losses=losses)
    with pytest.raises(SystemExit, match=msg):
        s4.select_epoch(str(tmp_path / "ck"), str(tmp_path / "s.json"), 3, dict(SEL_BIND))


def test_repeated_checkpoint_steps_are_refused(tmp_path):
    ck = tmp_path / "ck"
    fake_checkpoints(ck)
    state = ck / "checkpoint-30" / "trainer_state.json"
    log = json.loads(state.read_text())["log_history"]
    log[1]["step"] = 10  # epochs 1 and 2 claim the same checkpoint
    state.write_text(json.dumps({"log_history": log}))
    with pytest.raises(SystemExit, match="repeated checkpoint step"):
        s4.select_epoch(str(ck), str(tmp_path / "s.json"), 3, dict(SEL_BIND))


def test_a_tie_goes_to_the_later_epoch(tmp_path):
    fake_checkpoints(tmp_path / "ck", losses=(0.04, 0.04, 0.05))
    sel = s4.select_epoch(str(tmp_path / "ck"), str(tmp_path / "s.json"), 3, dict(SEL_BIND))
    assert sel["selected_epoch"] == 2 and sel["rule"] == s4.SELECTION_RULE


# --- shell level: the real train job over a stub tree ---------------------------------------------------------------


def _shell_ok() -> bool:
    if not (shutil.which("flock") and shutil.which("sha256sum")):
        return False
    v = subprocess.run(["bash", "-c", "echo $((BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1]))"], capture_output=True,
                       text=True).stdout.strip()  # fmt: skip
    return v.isdigit() and int(v) >= 404


shell = pytest.mark.skipif(not _shell_ok(), reason="needs bash >= 4.4, flock and sha256sum (Linux)")

STUB_TRAINER = r"""
import hashlib, json, os, sys
import yaml
args = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--") and "=" in a)
open(os.environ["FAKE_CALLS"], "a").write(json.dumps(sys.argv[1:]) + "\n")
ck, mode = args["output_dir"], os.environ.get("FAKE_TRAIN", "ok")
cfg = yaml.safe_load(open(sys.argv[1]))
data, epochs = cfg["dataset"][0], int(float(cfg["num_train_epochs"]))
init = args.get("init_adapter_from")
if init:  # the warm start: what the trainer would load
    files = {n: hashlib.sha256(open(os.path.join(init, n), "rb").read()).hexdigest() for n in sorted(os.listdir(init))}
    links = [n for n in os.listdir(init) if os.path.islink(os.path.join(init, n))]
    open(os.environ["FAKE_INIT"], "a").write(json.dumps({"dir": init, "files": files, "links": links}) + "\n")
if mode == "tamper_init":  # another writer of this user edits the private parent copy during training
    os.chmod(init, 0o700)
    f = os.path.join(init, "adapter_model.safetensors")
    os.chmod(f, 0o644)
    open(f, "ab").write(b"planted")
frozen = os.environ.get("FAKE_FROZEN", "")
if mode == "swap":  # a writer replaces the frozen corpus by rename during training, then restores it
    os.rename(frozen, frozen + ".orig")
    open(frozen, "w").write('{"id": "alternate"}\n')
if mode == "tamper_config":  # another writer of this user edits the private training config during training
    cfg = sys.argv[1]
    os.chmod(os.path.dirname(cfg), 0o700)
    os.chmod(cfg, 0o644)
    open(cfg, "a").write("gradient_accumulation_steps: 4\n")
if mode == "tamper_snapshot":  # another writer of this user replaces the private snapshot
    os.chmod(os.path.dirname(data), 0o700)
    os.chmod(data, 0o644)
    open(data, "a").write('{"id": "planted"}\n')
blob = open(data, "rb").read()
open(os.environ["FAKE_READ"], "a").write(json.dumps({"dataset": data, "sha256": hashlib.sha256(blob).hexdigest()}) + "\n")
if mode == "swap":
    os.replace(frozen + ".orig", frozen)
if mode == "fail":
    sys.exit(2)
os.makedirs(ck, exist_ok=True)
if mode == "incomplete":
    os.makedirs(ck + "/checkpoint-10", exist_ok=True)
    sys.exit(1)
log = []
for e in range(1, epochs + 1):
    d = f"{ck}/checkpoint-{e * 10}"
    os.makedirs(d, exist_ok=True)
    open(d + "/adapter_model.safetensors", "wb").write(os.urandom(64))
    open(d + "/adapter_config.json", "w").write("{}")
    log.append({"epoch": float(e), "step": e * 10, "eval_loss": 1.0, "eval_distillation_loss": [0.05, 0.04, 0.045][e - 1],
                "eval_sft_loss": 0.2})
    open(d + "/trainer_state.json", "w").write(json.dumps({"log_history": list(log)}))
print("stub trainer ok")
"""


STUBS = {
    "halo/__init__.py": "",
    "competition/__init__.py": "",
    "competition/elastic_loop.py": "GENERAL_DOMAINS = ('gen_if', 'gen_chat')\n",
    "scripts/benchmarks/inkling2_elastic_eval.py": "import os\ndef mini_path():\n    return os.path.join("
    "os.environ['HF_HOME'], 'hub/models--thinkingmachines--Inkling-2-Mini/snapshots', os.environ['INKLING_REV'])\n"
    "def row_token_counter(_tokenizer):  # the rows of id ending in 0 count 600 tokens\n"
    "    return lambda row: 600 if str(row.get('id', '')).endswith('0') else 40\n",
    "scripts/training/distillation/inkling2_pass_distill.py": STUB_TRAINER,
    "ruamel/__init__.py": "",
    "ruamel/yaml/__init__.py": "import yaml\nclass YAML:\n    def __init__(self, typ='safe'):\n        pass\n"
    "    def load(self, f):\n        return yaml.safe_load(f)\n",
}  # fmt: skip
GIT_ID = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
SLURM_HOME = "${EL_HOME:?set EL_HOME}"  # the cluster site's $H, fixed in the jobs (S4_SITE=slurm)


def source_repo(root: Path) -> tuple[Path, str]:
    """A throwaway git repo at one commit: the real jobs (the Slurm site's fixed $H moved to ``root/H``), configs and
    list, the stubs, and a symlink (Halo's own .claude/skills is one). Returns ``(repo, commit)``."""
    if not shutil.which("git"):
        pytest.skip("needs git")
    repo = root / "src"
    for rel in ("research/elastic_loop/jobs", "research/elastic_loop/configs"):
        shutil.copytree(ROOT / rel, repo / rel, ignore=shutil.ignore_patterns("__pycache__"))
    for f in (repo / "research/elastic_loop/jobs").iterdir():  # the Slurm site's $H is <root>/H in this world
        if f.is_file() and SLURM_HOME in (text := f.read_text()):
            f.write_text(text.replace(SLURM_HOME, str(root / "H")))
    shutil.copy(LIST, repo / "research/elastic_loop/training_exclusions.json")
    for rel, text in STUBS.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    (repo / ".claude").mkdir()
    (repo / ".claude/skills").symlink_to("../research/elastic_loop/jobs")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), *GIT_ID, "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), *GIT_ID, "commit", "-q", "-m", "jobs"], check=True)
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()  # fmt: skip
    return repo, commit


def runbook_block(title: str) -> str:
    """The bash block of STAGE4_RUNBOOK.md whose first line is ``# <title>`` (the documented sync commands)."""
    text = (JOBS / "STAGE4_RUNBOOK.md").read_text()
    blocks = [b.split("```", 1)[0] for b in text.split("```bash\n")[1:]]
    hits = [textwrap.dedent(b) for b in blocks if textwrap.dedent(b).startswith(f"# {title}")]
    assert len(hits) == 1, title
    return hits[0]


def local_sync(repo: Path, commit: str, scratch: Path | None) -> tuple[Path, str, str]:
    """The runbook's local sync block, literally; ``scratch=None`` leaves S to the block's default (``mktemp -d``: on
    Linux ``/tmp/tmp.XXXXXXXXXX``, two levels under ``/``). Returns ``(S, T, M)`` from its two sha256sum lines."""
    env = {k: v for k, v in os.environ.items() if k not in ("S", "TMPDIR")}
    env.update(C=commit, **({"S": str(scratch)} if scratch else {}))
    if scratch:
        scratch.mkdir(parents=True, exist_ok=True)
    r = subprocess.run(["bash", "-euo", "pipefail", "-c", runbook_block("sync (local checkout)")], cwd=repo, env=env,
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0, r.stderr
    (t, tar), (m, man) = (
        line.split() for line in r.stdout.splitlines()[-2:]
    )  # sha256sum "$S/tree-$C.tar" "$S/$C.json"
    assert (
        tar.endswith(f"/tree-{commit}.tar")
        and man.endswith(f"/{commit}.json")
        and Path(tar).parent == Path(man).parent
    )
    return Path(tar).parent, t, m


def cluster_sync(commit: str, h: Path, t: str, m: str) -> subprocess.CompletedProcess:
    """The runbook's cluster sync block, literally (PY: this interpreter in place of $H/.venv/bin/python)."""
    env = {**os.environ, "C": commit, "H": str(h), "T": t, "M": m, "PY": sys.executable}
    return subprocess.run(["bash", "-euo", "pipefail", "-c", runbook_block("sync (cluster)")], env=env,
                          capture_output=True, text=True)  # fmt: skip


def documented_sync(repo: Path, commit: str, h: Path, scratch: Path) -> str:
    """Runs the runbook's two sync blocks literally (local checkout, then the cluster side); returns M."""
    h.mkdir(parents=True, exist_ok=True)
    s, t, m = local_sync(repo, commit, scratch)
    for f in (f"tree-{commit}.tar", f"{commit}.json"):  # "copy them to the cluster's $H/"
        shutil.copy(s / f, h / f)
    r = cluster_sync(commit, h, t, m)
    assert r.returncode == 0, r.stderr
    assert sha(h / "tree_manifests" / f"{commit}.json") == m and sha(h / f"tree-{commit}.tar") == t
    return m


def test_the_documented_sync_makes_a_verifiable_tree_and_refuses_drift(tmp_path):
    """Confirm finding 1: the runbook's sync commands, run as written, produce a tree that passes; the manifest comes
    from git archive (outside the tree, so it never lists itself); an edited recipe fails even with a manifest
    refreshed from the destination; an extra file, a missing file and a manifest of another commit fail."""
    if not (shutil.which("tar") and shutil.which("sha256sum")):
        pytest.skip("needs tar and sha256sum")
    repo, commit = source_repo(tmp_path)
    h = tmp_path / "H"
    m = documented_sync(repo, commit, h, tmp_path / "sync")
    tree, man = h / "halo-mixed", h / "tree_manifests" / f"{commit}.json"
    doc = json.loads(man.read_text())
    assert doc["commit"] == commit and doc["symlinks"] == {".claude/skills": "../research/elastic_loop/jobs"}
    listed = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True).stdout.split()
    assert sorted(doc["files"]) == sorted(set(listed) - {".claude/skills"})
    ok = s4.tree_verify(str(tree), str(man), m, commit)
    assert ok["files"] == len(doc["files"]) and ok["symlinks"] == 1
    cfg = tree / "research/elastic_loop/configs/s4_pass2_r32_v2.yaml"
    cfg.write_text(cfg.read_text().replace("gradient_accumulation_steps: 8", "gradient_accumulation_steps: 4"))
    with pytest.raises(SystemExit, match="changed.*s4_pass2_r32_v2.yaml"):
        s4.tree_verify(str(tree), str(man), m, commit)
    files, links, _ = s4._walk_tree(str(tree))  # the manifest refreshed from the destination: another digest
    fresh = tmp_path / "fresh.json"
    fresh.write_text(json.dumps({**doc, "files": files, "symlinks": links}, indent=1, sort_keys=True) + "\n")
    with pytest.raises(SystemExit, match="is not the pinned"):
        s4.tree_verify(str(tree), str(fresh), m, commit)
    s4.tree_verify(str(tree), str(fresh), sha(fresh), commit)  # (only an independent pin tells them apart)
    subprocess.run(["git", "-C", str(repo), "show", f"{commit}:research/elastic_loop/configs/s4_pass2_r32_v2.yaml"],
                   stdout=cfg.open("wb"), check=True)  # fmt: skip
    (tree / "notes.txt").write_text("untracked\n")
    with pytest.raises(SystemExit, match="extra.*notes.txt"):
        s4.tree_verify(str(tree), str(man), m, commit)
    (tree / "notes.txt").unlink()
    (tree / "halo/__init__.py").unlink()
    with pytest.raises(SystemExit, match="missing.*halo/__init__.py"):
        s4.tree_verify(str(tree), str(man), m, commit)
    with pytest.raises(SystemExit, match="schema .* / commit"):
        s4.tree_verify(str(tree), str(man), m, "b" * 40)
    inside = tree / "manifest.json"
    shutil.copy(man, inside)
    with pytest.raises(SystemExit, match="lies inside the tree"):
        s4.tree_verify(str(tree), str(inside), m, commit)
    with pytest.raises(SystemExit, match="is not git archive"):
        s4.tree_manifest(str(tmp_path / "sync" / f"tree-{commit}.tar"), "b" * 40)


@pytest.fixture
def world(tmp_path):
    """$H with setup/env.sh, a tree synced from a real commit by the runbook's commands (real jobs, configs and list;
    stub halo / competition / eval / trainer / ruamel), its manifest outside the tree, the Mini snapshot, a published
    freeze of that commit, and stub nvidia-smi / free on PATH."""
    pytest.importorskip("yaml")
    if not (shutil.which("tar") and shutil.which("sha256sum")):
        pytest.skip("needs tar and sha256sum")
    h = tmp_path / "H"
    repo, commit = source_repo(tmp_path)
    m = documented_sync(repo, commit, h, tmp_path / "sync")
    tree = h / "halo-mixed"
    snap = h / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / MINI_REV
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (h / "setup").mkdir()
    (h / "setup/env.sh").write_text(f"export HF_HOME={h}/hf INKLING_REV={MINI_REV}\n")
    w = frozen_at(h / "data/elastic_loop/traces", h / "data/elastic_loop/general", tree=commit)
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for tool, body in (("nvidia-smi", "echo 'GPU 0: stub'"), ("free", "echo 'Mem: 1 1'")):
        (bin_ / tool).write_text(f"#!/bin/sh\n{body}\n")
        (bin_ / tool).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "INKLING", "HF_", "EXPECTED", "S4_"))}
    env.update(PATH=f"{bin_}:{env['PATH']}", S4_SITE="hfjobs", S4_HOME=str(h), S4_PY=sys.executable,
               S4_OUT_ROOT=str(h / "out"), TREE=str(tree), ADAPTER="p2r32_v2", EXPECTED_BUILD_ID=REVIEWED_BUILD,
               EXPECTED_TREE_COMMIT=commit, EXPECTED_TREE_MANIFEST_SHA256=m,
               EXPECTED_FREEZE_OK_SHA256=sha(w["freeze_ok"]), FAKE_CALLS=str(tmp_path / "calls.jsonl"),
               FAKE_READ=str(tmp_path / "read.jsonl"), FAKE_INIT=str(tmp_path / "init.jsonl"))  # fmt: skip
    out = h / "out/results/elastic/s4_train/p2r32_v2"
    return types.SimpleNamespace(h=h, tree=tree, env=env, w=w, out=out, ck=h / "out/checkpoints/elastic-s4-pass2-r32-v2",
                                 calls=tmp_path / "calls.jsonl", read=tmp_path / "read.jsonl", commit=commit, m=m,
                                 repo=repo, bin=bin_)  # fmt: skip


def frozen_at(traces: Path, general: Path, tree: str = TREE_C) -> dict:
    w = freeze_world(traces, general)
    for k in ("corpus", "p1", "stats"):
        w[k].chmod(0o444)
    run_freeze(w, tree=tree)
    return w


def train(world, **env) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(world.tree / "research/elastic_loop/jobs/halo-el-s4-train.sbatch")],
                          env={**world.env, **env}, capture_output=True, text=True, timeout=120)  # fmt: skip


def calls(world) -> int:
    return len(world.calls.read_text().splitlines()) if world.calls.exists() else 0


@shell
def test_train_job_runs_selects_and_reverifies(world):
    r = train(world)
    assert r.returncode == 0, r.stderr
    prov = json.loads((world.out / "provenance.json").read_text())
    assert prov["mini"]["revision"] == MINI_REV and prov["tree_commit"] == world.commit
    assert prov["tree_manifest_sha256"] == world.m
    assert prov["freeze_ok_sha256"] == sha(world.w["freeze_ok"]) and prov["corpus_sha256"] == sha(world.w["corpus"])
    sel = json.loads((world.out / "selection.json").read_text())
    assert sel["selected_epoch"] == 2 and sel["provenance_sha256"] == sha(world.out / "provenance.json")
    assert sel["mini"] == MINI_ID and sel["freeze_ok_sha256"] == sha(world.w["freeze_ok"])
    assert (world.out / "train_done").exists() and calls(world) == 1
    assert "--report_to=none" in world.calls.read_text()
    assert (world.ck / "s4_provenance.json").read_bytes() == (world.out / "provenance.json").read_bytes()
    assert not list(world.tree.rglob("__pycache__"))  # the next job's tree check stays clean
    r = train(world)  # a rerun: no training, the selection re-validated
    assert r.returncode == 0 and calls(world) == 1 and "re-validating" in r.stdout, r.stderr
    adapter = world.ck / "checkpoint-30" / "adapter_model.safetensors"
    adapter.parent.chmod(0o755)
    adapter.chmod(0o644)
    adapter.write_bytes(b"changed")
    r = train(world)
    assert r.returncode == 1 and "differ from the selection" in r.stderr


@shell
def test_the_trainer_reads_the_verified_private_snapshot(world):
    """Confirm finding 3, the review's live probe: a writer replaces the frozen corpus by rename during training and
    restores it before the final check. The trainer reads the job-private snapshot of the verified bytes, so it never
    sees the alternate bytes; the private config differs from the recipe only in its dataset."""
    r = train(world, FAKE_TRAIN="swap", FAKE_FROZEN=str(world.w["corpus"]))
    assert r.returncode == 0, r.stderr
    read = json.loads(world.read.read_text().splitlines()[-1])
    assert read["sha256"] == sha(world.w["corpus"]) and read["dataset"] == str(world.out / "input/corpus.jsonl")
    cfg = json.loads(world.calls.read_text().splitlines()[-1])[0]
    assert cfg == str(world.out / "input/train_config.yaml")
    import yaml  # noqa: PLC0415

    mine = yaml.safe_load(Path(cfg).read_text())
    recipe = yaml.safe_load((world.tree / "research/elastic_loop/configs/s4_pass2_r32_v2.yaml").read_text())
    assert {k for k in mine.keys() | recipe.keys() if mine.get(k) != recipe.get(k)} == {"dataset"}
    prov = json.loads((world.out / "provenance.json").read_text())
    assert prov["train_corpus_sha256"] == sha(world.w["corpus"]) and prov["train_config_sha256"] == sha(cfg)
    assert stat.S_IMODE((world.out / "input").stat().st_mode) & 0o222 == 0


@shell
def test_a_changed_snapshot_quarantines_the_attempt(world):
    """Confirm finding 3: bytes the trainer read that are not the verified ones never reach selection or resume."""
    r = train(world, FAKE_TRAIN="tamper_snapshot")
    assert r.returncode == 1 and "snapshot changed during training" in r.stderr, r.stderr
    assert list(world.ck.parent.glob("elastic-s4-pass2-r32-v2.quarantined-*/checkpoint-30"))
    assert not world.ck.exists() and not (world.out / "selection.json").exists()
    r = train(world)
    assert r.returncode == 0 and "--resume_from_checkpoint" not in world.calls.read_text().splitlines()[-1], r.stderr


@shell
def test_a_failed_log_write_quarantines_instead_of_resuming(world):
    """Confirm finding 3: with a failed tee the checkpoints are never resumed and blessed by the next run."""
    world.out.mkdir(parents=True, exist_ok=True)
    (world.out / "train.log").mkdir()
    r = train(world)
    assert r.returncode == 1 and "tee could not write" in r.stderr and "quarantined" in r.stderr
    assert not world.ck.exists() and not (world.out / "selection.json").exists()
    (world.out / "train.log").rmdir()
    r = train(world)
    assert r.returncode == 0, r.stderr
    assert "--resume_from_checkpoint" not in world.calls.read_text().splitlines()[-1]  # started fresh


@shell
def test_the_selection_is_published_after_the_checkpoint_provenance(world):
    """Confirm finding 4: if the provenance copy into the checkpoint dir fails, no selection (acceptance) exists."""
    world.ck.mkdir(parents=True)
    (world.ck / "s4_provenance.json").write_text("{}")
    r = train(world)
    assert r.returncode == 1 and "is not" in r.stderr and not (world.out / "selection.json").exists(), r.stderr


@shell
@pytest.mark.parametrize("probe", ["winner moved to epoch 1 with matching digests", "winner fields deleted"])
def test_the_job_refuses_a_tampered_selection_on_retry(world, probe):
    """Confirm finding 4, the review's probes at the job level: exit 1, the file kept."""
    assert train(world).returncode == 0
    sel = world.out / "selection.json"
    _edit_selection(sel, SELECTION_PROBES[probe][0])
    before = sel.read_bytes()
    r = train(world)
    assert r.returncode == 1 and "epoch selection" in r.stderr and sel.read_bytes() == before


@shell
def test_both_adapters_train_on_the_freezes_one_mini(world):
    """Confirm finding 5: a second adapter job against the same freeze with another full Mini revision is refused
    (confirm 2f11765a finding 5: any revision but the project's is refused before the freeze record is read)."""
    assert train(world).returncode == 0
    other = "d" * 40
    snap = world.h / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / other
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"other": 1}')
    (world.h / "setup/env.sh").write_text(f"export HF_HOME={world.h}/hf INKLING_REV={other}\n")
    r = train(world, ADAPTER="p1r64_v2")
    assert r.returncode == 1 and "is not the project's Mini" in r.stderr and calls(world) == 1, r.stderr
    (snap / "config.json").write_text("{}")  # the same revision name with other config bytes is refused as well
    (world.h / "setup/env.sh").write_text(f"export HF_HOME={world.h}/hf INKLING_REV={MINI_REV}\n")
    (world.h / f"hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/{MINI_REV}/config.json").write_text("{ }")
    r = train(world, ADAPTER="p1r64_v2")
    assert r.returncode == 1 and "is not the freeze's" in r.stderr and calls(world) == 1, r.stderr


def _refresh_destination_manifest(w) -> dict:
    """The review's probe: a manifest regenerated FROM THE DESTINATION after an edit (pin unchanged)."""
    m = w.h / "tree_manifests" / f"{w.commit}.json"
    doc = json.loads(m.read_text())
    files, links, _ = s4._walk_tree(str(w.tree))
    doc.update(files=files, symlinks=links)
    m.chmod(0o644)
    m.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return {}


def _edit_recipe(w) -> None:
    cfg = w.tree / "research/elastic_loop/configs/s4_pass2_r32_v2.yaml"
    cfg.write_text(cfg.read_text().replace("gradient_accumulation_steps: 8", "gradient_accumulation_steps: 4"))


SHELL_REFUSALS = {  # name: (mutate world -> extra env, expected stderr)
    "no freeze record": (lambda w: (w.w["freeze_ok"].unlink(), {})[1], "no freeze record"),
    "corpus bytes": (lambda w: (write_ro(w.w["corpus"], w.w["corpus"].read_bytes() + jsonl([{"id": "x"}])), {})[1],
                     "is not the frozen all"),
    "unpinned build": (lambda w: {"EXPECTED_BUILD_ID": "058cf79f00000000"}, "is not the reviewed build"),
    "build alias disagrees": (lambda w: {"BUILD_ID": "058cf79f00000000"}, "disagrees with EXPECTED_BUILD_ID"),
    "no tree pin": (lambda w: {"EXPECTED_TREE_COMMIT": ""}, "set EXPECTED_TREE_COMMIT"),
    "another tree commit": (lambda w: {"EXPECTED_TREE_COMMIT": "b" * 40}, "no tree manifest"),
    "no tree manifest pin": (lambda w: {"EXPECTED_TREE_MANIFEST_SHA256": ""}, "set EXPECTED_TREE_MANIFEST_SHA256"),
    "another tree manifest pin": (lambda w: {"EXPECTED_TREE_MANIFEST_SHA256": "e" * 64},
                                  "is not the pinned EXPECTED_TREE_MANIFEST_SHA256"),
    # confirm finding 1: an edited recipe under the old commit marker, with or without a refreshed manifest
    "an edited recipe": (lambda w: (_edit_recipe(w), {})[1], "is not the tree of"),
    "an edited recipe, refreshed manifest": (lambda w: (_edit_recipe(w), _refresh_destination_manifest(w))[1],
                                             "is not the pinned EXPECTED_TREE_MANIFEST_SHA256"),
    "an untracked file": (lambda w: ((w.tree / "research/elastic_loop/configs/extra.yaml").write_text("x: 1\n"), {})[1],
                          "is not the tree of"),
    "a __pycache__": (lambda w: ((w.tree / "halo/__pycache__").mkdir(), (w.tree / "halo/__pycache__/x.pyc")
                                 .write_bytes(b"x"), {})[2], "is not the tree of"),
    "a changed symlink": (lambda w: ((w.tree / ".claude/skills").unlink(), (w.tree / ".claude/skills")
                                     .symlink_to("/tmp"), {})[2], "is not the tree of"),
    "a missing file": (lambda w: ((w.tree / "research/elastic_loop/configs/s4_pass1_r64_v2.yaml").unlink(), {})[1],
                       "is not the tree of"),
    "the manifest inside the tree": (lambda w: (shutil.copy(w.h / "tree_manifests" / f"{w.commit}.json", w.tree / "m.json"),
                                                {"TREE_MANIFEST": str(w.tree / "m.json")})[1], "lies inside the tree"),
    "optimized python": (lambda w: {"PYTHONOPTIMIZE": "1"}, "PYTHONOPTIMIZE"),
    "another snapshot": (lambda w: {"INKLING_SNAPSHOT": str(w.h)}, "INKLING_SNAPSHOT"),
    "short revision": (lambda w: ((w.h / "setup/env.sh").write_text(f"export HF_HOME={w.h}/hf INKLING_REV=cccc\n"),
                                  {})[1], "40-hex"),
    "the anneal without its gate": (lambda w: {"ADAPTER": "p1r64_v2_anneal"}, "FALLBACK_FIRED=p1-bar"),
    "g20 without its gate": (lambda w: {"ADAPTER": "p2r32_v2_g20"}, "FALLBACK_FIRED=p2-regression"),
    "trainer fails": (lambda w: {"FAKE_TRAIN": "fail"}, "training exit 2"),
    "log not writable": (lambda w: ((w.out).mkdir(parents=True, exist_ok=True), (w.out / "train.log").mkdir(), {})[2],
                         "tee could not write"),
    # confirm finding 2: the operator's pin of the successful freeze, and the record's contents
    "no freeze pin": (lambda w: {"EXPECTED_FREEZE_OK_SHA256": ""}, "set EXPECTED_FREEZE_OK_SHA256"),
    "another freeze pin": (lambda w: {"EXPECTED_FREEZE_OK_SHA256": "e" * 64}, "is not the pinned EXPECTED_FREEZE_OK"),
    "the review's one-row corpus record": (lambda w: _one_row_record(w), "is not the pinned EXPECTED_FREEZE_OK"),
    "the one-row record, re-pinned": (lambda w: {"EXPECTED_FREEZE_OK_SHA256": (_one_row_record(w), sha(w.w["freeze_ok"]))[1]},
                                      "failed checks"),
    # confirm finding 3: a symlinked input is refused
    "a symlinked corpus": (lambda w: (_symlink_to_copy(w.w["corpus"]), {})[1], "is a symlink"),
}  # fmt: skip


def _one_row_record(w) -> dict:
    """Confirm finding 2's probe: one-row corpus, only its digest / count updated, one check, old post-merge, 8 hits."""
    one = jsonl([{"id": "x", "domain": "math", "messages": []}])
    write_ro(w.w["corpus"], one)
    _rewrite_record(
        w.w,
        lambda r: (
            r["corpus"].update(sha256=hashlib.sha256(one).hexdigest(), rows=1),
            r.update(checks={"post_merge.pass": True}),
            r["post_merge"].update(hits=8),
        ),
    )
    return {}


@shell
@pytest.mark.parametrize("probe", sorted(SHELL_REFUSALS))
def test_train_job_refuses_before_or_without_blessing(world, probe):
    """Each refusal exits 1 with its reason and leaves no train_done or selection."""
    mutate, msg = SHELL_REFUSALS[probe]
    r = train(world, **mutate(world))
    assert r.returncode == 1 and msg in r.stderr, (r.stdout[-2000:], r.stderr[-2000:])
    assert not (world.out / "train_done").exists() and not (world.out / "selection.json").exists()
    if probe not in ("trainer fails", "log not writable"):
        assert calls(world) == 0  # refused before the trainer (the model load) started


@shell
def test_the_tree_checks_pass_after_a_successful_run(world):
    """Nothing a run writes lands in the tree: a second job's tree check passes (no __pycache__, no outputs)."""
    assert train(world).returncode == 0
    assert s4.tree_verify(str(world.tree), str(world.h / "tree_manifests" / f"{world.commit}.json"), world.m,
                          world.commit)["files"] > 0  # fmt: skip


@shell
@pytest.mark.parametrize("lock", ["adapter", "freeze"])
def test_train_job_refuses_a_held_lock(world, lock):
    """Finding 5 (and finding 2's no-replacement-during-a-run): never waits, never trains beside another job."""
    path = world.h / ("locks/p2r32_v2.train.lock" if lock == "adapter" else "data/elastic_loop/traces/.s4_freeze.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        r = train(world)
    assert r.returncode == 1 and "is held by another job" in r.stderr and calls(world) == 0


@shell
def test_train_job_moves_an_incomplete_first_attempt_aside_only_when_asked(world):
    """Finding 5: a timeout in the first save leaves only incomplete checkpoints; resume refuses them, RESTART_FRESH
    keeps the attempt and starts fresh."""
    r = train(world, FAKE_TRAIN="incomplete")
    assert r.returncode == 1 and calls(world) == 1
    r = train(world)
    assert r.returncode == 1 and "only incomplete checkpoints" in r.stderr and calls(world) == 1
    r = train(world, RESTART_FRESH="1")
    assert r.returncode == 0, r.stderr
    assert list(world.ck.parent.glob("elastic-s4-pass2-r32-v2.failed-*/checkpoint-10"))
    assert "--resume_from_checkpoint" not in world.calls.read_text().splitlines()[-1]


@shell
def test_train_job_resumes_from_a_complete_epoch_and_refuses_changed_provenance(world):
    fake_checkpoints(world.ck, epochs=1)
    r = train(world)
    assert r.returncode == 1 and "without provenance" in r.stderr
    shutil.rmtree(world.ck)
    r = train(world, FAKE_TRAIN="fail")
    assert r.returncode == 1
    fake_checkpoints(world.ck, epochs=1)
    r = train(world)
    assert r.returncode == 0 and "--resume_from_checkpoint=true" in world.calls.read_text().splitlines()[-1], r.stderr
    other = world.h / "halo-mixed2"  # the same commit's tree at another path: a different run
    shutil.copytree(world.tree, other, symlinks=True)
    r = train(world, TREE=str(other))
    assert r.returncode == 1 and "differs: not a resume of the same run" in r.stderr, r.stderr


def test_read_only_uses_mode_bits(tmp_path):
    f = tmp_path / "f"
    f.write_text("x")
    f.chmod(0o444)
    assert s4.read_only(f)
    f.chmod(0o644 | stat.S_IRUSR)
    assert not s4.read_only(f)


# --- the HF Jobs launcher: prints, never submits ----------------------------------------------------------------------


@pytest.fixture
def launcher_repo(tmp_path):
    """A throwaway git repo holding the jobs (and stubs) at one commit, and a cluster-like freeze of that commit."""
    if not shutil.which("sha256sum"):
        pytest.skip("needs git and sha256sum")
    repo, commit = source_repo(tmp_path)
    w = freeze_world(tmp_path / "cluster/traces", tmp_path / "cluster/general")
    for k in ("corpus", "p1", "stats"):
        w[k].chmod(0o444)
    run_freeze(w, tree=commit)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("HF_", "EXPECTED", "INKLING", "STAGE", "CORPUS",
                                                                     "FALLBACK"))}  # fmt: skip
    env.update(ADAPTER="p2r32_v2", EXPECTED_BUILD_ID=REVIEWED_BUILD, EXPECTED_TREE_COMMIT=commit, INKLING_REV=MINI_REV,
               HF_BUCKET="someone/halo-runs", HF_STAGE_BUCKET="someone/halo-stage",
               HF_PRIVATE_APPROVED="someone/halo-stage someone/halo-runs", EXPECTED_FREEZE_OK_SHA256=sha(w["freeze_ok"]),
               FREEZE_DIR=str(w["corpus"].parent), TMPDIR=str(tmp_path))  # fmt: skip
    return types.SimpleNamespace(repo=repo, commit=commit, env=env, w=w)


def launch(lr, **env) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", str(lr.repo / "research/elastic_loop/jobs/hfjobs_train.sh")], cwd=lr.repo,
                          env={**lr.env, **env}, capture_output=True, text=True, timeout=120)  # fmt: skip


def _commands(r) -> tuple[str, str]:
    dry, detach = (line for line in r.stdout.splitlines() if line.startswith("hf jobs run"))
    return dry, detach


def test_the_hf_launcher_prints_a_pinned_dry_run_and_submits_nothing(launcher_repo, tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    token = "hf_SENTINEL-not-a-real-token"
    r = launch(launcher_repo, STAGE_DIR=str(stage), HF_TOKEN=token)
    assert r.returncode == 0, r.stderr
    dry, detach = _commands(r)
    assert "--dry-run" in dry and "--detach" in detach and dry.replace("--dry-run", "--detach") == detach
    manifest = tmp_path / "m.json"
    s4.main(
        ["tree-manifest", "--tar", str(stage / "tree.tar"), "--commit", launcher_repo.commit, "--out", str(manifest)]
    )
    for want in (f"EXPECTED_TREE_COMMIT={launcher_repo.commit}", f"EXPECTED_FREEZE_OK_SHA256={sha(launcher_repo.w['freeze_ok'])}",
                 f"EXPECTED_CORPUS_SHA256={sha(launcher_repo.w['corpus'])}", f"EXPECTED_TREE_TAR_SHA256={sha(stage / 'tree.tar')}",
                 f"EXPECTED_TREE_MANIFEST_SHA256={sha(manifest)}", "--secrets HF_TOKEN",
                 "public.ecr.aws/whitecircle/halo:hopper-1.3.0", "--flavor h200",
                 "hf://buckets/someone/halo-runs:/outputs", "hf://buckets/someone/halo-stage/halo-el-s4-stage/"):  # fmt: skip
        assert want in dry, want
    assert token not in r.stdout + r.stderr  # the job takes it from the environment at submission (--secrets)
    assert not [p for p in stage.rglob("*") if p.is_file() and token.encode() in p.read_bytes()]
    assert sorted(p.name for p in (stage / "corpus").iterdir()) == [
        "freeze_ok.json",
        "verified_traces_s4p_all.jsonl",
        "verified_traces_s4p_all.jsonl.stats.json",
    ]
    assert sorted(p.name for p in stage.iterdir()) == ["corpus", "tree.tar"]  # nothing else is uploaded


def test_the_hf_launcher_mounts_nothing_local_and_checks_privacy_before_upload(launcher_repo, tmp_path):
    """Confirm finding 6: no `-v <local dir>:` (the client would sync it to <namespace>/jobs-artifacts); the stage
    goes to the approved private stage bucket only after a visibility check of every destination."""
    stage = tmp_path / "stage"
    stage.mkdir()
    r = launch(launcher_repo, STAGE_DIR=str(stage))
    assert r.returncode == 0, r.stderr
    for cmd in _commands(r):
        args = cmd.split()
        sources = [args[i + 1] for i, a in enumerate(args) if a == "-v"]
        assert sources and all(v.startswith("hf://") for v in sources), sources
        assert str(stage) not in cmd and "jobs-artifacts" not in cmd
    lines = r.stdout.splitlines()
    i_check = next(i for i, x in enumerate(lines) if x.startswith("python3 -c"))
    i_sync = next(i for i, x in enumerate(lines) if x.startswith("hf buckets sync"))
    i_run = next(i for i, x in enumerate(lines) if x.startswith("hf jobs run") and "--detach" in x)
    assert i_check < i_sync < i_run and lines[i_check].endswith("&& \\") and lines[i_sync].endswith("&& \\")
    assert "bucket:someone/halo-stage" in lines[i_check] and "bucket:someone/halo-runs" in lines[i_check]
    assert f"{stage} hf://buckets/someone/halo-stage/halo-el-s4-stage/" in lines[i_sync]
    assert "PRIVATE DATA" in r.stdout


def test_the_hf_launcher_leaves_the_run_id_to_the_job(launcher_repo, tmp_path):
    """Confirm finding 7: no output run id is fixed at preparation time; the printed command is the same however
    often it is prepared, and the job appends its own execution-time id."""
    outs = []
    for n in (1, 2):
        (tmp_path / f"s{n}").mkdir()
        r = launch(launcher_repo, STAGE_DIR=str(tmp_path / f"s{n}"))
        assert r.returncode == 0, r.stderr
        outs.append(_commands(r)[1].replace(str(tmp_path / f"s{n}"), "<stage>"))
    assert (
        outs[0] == outs[1]
        and " RUN=" not in outs[0]
        and f"RUN_PREFIX=s4-p2r32_v2-{launcher_repo.commit[:12]}" in outs[0]
    )


@pytest.mark.parametrize(("env", "msg"), [
    ({"EXPECTED_BUILD_ID": "058cf79f00000000"}, "is not the reviewed"),
    ({"EXPECTED_TREE_COMMIT": "b" * 40}, "is not a commit"),
    ({"INKLING_REV": "abc"}, "INKLING_REV must be"),
    ({"INKLING_REV": "d" * 40}, "is not the project's Mini"),
    ({"HF_BUCKET": ""}, "HF_BUCKET"),
    ({"HF_STAGE_BUCKET": ""}, "HF_STAGE_BUCKET"),
    ({"HF_STAGE_BUCKET": "someone/jobs-artifacts", "HF_PRIVATE_APPROVED": "someone/jobs-artifacts someone/halo-runs"},
     "implicit jobs-artifacts"),
    ({"HF_PRIVATE_APPROVED": "someone/halo-runs"}, "not in HF_PRIVATE_APPROVED"),
    ({"CORPUS_SOURCE": "dataset:someone/corpus"}, "not in HF_PRIVATE_APPROVED"),
    ({"EXPECTED_FREEZE_OK_SHA256": ""}, "EXPECTED_FREEZE_OK_SHA256 must be"),
    ({"EXPECTED_FREEZE_OK_SHA256": "e" * 64}, "do not pass the training preflight"),
    ({"ADAPTER": "p1r64_v2_anneal", "FALLBACK_FIRED": "p1-bar"}, "is cluster-only"),
    ({"ADAPTER": "p2r32_v2_g20"}, "FALLBACK_FIRED=p2-regression"),
    ({"FLAVOR": "a100"}, "FLAVOR="),
])  # fmt: skip
def test_the_hf_launcher_refuses_unpinned_inputs(launcher_repo, env, msg):
    r = launch(launcher_repo, **env)
    assert r.returncode == 1 and msg in r.stderr and "hf jobs run" not in r.stdout, r.stderr


def test_the_hf_launcher_forwards_the_fired_fallback(launcher_repo, tmp_path):
    """Confirm finding 7: the g20 fallback's gate is validated and forwarded to the remote wrapper."""
    lr = launcher_repo
    out = lr.w["corpus"].parent / "verified_traces_s4p_all_g20.jsonl"
    s4.main(["derive", "general20", "--freeze_ok", str(lr.w["freeze_ok"]), "--corpus", str(lr.w["corpus"]),
             "--out", str(out), *_pins_args(tree=lr.commit, w=lr.w)])  # fmt: skip
    r = launch(lr, ADAPTER="p2r32_v2_g20", FALLBACK_FIRED="p2-regression")
    assert r.returncode == 0, r.stderr
    assert all("FALLBACK_FIRED=p2-regression" in c for c in _commands(r))


def test_the_hf_launcher_refuses_a_corpus_the_freeze_does_not_vouch_for(launcher_repo):
    c = launcher_repo.w["corpus"]
    write_ro(c, c.read_bytes() + jsonl([{"id": "x"}]))
    r = launch(launcher_repo)
    assert r.returncode == 1 and "do not pass the training preflight" in r.stderr and "hf jobs run" not in r.stdout


# --- the HF job's entry script (Linux: GNU tar / sha256sum / cp, flock) ----------------------------------------------


@pytest.fixture
def hfjob(launcher_repo, tmp_path):
    """The entry script's world: the launcher's stage as /stage (its tree.tar holds the stub tree), stub `hf`
    (download writes the Mini snapshot), nvidia-smi, free and python3 on PATH, the outputs bucket as a directory."""
    if not _shell_ok():
        pytest.skip("needs bash >= 4.4, flock and sha256sum (Linux)")
    pytest.importorskip("yaml")
    stage = tmp_path / "stage"
    stage.mkdir()
    r = launch(launcher_repo, STAGE_DIR=str(stage))
    assert r.returncode == 0, r.stderr
    dry = _commands(r)[0].split()
    env_pins = dict(dry[i + 1].split("=", 1) for i, a in enumerate(dry) if a == "-e")
    bin_ = tmp_path / "jbin"
    bin_.mkdir()
    hf = ('#!/bin/bash\n[ "$1" = download ] || exit 9\nd="$HF_HOME/hub/models--thinkingmachines--Inkling-2-Mini/'
          'snapshots/$4"\nmkdir -p "$d" && printf "{}" > "$d/config.json" && echo "$d"\n')  # fmt: skip
    for tool, body in (("hf", hf), ("nvidia-smi", "#!/bin/sh\necho 'GPU 0: stub'\n"),
                       ("free", "#!/bin/sh\necho 'Mem: 1 1'\n")):  # fmt: skip
        (bin_ / tool).write_text(body)
        (bin_ / tool).chmod(0o755)
    (bin_ / "python3").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')  # this interpreter (a venv's too)
    (bin_ / "python3").chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "INKLING", "HF_", "EXPECTED", "S4_"))}
    env.update(env_pins)
    env.update(PATH=f"{bin_}:{env['PATH']}", STAGE=str(stage), CORPUS_DIR=str(stage / "corpus"),
               RESULTS=str(tmp_path / "outputs/halo-el-s4/runs"), FAKE_CALLS=str(tmp_path / "calls.jsonl"),
               FAKE_READ=str(tmp_path / "read.jsonl"))  # fmt: skip
    return types.SimpleNamespace(env=env, tmp=tmp_path, bin=bin_, results=tmp_path / "outputs/halo-el-s4/runs")


def run_entry(job, n: int, **env) -> subprocess.CompletedProcess:
    root = job.tmp / f"job{n}"  # each execution: a fresh container disk
    return subprocess.run(["bash", str(JOBS / "hfjobs_train_entry.sh")],
                          env={**job.env, "S4_JOB_ROOT": str(root), **env}, capture_output=True, text=True,
                          timeout=180)  # fmt: skip


def test_each_hf_execution_writes_a_fresh_verified_run(hfjob):
    """Confirm finding 7: the same printed command twice -> two run directories, each verified and accepted; a failed
    execution lands in its own directory, never over an accepted one."""
    a = run_entry(hfjob, 1)
    assert a.returncode == 0, a.stdout[-3000:] + a.stderr[-3000:]
    b = run_entry(hfjob, 2, FAKE_TRAIN="fail")
    assert b.returncode == 1
    runs = sorted(hfjob.results.iterdir())
    assert len(runs) == 2
    outcomes = {json.loads((d / "outcome.json").read_text())["train_exit"]: d for d in runs}
    good = json.loads((outcomes[0] / "outcome.json").read_text())
    assert good["accepted"] is True and good["copy_verified"] is True and len(good["checked"]) == 4
    assert json.loads((outcomes[1] / "outcome.json").read_text())["accepted"] is False
    sel = json.loads((outcomes[0] / "results/elastic/s4_train/p2r32_v2/selection.json").read_text())
    assert sel["freeze_ok_sha256"] == hfjob.env["EXPECTED_FREEZE_OK_SHA256"] and sel["mini"]["revision"] == MINI_REV


def test_an_occupied_hf_destination_is_refused(hfjob):
    """Confirm finding 7: a run directory that exists (here: the same execution-time id forced twice) is refused
    before anything trains."""
    for tool, out in (("date", "20261203T000000Z"), ("od", "aa bb cc dd ee ff")):
        (hfjob.bin / tool).write_text(f"#!/bin/sh\necho '{out}'\n")
        (hfjob.bin / tool).chmod(0o755)
    assert run_entry(hfjob, 1).returncode == 0
    before = {p: p.stat().st_mtime_ns for p in hfjob.results.rglob("*")}
    r = run_entry(hfjob, 2)
    assert r.returncode == 1 and "occupied destination" in r.stderr
    assert {p: p.stat().st_mtime_ns for p in hfjob.results.rglob("*")} == before


def test_a_corrupted_hf_copy_is_not_accepted(hfjob):
    """Confirm finding 7: the copy is compared with the job's output file by file (here a tar that damages the copied
    selection on extraction into the run directory), and no outcome.json marks it accepted."""
    real = shutil.which("tar")
    (hfjob.bin / "tar").write_text(f'#!/bin/bash\n{real} "$@" || exit $?\n'
                                   'if [ "$1" = -C ] && [ "$3" = -xf ]; then case $2 in */runs/*) '
                                   'f=$(find "$2" -name selection.json | head -n 1); chmod u+w "$f"; echo " " >> "$f" ;; '
                                   'esac; fi\n')  # fmt: skip
    (hfjob.bin / "tar").chmod(0o755)
    r = run_entry(hfjob, 1)
    assert r.returncode == 1 and "is not the job's output" in r.stderr
    (run,) = hfjob.results.iterdir()
    assert not (run / "outcome.json").exists()


# --- confirm 2f11765a: bootstrap, the project Mini, the private config, complete metrics, the HF export ------------------


# the jobs of this tree that source s4_common.sh: the freeze and the training of the p1 draft's corpus and adapter
WRAPPERS = ["halo-el-s4-freeze.sbatch", "halo-el-s4-train.sbatch"]
SOURCE_COMMON = "source research/elastic_loop/jobs/s4_common.sh"


def _boot_block(name: str) -> str:
    text = (JOBS / name).read_text()
    return text[text.index("# s4_boot: BEFORE") : text.index("\ns4_boot research/")]


def test_every_job_that_sources_s4_common_authenticates_it_first():
    """Findings 1 + 7: every job that sources s4_common.sh carries the same inline s4_boot, and calls it on s4_common.sh,
    s4_checks.py and its own submitted bytes ($0) BEFORE the first line that sources or runs anything of the tree."""
    users = sorted(p.name for p in JOBS.glob("*.sbatch") if SOURCE_COMMON in p.read_text())
    assert users == sorted(WRAPPERS)
    blocks = {n: _boot_block(n) for n in WRAPPERS}
    assert len(set(blocks.values())) == 1  # one implementation, copied verbatim
    for n in WRAPPERS:
        lines = (JOBS / n).read_text().split("\n")
        call = next(i for i, x in enumerate(lines) if x.startswith("s4_boot research/"))
        assert (
            lines[call] == "s4_boot research/elastic_loop/jobs/s4_common.sh research/elastic_loop/jobs/s4_checks.py \\"
        )
        assert lines[call + 1] == f'  "research/elastic_loop/jobs/{n}=$0"'
        assert lines[call + 2].startswith(SOURCE_COMMON), n
        code = [x for x in lines[:call] if x.strip() and not x.lstrip().startswith("#")]
        assert not [x for x in code if "research/" in x or "S4_CHECKS" in x or "$PY" in x], n  # nothing of the tree
        assert [x for x in code if x.lstrip().startswith("source ")] == [
            x for x in code if "setup/env.sh" in x and x.lstrip().startswith("source ")
        ], n


def test_the_checker_runs_standalone_from_a_shallow_path(tmp_path):
    """Findings 1 + 7: the checker resolves the tree only for the subcommands that import it. A copy two levels under /
    (the runbook's Linux /tmp/<dir>/s4_checks.py, the HF job's /job/halo-inkling/s4_checks_boot.py) makes and checks a
    tree manifest; a tree-importing subcommand refuses with its reason instead of an IndexError."""
    if not Path("/tmp").is_dir():
        pytest.skip("no /tmp")
    shallow = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        assert (
            len(Path("/tmp/x/s4_checks.py").parents) == len(Path("/job/halo-inkling/s4_checks_boot.py").parents) == 3
        )
        boot = shallow / "s4_checks_boot.py"
        shutil.copy(JOBS / "s4_checks.py", boot)
        tar = tmp_path / "t.tar"
        import tarfile  # noqa: PLC0415

        with tarfile.open(tar, "w", format=tarfile.PAX_FORMAT, pax_headers={"comment": TREE_C}) as tf:
            tf.add(LIST, arcname="research/elastic_loop/training_exclusions.json")
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        run = lambda *a: subprocess.run([sys.executable, "-I", str(boot), *a], capture_output=True, text=True, env=env)  # noqa: E731
        r = run("tree-manifest", "--tar", str(tar), "--commit", TREE_C, "--out", str(shallow / "m.json"))
        assert r.returncode == 0 and "IndexError" not in r.stderr, r.stderr
        tree = tmp_path / "tree"
        (tree / "research/elastic_loop").mkdir(parents=True)
        shutil.copy(LIST, tree / "research/elastic_loop/training_exclusions.json")
        r = run("tree-verify", "--tree", str(tree), "--manifest", str(shallow / "m.json"), "--manifest_sha",
                sha(shallow / "m.json"), "--commit", TREE_C)  # fmt: skip
        assert r.returncode == 0, r.stderr
        r = subprocess.run([sys.executable, "-I", str(boot), "mini"], capture_output=True, text=True,
                           env={**env, "INKLING_REV": MINI_REV})  # fmt: skip
        assert r.returncode == 1 and "IndexError" not in r.stderr and "run the tree's own copy" in r.stderr, r.stderr
    finally:
        shutil.rmtree(shallow)


@pytest.mark.skipif(not shutil.which("sha256sum"), reason="needs sha256sum")
def test_the_runbook_sync_runs_with_its_default_scratch_and_checks_the_archive(tmp_path):
    """Finding 1: the local block with its default S (mktemp -d: /tmp/tmp.X on Linux, where the review's run failed);
    the cluster block refuses an archive that is not T before extracting anything, and a tree the archive's own
    checker does not verify before swapping it in."""
    repo, commit = source_repo(tmp_path)
    s, t, m = local_sync(repo, commit, None)
    try:
        h = tmp_path / "H"
        h.mkdir()
        for f in (f"tree-{commit}.tar", f"{commit}.json"):
            shutil.copy(s / f, h / f)
    finally:
        shutil.rmtree(s)
    r = cluster_sync(commit, h, "0" * 64, m)
    assert r.returncode != 0 and not (h / "halo-mixed").exists() and not (h / "halo-mixed.new").exists()
    r = cluster_sync(commit, h, t, "0" * 64)
    assert r.returncode != 0 and not (h / "halo-mixed").exists() and not (h / "halo-mixed.new").exists()
    assert cluster_sync(commit, h, t, m).returncode == 0
    assert s4.tree_verify(str(h / "halo-mixed"), str(h / "tree_manifests" / f"{commit}.json"), m, commit)
    assert (h / "tree_manifests" / f"s4_checks-{commit}.py").read_bytes() == (JOBS / "s4_checks.py").read_bytes()


def _append(path: Path, text: str) -> None:
    path.chmod(0o644)
    with open(path, "a") as f:
        f.write(text)


BOOT_PROBES = {  # the destination's code edited after the sync, the manifest and its pin unchanged
    "s4_common.sh": "research/elastic_loop/jobs/s4_common.sh",
    "s4_checks.py": "research/elastic_loop/jobs/s4_checks.py",
    "the job file itself": "research/elastic_loop/jobs/halo-el-s4-train.sbatch",
}
PAYLOAD = {".sh": "\ns4_tree() { echo SKIPPED-CHECKS; }\n", ".py": "\nprint('SKIPPED-CHECKS')\n",
           ".sbatch": "\necho SKIPPED-CHECKS\n"}  # fmt: skip


@shell
@pytest.mark.parametrize("probe", sorted(BOOT_PROBES))
def test_an_edited_shell_or_checker_is_never_sourced_or_run(world, probe):
    """Findings 1 + 7: the job authenticates s4_common.sh, s4_checks.py and its own bytes against the pinned manifest
    before it sources or runs any of them: an edited copy (here one that would skip the tree check) is refused with
    its path, and nothing of it runs."""
    rel = BOOT_PROBES[probe]
    _append(world.tree / rel, PAYLOAD[Path(rel).suffix])
    r = train(world)
    assert r.returncode == 1 and f"is not {rel} of the pinned tree manifest" in r.stderr, r.stderr
    assert "SKIPPED-CHECKS" not in r.stdout + r.stderr and calls(world) == 0
    assert not (world.out / "provenance.json").exists()


@shell
def test_the_submitted_copy_of_the_job_file_is_authenticated(world, tmp_path):
    """Slurm runs a spool copy of the submitted script: an unchanged copy outside the tree passes, an edited one is
    refused."""
    spool = tmp_path / "slurm_script"
    shutil.copy(world.tree / "research/elastic_loop/jobs/halo-el-s4-train.sbatch", spool)
    r = subprocess.run(["bash", str(spool)], env=world.env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    spool.write_text(spool.read_text().replace("LR=1e-4 EPOCHS=3", "LR=1e-3 EPOCHS=3"))
    r = subprocess.run(["bash", str(spool)], env=world.env, capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and "halo-el-s4-train.sbatch of the pinned tree manifest" in r.stderr, r.stderr


def test_the_project_mini_revision_is_one_constant():
    """Finding 5: s4_checks.py, the HF Jobs harness and the reproduce command name the same Mini repo and revision."""
    hfeval = (ROOT / "research/elastic_loop/hfeval/hfeval.py").read_text()
    reproduce = (ROOT / "research/elastic_loop/router_v2/reproduce.sh").read_text()
    assert s4.MINI_REVISION == MINI_REV and s4.MINI_REPO == "thinkingmachines/Inkling-2-Mini"
    assert f'MINI_REVISION = "{MINI_REV}"' in hfeval
    assert f"\nMINI_REPO={s4.MINI_REPO}\nMINI_REV={MINI_REV}\n" in reproduce

def test_the_freeze_issues_no_record_for_another_mini_revision(tmp_path, capsys):
    """Finding 5: the review's probe (a full synthetic revision of Mini): the freeze evidence fails and no record (so
    no pin) exists; a record carrying it, even re-pinned, is refused by training and by selection."""
    w = freeze_world(tmp_path / "traces", tmp_path / "general")
    for k in ("corpus", "p1", "stats"):
        w[k].chmod(0o444)
    with pytest.raises(SystemExit, match="mini base pinned"):
        run_freeze(w, mini={**MINI_ID, "revision": OFF_PLAN_REV})
    assert not w["freeze_ok"].exists() and "freeze_ok " not in capsys.readouterr().out
    run_freeze(w)
    _rewrite_record(w, lambda r: r["mini"].update(revision=OFF_PLAN_REV))
    for kw in ({"mini": {**MINI_ID, "revision": OFF_PLAN_REV}}, {"mini": None, "mini_revision": OFF_PLAN_REV}):
        with pytest.raises(SystemExit, match="no pinned Mini base"):
            verify(w, **kw)
    ck = tmp_path / "ck"
    fake_checkpoints(ck)
    with pytest.raises(SystemExit, match="not a pinned Mini base"):
        s4.main(["select", str(ck), str(tmp_path / "s.json"), "3", "--corpus_sha", "c" * 64, "--freeze_ok_sha",
                 "f" * 64, "--provenance_sha", "p" * 64, "--train_corpus_sha", "c" * 64, "--mini",
                 json.dumps({**MINI_ID, "revision": OFF_PLAN_REV})])  # fmt: skip


@shell
def test_the_train_job_refuses_another_mini_revision_before_training(world):
    """Finding 5 at the job: env.sh naming a full, present, off-plan revision stops the job before the trainer."""
    snap = world.h / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / OFF_PLAN_REV
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    (world.h / "setup/env.sh").write_text(f"export HF_HOME={world.h}/hf INKLING_REV={OFF_PLAN_REV}\n")
    r = train(world)
    assert r.returncode == 1 and "is not the project's Mini" in r.stderr and calls(world) == 0, r.stderr


@shell
def test_a_changed_private_config_quarantines_the_attempt(world):
    """Finding 3: the private YAML whose digest provenance records is checked after training like the corpus
    snapshot; a change never reaches resume or selection."""
    r = train(world, FAKE_TRAIN="tamper_config")
    assert r.returncode == 1 and "private training config changed during training" in r.stderr, r.stderr
    assert list(world.ck.parent.glob("elastic-s4-pass2-r32-v2.quarantined-*/checkpoint-30"))
    assert not world.ck.exists() and not (world.out / "selection.json").exists()
    r = train(world)
    assert r.returncode == 0 and "--resume_from_checkpoint" not in world.calls.read_text().splitlines()[-1], r.stderr


@shell
def test_a_hard_stopped_attempt_with_changed_private_inputs_is_never_resumed(world):
    """Confirm 3 finding 1: a wall-time kill skips the post-train check. The surviving private config differs from
    provenance's digest and an epoch checkpoint exists: the next submission quarantines that attempt instead of
    deleting the evidence and resuming; the one after starts fresh. (The untampered case still resumes:
    test_train_job_resumes_from_a_complete_epoch_and_refuses_changed_provenance.)"""
    r = train(world, FAKE_TRAIN="fail")
    assert r.returncode == 1
    priv = world.out / "input"
    cfg = priv / "train_config.yaml"
    priv.chmod(0o700)
    cfg.chmod(0o600)
    cfg.write_text(cfg.read_text() + "# changed while the trainer ran\n")
    fake_checkpoints(world.ck, epochs=1)  # the killed trainer had saved an epoch from the changed config
    r = train(world)
    assert r.returncode == 1 and "interrupted attempt's private inputs ( train_config )" in r.stderr, r.stderr
    assert list(world.ck.parent.glob("elastic-s4-pass2-r32-v2.quarantined-*/checkpoint-*"))
    assert not world.ck.exists()
    r = train(world)
    assert r.returncode == 0 and "--resume_from_checkpoint" not in world.calls.read_text().splitlines()[-1], r.stderr


@shell
def test_a_hard_stopped_attempt_whose_inputs_moved_behind_a_link_is_never_resumed(world):
    """Astra confirm 634cb1e1 finding 3 (residual): the resume check reads the recorded private inputs beneath the
    job's root; the same bytes reached through a linked directory count as stale, and the attempt is quarantined."""
    r = train(world, FAKE_TRAIN="fail")
    assert r.returncode == 1
    priv = world.out / "input"
    moved = world.out.parent / "moved-input"
    priv.chmod(0o700)  # a directory rename updates its ".." entry
    os.replace(priv, moved)
    moved.chmod(0o500)
    priv.symlink_to(moved, target_is_directory=True)
    fake_checkpoints(world.ck, epochs=1)
    r = train(world)
    assert r.returncode == 1 and "interrupted attempt's private inputs" in r.stderr, r.stderr
    assert list(world.ck.parent.glob("elastic-s4-pass2-r32-v2.quarantined-*/checkpoint-*"))
    assert not world.ck.exists()


def _set_metric(ckdir: Path, epoch: int, key: str, value, drop: bool = False) -> None:
    for state in ckdir.glob("checkpoint-*/trainer_state.json"):
        doc = json.loads(state.read_text())
        for e in doc["log_history"]:
            if e["epoch"] == epoch:
                e.pop(key) if drop else e.update({key: value})
        state.write_text(json.dumps(doc))


@pytest.mark.parametrize(("key", "value", "drop"), [
    ("eval_sft_loss", None, True), ("eval_sft_loss", None, False), ("eval_sft_loss", float("nan"), False),
    ("eval_loss", None, True), ("eval_loss", float("inf"), False), ("eval_loss", "1.0", False),
    ("eval_sft_loss", True, False),
])  # fmt: skip
def test_every_epoch_metric_is_a_finite_number(tmp_path, key, value, drop):
    """Finding 4: eval_loss, eval_distillation_loss and eval_sft_loss are all required, finite numbers in every epoch:
    a missing or null value is refused, never recorded as null."""
    ck = tmp_path / "ck"
    fake_checkpoints(ck)
    _set_metric(ck, 2.0, key, value, drop)
    with pytest.raises(SystemExit, match=f"{key} .* is not a finite number"):
        s4.select_epoch(str(ck), str(tmp_path / "s.json"), 3, dict(SEL_BIND))
    assert not (tmp_path / "s.json").exists()


def test_a_complete_selection_records_every_metric(tmp_path):
    ck = tmp_path / "ck"
    fake_checkpoints(ck)
    sel = s4.select_epoch(str(ck), str(tmp_path / "s.json"), 3, dict(SEL_BIND))
    assert all(isinstance(e[k], float) for e in sel["epochs"] for k in s4.EPOCH_METRICS)


def test_the_hf_corpus_snapshot_is_never_exported(hfjob):
    """Finding 6: the job-private corpus snapshot (private training rows) is not copied to the output bucket, after
    success or failure; outcome.json names it, and the launcher's PRIVATE DATA notice says what is exported."""
    snap = "results/elastic/s4_train/p2r32_v2/input/corpus.jsonl"
    for n, env in ((1, {}), (2, {"FAKE_TRAIN": "fail"})):
        r = run_entry(hfjob, n, **env)
        assert r.returncode == (0 if n == 1 else 1), r.stderr[-3000:]
        assert (hfjob.tmp / f"job{n}/out" / snap).is_file()  # the trainer did read it, on the container disk
    for run in hfjob.results.iterdir():
        assert (
            not (run / snap).exists() and (run / "results/elastic/s4_train/p2r32_v2/input/train_config.yaml").is_file()
        )
        assert json.loads((run / "outcome.json").read_text())["not_exported"] == [snap]
    doc = (JOBS / "hfjobs_train.md").read_text()
    assert "does **not** copy the job-private\n   corpus snapshot" in doc


def test_the_hf_launcher_discloses_what_the_output_bucket_receives(launcher_repo, tmp_path):
    (tmp_path / "st").mkdir()
    r = launch(launcher_repo, STAGE_DIR=str(tmp_path / "st"))
    assert r.returncode == 0, r.stderr
    notice = [x for x in r.stdout.splitlines() if x.startswith("PRIVATE DATA") and "someone/halo-runs" in x]
    assert len(notice) == 1 and "never copies the corpus snapshot there" in notice[0]


@pytest.mark.skipif(not _shell_ok() or not Path("/tmp").is_dir(), reason="needs bash >= 4.4, flock, sha256sum, /tmp")
def test_the_hf_job_runs_at_the_default_root_depth(hfjob):
    """Finding 7: the entry at a job root as shallow as the default /job/halo-inkling (two levels under /: the boot
    checker's parents[3] does not exist there) runs through and is accepted. With S4_TEST_DEFAULT_JOB_ROOT=1 (a
    throwaway container, root) it also runs at the literal default root, with S4_JOB_ROOT unset."""
    root = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        assert len((root / "s4_checks_boot.py").parents) == len(Path("/job/halo-inkling/s4_checks_boot.py").parents)
        r = subprocess.run(["bash", str(JOBS / "hfjobs_train_entry.sh")], env={**hfjob.env, "S4_JOB_ROOT": str(root)},
                           capture_output=True, text=True, timeout=180)  # fmt: skip
        assert r.returncode == 0 and "IndexError" not in r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
    finally:
        subprocess.run(["chmod", "-R", "u+w", str(root)], check=False)
        shutil.rmtree(root)
    if os.environ.get("S4_TEST_DEFAULT_JOB_ROOT") != "1":
        return
    assert not Path("/job").exists()
    try:
        env = {k: v for k, v in hfjob.env.items() if k != "S4_JOB_ROOT"}
        r = subprocess.run(["bash", str(JOBS / "hfjobs_train_entry.sh")], env=env, capture_output=True, text=True,
                           timeout=180)  # fmt: skip
        assert r.returncode == 0 and "IndexError" not in r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
        assert Path("/job/halo-inkling/s4_checks_boot.py").is_file()
    finally:
        shutil.rmtree("/job", ignore_errors=True)
    assert len(list(hfjob.results.iterdir())) == 2


# --- the conditional p1 anneal (PLAN-cluster-only.md section 6) -------------------------------------------------------
# ADAPTER=p1r64_v2_anneal runs on the cluster only, and only after the Slurm eval runtime recorded p1r64_v2 below its
# bar on cal (p1_bar_failure.json, its bytes pinned by the operator). It warm-starts from the selected p1r64_v2
# adapter. Before anything loads it, the parent's selection must hash to the operator's pin and re-validate in full
# beneath a trusted root with no symlink at any component, its provenance must bind this freeze, build, freeze tree,
# Mini and site, and the selected adapter and config bytes must be the selection's; those bytes are copied into the
# job-private input directory (regular read-only files) and their digests go into the anneal's provenance. A trainer
# tree later than the freeze's verifies the ONE freeze record against EXPECTED_FREEZE_TREE_COMMIT, which must be the
# registered 57981c8d. The concise corpus is reproduced from the frozen p1 subset, and the selection states its
# single-epoch rule and binds the failure record (Astra review ee71a099, findings 1-7).

ANNEAL_FREEZE_SHA = "f" * 64
PARENT = "p1r64_v2"


# --- the single-epoch selection rule ---------------------------------------------------------------------------------


def test_a_one_epoch_selection_states_its_rule_and_three_epochs_keep_theirs(tmp_path):
    bind = {"corpus_sha256": "c" * 64, "freeze_ok_sha256": ANNEAL_FREEZE_SHA, "provenance_sha256": "p" * 64,
            "train_corpus_sha256": "c" * 64, "mini": MINI_ID}  # fmt: skip
    fake_checkpoints(tmp_path / "three")
    assert s4.select_epoch(str(tmp_path / "three"), str(tmp_path / "s3.json"), 3, bind)["rule"] == s4.SELECTION_RULE
    fake_checkpoints(tmp_path / "one", epochs=1)
    out = tmp_path / "s1.json"
    sel = s4.select_epoch(str(tmp_path / "one"), str(out), 1, bind)
    assert sel["rule"] == s4.SINGLE_EPOCH_RULE and sel["selected_epoch"] == 1
    assert s4.select_epoch(str(tmp_path / "one"), str(out), 1, bind) == sel  # re-validated
    _edit_selection(out, lambda d: d.update(rule=s4.SELECTION_RULE))
    with pytest.raises(SystemExit, match="schema / rule"):
        s4.select_epoch(str(tmp_path / "one"), str(out), 1, bind)


# --- verify-parent, in process ---------------------------------------------------------------------------------------

REGISTERED_FREEZE_TREE = "57981c8d11515819016a62e7879d3db70a52dfa4"  # PLAN-cluster-only.md section 6
PARENT_CK = "elastic-s4-pass1-r64-v2"
PARENT_REC = f"results/elastic/s4_train/{PARENT}"


def _parent(tmp_path: Path, ck_at: Path | None = None, **prov_overrides) -> types.SimpleNamespace:
    """A published p1r64_v2 training under the root ``tmp_path/root`` (the site layout): 3 read-only epoch checkpoints
    in checkpoints/elastic-s4-pass1-r64-v2, provenance.json and the selection binding it in results/elastic/s4_train/
    p1r64_v2. ``ck_at``: train and select at that other checkpoint directory first, then move the checkpoints under
    the root (a primary trained elsewhere and copied back: the records keep the names it was trained under)."""
    root = tmp_path / "root"
    ckdir = root / "checkpoints" / PARENT_CK
    trained = ck_at or ckdir
    fake_checkpoints(trained)
    out = root / PARENT_REC
    out.mkdir(parents=True)
    prov = {"adapter": PARENT, "build_id": REVIEWED_BUILD, "checkpoint_dir": str(trained), "corpus_sha256": "c" * 64,
            "epochs": "3", "freeze_ok_sha256": ANNEAL_FREEZE_SHA, "mini": MINI_ID, "site": "slurm",
            "train_corpus_sha256": "d" * 64, "tree_commit": TREE_C, **prov_overrides}  # fmt: skip
    (out / "provenance.json").write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n")
    bind = s4.provenance_bind(prov, sha(out / "provenance.json"))
    sel = s4.select_epoch(str(trained), str(out / "selection.json"), 3, bind)
    if ck_at is not None:
        ckdir.parent.mkdir(parents=True)
        shutil.move(str(trained), str(ckdir))
    for f in ckdir.rglob("*"):
        if f.is_file():
            f.chmod(0o444)
    local = ckdir / Path(sel["selected"]).name
    return types.SimpleNamespace(root=root, ck=ckdir, out=out, sel=out / "selection.json", prov=out / "provenance.json",
                                 doc=sel, chosen=local)  # fmt: skip


def _verify(p, pin: str | None = None, copy_to: str | None = None, **kw) -> dict:
    args = {"root": str(p.root), "adapter": PARENT, "checkpoint_name": PARENT_CK,
            "expected_sha": sha(p.sel) if pin is None else pin, "freeze_ok_sha": ANNEAL_FREEZE_SHA,
            "build_id": REVIEWED_BUILD, "freeze_tree": TREE_C, "mini": MINI_ID, "out_root": str(p.root),
            "copy_to": copy_to, **kw}  # fmt: skip
    return s4.verify_parent(**args)


COPY_TO = "results/elastic/s4_train/p1r64_v2_anneal/input/init_adapter"


def _private_input(p) -> Path:
    priv = p.root / COPY_TO
    priv.parent.mkdir(parents=True)
    return priv


def test_the_parent_authenticates_and_its_adapter_is_copied_as_verified(tmp_path):
    p = _parent(tmp_path)
    copy = _private_input(p)
    out = _verify(p, copy_to=COPY_TO)
    chosen = p.chosen
    assert out["checkpoint"] == str(chosen) and out["epoch"] == 2 and out["selection_sha256"] == sha(p.sel)
    assert out["adapter_sha256"] == sha(chosen / "adapter_model.safetensors") == p.doc["selected_sha256"]
    assert out["adapter_config_sha256"] == sha(chosen / "adapter_config.json") == p.doc["selected_config_sha256"]
    assert out["provenance_sha256"] == sha(p.prov) and out["freeze_tree_commit"] == TREE_C and out["site"] == "slurm"
    assert sorted(f.name for f in copy.iterdir()) == ["adapter_config.json", "adapter_model.safetensors"]
    for f in copy.iterdir():
        assert f.is_file() and not f.is_symlink() and s4.read_only(f)
        assert f.read_bytes() == (chosen / f.name).read_bytes()
    assert s4.read_only(copy) and out["init_adapter_dir"] == str(copy)
    s4.verify_snapshot(out["init_adapter_model"], out["adapter_sha256"], out["init_adapter_model_id"])
    with pytest.raises(SystemExit, match="written once per job"):
        _verify(p, copy_to=COPY_TO)


def _rewrite(path: Path, data: bytes) -> None:
    path.parent.chmod(0o755)
    write_ro(path, data)


def _rebind_provenance(p, **fields) -> str:
    """The parent's provenance edited and its selection re-bound to it (digest updated): the re-pinned selection."""
    prov = json.loads(p.prov.read_text())
    prov.update(fields)
    p.prov.write_text(json.dumps(prov, indent=1, sort_keys=True) + "\n")
    _edit_selection(p.sel, lambda d: d.update(provenance_sha256=sha(p.prov)))
    return sha(p.sel)


def _symlink_dir_to_copy(path: Path) -> None:
    """The directory ``path`` becomes a symlink to a copy of itself (same bytes: only the link is wrong)."""
    real = path.with_name(f"{path.name}.real")
    shutil.copytree(path, real, symlinks=True)
    for d in (path, *[x for x in path.rglob("*") if x.is_dir()]):
        d.chmod(0o755)
    shutil.rmtree(path)
    path.symlink_to(real, target_is_directory=True)


PARENT_PROBES = {  # name: (mutate parent -> pin override or None, expected message)
    "another pin": (lambda p: "e" * 64, "is not the pinned EXPECTED_PARENT_SELECTION_SHA256"),
    "no pin": (lambda p: "", "is not a 64-hex digest"),
    "selection winner moved, re-pinned": (lambda p: (_edit_selection(p.sel, SELECTION_PROBES[
        "winner moved to epoch 1 with matching digests"][0]), sha(p.sel))[1], "not the rule's winner"),
    "selection's freeze binding, re-pinned": (lambda p: (_edit_selection(p.sel, lambda d: d.update(
        freeze_ok_sha256="0" * 64)), sha(p.sel))[1], "other inputs"),
    "writable selection": (lambda p: (p.sel.chmod(0o644), None)[1], "is writable"),
    "provenance edited": (lambda p: (p.prov.write_text(p.prov.read_text().replace('"3"', '"4"')), None)[1],
                          "is not the provenance"),
    "provenance of another adapter": (lambda p: _rebind_provenance(p, adapter="p2r32_v2"), "does not bind"),
    "provenance of another freeze": (lambda p: _rebind_provenance(p, freeze_ok_sha256="0" * 64), "does not bind"),
    "provenance of another build": (lambda p: _rebind_provenance(p, build_id="058cf79f00000000"), "does not bind"),
    "provenance of another freeze tree": (lambda p: _rebind_provenance(p, tree_commit="b" * 40), "does not bind"),
    "provenance of another Mini": (lambda p: _rebind_provenance(p, mini={**MINI_ID, "config_sha256": "0" * 64}),
                                   "does not bind"),
    "provenance of an unknown site": (lambda p: _rebind_provenance(p, site="modal"), "does not bind"),
    "an HF parent without its accepted outcome": (lambda p: _rebind_provenance(p, site="hfjobs"), "outcome.json"),
    "selected adapter bytes": (lambda p: (_rewrite(p.chosen / "adapter_model.safetensors", b"x"), None)[1],
                               "differ from the selection"),
    "selected adapter config": (lambda p: (_rewrite(p.chosen / "adapter_config.json", b'{"r": 8}'), None)[1],
                                "differ from the selection"),
    "an unselected epoch's bytes": (lambda p: (_rewrite(p.ck / "checkpoint-10" / "adapter_model.safetensors", b"x"),
                                               None)[1], "differ from the selection"),
    "writable selected adapter": (lambda p: ((p.chosen / "adapter_model.safetensors").chmod(0o644), None)[1],
                                  "is writable"),
    "symlinked selection": (lambda p: (_symlink_to_copy(p.sel), None)[1], "is a symlink"),
    "symlinked provenance": (lambda p: (_symlink_to_copy(p.prov), None)[1], "is a symlink"),
    "symlinked selected adapter": (lambda p: (p.chosen.chmod(0o755), _symlink_to_copy(
        p.chosen / "adapter_model.safetensors"), None)[2], "is a symlink"),
    "symlinked selected checkpoint": (lambda p: (_symlink_dir_to_copy(p.chosen), None)[1], "is a symlink"),
    "a checkpoint removed": (lambda p: (shutil.rmtree(p.ck / "checkpoint-30"), None)[1], "not one per epoch"),
    # Astra ee71a099 finding 3: a link at any component below the trusted root, not only the files themselves
    "a linked ancestor of the parent records": (lambda p: (_symlink_dir_to_copy(p.root / "results/elastic"), None)[1],
                                                "is a symlink"),
    "a linked checkpoints directory": (lambda p: (_symlink_dir_to_copy(p.root / "checkpoints"), None)[1],
                                       "is a symlink"),
    "a linked unselected epoch": (lambda p: (_symlink_dir_to_copy(p.ck / "checkpoint-10"), None)[1], "is a symlink"),
    "a linked last trainer state": (lambda p: (p.ck.joinpath("checkpoint-30").chmod(0o755), _symlink_to_copy(
        p.ck / "checkpoint-30" / "trainer_state.json"), None)[2], "is a symlink"),
}  # fmt: skip


@pytest.mark.parametrize("probe", sorted(PARENT_PROBES))
def test_a_tampered_parent_is_refused_and_nothing_is_copied(tmp_path, probe):
    p = _parent(tmp_path)
    copy = _private_input(p)
    mutate, msg = PARENT_PROBES[probe]
    pin = mutate(p)
    with pytest.raises(SystemExit, match=msg):
        _verify(p, pin=pin, copy_to=COPY_TO)
    assert not copy.exists()


def test_a_linked_private_destination_is_refused(tmp_path):
    """Astra ee71a099 finding 3: the private copy's directory is created and written beneath the job's root without
    following a link: a linked input directory is refused and nothing lands at its target."""
    p = _parent(tmp_path)
    priv = _private_input(p).parent
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    priv.rmdir()
    priv.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(SystemExit, match="is a symlink"):
        _verify(p, copy_to=COPY_TO)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize(("pins", "msg"), [
    ({"freeze_ok_sha": "0" * 64}, "does not bind"),
    ({"build_id": "058cf79f00000000"}, "does not bind"),
    ({"freeze_tree": "b" * 40}, "does not bind"),
    ({"mini": {**MINI_ID, "revision": "d" * 40}}, "does not bind"),
    ({"checkpoint_name": "elastic-s4-pass2-r32-v2"}, "not .../elastic-s4-pass2-r32-v2"),
])  # fmt: skip
def test_the_parent_must_match_this_jobs_pins(tmp_path, pins, msg):
    with pytest.raises(SystemExit, match=msg):
        _verify(_parent(tmp_path), **pins)


def _hf_outcome(root: Path, **over) -> None:
    write_ro(root / "outcome.json", json.dumps({"accepted": True, "adapter": PARENT, "train_exit": 0, "run": "r",
                                                "copy_verified": True, **over}) + "\n")  # fmt: skip


def test_a_relocated_hf_trained_parent_verifies_under_its_recorded_names(tmp_path):
    """Astra ee71a099 finding 4: a primary trained on HF Jobs records the container's checkpoint directory; its
    accepted run copied back to the cluster verifies with the epochs read under the trusted root and compared under
    the names the selection recorded, without editing a record; an unaccepted run is refused."""
    container = tmp_path / "job/halo-inkling/out/checkpoints" / PARENT_CK
    p = _parent(tmp_path, ck_at=container, site="hfjobs")
    assert not container.exists() and p.doc["selected"].startswith(str(container))
    _hf_outcome(p.root)
    copy = _private_input(p)
    out = _verify(p, copy_to=COPY_TO)
    assert out["checkpoint"] == p.doc["selected"] and out["site"] == "hfjobs"
    assert (copy / "adapter_model.safetensors").read_bytes() == (p.chosen / "adapter_model.safetensors").read_bytes()
    for over, msg in (({"accepted": False}, "not an accepted"), ({"train_exit": 1}, "not an accepted"),
                      ({"adapter": "p2r32_v2"}, "not an accepted")):  # fmt: skip
        _hf_outcome(p.root, **over)
        with pytest.raises(SystemExit, match=msg):
            _verify(p)


# --- the p1-bar failure record (the anneal's admission ticket) -------------------------------------------------------


def p1_bar_failure_doc(selection_sha: str, gsm8k: int = 25, proc_easy: int = 19, bank: str = "b" * 64, **over) -> dict:
    """The record the Slurm eval runtime writes once when p1r64_v2 misses its bar on cal (s4_checks contract)."""
    return {"schema": "elastic-p1-bar-failure/1", "build_id": REVIEWED_BUILD, "tier": "tier1_5", "adapter": PARENT,
            "selection_sha256": selection_sha, "bank_pin_sha256": bank,
            "cal": {"cohort_sha256": "c" * 64, "records": {"cal/s0/p1r64_v2_1.jsonl": "d" * 64}},
            "bar": {"mode": "stop", "gsm8k": 0.85, "proc_easy": 0.88},
            "counts": {"gsm8k": {"correct": gsm8k, "n": 30}, "proc_easy": {"correct": proc_easy, "n": 20}},
            "pass": False, **over}  # fmt: skip


def write_primary_pin(root: Path, p1_selection: str, bank: str = "bank", fallback: bool = False) -> str:
    """A bank pin of the eval root as the Slurm runtime writes it (the slots' selections; a registered fallback
    names its training run per slot); returns its sha256."""
    p2 = {"selection_sha256": "f" * 64, **({"adapter": "p2r32_v2_g20"} if fallback else {})}
    pin = root / "results/elastic/mixed/tier1_5/common" / bank / "bank_pin.json"
    pin.parent.mkdir(parents=True, exist_ok=True)
    pin.write_text(json.dumps({"pass": True, "p2r32_v2": p2, "p1r64_v2": {"selection_sha256": p1_selection}}))
    return sha(pin)


def write_p1_bar_failure(root: Path, doc: dict, run: str | None = None) -> Path:
    """The record under its run directory; the placeholder bank ("b" * 64) becomes a primary bank pin written for
    the record's p1 selection (the anneal is authorized by a primary bank's failure only)."""
    if doc["bank_pin_sha256"] == "b" * 64:
        doc = {**doc, "bank_pin_sha256": write_primary_pin(root, doc["selection_sha256"])}
    run = run or f"run_{doc['bank_pin_sha256'][:12]}"
    path = root / "results/elastic/mixed/tier1_5" / run / "prefit/p1_bar_failure.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_ro(path, json.dumps(doc, indent=1, sort_keys=True) + "\n")


def test_the_p1_bar_matches_the_anneal_recipes_cohort():
    anneal = (ROOT / "research/elastic_loop/configs/s4_pass1_r64_v2_anneal.yaml").read_text()
    assert s4.P1_BAR == {"gsm8k": 0.85, "proc_easy": 0.88}
    assert "< 26/30 GSM8K or < 18/20 proc_easy" in anneal and s4.P1_BAR_COHORT == {"gsm8k": 30, "proc_easy": 20}


@pytest.mark.parametrize(("gsm8k", "proc_easy", "below"), [
    (25, 20, {"gsm8k": "25/30"}), (30, 17, {"proc_easy": "17/20"}), (0, 0, {"gsm8k": "0/30", "proc_easy": "0/20"}),
])  # fmt: skip
def test_a_genuine_p1_bar_failure_verifies(tmp_path, gsm8k, proc_easy, below):
    rec = write_p1_bar_failure(tmp_path, p1_bar_failure_doc("a" * 64, gsm8k, proc_easy))
    out = s4.verify_p1_bar_failure(str(tmp_path), sha(rec), REVIEWED_BUILD, "a" * 64)
    run = rec.parent.parent.name
    assert out["below"] == below and out["record"] == str(rec) and out["run"] == run
    assert s4.verify_p1_bar_failure(str(tmp_path), sha(rec), REVIEWED_BUILD, "a" * 64, run=run) == out
    r = subprocess.run([sys.executable, str(JOBS / "s4_checks.py"), "verify-p1-bar-failure", "--root", str(tmp_path),
                        "--expected_sha", sha(rec), "--build_id", REVIEWED_BUILD, "--selection_sha", "a" * 64],
                       capture_output=True, text=True)  # fmt: skip
    assert r.returncode == 0 and json.loads(r.stdout) == out, r.stderr


def _relink(rec: Path, what: str) -> None:
    if what == "record":
        _symlink_to_copy(rec)
    else:
        _symlink_dir_to_copy(rec.parent if what == "prefit" else rec.parent.parent)


P1_BAR_PROBES = {  # name: (record doc overrides or a mutation of the written record, expected message)
    "the counts meet the bar": ({"counts": {"gsm8k": {"correct": 26, "n": 30}, "proc_easy": {"correct": 18, "n": 20}}},
                                "meet the bar"),
    "pass is true": ({"pass": True}, "is not false"),
    "pass is a string": ({"pass": "false"}, "is not false"),
    "no pass field": (lambda d: d.pop("pass"), "keys missing"),
    "an unknown field": ({"note": "x"}, "unknown"),
    "another p1 selection": ({"selection_sha256": "e" * 64}, "is not this build / p1 selection"),
    "another build": ({"build_id": "058cf79f00000000"}, "is not this build / p1 selection"),
    "another adapter": ({"adapter": "p2r32_v2"}, "is not this build / p1 selection"),
    "another tier": ({"tier": "tier1"}, "is not this build / p1 selection"),
    "a report-mode bar": ({"bar": {"mode": "report", "gsm8k": 0.85, "proc_easy": 0.88}}, "is not this build"),
    "a lowered bar": ({"bar": {"mode": "stop", "gsm8k": 0.8, "proc_easy": 0.88}}, "is not this build"),
    "a partial cohort": ({"counts": {"gsm8k": {"correct": 20, "n": 29}, "proc_easy": {"correct": 19, "n": 20}}},
                         "with 0 <= k <= n"),
    "a boolean count": ({"counts": {"gsm8k": {"correct": True, "n": 30}, "proc_easy": {"correct": 19, "n": 20}}},
                        "with 0 <= k <= n"),
    "a family missing": ({"counts": {"gsm8k": {"correct": 20, "n": 30}}}, "counts"),
    "no cal records": ({"cal": {"cohort_sha256": "c" * 64, "records": {}}}, "cal is not"),
    "no bank pin": ({"bank_pin_sha256": "b" * 12}, "bank pin"),
    "another run directory": ("run_" + "0" * 12, "not its bank's run_"),
    "a writable record": ("writable", "is writable"),
    "a linked record": ("record", "is a symlink"),
    "a linked prefit directory": ("prefit", "is a symlink"),
}  # fmt: skip


@pytest.mark.parametrize("probe", sorted(P1_BAR_PROBES))
def test_a_p1_bar_record_that_is_no_genuine_failure_is_refused(tmp_path, probe):
    """Astra ee71a099 finding 1: only the pinned, read-only runtime record of THIS p1 below the bar is a failure."""
    change, msg = P1_BAR_PROBES[probe]
    doc = p1_bar_failure_doc("a" * 64)
    if isinstance(change, dict):
        doc.update(change)
    elif callable(change):
        change(doc)
    run = change if isinstance(change, str) and change.startswith("run_") else None
    rec = write_p1_bar_failure(tmp_path, doc, run)
    pin = sha(rec)
    if change == "writable":
        rec.chmod(0o644)
    elif change in ("record", "prefit"):
        _relink(rec, change)
    with pytest.raises(SystemExit, match=msg):
        s4.verify_p1_bar_failure(str(tmp_path), pin, REVIEWED_BUILD, "a" * 64)


def test_a_fallback_derived_banks_failure_never_authorizes_the_anneal(tmp_path):
    """Astra 0027f5ac finding 2: a p1 miss of a bank whose p2 slot a registered fallback filled (or whose pin is
    missing, or not unique) is no primary failure: training is not authorized."""
    for case in ("fallback", "missing", "duplicate"):
        root = tmp_path / case
        bank = write_primary_pin(root, "a" * 64, fallback=case == "fallback")
        if case == "missing":
            (root / "results/elastic/mixed/tier1_5/common/bank/bank_pin.json").unlink()
        if case == "duplicate":
            write_primary_pin(root, "a" * 64, bank="bank_copy")
        rec = write_p1_bar_failure(root, p1_bar_failure_doc("a" * 64, bank=bank))
        with pytest.raises(SystemExit, match="not a primary bank|bank pins under"):
            s4.verify_p1_bar_failure(str(root), sha(rec), REVIEWED_BUILD, "a" * 64)


def test_no_record_or_another_pin_is_no_failure(tmp_path):
    (tmp_path / "results/elastic/mixed/tier1_5").mkdir(parents=True)
    with pytest.raises(SystemExit, match="0 p1-bar failure records"):
        s4.verify_p1_bar_failure(str(tmp_path), "e" * 64, REVIEWED_BUILD, "a" * 64)
    write_p1_bar_failure(tmp_path, p1_bar_failure_doc("a" * 64))
    with pytest.raises(SystemExit, match="0 p1-bar failure records"):
        s4.verify_p1_bar_failure(str(tmp_path), "e" * 64, REVIEWED_BUILD, "a" * 64)
    with pytest.raises(SystemExit, match="is not a 64-hex digest"):
        s4.verify_p1_bar_failure(str(tmp_path), "", REVIEWED_BUILD, "a" * 64)
    rec = write_p1_bar_failure(tmp_path, p1_bar_failure_doc("a" * 64, bank="9" * 64))  # a linked run: never read
    _symlink_dir_to_copy(rec.parent.parent)
    with pytest.raises(SystemExit, match="0 p1-bar failure records"):
        s4.verify_p1_bar_failure(str(tmp_path), sha(rec), REVIEWED_BUILD, "a" * 64)


# --- the concise derivation, reproduced ------------------------------------------------------------------------------


def _reseal(derived: Path, blob: bytes) -> None:
    """The derived file and its sidecar rewritten as a self-consistent pair (sha256 and rows agree)."""
    write_ro(derived, blob)
    rec = Path(f"{derived}.select.json")
    doc = json.loads(rec.read_text())
    doc.update(sha256=hashlib.sha256(blob).hexdigest(), rows=len(s4.jsonl_records(blob)))
    write_ro(rec, json.dumps(doc, indent=1, sort_keys=True) + "\n")


@pytest.fixture
def concise_world(tmp_path):
    """A published freeze and its concise derivation (the rows of id ending in 0 count 600 tokens and drop out)."""
    w = frozen(tmp_path)
    out = w["p1"].parent / "verified_traces_s4p_p1_concise512.jsonl"
    count = lambda row: 600 if row["id"].endswith("0") else 40  # noqa: E731
    orig = s4._token_counter
    s4._token_counter = lambda: count
    try:
        s4.main(["derive", "concise", "--freeze_ok", str(w["freeze_ok"]), "--corpus", str(w["p1"]),
                 "--out", str(out), *_pins_args(w=w)])  # fmt: skip
        yield w, out
    finally:
        s4._token_counter = orig


@pytest.mark.parametrize("change", ["an overlength row", "a foreign row", "a dropped row", "reordered rows"])
def test_a_self_consistent_concise_pair_is_reproduced_not_trusted(concise_world, change):
    """Astra ee71a099 finding 5: the derived file and its sidecar agreeing is not enough; the derivation is reproduced
    from the verified frozen corpus and an overlength, foreign, missing or reordered row is refused."""
    w, out = concise_world
    fsha, psha, src = sha(w["freeze_ok"]), sha(w["p1"]), str(w["p1"])
    assert s4.verify_derived(str(out), fsha, psha, "concise", src)["corpus_rows"] > 1
    rows = s4.jsonl_records(out.read_bytes())
    long = [r for r in s4.jsonl_records(w["p1"].read_bytes()) if json.loads(r)["id"].endswith("0")]
    assert long  # the source holds rows the concise rule drops
    new = {"an overlength row": rows + long[:1], "a foreign row": rows + [b'{"id": "planted", "messages": []}'],
           "a dropped row": rows[:-1], "reordered rows": rows[::-1]}[change]  # fmt: skip
    _reseal(out, b"".join(r + b"\n" for r in new))
    s4.verify_derived(str(out), fsha, psha, "concise", sidecar_only=True)  # the pair alone agrees
    with pytest.raises(SystemExit, match="is not the concise derivation"):
        s4.verify_derived(str(out), fsha, psha, "concise", src)
    with pytest.raises(SystemExit, match="is not the verified source"):  # the source must be the bytes it names
        s4.verify_derived(str(out), fsha, psha, "concise", str(w["corpus"]))


# --- the shell level: the real train job, parent then anneal, on the Slurm layout ------------------------------------


def _concise(world) -> Path:
    """`derive concise` of the frozen p1 corpus (the rows of id ending in 0 count 600 tokens and drop out)."""
    out = world.w["p1"].parent / "verified_traces_s4p_p1_concise512.jsonl"
    count = lambda row: 600 if row["id"].endswith("0") else 40  # noqa: E731
    orig = s4._token_counter
    s4._token_counter = lambda: count
    try:
        s4.main(["derive", "concise", "--freeze_ok", str(world.w["freeze_ok"]), "--corpus", str(world.w["p1"]),
                 "--out", str(out), *_pins_args(tree=world.commit, w=world.w)])  # fmt: skip
    finally:
        s4._token_counter = orig
    return out


def _anneal_commit(world, freeze_tree: str | None = None) -> str:
    """A later commit of the source repo: the anneal's trainer tree (one more file), whose registered freeze tree
    (S4_FREEZE_TREE_COMMIT) is ``freeze_tree`` (default: this world's freeze commit; "registered" keeps 57981c8d)."""
    common = world.repo / "research/elastic_loop/jobs/s4_common.sh"
    if freeze_tree != "registered":
        text = common.read_text()
        assert f"S4_FREEZE_TREE_COMMIT={REGISTERED_FREEZE_TREE}\n" in text
        common.write_text(text.replace(f"S4_FREEZE_TREE_COMMIT={REGISTERED_FREEZE_TREE}",
                                       f"S4_FREEZE_TREE_COMMIT={freeze_tree or world.commit}"))  # fmt: skip
    (world.repo / "research/elastic_loop/ANNEAL_TREE.txt").write_text("the anneal's later trainer tree\n")
    subprocess.run(["git", "-C", str(world.repo), *GIT_ID, "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(world.repo), *GIT_ID, "commit", "-q", "-m", "anneal tree"], check=True)
    return subprocess.run(["git", "-C", str(world.repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()  # fmt: skip


def _slurm(world) -> dict:
    """The cluster site (S4_SITE=slurm, $H = world.h): its interpreter $H/.venv/bin/python is this one."""
    venv = world.h / ".venv/bin"
    if not (venv / "python").exists():
        venv.mkdir(parents=True)
        (venv / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (venv / "python").chmod(0o755)
    return {"S4_SITE": "slurm"}


@pytest.fixture
def anneal(world, tmp_path):
    """On the Slurm layout: p1r64_v2 trained and selected by the freeze's tree (commit 1); the runtime's record that
    it missed its bar on cal; the concise corpus derived; then the tree synced to a later commit 2 (the anneal's
    trainer tree, its registered freeze tree commit 1). Returns the anneal job's env and paths."""
    slurm = _slurm(world)
    r = train(world, ADAPTER=PARENT, **slurm)
    assert r.returncode == 0, r.stderr
    parent_out = world.h / PARENT_REC
    psel = sha(parent_out / "selection.json")
    failure = write_p1_bar_failure(world.h, p1_bar_failure_doc(psel))
    concise = _concise(world)
    commit2 = _anneal_commit(world)
    m2 = documented_sync(world.repo, commit2, world.h, tmp_path / "sync2")
    env = {**slurm, "ADAPTER": "p1r64_v2_anneal", "FALLBACK_FIRED": "p1-bar", "EXPECTED_TREE_COMMIT": commit2,
           "EXPECTED_TREE_MANIFEST_SHA256": m2, "EXPECTED_FREEZE_TREE_COMMIT": world.commit,
           "EXPECTED_PARENT_SELECTION_SHA256": psel, "EXPECTED_P1_BAR_FAILURE_SHA256": sha(failure)}  # fmt: skip
    out = world.h / "results/elastic/s4_train/p1r64_v2_anneal"
    return types.SimpleNamespace(env=env, out=out, parent=parent_out, concise=concise, commit2=commit2, m2=m2,
                                 failure=failure, ck=world.h / "checkpoints/elastic-s4-pass1-r64-v2-anneal",
                                 init=tmp_path / "init.jsonl", locks=world.h / "results/elastic/s4_train")  # fmt: skip


@shell
def test_the_anneal_warm_starts_from_the_authenticated_parent(world, anneal):
    n = calls(world)
    r = train(world, **anneal.env)
    assert r.returncode == 0, r.stderr[-3000:]
    assert calls(world) == n + 1
    argv = json.loads(world.calls.read_text().splitlines()[-1])
    init = anneal.out / "input/init_adapter"
    assert f"--init_adapter_from={init}" in argv and not any(a.startswith("--resume_from_checkpoint") for a in argv)
    psel = json.loads((anneal.parent / "selection.json").read_text())
    seen = json.loads(anneal.init.read_text().splitlines()[-1])
    assert seen == {"dir": str(init), "links": [], "files": {"adapter_config.json": psel["selected_config_sha256"],
                                                             "adapter_model.safetensors": psel["selected_sha256"]}}
    read = json.loads(world.read.read_text().splitlines()[-1])
    assert read == {"dataset": str(anneal.out / "input/corpus.jsonl"), "sha256": sha(anneal.concise)}
    prov = json.loads((anneal.out / "provenance.json").read_text())
    assert prov["site"] == "slurm" and prov["checkpoint_dir"] == str(anneal.ck)
    assert prov["tree_commit"] == anneal.commit2 and prov["freeze_tree_commit"] == world.commit
    assert prov["freeze_ok_sha256"] == sha(world.w["freeze_ok"]) and prov["corpus_sha256"] == sha(anneal.concise)
    assert (prov["epochs"], prov["learning_rate"]) == ("1", "3e-5")
    assert prov["parent"] == {"adapter": PARENT, "selection": str(anneal.parent / "selection.json"),
                              "selection_sha256": anneal.env["EXPECTED_PARENT_SELECTION_SHA256"],
                              "provenance_sha256": sha(anneal.parent / "provenance.json"),
                              "checkpoint": psel["selected"], "epoch": psel["selected_epoch"],
                              "adapter_sha256": psel["selected_sha256"],
                              "adapter_config_sha256": psel["selected_config_sha256"]}  # fmt: skip
    assert prov["p1_bar_failure"] == {"record": str(anneal.failure), "sha256": sha(anneal.failure),
                                      "run": anneal.failure.parent.parent.name, "bank_pin_sha256": json.loads(
                                          anneal.failure.read_text())["bank_pin_sha256"]}  # fmt: skip
    assert prov["init_adapter_model"] == str(init / "adapter_model.safetensors")
    assert prov["init_adapter_model_sha256"] == psel["selected_sha256"]
    sel = json.loads((anneal.out / "selection.json").read_text())
    assert sel["rule"] == s4.SINGLE_EPOCH_RULE and [e["epoch"] for e in sel["epochs"]] == [1]
    assert sel["freeze_ok_sha256"] == sha(world.w["freeze_ok"]) and sel["provenance_sha256"] == sha(
        anneal.out / "provenance.json")
    assert sel["p1_bar_failure_sha256"] == sha(anneal.failure)
    s4.check_selection(sel, sel["epochs"], s4.provenance_bind(prov, sha(anneal.out / "provenance.json")), "anneal")
    r = train(world, **anneal.env)  # a rerun re-validates the selection, trains nothing
    assert r.returncode == 0 and calls(world) == n + 1 and "re-validating" in r.stdout, r.stderr[-2000:]


@shell
def test_the_anneal_warm_starts_from_a_relocated_hf_trained_parent(world, tmp_path):
    """Astra ee71a099 finding 4: p1r64_v2 trained through the HF Jobs path (the same job file, S4_SITE=hfjobs) and its
    accepted run copied back to the cluster under another root; the anneal reads it beneath PARENT_ROOT, with its
    records unedited, and warm-starts from it."""
    r = train(world, ADAPTER=PARENT)
    assert r.returncode == 0, r.stderr
    run = world.h / "hf_runs/s4-p1r64_v2-run1"
    run.parent.mkdir()
    shutil.move(str(world.h / "out"), str(run))  # the container's output root is gone; only the copy remains
    _hf_outcome(run)
    psel = sha(run / PARENT_REC / "selection.json")
    assert json.loads((run / PARENT_REC / "provenance.json").read_text())["site"] == "hfjobs"
    slurm = _slurm(world)
    failure = write_p1_bar_failure(world.h, p1_bar_failure_doc(psel))
    _concise(world)
    commit2 = _anneal_commit(world)
    m2 = documented_sync(world.repo, commit2, world.h, tmp_path / "sync2")
    env = {**slurm, "ADAPTER": "p1r64_v2_anneal", "FALLBACK_FIRED": "p1-bar", "EXPECTED_TREE_COMMIT": commit2,
           "EXPECTED_TREE_MANIFEST_SHA256": m2, "EXPECTED_FREEZE_TREE_COMMIT": world.commit,
           "EXPECTED_PARENT_SELECTION_SHA256": psel, "EXPECTED_P1_BAR_FAILURE_SHA256": sha(failure)}  # fmt: skip
    r = train(world, **env)  # without PARENT_ROOT: no parent under the cluster root
    assert r.returncode == 1 and "does not authenticate" in r.stderr, r.stderr[-2000:]
    r = train(world, PARENT_ROOT=str(run), **env)
    assert r.returncode == 0, r.stderr[-3000:]
    prov = json.loads((world.h / "results/elastic/s4_train/p1r64_v2_anneal/provenance.json").read_text())
    assert prov["parent"]["selection"] == str(run / PARENT_REC / "selection.json")
    assert prov["parent"]["checkpoint"].startswith(str(world.h / "out/checkpoints"))  # the recorded name, unedited


@shell
def test_the_runbook_anneal_commands_run_as_written(world, tmp_path):
    """The runbook's anneal tree, corpus and training blocks, run literally on the Slurm layout after a p1r64_v2
    training and the runtime's p1-bar failure record (PY: this interpreter as $H/.venv/bin/python), end in a verified
    one-epoch anneal selection on the concise corpus."""
    slurm = _slurm(world)
    assert train(world, ADAPTER=PARENT, **slurm).returncode == 0
    parent = world.h / PARENT_REC
    failure = write_p1_bar_failure(world.h, p1_bar_failure_doc(sha(parent / "selection.json")))
    commit2 = _anneal_commit(world)
    s2, t2, m2 = local_sync(world.repo, commit2, tmp_path / "sync2")
    for f in (f"tree-{commit2}.tar", f"{commit2}.json"):
        shutil.copy(s2 / f, world.h / f)
    env = {**world.env, **slurm, "H": str(world.h), "D": str(world.h / "data/elastic_loop"), "C2": commit2, "T2": t2,
           "M2": m2, "EXPECTED_FREEZE_TREE_COMMIT": world.commit,
           "EXPECTED_PARENT_SELECTION_SHA256": sha(parent / "selection.json"),
           "EXPECTED_P1_BAR_FAILURE_SHA256": sha(failure)}  # fmt: skip
    for title in ("anneal tree", "anneal corpus", "anneal training"):
        r = subprocess.run(["bash", "-euo", "pipefail", "-c", runbook_block(title)], env=env, cwd=tmp_path,
                           capture_output=True, text=True, timeout=180)  # fmt: skip
        assert r.returncode == 0, (title, r.stdout[-2000:], r.stderr[-3000:])
    concise = world.h / "data/elastic_loop/traces/verified_traces_s4p_p1_concise512.jsonl"
    ids = [row["id"] for row in s4.jsonl_rows(concise.read_bytes())]
    assert ids and not [i for i in ids if i.endswith("0")]
    out = world.h / "results/elastic/s4_train/p1r64_v2_anneal"
    sel = json.loads((out / "selection.json").read_text())
    assert sel["rule"] == s4.SINGLE_EPOCH_RULE and sel["corpus_sha256"] == sha(concise)
    assert sel["p1_bar_failure_sha256"] == sha(failure)
    prov = json.loads((out / "provenance.json").read_text())
    assert prov["tree"] == str(world.h / "halo-s4-anneal") and prov["tree_commit"] == commit2
    assert prov["parent"]["selection_sha256"] == sha(parent / "selection.json")
    assert s4.tree_verify(str(world.h / "halo-s4-anneal"), str(world.h / "tree_manifests" / f"{commit2}.json"), m2,
                          commit2)["files"] > 0  # fmt: skip


def _hold(locks: Path, name: str):
    f = open(locks / f"{name}.train.lock", "a")  # noqa: SIM115
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return f


def _overlength_concise(w, a) -> dict:
    """The concise file and its sidecar rewritten as a self-consistent pair holding an overlength source row."""
    long = [r for r in s4.jsonl_records(w.w["p1"].read_bytes()) if json.loads(r)["id"].endswith("0")][0]
    _reseal(a.concise, a.concise.read_bytes() + long + b"\n")
    return {}


def _passing_record(w, a) -> dict:
    """The runtime's record of a PASSING cal (26/30, 18/20) pinned, in another bank's run."""
    doc = p1_bar_failure_doc(a.env["EXPECTED_PARENT_SELECTION_SHA256"], 26, 18, bank="7" * 64)
    return {"EXPECTED_P1_BAR_FAILURE_SHA256": sha(write_p1_bar_failure(w.h, doc))}


def _unrelated_record(w, a) -> dict:
    doc = p1_bar_failure_doc("e" * 64, bank="8" * 64)
    return {"EXPECTED_P1_BAR_FAILURE_SHA256": sha(write_p1_bar_failure(w.h, doc))}


def _repin(w, a, selection_sha: str) -> dict:
    """Both pins moved to another parent selection: a runtime record naming it (another bank's run) and the pin."""
    doc = p1_bar_failure_doc(selection_sha, bank=write_primary_pin(w.h, selection_sha, bank="bank_repin"))
    return {"EXPECTED_PARENT_SELECTION_SHA256": selection_sha,
            "EXPECTED_P1_BAR_FAILURE_SHA256": sha(write_p1_bar_failure(w.h, doc))}  # fmt: skip


def _no_record(w, a) -> dict:
    a.failure.parent.chmod(0o755)
    a.failure.unlink()
    return {}


ANNEAL_REFUSALS = {  # name: (mutate (world, anneal) -> env overrides (None: unset), expected stderr)
    "no fallback gate": (lambda w, a: {"FALLBACK_FIRED": ""}, "FALLBACK_FIRED=p1-bar"),
    # Astra ee71a099 finding 1: FALLBACK_FIRED=p1-bar is a claim; only the runtime's pinned failure record admits
    "the gate claimed with no failure pin": (lambda w, a: {"EXPECTED_P1_BAR_FAILURE_SHA256": None},
                                             "set EXPECTED_P1_BAR_FAILURE_SHA256"),
    "the gate claimed with no failure record": (_no_record, "0 p1-bar failure records"),
    "a passing cal pinned as the failure": (_passing_record, "meet the bar"),
    "a failure of another p1 selection": (_unrelated_record, "is not this build / p1 selection"),
    "a linked failure record": (lambda w, a: (_symlink_to_copy(a.failure), {})[1], "is a symlink"),
    # finding 2: the shared training entry refuses the HF site itself
    "the HF Jobs site": (lambda w, a: {"S4_SITE": "hfjobs"}, "is cluster-only (S4_SITE=slurm"),
    "REFREEZE set": (lambda w, a: {"REFREEZE": "1"}, "REFREEZE is set"),
    "no parent pin": (lambda w, a: {"EXPECTED_PARENT_SELECTION_SHA256": ""}, "set EXPECTED_PARENT_SELECTION_SHA256"),
    "another parent pin": (lambda w, a: {"EXPECTED_PARENT_SELECTION_SHA256": "e" * 64},
                           "is not this build / p1 selection"),
    "another parent pin and its own failure record": (lambda w, a: _repin(w, a, "e" * 64),
                                                      "is not the pinned EXPECTED_PARENT_SELECTION_SHA256"),
    "a re-pinned tampered selection": (lambda w, a: (_edit_selection(a.parent / "selection.json", SELECTION_PROBES[
        "winner moved to epoch 1 with matching digests"][0]), _repin(w, a, sha(a.parent / "selection.json")))[1],
        "not the rule's winner"),
    "an edited parent provenance": (lambda w, a: ((a.parent / "provenance.json").write_text(
        (a.parent / "provenance.json").read_text().replace('"learning_rate": "1e-4"', '"learning_rate": "2e-4"')),
        {})[1], "is not the provenance"),
    "changed selected adapter": (lambda w, a: (_rewrite(Path(json.loads((a.parent / "selection.json").read_text())[
        "selected"]) / "adapter_model.safetensors", b"x"), {})[1], "differ from the selection"),
    "symlinked parent selection": (lambda w, a: (_symlink_to_copy(a.parent / "selection.json"), {})[1],
                                   "is a symlink"),
    "a linked parent records directory": (lambda w, a: (_symlink_dir_to_copy(a.parent), {})[1], "is a symlink"),
    # finding 6: the explicit pin must be the registered freeze tree
    "the freeze tree pin unset": (lambda w, a: {"EXPECTED_FREEZE_TREE_COMMIT": None},
                                  "set EXPECTED_FREEZE_TREE_COMMIT="),
    "another freeze tree pin": (lambda w, a: {"EXPECTED_FREEZE_TREE_COMMIT": "b" * 40},
                                "the registered tree of the ONE freeze"),
    "a short freeze tree pin": (lambda w, a: {"EXPECTED_FREEZE_TREE_COMMIT": "57981c8d"},
                                "the registered tree of the ONE freeze"),
    "a freeze tree pin for p1r64_v2": (lambda w, a: {"ADAPTER": PARENT}, "only the anneal"),
    "a tampered concise corpus": (lambda w, a: (write_ro(a.concise, a.concise.read_bytes()[:-1] + b" \n"), {})[1],
                                  "is not the frozen, checked corpus"),
    # finding 5: a self-consistent derived pair is reproduced, not trusted
    "a self-consistent concise pair with an overlength row": (_overlength_concise, "is not the concise derivation"),
    "no concise record": (lambda w, a: (Path(f"{a.concise}.select.json").chmod(0o644),
                                        Path(f"{a.concise}.select.json").unlink(), {})[2], "no read-only selection"),
}  # fmt: skip


@shell
@pytest.mark.parametrize("probe", sorted(ANNEAL_REFUSALS))
def test_the_anneal_refuses_before_training(world, anneal, probe):
    mutate, msg = ANNEAL_REFUSALS[probe]
    n = calls(world)
    env = {k: v for k, v in {**anneal.env, **mutate(world, anneal)}.items() if v is not None}
    r = train(world, **env)
    assert r.returncode == 1 and msg in r.stderr, (r.stdout[-2000:], r.stderr[-2000:])
    assert calls(world) == n and not (anneal.out / "selection.json").exists()
    assert not (anneal.out / "input/init_adapter").exists()  # nothing copied from a parent that did not verify


@shell
def test_the_anneal_refuses_a_consistent_freeze_of_an_unregistered_tree(world, tmp_path):
    """Astra ee71a099 finding 6, the reviewer's probe: a consistent fixture freeze and parent from a commit that is not
    the registered 57981c8d, with the anneal's freeze-tree pin set to that commit, is refused before anything loads."""
    slurm = _slurm(world)
    assert train(world, ADAPTER=PARENT, **slurm).returncode == 0
    psel = sha(world.h / PARENT_REC / "selection.json")
    failure = write_p1_bar_failure(world.h, p1_bar_failure_doc(psel))
    _concise(world)
    commit2 = _anneal_commit(world, freeze_tree="registered")
    m2 = documented_sync(world.repo, commit2, world.h, tmp_path / "sync2")
    n = calls(world)
    r = train(world, **slurm, ADAPTER="p1r64_v2_anneal", FALLBACK_FIRED="p1-bar", EXPECTED_TREE_COMMIT=commit2,
              EXPECTED_TREE_MANIFEST_SHA256=m2, EXPECTED_FREEZE_TREE_COMMIT=world.commit,
              EXPECTED_PARENT_SELECTION_SHA256=psel, EXPECTED_P1_BAR_FAILURE_SHA256=sha(failure))  # fmt: skip
    assert r.returncode == 1 and f"set EXPECTED_FREEZE_TREE_COMMIT={REGISTERED_FREEZE_TREE}" in r.stderr, r.stderr
    assert calls(world) == n


@shell
def test_the_anneal_refuses_while_a_parent_job_runs(world, anneal):
    n = calls(world)
    with _hold(anneal.locks, PARENT):
        r = train(world, **anneal.env)
    assert r.returncode == 1 and "is held by another job" in r.stderr and calls(world) == n


@shell
def test_a_changed_parent_copy_quarantines_the_anneal(world, anneal):
    r = train(world, FAKE_TRAIN="tamper_init", **anneal.env)
    assert r.returncode == 1 and "private copy of the p1r64_v2 adapter changed" in r.stderr, r.stderr[-2000:]
    assert list(anneal.ck.parent.glob("elastic-s4-pass1-r64-v2-anneal.quarantined-*/checkpoint-10"))
    assert not (anneal.out / "selection.json").exists()
    r = train(world, **anneal.env)  # the next submission starts fresh from a new private copy
    assert r.returncode == 0, r.stderr[-2000:]


@shell
def test_the_parent_selection_is_untouched_by_the_anneal(world, anneal):
    before = {p: p.read_bytes() for p in anneal.parent.iterdir() if p.is_file()}
    assert train(world, **anneal.env).returncode == 0
    assert {p: p.read_bytes() for p in anneal.parent.iterdir() if p.is_file()} == before


# --- the registered freeze tree and the cluster recovery instructions ------------------------------------------------


def test_the_registered_freeze_tree_is_one_constant():
    """Astra ee71a099 finding 6: the anneal's freeze tree is a constant of the jobs, as the plan and runbook name it."""
    common = (JOBS / "s4_common.sh").read_text()
    assert f"\nS4_FREEZE_TREE_COMMIT={REGISTERED_FREEZE_TREE}\n" in common
    runbook = (JOBS / "STAGE4_RUNBOOK.md").read_text()
    assert f"EXPECTED_FREEZE_TREE_COMMIT={REGISTERED_FREEZE_TREE}" in runbook
    assert "## The concise p1 anneal (conditional, cluster only)" in runbook


# --- HF Jobs: never --------------------------------------------------------------------------------------------------


def test_the_hf_entry_refuses_the_anneal(hfjob):
    """The launcher's refusal is test_the_hf_launcher_refuses_unpinned_inputs; the job's own entry refuses too."""
    r = run_entry(hfjob, 1, ADAPTER="p1r64_v2_anneal")
    assert r.returncode == 1 and "is cluster-only" in r.stderr and not hfjob.results.exists(), r.stderr
    assert not os.path.exists(hfjob.env["FAKE_CALLS"])
