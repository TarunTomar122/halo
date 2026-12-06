#!/usr/bin/env python
"""Elastic-Loop Stage 4+ training-side checks, called by halo-el-s4-freeze.sbatch, halo-el-s4-train.sbatch (through
s4_common.sh) and hfjobs_train.sh. Every check is an explicit failure (``SystemExit`` with the reason, exit 1), never
an ``assert``, so ``PYTHONOPTIMIZE`` cannot switch one off. JSONL files are split on the record delimiter ``b"\\n"``
only (``str.splitlines`` also breaks at U+2028 / U+2029 / U+0085, which a UTF-8 writer leaves literal in a string).

Subcommands (``python s4_checks.py <cmd> -h``):
  tree-manifest    the inventory (paths, file sha256, symlink targets) of ``git archive <commit>``, made on the source side
  tree-verify      a synced tree is exactly that inventory: no missing, changed or extra file, symlink or other entry
  build            the mixed build under the reviewed build id, and one split file's bytes and rows
  freeze-evidence  the Step-3 freeze evidence; writes the freeze_ok record ONLY when every check passes
  verify-freeze    training's preflight: the freeze_ok record (bytes pinned by the operator) against the pins, the
                   merge stats, the Mini base, the tree's list and the corpus bytes; optionally snapshots those bytes
  derive           a conditional fallback corpus (p1 concise <= 512 tokens, or p2 general at 20 %) from the frozen one
  verify-derived   a derived corpus against its selection record and the freeze_ok record, reproduced from its source
  verify-snapshot  a job-private snapshot (the corpus or the training config) is still the same file, same bytes
  train-config     the training YAML is the adapter's recipe on this corpus; writes the job-private training config
  mini             the Inkling-2-Mini snapshot the bank and evals load (``mini_path()``), with its revision pinned
  provenance       the training provenance record (deterministic JSON)
  select           the epoch selection: written once, fully re-validated against the checkpoints on every later call
  verify-parent    the conditional anneal's parent: its selection (bytes pinned by the operator), provenance and selected
                   adapter, re-validated in full beneath a trusted root; optionally copies the selected adapter into a
                   new private directory
  verify-p1-bar-failure  the Slurm eval runtime's record of a genuine primary p1-bar failure on cal (bytes pinned by
                   the operator): the anneal's admission ticket, also callable by the runtime
  jsonl-rows       the row count of a JSONL file (LF records)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import stat
import sys
import tarfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

FREEZE_SCHEMA = "elastic-s4-freeze-ok/1"
DERIVED_SCHEMA = "elastic-s4-derived-corpus/1"
SELECTION_SCHEMA = "elastic-s4-selection/2"
TREE_SCHEMA = "elastic-s4-tree-manifest/1"
SELECTION_RULE = "lowest eval_distillation_loss (eval KL); a tie goes to the later epoch"
SINGLE_EPOCH_RULE = "the run's single epoch (a one-epoch run such as the concise anneal: nothing to choose between)"
MINI_KEYS = ("repo", "revision", "config_sha256", "index_sha256")  # the portable identity (cache paths differ by site)
MINI_REPO = "thinkingmachines/Inkling-2-Mini"
# the project's ONE Mini revision (PLAN.md section 1, cloud/el_plan.py INKLING_REV; the tests check all three agree):
# the freeze refuses to record, and training / selection to use, any other commit of MINI_REPO
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
P1_MAX_TOKENS = 1024
CONCISE_MAX_TOKENS = 512  # NEON-adaptive-router-plan.md Step 5 kill (a): the concise anneal's rows
GENERAL_SHARE = 0.20  # NEON-adaptive-router-plan.md Step 4 kill / fallback: general downweighted to 20 %
# PLAN-cluster-only.md section 6: p1 missed its bar on Tier-1.5 cal. The Slurm eval runtime writes this record once,
# read-only, at P1_BAR_FAILURE_RECORD; its fields are exactly P1_BAR_FAILURE_KEYS (check_p1_bar_failure)
P1_BAR_FAILURE_SCHEMA = "elastic-p1-bar-failure/1"
P1_BAR_FAILURE_KEYS = ("schema", "build_id", "tier", "adapter", "selection_sha256", "bank_pin_sha256", "cal", "bar",
                       "counts", "pass")  # fmt: skip
P1_BAR_TIER = "tier1_5"
P1_BAR_ADAPTER = "p1r64_v2"
P1_BAR = {"gsm8k": 0.85, "proc_easy": 0.88}  # cloud/gates.py P1_BAR, the stop-mode bar (a test keeps them equal)
P1_BAR_COHORT = {"gsm8k": 30, "proc_easy": 20}  # the registered Tier-1.5 cal items per family (< 26/30 or < 18/20)
P1_BAR_EVAL_ROOT = f"results/elastic/mixed/{P1_BAR_TIER}"  # under the site's output root: one run_<bank pin[:12]>/
P1_BAR_FAILURE_RECORD = "prefit/p1_bar_failure.json"  # under the eval run directory
EVAL_RUN_DIR = re.compile(r"run_[0-9a-f]{12}")
EVAL_BANK_DIR = re.compile(r"bank[a-z0-9_]*")  # the Slurm runtime's bank directories under <eval root>/common
# the eval roots the Slurm runtime may hold (CLUSTER_RUNBOOK.md: a new root only for an environment change, before dev)
EVAL_ROOT_RE = re.compile(rf"results/elastic/mixed/{P1_BAR_TIER}(_[a-z0-9_]+)?")
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX16 = re.compile(r"[0-9a-f]{16}")
HEX64 = re.compile(r"[0-9a-f]{64}")


def emit(text: str) -> None:
    """The CLI's output (the jobs read it off stdout)."""
    sys.stdout.write(text + "\n")


def fail(msg: str) -> None:
    raise SystemExit(f"FAILED: {msg}")


def need(ok: bool, msg: str) -> None:
    if not ok:
        fail(msg)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def jsonl_records(blob: bytes) -> list[bytes]:
    """The records of a JSONL blob: split on ``b"\\n"`` only; one trailing newline ends the last record. A blank
    record is refused (it would be a row no reader counts the same way)."""
    lines = blob.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    blank = [i for i, line in enumerate(lines) if not line.strip()]
    need(not blank, f"blank JSONL record(s) at line(s) {[i + 1 for i in blank[:5]]}")
    return lines


def jsonl_rows(blob: bytes) -> list[dict]:
    out = []
    for i, line in enumerate(jsonl_records(blob)):
        try:
            row = json.loads(line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            fail(f"JSONL record {i + 1} does not parse: {e}")
        need(isinstance(row, dict), f"JSONL record {i + 1} is not an object")
        out.append(row)
    return out


def read_only(path: str | Path) -> bool:
    """No write bit at all (mode bits, not ``os.access``: root passes ``W_OK`` on a read-only file)."""
    return stat.S_IMODE(os.stat(path).st_mode) & 0o222 == 0


def load_json(path: str | Path, what: str) -> dict:
    try:
        doc = json.loads(Path(path).read_bytes())
    except (OSError, json.JSONDecodeError) as e:
        fail(f"{what} {path}: {e}")
    need(isinstance(doc, dict), f"{what} {path} is not a JSON object")
    return doc


def parse_json(blob: bytes, what: str) -> dict:
    try:
        doc = json.loads(blob)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        fail(f"{what}: {e}")
    need(isinstance(doc, dict), f"{what} is not a JSON object")
    return doc


def read_exact(path: str | Path, what: str) -> bytes:
    """The bytes of the regular file at ``path``, read through one descriptor that cannot follow a symlink: the file
    itself must not be a symlink (``O_NOFOLLOW``; its directory is resolved once, so a site whose home directory is
    a symlink still works), and the same inode / size / mtime at the path before and after the read (a
    rename-replacement or an in-place write during the read is refused)."""
    path = os.path.join(os.path.realpath(os.path.dirname(os.path.abspath(path))), os.path.basename(path))
    need(not os.path.islink(path), f"{what} {path} is a symlink: refused")
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as e:
        fail(f"{what} {path}: {e}")
    try:
        st = os.fstat(fd)
        need(stat.S_ISREG(st.st_mode), f"{what} {path} is not a regular file")
        chunks = []
        while block := os.read(fd, 1 << 20):
            chunks.append(block)
        after = os.fstat(fd)
    finally:
        os.close(fd)
    blob = b"".join(chunks)
    now = os.lstat(path)
    ident = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)  # noqa: E731
    need(ident(st) == ident(after) == ident(now) and len(blob) == st.st_size,
         f"{what} {path} changed or was replaced while it was read")  # fmt: skip
    return blob


def write_snapshot(path: str | Path, blob: bytes) -> dict:
    """``blob`` as a new read-only file at ``path`` (never an existing file, never through a symlink), fsynced; returns
    its sha256 (re-read from the file) and identity."""
    path = os.path.abspath(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400)
    try:
        view = memoryview(blob)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
        os.fchmod(fd, 0o444)
    finally:
        os.close(fd)
    st = os.lstat(path)
    sha = hashlib.sha256(read_exact(path, "snapshot")).hexdigest()
    need(sha == hashlib.sha256(blob).hexdigest(), f"snapshot {path} does not hold the verified bytes")
    return {"path": path, "sha256": sha, "id": f"{st.st_dev}:{st.st_ino}"}


def verify_snapshot(path: str, want_sha: str, want_id: str, root: str | None = None) -> dict:
    """A job-private snapshot the trainer read (the corpus or the training config) is still the file written (same
    inode, read-only) with the verified bytes. With ``root`` (the job's output root) the file is opened beneath it
    (``open_beneath``: no symlink at any component below ``root``), so a linked ancestor that leads to the same inode
    is refused too."""
    if root is None:
        blob = read_exact(path, "job-private snapshot")
        st = os.lstat(path)
        need(read_only(path), f"job-private snapshot {path} became writable")
    else:
        fd = open_beneath(root, _beneath(root, path, "job-private snapshot"), "job-private snapshot")
        try:
            st = os.fstat(fd)
            blob = _read_fd(fd, f"job-private snapshot {path}")
        finally:
            os.close(fd)
        need(stat.S_IMODE(st.st_mode) & 0o222 == 0, f"job-private snapshot {path} became writable")
    need(f"{st.st_dev}:{st.st_ino}" == want_id, f"job-private snapshot {path} was replaced during the job")
    sha = hashlib.sha256(blob).hexdigest()
    need(sha == want_sha, f"job-private snapshot {path} sha256 {sha} is not the verified {want_sha}")
    return {"path": path, "sha256": sha}


def _beneath(root: str, path: str, what: str) -> str:
    """``path`` relative to ``root`` (both made absolute without resolving links): refused when it is not below it."""
    rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
    need(rel != "." and rel != ".." and not rel.startswith("../"), f"{what} {path} is not beneath {root}")
    return rel


def sha_beneath(root: str, path: str) -> str:
    """The sha256 of the regular file ``path`` read beneath ``root`` (no symlink at any component below it)."""
    return hashlib.sha256(read_beneath(root, _beneath(root, path, "file"), "file")).hexdigest()


def _open_at(dir_fd: int, name: str, what: str, directory: bool = False) -> int:
    """A descriptor of entry ``name`` of the open directory ``dir_fd``, never through a symlink (``O_NOFOLLOW``): a
    directory or a regular file as asked, the inode its lstat saw."""
    need(name not in ("", ".", "..") and "/" not in name, f"{what}: path component {name!r}")
    try:
        st = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except OSError as e:
        fail(f"{what}: {e.strerror}")
    need(not stat.S_ISLNK(st.st_mode), f"{what} is a symlink: refused")
    need((stat.S_ISDIR if directory else stat.S_ISREG)(st.st_mode),
         f"{what} is not a {'directory' if directory else 'regular file'}")  # fmt: skip
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | (os.O_DIRECTORY if directory else 0), dir_fd=dir_fd)
    except OSError as e:
        fail(f"{what}: {e.strerror}")
    got = os.fstat(fd)
    if (got.st_dev, got.st_ino) != (st.st_dev, st.st_ino):
        os.close(fd)
        fail(f"{what} was replaced while it was opened")
    return fd


def _components(rel: str, what: str) -> list[str]:
    parts = rel.split("/")
    need(bool(rel) and all(p not in ("", ".", "..") for p in parts), f"{what}: {rel!r} is not a plain relative path")
    return parts


def _open_root(root: str) -> int:
    """The trusted root, resolved once (a site whose home directory is a symlink still works)."""
    try:
        return os.open(os.path.realpath(root), os.O_RDONLY | os.O_DIRECTORY)
    except OSError as e:
        fail(f"root {root}: {e.strerror}")


def open_beneath(root: str, rel: str, what: str, directory: bool = False) -> int:
    """A descriptor of ``root/rel``: from the trusted ``root`` every component of ``rel`` is opened with
    ``O_NOFOLLOW`` (``_open_at``), so a symlinked directory or file anywhere below ``root`` is refused."""
    parts = _components(rel, what)
    fd = _open_root(root)
    try:
        for i, name in enumerate(parts):
            last = i == len(parts) - 1
            nxt = _open_at(fd, name, f"{what} {os.path.join(root, *parts[: i + 1])}", directory or not last)
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


def _read_fd(fd: int, what: str, *, read_only_file: bool = False) -> bytes:
    """All bytes of the open regular file ``fd``, refused when it changed during the read (inode, size, mtime) or,
    with ``read_only_file``, carries a write bit."""
    st = os.fstat(fd)
    need(not read_only_file or stat.S_IMODE(st.st_mode) & 0o222 == 0, f"{what} is writable")
    chunks = []
    while block := os.read(fd, 1 << 20):
        chunks.append(block)
    after = os.fstat(fd)
    blob = b"".join(chunks)
    ident = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)  # noqa: E731
    need(ident(st) == ident(after) and len(blob) == st.st_size, f"{what} changed while it was read")
    return blob


def read_beneath(root: str, rel: str, what: str, *, read_only_file: bool = False) -> bytes:
    """The bytes of the regular file ``root/rel``, opened by ``open_beneath`` (no symlink below ``root``)."""
    fd = open_beneath(root, rel, what)
    try:
        return _read_fd(fd, f"{what} {os.path.join(root, rel)}", read_only_file=read_only_file)
    finally:
        os.close(fd)


def write_atomic(path: str | Path, text: str, mode: int = 0o444) -> None:
    """``text`` to ``path`` through a temporary file in the same directory, fsynced, then one rename."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "x") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    try:  # the rename is durable only after the directory fsync: a failure here withdraws the published file
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def listed_s3_ids(list_path: str | Path) -> list[str]:
    doc = load_json(list_path, "training exclusion list")
    return sorted(e["id"] for e in doc.get("rows", []) if e.get("source_set") == "s3_traces")


def tree_root() -> Path:
    """The tree this file belongs to (``<root>/research/elastic_loop/jobs/s4_checks.py``), resolved only when a
    subcommand imports the tree's code: the standalone copies (``/tmp/<dir>/s4_checks.py`` of the runbook's sync,
    ``/job/halo-inkling/s4_checks_boot.py`` of the HF job) run tree-manifest / tree-verify / verify-freeze without one."""
    here = Path(__file__).resolve()
    root = here.parents[3] if len(here.parents) > 3 else None
    need(root is not None and here.relative_to(root).as_posix() == "research/elastic_loop/jobs/s4_checks.py"
         and (root / "scripts" / "benchmarks" / "inkling2_elastic_eval.py").is_file(),
         f"{here} is not research/elastic_loop/jobs/s4_checks.py of a Halo tree: this subcommand imports the tree's "
         "code, run the tree's own copy")  # fmt: skip
    return root


def _bench():
    root = tree_root()
    sys.path.insert(0, str(root / "scripts" / "benchmarks"))
    sys.path.insert(0, str(root))
    import inkling2_elastic_eval as ev  # noqa: PLC0415

    return ev


# --- tree ------------------------------------------------------------------------------------------------------------


def tree_manifest(tar_path: str, commit: str) -> dict:
    """The inventory of ``git archive <commit>`` (the tar, read on the source side): every regular file's sha256 and
    every symlink's target, by path. The archive's pax ``comment`` (git writes the commit id there) must be
    ``commit``; any other entry type (hard link, device, ...) is refused."""
    need(bool(HEX40.fullmatch(commit)), f"commit {commit!r} is not 40 hex")
    files, links = {}, {}
    with tarfile.open(tar_path, mode="r:") as tf:
        for m in tf:
            name = m.name[2:] if m.name.startswith("./") else m.name
            name = name.rstrip("/")
            need(name and not name.startswith("/") and ".." not in name.split("/"), f"archive path {m.name!r}")
            if m.isdir():
                continue
            if m.issym():
                links[name] = m.linkname
            elif m.isreg():
                files[name] = hashlib.sha256(tf.extractfile(m).read()).hexdigest()
            else:
                fail(f"archive entry {m.name!r} is neither a file, a directory nor a symlink")
        need(tf.pax_headers.get("comment") == commit,
             f"{tar_path} is not git archive {commit} (pax comment {tf.pax_headers.get('comment')!r})")  # fmt: skip
    need(bool(files), f"{tar_path} holds no files")
    return {"schema": TREE_SCHEMA, "commit": commit, "files": files, "symlinks": links}


def cmd_tree_manifest(a) -> None:
    doc = tree_manifest(a.tar, a.commit)
    write_atomic(a.out, json.dumps(doc, indent=1, sort_keys=True) + "\n")
    emit(
        f"tree_manifest {a.out} sha256 {sha256_file(a.out)} ({len(doc['files'])} files, {len(doc['symlinks'])} symlinks)"
    )


def _walk_tree(root: str) -> tuple[dict, dict, list]:
    """``(files, symlinks, others)`` under ``root`` by relative path, never following a symlink; a top-level ``.git``
    (a git checkout's metadata) is not part of the tree."""
    files, links, others = {}, {}, []
    stack = [""]
    while stack:
        rel = stack.pop()
        with os.scandir(os.path.join(root, rel) if rel else root) as it:
            for e in it:
                p = f"{rel}/{e.name}" if rel else e.name
                if p == ".git":
                    continue
                st = os.lstat(e.path)
                if stat.S_ISLNK(st.st_mode):
                    links[p] = os.readlink(e.path)
                elif stat.S_ISDIR(st.st_mode):
                    stack.append(p)
                elif stat.S_ISREG(st.st_mode):
                    files[p] = hashlib.sha256(read_exact(e.path, "tree file")).hexdigest()
                else:
                    others.append(p)
    return files, links, others


def tree_verify(tree: str, manifest: str, manifest_sha: str, commit: str) -> dict:
    """``tree`` holds exactly the inventory of ``commit``: the manifest's bytes are the independently pinned
    ``manifest_sha`` (it lies outside the tree, so the tree cannot vouch for itself), and every file and symlink of
    the tree is in it with the same bytes / target; a missing, changed or extra entry (an untracked file, a
    ``__pycache__``, an edited config under the old commit marker) is refused."""
    need(bool(HEX64.fullmatch(manifest_sha or "")), f"tree manifest pin {manifest_sha!r} is not a 64-hex sha256")
    root = os.path.realpath(tree)
    need(not os.path.realpath(manifest).startswith(root + os.sep), f"{manifest} lies inside the tree it describes")
    blob = read_exact(manifest, "tree manifest")
    got = hashlib.sha256(blob).hexdigest()
    need(got == manifest_sha, f"tree manifest {manifest} sha256 {got} is not the pinned {manifest_sha}")
    m = parse_json(blob, f"tree manifest {manifest}")
    need(m.get("schema") == TREE_SCHEMA and m.get("commit") == commit,
         f"{manifest}: schema {m.get('schema')!r} / commit {m.get('commit')!r}, not {commit}")  # fmt: skip
    files, links, others = _walk_tree(root)
    want_f, want_l = m.get("files") or {}, m.get("symlinks") or {}
    bad = {
        "missing": sorted((want_f.keys() - files.keys()) | (want_l.keys() - links.keys())),
        "extra": sorted((files.keys() - want_f.keys()) | (links.keys() - want_l.keys())) + sorted(others),
        "changed": sorted(p for p in files.keys() & want_f.keys() if files[p] != want_f[p])
        + sorted(p for p in links.keys() & want_l.keys() if links[p] != want_l[p]),
    }
    bad = {k: v[:10] + ([f"... {len(v) - 10} more"] if len(v) > 10 else []) for k, v in bad.items() if v}
    need(not bad, f"{tree} is not commit {commit}'s tree: {bad}")
    return {"tree": root, "commit": commit, "manifest_sha256": got, "files": len(files), "symlinks": len(links)}


# --- build -----------------------------------------------------------------------------------------------------------


def check_build(x: str, split: str, n: int, expected: str) -> dict:
    """The whole mixed build in ``x`` authenticates (every recorded sha256, one read) under ``expected`` (supplied
    independently, never read from the manifest), and ``split`` is the build's file with ``n`` distinct-id rows."""
    need(bool(HEX16.fullmatch(expected)), f"expected build id {expected!r} is not 16 hex characters")
    ev = _bench()
    b = ev.load_expansion_build(x + "/manifest_expansion.json")
    mixed = load_json(x + "/manifest_mixed.json", "mixed manifest")
    need(b.get("build_id") == mixed.get("build_id") == expected,
         f"build id: expansion {b.get('build_id')} / mixed {mixed.get('build_id')} is not the reviewed {expected}")  # fmt: skip
    rec = mixed.get("files", {}).get(split)
    need(isinstance(rec, dict), f"{split} is not a file of build {expected}")
    blob = Path(x, split).read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    need(sha == rec.get("sha256"), f"{split} sha256 {sha} is not the build's {rec.get('sha256')}")
    rows = jsonl_rows(blob)
    need(len(rows) == n and rec.get("n", n) == n, f"{split}: {len(rows)} rows (manifest {rec.get('n')}), not {n}")
    need(len({r.get("id") for r in rows}) == n, f"{split}: repeated id")
    return {"build": expected, "split": split, "sha256": sha, "rows": n}


# --- freeze ----------------------------------------------------------------------------------------------------------


FREEZE_CHECKS = (  # the complete, exact set a freeze record must carry, every one true
    "post_merge.pass",
    "post_merge names this corpus",
    "corpus sha256 = stats = post_merge",
    "p1 sha256 = stats = post_merge",
    "corpus rows = stats",
    "p1 rows = stats",
    "p1 max_tokens 1024",
    "merge corpus pass",
    "expansion build id",
    "list sha256",
    "raw Stage-3 rows",
    "retained Stage-3 rows",
    "excluded Stage-3 ids = the list's",
    "mini base pinned",
)


def mini_identity(rec: dict) -> dict:
    """The portable identity of a Mini record (``mini_record``): repo, full revision, config / index sha256."""
    return {k: rec.get(k) for k in MINI_KEYS}


def check_mini_identity(mini: dict) -> bool:
    """The project's Mini (MINI_REPO at MINI_REVISION) with a config digest: what a freeze may record and every later
    record must carry."""
    return (mini.get("repo") == MINI_REPO and mini.get("revision") == MINI_REVISION
            and bool(HEX64.fullmatch(str(mini.get("config_sha256") or ""))))  # fmt: skip


def freeze_evidence(
    corpus: str, p1: str, report: str, list_path: str, want_list_sha: str, raw: int, kept: int, build_id: str,
    tree_commit: str, mini: dict,
) -> tuple[dict, dict]:  # fmt: skip
    """``(record, checks)``: the freeze evidence of the merge's stats sidecar and the independent post-merge record
    against the bytes on disk, the reviewed list and the pinned build / tree. The record is the freeze_ok document;
    it also fixes the ONE Mini base (repo, revision, config / index sha256) every Stage-4 job must use (the p1 subset
    is counted with its tokenizer)."""
    stats = load_json(corpus + ".stats.json", "merge stats")
    pm = load_json(report, "decontam report").get("post_merge") or {}
    ex, pex = stats.get("training_exclusions") or {}, pm.get("training_exclusions") or {}
    sp1, pp1 = stats.get("p1") or {}, pm.get("p1") or {}
    corpus_sha, p1_sha, list_sha = sha256_file(corpus), sha256_file(p1), sha256_file(list_path)
    corpus_rows, p1_rows = len(jsonl_records(Path(corpus).read_bytes())), len(jsonl_records(Path(p1).read_bytes()))
    listed = listed_s3_ids(list_path)
    mini = mini_identity(mini)
    checks = {
        "post_merge.pass": pm.get("pass") is True and not pm.get("problems") and pm.get("hits") == 0,
        "post_merge names this corpus": os.path.realpath(str(pm.get("file", ""))) == os.path.realpath(corpus),
        "corpus sha256 = stats = post_merge": corpus_sha == stats.get("sha256") == pm.get("sha256"),
        "p1 sha256 = stats = post_merge": p1_sha == sp1.get("sha256") == pp1.get("sha256"),
        "corpus rows = stats": corpus_rows == stats.get("rows"),
        "p1 rows = stats": p1_rows == sp1.get("rows"),
        "p1 max_tokens 1024": sp1.get("max_tokens") == pp1.get("max_tokens") == P1_MAX_TOKENS,
        "merge corpus pass": (stats.get("corpus") or {}).get("pass") is True,
        "expansion build id": (stats.get("expansion") or {}).get("build_id")
        == (pm.get("expansion") or {}).get("build_id")
        == build_id,
        "list sha256": list_sha == ex.get("sha256") == pex.get("sha256") == want_list_sha,
        "raw Stage-3 rows": ex.get("raw_s3_rows") == pex.get("raw_s3_rows") == raw,
        "retained Stage-3 rows": ex.get("retained_s3_rows") == pex.get("retained_s3_rows") == kept,
        "excluded Stage-3 ids = the list's": sorted(ex.get("excluded_s3_ids") or [])
        == sorted(pex.get("excluded_s3_ids") or [])
        == listed,
        "mini base pinned": check_mini_identity(mini),
    }
    need(tuple(checks) == FREEZE_CHECKS, "internal: the freeze checks are not FREEZE_CHECKS")
    record = {
        "schema": FREEZE_SCHEMA,
        "build_id": build_id,
        "tree_commit": tree_commit,
        "mini": mini,
        "training_exclusions": {
            "sha256": list_sha,
            "excluded_s3_ids": listed,
            "raw_s3_rows": raw,
            "retained_s3_rows": kept,
        },  # fmt: skip
        "corpus": {
            "file": corpus,
            "sha256": corpus_sha,
            "rows": corpus_rows,
            "domains": stats.get("domains"),
            "general": stats.get("general"),
        },  # fmt: skip
        "p1": {"file": p1, "sha256": p1_sha, "rows": p1_rows, "max_tokens": sp1.get("max_tokens")},
        "stats_sha256": sha256_file(corpus + ".stats.json"),
        "post_merge": {
            "pass": pm.get("pass"),
            "hits": pm.get("hits"),
            "sha256": pm.get("sha256"),
            "p1_sha256": pp1.get("sha256"),
            "report": report,
        },  # fmt: skip
        "checks": checks,
    }
    return record, checks


def cmd_freeze_evidence(a) -> None:
    record, checks = freeze_evidence(a.corpus, a.p1, a.report, a.list, a.list_sha, a.raw, a.kept, a.build_id, a.tree,
                                     json.loads(a.mini))  # fmt: skip
    emit(json.dumps(record, indent=1, default=str))
    bad = [k for k, v in checks.items() if v is not True]
    need(not bad, f"freeze evidence: {bad}")
    write_atomic(a.out, json.dumps(record, indent=1, sort_keys=True) + "\n")
    emit(f"freeze_ok {a.out} sha256 {sha256_file(a.out)}")


def verify_freeze(
    freeze_ok: str, key: str, corpus: str, list_path: str, want_list_sha: str, build_id: str, tree_commit: str,
    raw: int, kept: int, expected_sha: str, stats: str, mini: dict | None = None, mini_revision: str | None = None,
    snapshot: str | None = None,
) -> dict:  # fmt: skip
    """Training's preflight. The freeze record's bytes (read once, never through a symlink) hash to ``expected_sha``,
    the digest the successful freeze printed and the operator pinned; the same bytes are parsed. The record carries
    exactly FREEZE_CHECKS, all true; its post-merge digests and zero hits agree with its own corpus / p1 digests and
    with the read-only merge stats sidecar (whose bytes it pins); it names the pinned build and tree, the reviewed
    list (= the tree's own list file), its excluded ids and 541 / 536, and the Mini base of this job (``mini``: the
    full portable identity; ``mini_revision``: repo and revision only, for a machine without the snapshot). The
    corpus file of ``key`` (``all`` / ``p1``) is read-only with exactly the recorded bytes and rows; with
    ``snapshot``, exactly those verified bytes are written there (the trainer's private copy)."""
    need(bool(HEX64.fullmatch(expected_sha or "")),
         "EXPECTED_FREEZE_OK_SHA256 (the sha256 the freeze job printed) is not a 64-hex digest")  # fmt: skip
    need(os.path.isfile(freeze_ok), f"no freeze record {freeze_ok}: the freeze did not finish (halo-el-s4-freeze)")
    need(read_only(freeze_ok), f"{freeze_ok} is writable: not a published freeze record")
    blob = read_exact(freeze_ok, "freeze record")
    got = hashlib.sha256(blob).hexdigest()
    need(got == expected_sha, f"{freeze_ok} sha256 {got} is not the pinned EXPECTED_FREEZE_OK_SHA256 {expected_sha}")
    r = parse_json(blob, f"freeze record {freeze_ok}")
    need(r.get("schema") == FREEZE_SCHEMA, f"{freeze_ok}: schema {r.get('schema')!r}")
    checks = r.get("checks") if isinstance(r.get("checks"), dict) else {}
    need(set(checks) == set(FREEZE_CHECKS) and all(checks[k] is True for k in FREEZE_CHECKS),
         f"{freeze_ok}: failed checks {[k for k, v in checks.items() if v is not True]}, missing "
         f"{sorted(set(FREEZE_CHECKS) - set(checks))}, unknown {sorted(set(checks) - set(FREEZE_CHECKS))}")  # fmt: skip
    pm, rc, rp = r.get("post_merge") or {}, r.get("corpus") or {}, r.get("p1") or {}
    need(pm.get("pass") is True, f"{freeze_ok}: post_merge did not pass")
    need(pm.get("hits") == 0, f"{freeze_ok}: post_merge reports {pm.get('hits')} hits")
    need(pm.get("sha256") == rc.get("sha256") and pm.get("p1_sha256") == rp.get("sha256"),
         f"{freeze_ok}: post_merge digests {pm.get('sha256')} / {pm.get('p1_sha256')} are not the record's corpus / p1 "
         f"{rc.get('sha256')} / {rp.get('sha256')}")  # fmt: skip
    need(r.get("build_id") == build_id, f"{freeze_ok}: build {r.get('build_id')} is not the pinned {build_id}")
    need(r.get("tree_commit") == tree_commit,
         f"{freeze_ok}: frozen by tree {r.get('tree_commit')}, not the pinned {tree_commit} (one tree from Step 3)")  # fmt: skip
    ex = r.get("training_exclusions") or {}
    list_sha = sha256_file(list_path)
    need(ex.get("sha256") == want_list_sha == list_sha,
         f"exclusion list: record {ex.get('sha256')}, reviewed {want_list_sha}, tree's {list_sha}")  # fmt: skip
    need(ex.get("excluded_s3_ids") == listed_s3_ids(list_path), f"{freeze_ok}: excluded ids are not the list's")
    need(ex.get("raw_s3_rows") == raw and ex.get("retained_s3_rows") == kept,
         f"{freeze_ok}: Stage-3 rows {ex.get('raw_s3_rows')} -> {ex.get('retained_s3_rows')}, not {raw} -> {kept}")  # fmt: skip
    # the merge stats sidecar: its bytes are the record's, and its digests / rows are the record's
    need(read_only(stats), f"{stats} is writable: not the frozen merge stats")
    sblob = read_exact(stats, "merge stats")
    need(
        hashlib.sha256(sblob).hexdigest() == r.get("stats_sha256"), f"{stats} is not the merge stats {freeze_ok} pins"
    )
    st = parse_json(sblob, f"merge stats {stats}")
    sp1, sx = st.get("p1") or {}, st.get("training_exclusions") or {}
    need(st.get("sha256") == rc.get("sha256") and st.get("rows") == rc.get("rows")
         and sp1.get("sha256") == rp.get("sha256") and sp1.get("rows") == rp.get("rows")
         and sp1.get("max_tokens") == rp.get("max_tokens") == P1_MAX_TOKENS
         and (st.get("corpus") or {}).get("pass") is True
         and (st.get("expansion") or {}).get("build_id") == build_id
         and sx.get("sha256") == ex.get("sha256") and sx.get("raw_s3_rows") == raw
         and sx.get("retained_s3_rows") == kept and sorted(sx.get("excluded_s3_ids") or []) == ex.get("excluded_s3_ids"),
         f"{stats} disagrees with {freeze_ok} (corpus / p1 digests and rows, build, exclusions)")  # fmt: skip
    # the one Mini base
    rm = r.get("mini") or {}
    need(
        check_mini_identity(rm),
        f"{freeze_ok}: no pinned Mini base ({rm}; the project's is {MINI_REPO}@{MINI_REVISION})",
    )
    need((mini is None) != (mini_revision is None), "internal: pass exactly one of mini / mini_revision")
    if mini is not None:
        need(mini_identity(mini) == mini_identity(rm), f"Mini base {mini_identity(mini)} is not the freeze's {rm}")
    else:
        need(mini_revision == MINI_REVISION, f"INKLING_REV={mini_revision} is not the project's Mini {MINI_REVISION}")
        need(
            rm.get("revision") == mini_revision,
            f"INKLING_REV={mini_revision} is not the freeze's {rm.get('revision')}",
        )
    # the corpus bytes
    need(key in ("all", "p1"), f"corpus key {key!r}")
    rec = rc if key == "all" else rp
    need(os.path.isfile(corpus), f"no corpus {corpus}")
    need(read_only(corpus), f"{corpus} is writable: not the frozen file")
    cblob = read_exact(corpus, "corpus")
    sha = hashlib.sha256(cblob).hexdigest()
    need(sha == rec.get("sha256"), f"{corpus} sha256 {sha} is not the frozen {key} {rec.get('sha256')}")
    rows = len(jsonl_records(cblob))
    need(rows == rec.get("rows"), f"{corpus}: {rows} rows, frozen {rec.get('rows')}")
    if key == "p1":
        need(rec.get("max_tokens") == P1_MAX_TOKENS, f"{freeze_ok}: p1 max_tokens {rec.get('max_tokens')}")
    out = {"freeze_ok": freeze_ok, "freeze_ok_sha256": got, "corpus_sha256": sha, "corpus_rows": rows,
           "build_id": build_id, "mini": mini_identity(rm)}  # fmt: skip
    if snapshot:
        snap = write_snapshot(snapshot, cblob)
        out.update(train_corpus=snap["path"], train_corpus_sha256=snap["sha256"], train_corpus_id=snap["id"])
    return out


def cmd_verify_freeze(a) -> None:
    out = verify_freeze(a.freeze_ok, a.key, a.corpus, a.list, a.list_sha, a.build_id, a.tree, a.raw, a.kept,
                        a.expected_sha, a.stats, json.loads(a.mini) if a.mini else None, a.mini_revision,
                        a.snapshot)  # fmt: skip
    emit(json.dumps(out, sort_keys=True))


# --- conditional fallback corpora ------------------------------------------------------------------------------------


def _token_counter():
    ev = _bench()
    return ev.row_token_counter(None)  # Mini's tokenizer at INKLING_REPO / INKLING_REV, as the p1 rule counts


def concise_subset(rows: list[dict], count_tokens, max_tokens: int = CONCISE_MAX_TOKENS) -> list[dict]:
    """Step 5 kill (a): the rows, in order, of at most ``max_tokens`` rendered tokens (the p1 rule's counter)."""
    return [r for r in rows if count_tokens(r) <= max_tokens]


def general_share_subset(rows: list[dict], general_domains, share: float = GENERAL_SHARE, seed: int = 42) -> tuple:
    """Step 4 fallback: every non-general row, and general rows cut to ``share`` of the result, allocated over the
    general ``source``s in proportion to their current counts (largest remainder) and drawn per source with
    ``random.Random(seed)``; the corpus order is kept. Returns ``(rows, report)``."""
    general = [i for i, r in enumerate(rows) if r.get("domain") in general_domains]
    other = len(rows) - len(general)
    target = round(other * share / (1 - share))
    need(0 < target < len(general), f"general rows {len(general)} vs target {target}: nothing to downweight")
    by_src: dict[str, list[int]] = {}
    for i in general:
        by_src.setdefault(str(rows[i].get("source") or rows[i].get("domain")), []).append(i)
    quota = {s: len(ix) * target // len(general) for s, ix in by_src.items()}
    rema = sorted(by_src, key=lambda s: (-(len(by_src[s]) * target % len(general)), s))
    for s in rema[: target - sum(quota.values())]:
        quota[s] += 1
    rng = random.Random(seed)
    keep = set()
    for s in sorted(by_src):
        keep.update(rng.sample(by_src[s], quota[s]))
    out = [r for i, r in enumerate(rows) if r.get("domain") not in general_domains or i in keep]
    kept_dom = Counter(r["domain"] for r in out if r.get("domain") in general_domains)
    report = {"share": share, "seed": seed, "non_general": other, "general_before": len(general),
              "general_after": len(keep), "per_source": quota, "general_domains_after": dict(sorted(kept_dom.items())),
              "floors": {"general >= 250": len(keep) >= 250,
                         "every general domain >= 15": bool(kept_dom) and min(kept_dom.values()) >= 15}}  # fmt: skip
    return out, report


def derive_rows(rows: list[dict], kind: str) -> tuple[list[dict], dict]:
    """``(rows, report)`` of the ``kind`` derivation of the frozen corpus ``rows`` (deterministic, order kept)."""
    if kind == "concise":
        return concise_subset(rows, _token_counter()), {"max_tokens": CONCISE_MAX_TOKENS}
    from competition import elastic_loop as E  # noqa: PLC0415

    return general_share_subset(rows, E.GENERAL_DOMAINS)


def jsonl_blob(rows: list[dict]) -> bytes:
    """The derived corpus bytes: one ``json.dumps(row, ensure_ascii=False)`` record per row, LF-terminated."""
    return b"".join((json.dumps(r, ensure_ascii=False) + "\n").encode() for r in rows)


def cmd_derive(a) -> None:
    key = "p1" if a.kind == "concise" else "all"
    facts = verify_freeze(a.freeze_ok, key, a.corpus, a.list, a.list_sha, a.build_id, a.tree, a.raw, a.kept,
                          a.expected_sha, a.stats, json.loads(a.mini) if a.mini else None, a.mini_revision)  # fmt: skip
    out = Path(a.out)
    need(not out.exists(), f"{out} exists: a derived corpus is written once (move it aside to redo)")
    blob = read_exact(a.corpus, "corpus")
    need(hashlib.sha256(blob).hexdigest() == facts["corpus_sha256"], f"{a.corpus} changed after its verification")
    picked, report = derive_rows(jsonl_rows(blob), a.kind)
    need(bool(picked), "the derived corpus is empty")
    blob = jsonl_blob(picked)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "xb") as f:
            f.write(blob)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o444)
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    record = {"schema": DERIVED_SCHEMA, "kind": a.kind, "conditional": True, "source": a.corpus,
              "source_sha256": facts["corpus_sha256"], "freeze_ok_sha256": facts["freeze_ok_sha256"],
              "file": str(out), "sha256": hashlib.sha256(blob).hexdigest(), "rows": len(picked),
              "domains": dict(sorted(Counter(r.get("domain") for r in picked).items())), "selection": report}  # fmt: skip
    write_atomic(f"{out}.select.json", json.dumps(record, indent=1, sort_keys=True) + "\n")
    emit(json.dumps(record, indent=1, sort_keys=True))


def verify_derived(
    corpus: str, freeze_ok_sha: str, source_sha: str, kind: str, source: str | None = None,
    snapshot: str | None = None, sidecar_only: bool = False,
) -> dict:  # fmt: skip
    """The derived corpus is its read-only ``.select.json`` record's (kind, freeze, source, bytes, rows) AND, from
    ``source`` (the verified frozen corpus, ``source_sha``), exactly the bytes ``derive_rows`` reproduces: the record
    and the file never vouch for each other alone, so an overlength, foreign, missing or reordered row is refused even
    when the sidecar agrees. ``sidecar_only`` skips the reproduction, only for a pre-check whose job re-verifies."""
    need(source is not None or sidecar_only,
         "verify-derived reproduces the derivation from --source (the verified frozen corpus); --sidecar_only is only "
         "for a pre-check whose job re-verifies")  # fmt: skip
    sel = f"{corpus}.select.json"
    need(os.path.isfile(sel) and read_only(sel), f"no read-only selection record {sel} (s4_checks.py derive)")
    sel_blob = read_exact(sel, "derived-corpus record")
    r = parse_json(sel_blob, f"derived-corpus record {sel}")
    need(r.get("schema") == DERIVED_SCHEMA and r.get("kind") == kind, f"{sel}: not a {kind} derived corpus")
    need(r.get("freeze_ok_sha256") == freeze_ok_sha, f"{sel}: derived under another freeze record")
    need(r.get("source_sha256") == source_sha, f"{sel}: derived from another corpus")
    need(read_only(corpus), f"{corpus} is writable")
    blob = read_exact(corpus, "derived corpus")
    sha = hashlib.sha256(blob).hexdigest()
    need(sha == r.get("sha256"), f"{corpus} sha256 {sha} is not the recorded {r.get('sha256')}")
    rows = len(jsonl_records(blob))
    need(rows == r.get("rows"), f"{corpus}: {rows} rows, recorded {r.get('rows')}")
    if source is not None:
        sblob = read_exact(source, "derivation source")
        need(hashlib.sha256(sblob).hexdigest() == source_sha, f"{source} is not the verified source {source_sha}")
        need(jsonl_blob(derive_rows(jsonl_rows(sblob), kind)[0]) == blob,
             f"{corpus} is not the {kind} derivation of {source}: an overlength, foreign, missing or reordered row "
             "(its record agrees, the rows do not)")  # fmt: skip
    out = {"corpus_sha256": sha, "corpus_rows": rows, "derived_record_sha256": hashlib.sha256(sel_blob).hexdigest()}
    if snapshot:
        snap = write_snapshot(snapshot, blob)
        out.update(train_corpus=snap["path"], train_corpus_sha256=snap["sha256"], train_corpus_id=snap["id"])
    return out


def cmd_verify_derived(a) -> None:
    emit(json.dumps(verify_derived(a.corpus, a.freeze_ok_sha, a.source_sha, a.kind, a.source, a.snapshot,
                                   a.sidecar_only), sort_keys=True))  # fmt: skip


# --- training config, base, provenance, selection -------------------------------------------------------------------


def check_train_config(cfg: str, corpus: str, ckdir: str, passes: int, rank: int, lr: float, epochs: float) -> dict:
    """The YAML is the adapter's recipe: the Stage-3 pass distillation (teacher 3 passes, KL T=1 + CE 50/50, 2048, seed
    42, save + eval per epoch, all epochs kept) with this student depth, rank, LR and epochs, on exactly ``corpus``."""
    from ruamel.yaml import YAML  # noqa: PLC0415

    with open(cfg) as f:
        c = YAML(typ="safe").load(f)
    data = [os.path.realpath(p) for p in c.get("dataset") or []]
    want = {
        "dataset": [os.path.realpath(corpus)],
        "output_dir basename": os.path.basename(ckdir.rstrip("/")),
        "student_loop_passes": passes,
        "teacher_loop_passes": 3,
        "lora_r": rank,
        "lora_alpha": 2 * rank,
        "max_length": 2048,
        "num_train_epochs": float(epochs),
        "learning_rate": float(lr),
        "seed": 42,
        "save_strategy": "epoch",
        "eval_strategy": "epoch",
        "distill_loss": "kl_divergence",
        "distill_temperature": 1.0,
        "distill_alpha": 0.5,
        "use_peft": True,
    }
    got = {
        "dataset": data,
        "output_dir basename": os.path.basename(str(c.get("output_dir", "")).rstrip("/")),
        **{k: c.get(k) for k in want if k not in ("dataset", "output_dir basename")},
    }
    got["num_train_epochs"] = float(got["num_train_epochs"] or 0)
    got["learning_rate"] = float(got["learning_rate"] or 0)
    bad = {k: (got[k], want[k]) for k in want if got[k] != want[k]}
    need(not bad, f"{cfg} is not the recipe: {bad}")
    need(int(c.get("save_total_limit") or 0) >= epochs, f"{cfg}: save_total_limit keeps fewer than {epochs} epochs")
    return {"config": cfg, "config_sha256": sha256_file(cfg), "dataset": data[0]}


def private_train_config(cfg: str, train_corpus: str, out: str) -> dict:
    """The job-private training config: ``cfg``'s bytes with ONLY its one ``dataset`` entry pointed at the private
    corpus snapshot ``train_corpus`` (re-parsed: every other key must be unchanged), written read-only to ``out``."""
    from ruamel.yaml import YAML  # noqa: PLC0415

    text = read_exact(cfg, "training config").decode()
    lines = text.split("\n")
    i = [n for n, line in enumerate(lines) if line == "dataset:"]
    need(len(i) == 1 and i[0] + 1 < len(lines) and lines[i[0] + 1].startswith("- "),
         f"{cfg}: no single top-level 'dataset:' list")  # fmt: skip
    need(i[0] + 2 >= len(lines) or not lines[i[0] + 2].startswith("- "), f"{cfg}: more than one dataset")
    lines[i[0] + 1] = "- " + json.dumps(os.path.abspath(train_corpus))
    new = "\n".join(lines)
    old_doc, new_doc = YAML(typ="safe").load(text), YAML(typ="safe").load(new)
    need({**old_doc, "dataset": [os.path.abspath(train_corpus)]} == new_doc, f"{cfg}: the private copy differs")
    snap = write_snapshot(out, new.encode())
    return {"train_config": snap["path"], "train_config_sha256": snap["sha256"], "train_config_id": snap["id"]}


def mini_record(rev: str, repo: str | None) -> dict:
    """``mini_path()`` of the eval module (INKLING_REPO / INKLING_REV, local files only): the one base the bank and
    every eval load. The revision must be the project's MINI_REVISION (checked before a freeze issues its pin) and the
    snapshot directory that commit."""
    need(bool(HEX40.fullmatch(rev or "")), f"INKLING_REV={rev!r} is not a 40-hex commit of {MINI_REPO}")
    need(rev == MINI_REVISION, f"INKLING_REV={rev} is not the project's Mini {MINI_REPO}@{MINI_REVISION}")
    need(repo in (None, "", MINI_REPO), f"INKLING_REPO={repo!r} is not {MINI_REPO}")
    path = _bench().mini_path()
    need(os.path.basename(os.path.normpath(path)) == rev, f"mini_path() {path} is not snapshot {rev}")
    files = {f: sha256_file(os.path.join(path, f)) for f in ("config.json", "model.safetensors.index.json")
             if os.path.isfile(os.path.join(path, f))}  # fmt: skip
    need("config.json" in files, f"{path} has no config.json")
    return {"repo": MINI_REPO, "revision": rev, "path": path, "config_sha256": files["config.json"],
            "index_sha256": files.get("model.safetensors.index.json")}  # fmt: skip


def cmd_mini(a) -> None:
    rec = mini_record(os.environ.get("INKLING_REV", ""), os.environ.get("INKLING_REPO"))
    snap = os.environ.get("INKLING_SNAPSHOT")
    need(not snap or os.path.realpath(snap) == os.path.realpath(rec["path"]),
         f"INKLING_SNAPSHOT={snap} is not mini_path() {rec['path']}: training uses the bank's base only")  # fmt: skip
    emit(json.dumps(rec, sort_keys=True))


def cmd_provenance(a) -> None:
    doc = {}
    for kv in a.field:
        k, sep, v = kv.partition("=")
        need(bool(sep) and k not in doc, f"provenance field {kv!r}")
        doc[k] = json.loads(v[1:]) if v.startswith("@") else v  # "@<json>": a structured value
    emit(json.dumps(doc, indent=1, sort_keys=True))


EPOCH_METRICS = ("eval_loss", "eval_distillation_loss", "eval_sft_loss")  # every one a finite number, every epoch
EPOCH_KEYS = ("epoch", "checkpoint", "eval_loss", "eval_distillation_loss", "eval_sft_loss", "adapter_sha256",
              "adapter_config_sha256")  # fmt: skip
SELECTION_KEYS = (
    "schema",
    "rule",
    "epochs",
    "selected",
    "selected_epoch",
    "selected_sha256",
    "selected_config_sha256",
)


def _sha_fd(fd: int, what: str) -> str:
    """The sha256 of the open regular file ``fd`` (``_read_fd``); closes it."""
    try:
        return hashlib.sha256(_read_fd(fd, what)).hexdigest()
    finally:
        os.close(fd)


def _epoch_rows_at(dfd: int, ckdir: str, epochs: int) -> list[dict]:
    """The epoch rows of the checkpoint directory open at ``dfd``, named by ``ckdir`` (the recorded path: a relocated
    copy keeps the names its selection recorded). Nothing below ``dfd`` is read through a symlink: a linked epoch
    directory, trainer state or adapter file is refused."""
    with os.scandir(dfd) as it:
        names = sorted(e.name for e in it if re.fullmatch(r"checkpoint-\d+", e.name))
    ck = {}
    for name in names:
        st = os.stat(name, dir_fd=dfd, follow_symlinks=False)
        need(not stat.S_ISLNK(st.st_mode), f"{ckdir}/{name} is a symlink: refused")
        if stat.S_ISDIR(st.st_mode):
            ck[int(name.split("-")[1])] = str(Path(ckdir) / name)
    need(len(ck) == epochs, f"{ckdir}: {len(ck)} checkpoints, not one per epoch ({epochs})")

    def file_at(step: int, name: str) -> int:
        cfd = _open_at(dfd, os.path.basename(ck[step]), f"checkpoint {ck[step]}", directory=True)
        try:
            return _open_at(cfd, name, f"{ck[step]}/{name}")
        finally:
            os.close(cfd)

    sfd = file_at(max(ck), "trainer_state.json")
    try:
        state = parse_json(_read_fd(sfd, "trainer state"), f"trainer state {ck[max(ck)]}/trainer_state.json")
    finally:
        os.close(sfd)
    evals = [e for e in state.get("log_history", []) if "eval_distillation_loss" in e]
    need(sorted(round(float(e["epoch"])) for e in evals) == list(range(1, epochs + 1)), f"eval epochs {evals}")
    need(len({int(e["step"]) for e in evals}) == len(evals), f"{ckdir}: repeated checkpoint step in {evals}")
    rows = []
    for e in evals:
        step = int(e["step"])
        need(step in ck, f"no checkpoint-{step} for epoch {e['epoch']}")
        for k in EPOCH_METRICS:
            v = e.get(k)
            need(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
                 f"{ck[step]}: {k} {v!r} is not a finite number")  # fmt: skip
        rows.append({"epoch": round(float(e["epoch"])), "checkpoint": ck[step], **{k: e[k] for k in EPOCH_METRICS},
                     "adapter_sha256": _sha_fd(file_at(step, "adapter_model.safetensors"), "adapter file"),
                     "adapter_config_sha256": _sha_fd(file_at(step, "adapter_config.json"),
                                                      "adapter config")})  # fmt: skip
    return sorted(rows, key=lambda r: r["epoch"])


def _epoch_rows(ckdir: str, epochs: int) -> list[dict]:
    """``_epoch_rows_at`` of the checkpoint directory ``ckdir`` (its parent resolved once, itself never a symlink)."""
    path = os.path.abspath(ckdir.rstrip("/"))
    dfd = open_beneath(os.path.dirname(path), os.path.basename(path), "checkpoint directory", directory=True)
    try:
        return _epoch_rows_at(dfd, ckdir, epochs)
    finally:
        os.close(dfd)


def _winner(rows: list[dict]) -> dict:
    """SELECTION_RULE: the lowest eval KL; a tie goes to the later epoch."""
    return min(rows, key=lambda r: (r["eval_distillation_loss"], -r["epoch"]))


def _rule(rows: list[dict]) -> str:
    """SELECTION_RULE over two or more epochs; a one-epoch run (the concise anneal) states SINGLE_EPOCH_RULE."""
    return SINGLE_EPOCH_RULE if len(rows) == 1 else SELECTION_RULE


def _selection(rows: list[dict], bind: dict) -> dict:
    best = _winner(rows)
    return {"schema": SELECTION_SCHEMA, "rule": _rule(rows), **bind, "epochs": rows, "selected": best["checkpoint"],
            "selected_epoch": best["epoch"], "selected_sha256": best["adapter_sha256"],
            "selected_config_sha256": best["adapter_config_sha256"]}  # fmt: skip


def check_selection(doc: dict, rows: list[dict], bind: dict, where: str) -> None:
    """The complete selection document is the one these checkpoints and inputs determine: exactly the expected keys,
    the schema and rule, every binding (corpus, freeze record, provenance, Mini base), every epoch's metrics,
    checkpoint and adapter / adapter_config sha256 as recomputed now, and the winner = the rule's argmin (the rule is
    SINGLE_EPOCH_RULE exactly when one epoch was saved)."""
    want = _selection(rows, bind)
    need(set(doc) == set(want), f"{where}: keys missing {sorted(set(want) - set(doc))} / unknown "
         f"{sorted(set(doc) - set(want))}")  # fmt: skip
    need(doc.get("schema") == SELECTION_SCHEMA and doc.get("rule") == want["rule"],
         f"{where}: schema / rule {doc.get('schema')!r} / {doc.get('rule')!r}")  # fmt: skip
    diff = {k: (doc.get(k), v) for k, v in bind.items() if doc.get(k) != v}
    need(not diff, f"{where} was selected under other inputs: {diff}")
    old = doc.get("epochs")
    need(isinstance(old, list) and all(isinstance(e, dict) and set(e) == set(EPOCH_KEYS) for e in old),
         f"{where}: epochs are not {len(rows)} complete records")  # fmt: skip
    need(old == rows, f"{rows[0]['checkpoint'].rsplit('/', 1)[0]}: checkpoint bytes or metrics differ from the "
         f"selection's record {where} (do not re-select)")  # fmt: skip
    bad = {k: (doc.get(k), want[k]) for k in SELECTION_KEYS[3:] if doc.get(k) != want[k]}
    need(not bad, f"{where}: the selected epoch is not the rule's winner ({want['rule']}): {bad}")


def select_epoch(ckdir: str, out: str, epochs: int, bind: dict) -> dict:
    """Write the selection once (SELECTION_RULE); on every later call, re-validate the whole document against the
    recomputed epochs and the bindings (``check_selection``). A disagreement is refused and the file kept; changed
    bytes are never re-blessed."""
    rows = _epoch_rows(ckdir, epochs)
    if os.path.lexists(out):
        doc = parse_json(read_exact(out, "selection"), f"selection {out}")
        check_selection(doc, rows, bind, out)
        return doc
    sel = _selection(rows, bind)
    write_atomic(out, json.dumps(sel, indent=1, sort_keys=True) + "\n")
    return sel


def provenance_bind(prov: dict, prov_sha: str) -> dict:
    """The bindings a selection carries as its provenance determines them (``check_selection``'s ``bind``): corpus,
    freeze record, provenance digest, train corpus and Mini identity, plus, for a conditional anneal, the p1-bar
    failure record it trained under."""
    bind = {"corpus_sha256": prov.get("corpus_sha256"), "freeze_ok_sha256": prov.get("freeze_ok_sha256"),
            "provenance_sha256": prov_sha, "train_corpus_sha256": prov.get("train_corpus_sha256"),
            "mini": mini_identity(prov.get("mini") or {})}  # fmt: skip
    if "p1_bar_failure" in prov:
        bind["p1_bar_failure_sha256"] = (prov.get("p1_bar_failure") or {}).get("sha256")
    return bind


def cmd_select(a) -> None:
    mini = mini_identity(json.loads(a.mini))
    need(check_mini_identity(mini), f"--mini {a.mini} is not a pinned Mini base")
    bind = {"corpus_sha256": a.corpus_sha, "freeze_ok_sha256": a.freeze_ok_sha, "provenance_sha256": a.provenance_sha,
            "train_corpus_sha256": a.train_corpus_sha, "mini": mini}  # fmt: skip
    if a.p1_bar_failure_sha:
        need(bool(HEX64.fullmatch(a.p1_bar_failure_sha)), f"--p1_bar_failure_sha {a.p1_bar_failure_sha!r}: 64 hex")
        bind["p1_bar_failure_sha256"] = a.p1_bar_failure_sha
    emit(json.dumps(select_epoch(a.ckdir, a.out, a.epochs, bind), indent=1, sort_keys=True))


def _copy_beneath(root: str, rel: str, blobs: dict[str, bytes]) -> dict:
    """``blobs`` as new read-only files in the new directory ``root/rel`` (its parent opened by ``open_beneath``; the
    directory and every file created there, never through a symlink), fsynced and re-read; the directory goes
    read-only. Returns each file's path, sha256 and identity by name."""
    parts = _components(rel, "private copy")
    path = os.path.join(os.path.abspath(root), rel)
    pfd = open_beneath(root, "/".join(parts[:-1]), "private input directory", directory=True) if len(parts) > 1 \
        else _open_root(root)  # fmt: skip
    try:
        try:
            os.mkdir(parts[-1], 0o700, dir_fd=pfd)
        except FileExistsError:
            fail(f"{path} exists: the private parent copy is written once per job")
        dfd = _open_at(pfd, parts[-1], path, directory=True)
    finally:
        os.close(pfd)
    out = {}
    try:
        for name, blob in blobs.items():
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o400, dir_fd=dfd)
            try:
                view = memoryview(blob)
                while view:
                    view = view[os.write(fd, view) :]
                os.fsync(fd)
                os.fchmod(fd, 0o444)
                st = os.fstat(fd)
            finally:
                os.close(fd)
            sha = _sha_fd(_open_at(dfd, name, f"{path}/{name}"), "private copy")
            need(sha == hashlib.sha256(blob).hexdigest(), f"{path}/{name} does not hold the verified bytes")
            out[name] = {"path": f"{path}/{name}", "sha256": sha, "id": f"{st.st_dev}:{st.st_ino}"}
        os.fsync(dfd)
        os.fchmod(dfd, 0o500)
    finally:
        os.close(dfd)
    return out


PARENT_ADAPTER_FILES = (("adapter_model.safetensors", "selected_sha256"), ("adapter_config.json", "selected_config_sha256"))
PARENT_SITES = ("slurm", "hfjobs")


def verify_parent(
    root: str, adapter: str, checkpoint_name: str, expected_sha: str, freeze_ok_sha: str, build_id: str,
    freeze_tree: str, mini: dict, out_root: str | None = None, copy_to: str | None = None,
) -> dict:  # fmt: skip
    """The conditional anneal's parent, before anything loads it, read beneath the trusted ``root`` (``open_beneath``:
    no symlink at any component): ``results/elastic/s4_train/<adapter>/`` holds its records and
    ``checkpoints/<checkpoint_name>/`` its epochs. On the cluster ``root`` is the site's output root; for a primary
    trained on HF Jobs it is that accepted run's directory copied back (its ``outcome.json`` accepted): the epochs
    are read there and keep the names the selection recorded. The ``selection.json`` (read-only) hashes to
    ``expected_sha``, the operator's pin; the ``provenance.json`` it binds names this adapter, the anneal's verified
    freeze record, the pinned build, the freeze's tree, this job's Mini and a known site; the whole selection
    re-validates against the epochs (``check_selection``: every epoch's metrics and adapter / adapter_config bytes,
    the winner); and the selected checkpoint's adapter and config, read-only regular files, hash to the selection's
    digests. With ``copy_to`` (a new directory, relative to ``out_root``), exactly those verified bytes are written
    there read-only (``_copy_beneath``: the trainer's private ``init_adapter_from``)."""
    need(bool(HEX64.fullmatch(expected_sha or "")),
         "EXPECTED_PARENT_SELECTION_SHA256 (the parent's selection.json sha256) is not a 64-hex digest")  # fmt: skip
    rec = f"results/elastic/s4_train/{adapter}"
    selection, provenance = os.path.join(root, rec, "selection.json"), os.path.join(root, rec, "provenance.json")
    sblob = read_beneath(root, f"{rec}/selection.json", "parent selection", read_only_file=True)
    got = hashlib.sha256(sblob).hexdigest()
    need(got == expected_sha, f"{selection} sha256 {got} is not the pinned EXPECTED_PARENT_SELECTION_SHA256 {expected_sha}")
    doc = parse_json(sblob, f"parent selection {selection}")
    pblob = read_beneath(root, f"{rec}/provenance.json", "parent provenance")
    psha = hashlib.sha256(pblob).hexdigest()
    need(psha == doc.get("provenance_sha256"), f"{provenance} sha256 {psha} is not the provenance {selection} binds")
    prov = parse_json(pblob, f"parent provenance {provenance}")
    m = mini_identity(mini)
    want = {"adapter": adapter, "freeze_ok_sha256": freeze_ok_sha, "build_id": build_id, "tree_commit": freeze_tree}
    bad = {k: (prov.get(k), v) for k, v in want.items() if prov.get(k) != v}
    if mini_identity(prov.get("mini") or {}) != m:
        bad["mini"] = (mini_identity(prov.get("mini") or {}), m)
    if prov.get("site") not in PARENT_SITES:
        bad["site"] = (prov.get("site"), PARENT_SITES)
    need(not bad,
         f"{provenance} does not bind this freeze / build / freeze tree / Mini / site (recorded, wanted): {bad}")  # fmt: skip
    if prov["site"] == "hfjobs":  # trained on HF Jobs: only the run the job itself accepted after verifying its copy
        oc = parse_json(read_beneath(root, "outcome.json", "the HF run's outcome"), f"{root}/outcome.json")
        need(oc.get("accepted") is True and oc.get("train_exit") == 0 and oc.get("adapter") == adapter,
             f"{root}/outcome.json: not an accepted {adapter} HF Jobs run (accepted {oc.get('accepted')!r}, train exit "
             f"{oc.get('train_exit')!r}, adapter {oc.get('adapter')!r}); root names that run's copied "
             "directory")  # fmt: skip
    epochs, ckdir = str(prov.get("epochs") or ""), str(prov.get("checkpoint_dir") or "").rstrip("/")
    need(epochs.isdigit() and int(epochs) >= 1 and os.path.basename(ckdir) == checkpoint_name,
         f"{provenance}: epochs {epochs!r} / checkpoint_dir {ckdir!r} (not .../{checkpoint_name})")  # fmt: skip
    dfd = open_beneath(root, f"checkpoints/{checkpoint_name}", "parent checkpoint directory", directory=True)
    blobs = {}
    try:
        check_selection(doc, _epoch_rows_at(dfd, ckdir, int(epochs)), provenance_bind(prov, psha), selection)
        chosen = doc["selected"]
        local = os.path.join(root, "checkpoints", checkpoint_name, os.path.basename(chosen))
        cfd = _open_at(dfd, os.path.basename(chosen), f"the selected parent checkpoint {local}", directory=True)
        try:
            for name, key in PARENT_ADAPTER_FILES:
                fd = _open_at(cfd, name, f"parent adapter file {local}/{name}")
                try:
                    blob = _read_fd(fd, f"parent adapter file {local}/{name}", read_only_file=True)
                finally:
                    os.close(fd)
                need(hashlib.sha256(blob).hexdigest() == doc[key],
                     f"{local}/{name} is not the bytes of the selection's {key}")  # fmt: skip
                blobs[name] = blob
        finally:
            os.close(cfd)
    finally:
        os.close(dfd)
    out = {"adapter": adapter, "selection": os.path.abspath(selection), "selection_sha256": got,
           "provenance_sha256": psha, "checkpoint": chosen, "epoch": doc["selected_epoch"],
           "adapter_sha256": doc["selected_sha256"], "adapter_config_sha256": doc["selected_config_sha256"],
           "freeze_tree_commit": freeze_tree, "site": prov["site"]}  # fmt: skip
    if copy_to:
        need(out_root is not None, "internal: --copy_to needs --out_root")
        snaps = _copy_beneath(out_root, copy_to, blobs)
        model, cfg = snaps["adapter_model.safetensors"], snaps["adapter_config.json"]
        out.update(init_adapter_dir=os.path.join(os.path.abspath(out_root), copy_to), init_adapter_model=model["path"],
                   init_adapter_model_id=model["id"], init_adapter_config=cfg["path"],
                   init_adapter_config_id=cfg["id"])  # fmt: skip
    return out


def cmd_verify_parent(a) -> None:
    out = verify_parent(a.root, a.adapter, a.checkpoint_name, a.expected_sha, a.freeze_ok_sha, a.build_id,
                        a.freeze_tree, json.loads(a.mini), a.out_root, a.copy_to)  # fmt: skip
    emit(json.dumps(out, sort_keys=True))


# --- the p1-bar failure record (the anneal's admission) --------------------------------------------------------------


def check_p1_bar_failure(doc: dict, build_id: str, selection_sha: str, run: str | None = None) -> dict:
    """The Slurm eval runtime's p1-bar failure record (P1_BAR_FAILURE_SCHEMA) is a genuine failure of THIS p1:
    exactly P1_BAR_FAILURE_KEYS; tier1_5, p1r64_v2; the pinned build and the pinned p1 ``selection_sha256``; a 64-hex
    accepted bank pin (``run``, the eval run directory holding the record, is ``run_<bank pin[:12]>``); the cal cohort
    digest and at least one cal record digest; the registered bar in stop mode; per family ``correct`` of ``n`` with
    ``n`` the registered cohort size; ``pass`` false, and the counts below the bar on at least one family (exact:
    k / n < bar). Returns the families below the bar ({family: "k/n"})."""
    need(set(doc) == set(P1_BAR_FAILURE_KEYS),
         f"p1-bar failure record: keys missing {sorted(set(P1_BAR_FAILURE_KEYS) - set(doc))} / unknown "
         f"{sorted(set(doc) - set(P1_BAR_FAILURE_KEYS))}")  # fmt: skip
    want = {"schema": P1_BAR_FAILURE_SCHEMA, "tier": P1_BAR_TIER, "adapter": P1_BAR_ADAPTER, "build_id": build_id,
            "selection_sha256": selection_sha, "bar": {"mode": "stop", **P1_BAR}}  # fmt: skip
    bad = {k: (doc[k], v) for k, v in want.items() if doc[k] != v}
    need(not bad, f"p1-bar failure record is not this build / p1 selection / tier / bar (recorded, wanted): {bad}")
    need(bool(HEX16.fullmatch(build_id)) and bool(HEX64.fullmatch(selection_sha)),
         f"p1-bar failure pins: build {build_id!r} / selection {selection_sha!r}")  # fmt: skip
    bank = doc["bank_pin_sha256"]
    need(isinstance(bank, str) and bool(HEX64.fullmatch(bank)), f"p1-bar failure record: bank pin {bank!r}")
    need(run is None or run == f"run_{bank[:12]}", f"p1-bar failure record in {run}, not its bank's run_{bank[:12]}")
    cal = doc["cal"]
    recs = cal.get("records") if isinstance(cal, dict) else None
    need(isinstance(cal, dict) and set(cal) == {"cohort_sha256", "records"}
         and isinstance(cal["cohort_sha256"], str) and bool(HEX64.fullmatch(cal["cohort_sha256"]))
         and isinstance(recs, dict) and bool(recs)
         and all(isinstance(k, str) and k and isinstance(v, str) and HEX64.fullmatch(v) for k, v in recs.items()),
         "p1-bar failure record: cal is not {cohort_sha256, records: {path: sha256, ...}}")  # fmt: skip
    counts = doc["counts"]
    need(isinstance(counts, dict) and set(counts) == set(P1_BAR_COHORT), f"p1-bar failure record: counts {counts!r}")
    for fam, n_want in P1_BAR_COHORT.items():
        c = counts[fam]
        ok = isinstance(c, dict) and set(c) == {"correct", "n"} and all(type(c[k]) is int for k in c)
        need(ok and c["n"] == n_want and 0 <= c["correct"] <= c["n"],
             f"p1-bar failure record: {fam} {c!r} is not {{correct: k, n: {n_want}}} with 0 <= k <= n")  # fmt: skip
    need(doc["pass"] is False, f"p1-bar failure record: pass {doc['pass']!r} is not false")
    below = {f: f"{counts[f]['correct']}/{counts[f]['n']}" for f in P1_BAR
             if Fraction(counts[f]["correct"], counts[f]["n"]) < Fraction(str(P1_BAR[f]))}  # fmt: skip
    need(bool(below), f"p1-bar failure record: the counts {counts} meet the bar {P1_BAR}: not a p1-bar failure")
    return below


def verify_p1_bar_failure(
    root: str, expected_sha: str, build_id: str, selection_sha: str, run: str | None = None,
    eval_root: str = P1_BAR_EVAL_ROOT,
) -> dict:  # fmt: skip
    """The record ``<eval_root>/<run>/P1_BAR_FAILURE_RECORD`` beneath the trusted ``root`` (``read_beneath``: no
    symlink at any component, read-only, parsed from the bytes it hashed) hashes to ``expected_sha``, the operator's
    pin, and passes ``check_p1_bar_failure``. ``eval_root``: the Slurm runtime's eval root relative to ``root``
    (P1_BAR_EVAL_ROOT, or a replacement root ``..._<n>`` the runtime prints with the record's digest). Without
    ``run`` exactly one eval run directory must hold the pinned bytes."""
    need(bool(HEX64.fullmatch(expected_sha or "")),
         "EXPECTED_P1_BAR_FAILURE_SHA256 (the runtime's p1_bar_failure.json sha256) is not a 64-hex digest")  # fmt: skip
    need(bool(EVAL_ROOT_RE.fullmatch(eval_root or "")), f"eval root {eval_root!r} is not {EVAL_ROOT_RE.pattern}")
    if run is None:
        dfd = open_beneath(root, eval_root, "eval root", directory=True)
        try:
            with os.scandir(dfd) as it:
                runs = sorted(e.name for e in it if EVAL_RUN_DIR.fullmatch(e.name) and e.is_dir(follow_symlinks=False))
        finally:
            os.close(dfd)
        runs = [r for r in runs if os.path.lexists(os.path.join(root, eval_root, r, P1_BAR_FAILURE_RECORD))]
    else:
        need(bool(EVAL_RUN_DIR.fullmatch(run)), f"eval run directory {run!r} is not run_<12 hex>")
        runs = [run]
    hits = []
    for r in runs:
        rel = f"{eval_root}/{r}/{P1_BAR_FAILURE_RECORD}"
        blob = read_beneath(root, rel, "p1-bar failure record", read_only_file=True)
        if hashlib.sha256(blob).hexdigest() == expected_sha:
            hits.append((r, rel, blob))
    need(len(hits) == 1, f"{len(hits)} p1-bar failure records under {os.path.join(root, eval_root)} hash to "
         f"the pinned EXPECTED_P1_BAR_FAILURE_SHA256 {expected_sha} (searched {runs}): the anneal runs only after "
         "the runtime recorded p1r64_v2 below its bar on cal")  # fmt: skip
    r, rel, blob = hits[0]
    doc = parse_json(blob, f"p1-bar failure record {rel}")
    below = check_p1_bar_failure(doc, build_id, selection_sha, r)
    primary_bank_pin(root, eval_root, doc["bank_pin_sha256"], selection_sha)
    return {"record": os.path.join(os.path.abspath(root), rel), "sha256": expected_sha, "run": r,
            "bank_pin_sha256": doc["bank_pin_sha256"], "selection_sha256": doc["selection_sha256"],
            "counts": doc["counts"], "below": below}  # fmt: skip


def primary_bank_pin(root: str, eval_root: str, bank_pin_sha: str, selection_sha: str) -> str:
    """The bank whose pin the p1-bar failure names is a PRIMARY bank of the eval root: exactly one bank directory
    under ``<eval_root>/common`` holds a pin with that sha256 (read beneath ``root``, no symlink), and the pin fills
    both slots with their own training runs (no registered fallback source: a fallback-derived bank never authorizes
    the anneal) with the p1 slot the pinned parent selection. Returns the bank directory's name."""
    dfd = open_beneath(root, f"{eval_root}/common", "eval root common", directory=True)
    try:
        with os.scandir(dfd) as it:
            banks = sorted(e.name for e in it if EVAL_BANK_DIR.fullmatch(e.name) and e.is_dir(follow_symlinks=False))
    finally:
        os.close(dfd)
    hits = []
    for b in banks:
        rel = f"{eval_root}/common/{b}/bank_pin.json"
        if os.path.lexists(os.path.join(root, rel)):
            blob = read_beneath(root, rel, "bank pin")
            if hashlib.sha256(blob).hexdigest() == bank_pin_sha:
                hits.append((b, parse_json(blob, f"bank pin {rel}")))
    need(len(hits) == 1, f"{len(hits)} bank pins under {eval_root}/common hash to the record's bank_pin_sha256")
    b, pin = hits[0]
    slots = {k: pin.get(k) for k in ("p2r32_v2", "p1r64_v2")}
    need(all(isinstance(v, dict) and "adapter" not in v for v in slots.values())
         and slots["p1r64_v2"].get("selection_sha256") == selection_sha,
         f"the p1-bar failure's bank {b} is not a primary bank (a registered fallback fills a slot, or its p1 is not "
         "the pinned parent selection): the anneal is authorized by the primary's failure only")  # fmt: skip
    return b


def cmd_verify_p1_bar_failure(a) -> None:
    emit(json.dumps(verify_p1_bar_failure(a.root, a.expected_sha, a.build_id, a.selection_sha, a.run, a.eval_root),
                    sort_keys=True))  # fmt: skip


def cmd_build(a) -> None:
    emit(json.dumps(check_build(a.x, a.split, a.n, a.expected)))


def cmd_jsonl_rows(a) -> None:
    emit(str(len(jsonl_records(Path(a.path).read_bytes()))))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    def pins(s):
        s.add_argument("--list", required=True, help="the tree's research/elastic_loop/training_exclusions.json")
        s.add_argument("--list_sha", required=True, help="the reviewed list sha256")
        s.add_argument("--build_id", required=True, help="EXPECTED_BUILD_ID")
        s.add_argument("--tree", required=True, help="EXPECTED_TREE_COMMIT")
        s.add_argument("--raw", type=int, required=True)
        s.add_argument("--kept", type=int, required=True)

    def freeze_pins(s):
        pins(s)
        s.add_argument("--expected_sha", required=True, help="EXPECTED_FREEZE_OK_SHA256 (printed by the freeze job)")
        s.add_argument(
            "--stats", required=True, help="the merge stats sidecar verified_traces_s4p_all.jsonl.stats.json"
        )
        g = s.add_mutually_exclusive_group(required=True)
        g.add_argument("--mini", help="this job's Mini record (s4_checks.py mini), compared in full")
        g.add_argument("--mini_revision", help="INKLING_REV only (a machine without the Mini snapshot)")

    s = sub.add_parser("tree-manifest")
    s.add_argument("--tar", required=True, help="git archive --format=tar <commit>")
    s.add_argument("--commit", required=True)
    s.add_argument("--out", required=True, help="the manifest file (outside the tree it describes)")
    s.set_defaults(fn=cmd_tree_manifest)
    s = sub.add_parser("tree-verify")
    for k in ("tree", "manifest", "manifest_sha", "commit"):
        s.add_argument(f"--{k}", required=True)
    s.set_defaults(fn=lambda a: emit(json.dumps(tree_verify(a.tree, a.manifest, a.manifest_sha, a.commit))))
    s = sub.add_parser("build")
    s.add_argument("x"), s.add_argument("split"), s.add_argument("n", type=int), s.add_argument("expected")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("freeze-evidence")
    for k in ("corpus", "p1", "report", "out", "mini"):
        s.add_argument(f"--{k}", required=True)
    pins(s)
    s.set_defaults(fn=cmd_freeze_evidence)
    s = sub.add_parser("verify-freeze")
    for k in ("freeze_ok", "corpus"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--key", choices=("all", "p1"), required=True)
    s.add_argument("--snapshot", help="write the verified corpus bytes to this new, private file")
    freeze_pins(s)
    s.set_defaults(fn=cmd_verify_freeze)
    s = sub.add_parser("derive")
    s.add_argument("kind", choices=("concise", "general20"))
    for k in ("freeze_ok", "corpus", "out"):
        s.add_argument(f"--{k}", required=True)
    freeze_pins(s)
    s.set_defaults(fn=cmd_derive)
    s = sub.add_parser("verify-derived")
    s.add_argument("kind", choices=("concise", "general20"))
    for k in ("corpus", "freeze_ok_sha", "source_sha"):
        s.add_argument(f"--{k}", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--source", help="the verified frozen corpus (--source_sha): the derivation is reproduced from it")
    g.add_argument("--sidecar_only", action="store_true", help="a pre-check only: the job re-verifies by reproduction")
    s.add_argument("--snapshot", help="write the verified corpus bytes to this new, private file")
    s.set_defaults(fn=cmd_verify_derived)
    s = sub.add_parser("verify-snapshot")
    s.add_argument("path"), s.add_argument("sha"), s.add_argument("id")
    s.add_argument("--root", help="open the snapshot beneath this root: no symlink at any component below it")
    s.set_defaults(fn=lambda a: emit(json.dumps(verify_snapshot(a.path, a.sha, a.id, a.root))))
    s = sub.add_parser("sha-beneath", help="the sha256 of a regular file read beneath ROOT without following links")
    s.add_argument("--root", required=True), s.add_argument("path")
    s.set_defaults(fn=lambda a: emit(sha_beneath(a.root, a.path)))
    s = sub.add_parser("train-config")
    s.add_argument("cfg"), s.add_argument("corpus"), s.add_argument("ckdir")
    s.add_argument("passes", type=int), s.add_argument("rank", type=int)
    s.add_argument("lr", type=float), s.add_argument("epochs", type=int)
    s.add_argument("--train_corpus", help="the private corpus snapshot the trainer reads")
    s.add_argument("--private_out", help="write the job-private config (dataset = --train_corpus) here")

    def train_config(a):
        out = check_train_config(a.cfg, a.corpus, a.ckdir, a.passes, a.rank, a.lr, a.epochs)
        need(bool(a.train_corpus) == bool(a.private_out), "--train_corpus and --private_out go together")
        if a.private_out:
            out.update(private_train_config(a.cfg, a.train_corpus, a.private_out))
        emit(json.dumps(out))

    s.set_defaults(fn=train_config)
    s = sub.add_parser("mini")
    s.set_defaults(fn=cmd_mini)
    s = sub.add_parser("provenance")
    s.add_argument("field", nargs="+", help="key=value, or key=@<json>")
    s.set_defaults(fn=cmd_provenance)
    s = sub.add_parser("select")
    s.add_argument("ckdir"), s.add_argument("out"), s.add_argument("epochs", type=int)
    for k in ("corpus_sha", "freeze_ok_sha", "provenance_sha", "train_corpus_sha", "mini"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--p1_bar_failure_sha", help="the conditional anneal: the p1-bar failure record it trained under")
    s.set_defaults(fn=cmd_select)
    s = sub.add_parser("verify-parent")
    s.add_argument("--root", required=True, help="trusted: holds results/elastic/s4_train/<adapter>/ and checkpoints/")
    for k in ("adapter", "checkpoint_name", "freeze_ok_sha", "build_id", "mini"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--expected_sha", required=True, help="EXPECTED_PARENT_SELECTION_SHA256")
    s.add_argument("--freeze_tree", required=True, help="EXPECTED_FREEZE_TREE_COMMIT: the tree that made the freeze")
    s.add_argument("--out_root", help="trusted: the job's output root, which --copy_to is relative to")
    s.add_argument("--copy_to", help="write the verified selected adapter files into this new, private directory")
    s.set_defaults(fn=cmd_verify_parent)
    s = sub.add_parser("verify-p1-bar-failure")
    s.add_argument("--root", required=True, help=f"trusted: the site's output root, holding {P1_BAR_EVAL_ROOT}/")
    s.add_argument("--expected_sha", required=True, help="EXPECTED_P1_BAR_FAILURE_SHA256")
    s.add_argument("--build_id", required=True, help="EXPECTED_BUILD_ID")
    s.add_argument("--selection_sha", required=True, help="the p1r64_v2 selection.json sha256 the failure names")
    s.add_argument("--run", help="the eval run directory run_<bank pin[:12]> (default: the one with the pinned bytes)")
    s.add_argument("--eval_root", default=P1_BAR_EVAL_ROOT,
                   help="the runtime's eval root under --root (a replacement root: the one it printed)")  # fmt: skip
    s.set_defaults(fn=cmd_verify_p1_bar_failure)
    s = sub.add_parser("jsonl-rows")
    s.add_argument("path")
    s.set_defaults(fn=cmd_jsonl_rows)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    if sys.flags.optimize:
        raise SystemExit("FAILED: python runs optimized (PYTHONOPTIMIZE / -O): refused")
    main()
