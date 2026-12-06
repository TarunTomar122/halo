"""Router v4's fixed values (recipe_v4.yaml, the one place they live) and the helpers its scripts share. v4 reuses OP1's
recipe module (op1/recipe.py: hashing, JSONL, the Mini snapshot check) but never OP1's output confinement ($H/op1): v4
writes private files OUTSIDE the repository (never committed) or under the container's /outputs."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT / "research" / "elastic_loop" / "op1", ROOT / "research" / "elastic_loop" / "router_v2",
           ROOT / "research" / "elastic_loop", ROOT / "scripts" / "benchmarks", ROOT):  # fmt: skip
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import recipe as rc  # noqa: E402 - OP1's recipe module (sha256, canonical JSON, JSONL, Mini snapshot check)

RECIPE_PATH = HERE / "recipe_v4.yaml"


def load_recipe(path: Path = RECIPE_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


RECIPE = load_recipe()

sha256_bytes, sha256_file, canonical, digest, jsonl_bytes = (
    rc.sha256_bytes, rc.sha256_file, rc.canonical, rc.digest, rc.jsonl_bytes)  # fmt: skip


def read_jsonl(path) -> list[dict]:
    return rc.read_jsonl(path)


def need(ok: bool, why: str) -> None:
    if not ok:
        raise SystemExit(f"v4 check FAILED: {why}")


def pinned_bytes(path, sha: str, what: str) -> bytes:
    """The bytes of ``path`` (a regular file, no symlink) when they hash to ``sha``; else ``SystemExit``."""
    p = Path(path)
    need(p.is_file() and not p.is_symlink(), f"{what}: {p} is missing or a symlink")
    blob = p.read_bytes()
    need(sha256_bytes(blob) == sha, f"{what}: {p} is not the pinned {sha[:12]}")
    return blob


def private_output_problems(path, root: Path = ROOT) -> list[str]:
    """Why ``path`` (resolved) is not a place for v4's private outputs (empty: it is): never inside the repository
    (private rows must never be committed), never a symlink."""
    p = Path(os.path.expanduser(str(path)))
    out = []
    if p.is_symlink():
        out.append(f"{p} is a symlink")
    real, top = Path(os.path.realpath(p)), Path(os.path.realpath(root))
    if real == top or top in real.parents:
        out.append(f"{real} lies inside the repository {top} (private data is never committed)")
    return out


def write_once(path, blob: bytes, root: Path = ROOT) -> bool:
    """Publish ``blob`` at ``path`` read-only, once (an existing file must hold exactly these bytes: ``False``),
    outside the repository, never through a symlink; temp file, fsync, rename. ``True``: written."""
    p = Path(os.path.expanduser(str(path)))
    bad = private_output_problems(p, root) + private_output_problems(p.parent, root)
    need(not bad, f"refused output {p}: {'; '.join(bad)}")
    if p.exists():
        need(p.read_bytes() == blob, f"{p} exists with other bytes: never rewritten")
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    if os.path.lexists(tmp):
        os.unlink(tmp)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o444)
    try:
        view = memoryview(blob)
        while view:
            view = view[os.write(fd, view) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, p)
    return True


def mini_snapshot_problems(path, what: str = "the Mini snapshot") -> list[str]:
    """OP1's snapshot check (``.../models--thinkingmachines--Inkling-2-Mini/snapshots/<revision>``); v4's recipe
    names the same snapshot (a CPU test pins that)."""
    return rc.mini_snapshot_problems(path, what)
