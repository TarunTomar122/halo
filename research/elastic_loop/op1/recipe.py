"""The OP1 study's fixed values (recipe.yaml, the one place they live) and the small helpers its scripts share."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
for _p in (ROOT, ROOT / "scripts" / "benchmarks", ROOT / "research" / "elastic_loop"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

RECIPE_PATH = HERE / "recipe.yaml"
FAMILIES = ("gsm8k", "proc_easy")


def load_recipe(path: Path = RECIPE_PATH) -> dict:
    return yaml.safe_load(Path(path).read_text())


RECIPE = load_recipe()


def sha256_bytes(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def sha256_file(path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def digest(value) -> str:
    return sha256_bytes(canonical(value))


def jsonl_bytes(rows: list[dict]) -> bytes:
    return b"".join(json.dumps(r, ensure_ascii=False).encode() + b"\n" for r in rows)


def read_jsonl(path) -> list[dict]:
    """Rows of a JSONL file split on LF bytes only (a U+2028 inside a string never splits a record)."""
    return [json.loads(line) for line in Path(path).read_bytes().split(b"\n") if line.strip()]


def family_of(row: dict) -> str:
    """``gsm8k`` or ``proc_easy``: the OP1 family label written into every R / E row, else derived from the domain."""
    fam = row.get("op1_family")
    if fam in FAMILIES:
        return fam
    return {"gsm8k": "gsm8k", "proc": "proc_easy"}[row["domain"]]


def mini_snapshot_problems(path, what: str = "the Mini snapshot") -> list[str]:
    """Why ``path`` is not the registered Mini snapshot (empty: it is): a Hugging Face snapshot directory
    ``.../models--<org>--<name>/snapshots/<revision>`` of recipe.yaml ``mini.repo`` at ``mini.revision``."""
    m = RECIPE["mini"]
    want = ("models--" + m["repo"].replace("/", "--"), "snapshots", m["revision"])
    if not isinstance(path, str) or not path or Path(os.path.abspath(os.path.expanduser(path))).parts[-3:] != want:
        return [f"{what} {path!r} is not the registered Mini snapshot .../{'/'.join(want)}"]
    return []


# --- where OP1 may write (finding 6: A1 has priority; nothing of OP1 lands in a registered tree) ----------------------

# never written, whatever the path resolves to: the registered eval / selection store, training's records, the
# registered checkpoints (the substrings of a resolved path)
FORBIDDEN_OUTPUT = ("/results/elastic/mixed", "/.el_store", "/s4_train", "/selection", "/checkpoints/elastic-")


def home() -> Path:
    """``$H`` as the jobs set it: ``EL_HOME`` (required)."""
    if not os.environ.get("EL_HOME"):
        raise SystemExit("set EL_HOME (the site root the OP1 jobs use)")
    return Path(os.path.expanduser(os.environ["EL_HOME"]))


def output_problems(path, kind: str = "op1", h=None) -> list[str]:
    """Why ``path`` (resolved: symlinks followed, ``..`` removed) is not a place OP1 may write (empty: it is).
    ``kind`` ``op1``: inside ``$H/op1``; ``checkpoint``: a directory ``$H/checkpoints/op1-*`` or inside one. Either
    way never inside a registered tree (:data:`FORBIDDEN_OUTPUT`). ``$H`` itself is resolved, ``$H/op1`` is not: an
    ``op1`` that is a symlink elsewhere is refused."""
    jobs = RECIPE["jobs"]
    base = Path(os.path.realpath(h if h is not None else home()))
    got = Path(os.path.realpath(os.path.expanduser(str(path))))
    out = [f"{got} lies in a registered tree ({bad})" for bad in FORBIDDEN_OUTPUT if bad in f"{got}/"]
    if kind == "op1":
        root = base / jobs["root"]
        if got != root and root not in got.parents:
            out.append(f"{got} is outside {root}")
    elif kind == "checkpoint":
        ck = base / "checkpoints"
        rel = got.relative_to(ck).parts if ck in got.parents else ()
        if not rel or not rel[0].startswith(jobs["checkpoint_prefix"]):
            out.append(f"{got} is not {ck}/{jobs['checkpoint_prefix']}*")
    else:
        out.append(f"no output kind {kind!r}")
    return out


def check_output(path, kind: str = "op1") -> Path:
    """``path`` when OP1 may write there (:func:`output_problems`), else ``SystemExit``."""
    bad = output_problems(path, kind)
    if bad:
        raise SystemExit(f"op1: refused output {path}: {'; '.join(bad)}")
    return Path(os.path.expanduser(str(path)))


def symlinks_under(path) -> list[str]:
    """Every symlink at or below ``path`` (a directory is walked without following links)."""
    p = Path(path)
    out = [str(p)] if p.is_symlink() else []
    if p.is_dir() and not p.is_symlink():
        for root, dirs, files in os.walk(p, followlinks=False):
            out += [os.path.join(root, n) for n in dirs + files if os.path.islink(os.path.join(root, n))]
    return sorted(out)


def check_output_dir(path, kind: str = "op1", *, recursive: bool = True) -> Path:
    """An OP1 output directory, created if absent: confined (:func:`check_output`) before AND after it is made (each
    resolved: a symlink anywhere on the path is followed), itself no symlink, and (``recursive``) holding no symlink
    below it, so every file a writer creates in it by name stays in it. ``SystemExit`` otherwise."""
    p = check_output(path, kind)
    if p.is_symlink():
        raise SystemExit(f"op1: refused output {path}: a symlink")
    p.mkdir(parents=True, exist_ok=True)
    check_output(p, kind)
    links = symlinks_under(p) if recursive else []
    if links:
        raise SystemExit(f"op1: refused output {path}: it holds symlinks {links[:4]} (OP1 writes only real files)")
    return p


def check_output_file(path, kind: str = "op1") -> Path:
    """A file OP1 is about to write: neither it nor its directory a symlink, both confined after resolution."""
    p = Path(os.path.expanduser(str(path)))
    if p.is_symlink() or p.parent.is_symlink():
        raise SystemExit(f"op1: refused output {path}: a symlink")
    check_output(p.parent, kind)
    return check_output(p, kind)


def write_once(path, blob: bytes, kind: str = "op1") -> bool:
    """Publish ``blob`` at ``path`` read-only, once: confined (:func:`check_output_file`); an existing file must hold
    exactly these bytes (``False``: nothing written); otherwise a fresh temp file (never followed: a stale one,
    link or not, is removed first, then created exclusively without following links), fsynced, renamed into place.
    ``True``: written."""
    p = check_output_file(path, kind)
    if p.exists():
        if p.read_bytes() != blob:
            raise SystemExit(f"op1: {p} exists with other bytes: never rewritten")
        return False
    tmp = p.with_name(p.name + ".tmp")
    if os.path.lexists(tmp):  # a stale temp file of an interrupted write, or a planted link: removed, never followed
        os.unlink(tmp)
    check_output_file(tmp, kind)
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
