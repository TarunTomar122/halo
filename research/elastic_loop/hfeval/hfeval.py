#!/usr/bin/env python3
"""Helpers for the Inkling-2-Mini sealed-test evaluation on Hugging Face Jobs (research/elastic_loop/hfeval/).

One file, stdlib only at import time (``huggingface_hub`` is imported only by the commands that talk to the Hub), used
by three sides:
  * the participant's machine (upload_inputs.sh, launch.sh, fetch.sh): pins, local digests, privacy checks, the
    upload's verification at its revision, the job timeout, and the fetched run's verification and merge;
  * the job (job_entry.sh, inside the pinned Halo image): input download and digest checks, the Mini snapshot download
    checked file by file against the Hub's own digests at the pinned revision, output manifests and status;
  * tests/cpu/test_hfeval.py (no network).

Nothing here reads, prints or stores a token: the Hub client finds it itself (HF_TOKEN in the job, the saved login on
the participant's machine). Nothing here prints a row of the sealed test: only ids are compared, and only counts are
printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# ---------------------------------------------------------------------------------------------------------- pins
MINI_REPO = "thinkingmachines/Inkling-2-Mini"
MINI_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"  # PLAN.md section 1; s4_checks.py MINI_REVISION
BUILD_ID = "b45c170aa2e0a881"
TEST_NAME = "test_300.jsonl"
TEST_N = 300
# research/elastic_loop/cloud/tier_subsets_v2_b45c170aa2e0a881.json: subsets["tier1_5/test_300.jsonl"]["sha256"]
TEST_SHA256 = "c9a859262f91ecad0706cd059d561c82edeef2de824b352871bd070217293700"
ADAPTER_NAME = "p2r32_v2"
ADAPTER_FILES = {  # loop2_p2r32_v2_g20: the 2-pass LoRA the arm p2r32_v2:2 evaluates
    "adapter_model.safetensors": "7de52b568501d139351fc2c2611029186bac4f0a1ff4e7ff4a81f9903f3a99ff",
    "adapter_config.json": "c9e1983ed90382dfdb2d7da10f09be51be47231858f9779378450fa9c01778f8",
}
# where each input lives in the private inputs dataset repo (and, after download, under the job's inputs dir)
ADAPTER_DIR_IN_REPO = f"adapter/{ADAPTER_NAME}"
TEST_IN_REPO = f"data/{TEST_NAME}"

# --- specgate mode (research/elastic_loop/router_v2/spec_gate.py): both adapters and the deduped cal records
P1_NAME = "p1r64_v2"
P1_FILES = {  # loop1_p1r64_v2_anneal: the 1-pass LoRA (~/elastic-loop-weights/README.md)
    "adapter_model.safetensors": "2539d15f77e6a4b2424d2cdb32bfb6d77a3a005e06cb614f7429fb61a68637cd",
    "adapter_config.json": "d49d1c1c933806a9fed62833d006b195d4c183e54317a105417c53bab090915f",
}
P1_DIR_IN_REPO = f"adapter/{P1_NAME}"
CAL_NAME = "cal_a1_mini3.jsonl"  # router_v2/cal_records.py over cal_a1/s*/ckpt-*/records.jsonl, arm mini:3, --expect 180
CAL_SHA256 = "e695a8920d6a474bf986f46473d67c1b63cc074062a3c81c138e476fd4ec6050"
CAL_N = 180
CAL_IN_REPO = f"data/{CAL_NAME}"
SPECGATE_ARM = "specgate"
SPECGATE_MODES = {"smoke": 4, "full": CAL_N}  # items teacher-forced (timing runs in both)
SPECGATE_TIMEOUT_MIN = 90
# --- specdec mode (router_v2/specdec_smoke.py: live serial mini:3 vs specp1 arms on cal items, sharded)
CALDATA_NAME = "cal_mixed_360.jsonl"  # cluster data/elastic_loop/mixed/cal_mixed_360.jsonl: the cal item rows (grading)
CALDATA_SHA256 = "6d6f1b1fe01496b4252acff6dcd1c7021ce5e3e374448cd31696d1492a5596c0"
CALDATA_IN_REPO = f"data/{CALDATA_NAME}"
# the fresh set (specdec_smoke.py --ids): the 180 cal_mixed_360 ids WITHOUT a stored stock record (not in cal_a1_mini3)
CALB_NAME = "calB_ids.txt"
CALB_SHA256 = "f6fb4ed515b8c1fbc0e62151c5d71d5b3caa37e67730e08fd3bc1488b4ff99d7"
CALB_N = 180
CALB_IN_REPO = f"data/{CALB_NAME}"
SPECDEC_ARM = "specdec"
SPECDEC_TIMEOUT_MIN = 240
# one arm: specp1:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP] (inkling2_specdec.parse_spec_arm validates the ranges)
_SPECDEC_ONE = r"specp1:\d+(:\d+(\.\d+)?)?(:look\d+(-\d+)?x\d+)?(@\d+)?"
SPECDEC_ARMS_RE = rf"{_SPECDEC_ONE}(,{_SPECDEC_ONE})*"
SPECDEC_MODE_RE = r"(calB-)?n(\d+)"  # nN: stored-record cal items; calB-nN: the fresh set
SPECDEC_DECISIONS = ("all", "first", "none")


def tree_in_repo(commit: str) -> str:
    return f"code/tree-{commit}.tar"


FLAVOR = "h200"  # `hf jobs run --flavor` (huggingface_hub 2.6.0 choices; human-docs/huggingface-jobs.md): 1x H200 141 GB
# the Halo release the training launcher uses (hfjobs_train.sh), pinned by digest as well as tag (public.ecr.aws,
# manifest of hopper-1.3.0 resolved 2026-12-05)
IMAGE = (
    "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    "@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5"
)
GRADER_PACKAGES = ["lm-eval[ifeval]==0.4.13", "sympy"]  # cloud/modal_eval.py GRADER_PACKAGES (IFEval rows)

# arm name (the CLI's ARM) -> the harness's --arms value, and whether the job also computes router features
ARMS = {
    "p2r32_v2": {"arms": f"{ADAPTER_NAME}:2", "router_features": False},
    "mini": {"arms": "mini:3", "router_features": True},
}
EVAL_ARGS = ["--effort", "high", "--max_new_tokens", "3072", "--experts", "grouped_mm", "--batch_size", "1",
             "--merge_adapter"]  # fmt: skip
PILOT_N = 4

# calibration: seconds per item on an H200 3g.71gb MIG slice (the cluster); a full H200 is expected ~1.5-2x faster
CALIB_SEC_PER_ITEM = {"p2r32_v2": 71.0, "mini": 97.0}
SPEEDUP_RANGE = (1.5, 2.0)
SETUP_MIN = 30  # image pull, tree, graders, Mini download (~53 GB) and digest check, model load: an allowance
ROUTER_FEATURES_MIN = 10  # a second Mini load plus one prelude probe per item
RESERVE_MIN = 15  # the harness starts no item after its budget; one worst-case item plus the final sync fit here
TIMEOUT_SAFETY = 1.25
MIN_TIMEOUT_MIN = 90  # a pilot's setup (image pull, ~53 GB download and digest check) must not eat its items

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class Refused(SystemExit):
    """A check failed: exit 1 with the reason (never a traceback)."""

    def __init__(self, msg: str):
        super().__init__(f"FAILED: {msg}")


def need(ok: bool, msg: str) -> None:
    if not ok:
        raise Refused(msg)


# ------------------------------------------------------------------------------------------------------- digests
def sha256_file(path: str | Path, bufsize: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: str | Path) -> str:
    """The git object id of a file (what the Hub reports as ``blob_id`` for a file stored without LFS / Xet)."""
    data = Path(path).read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def check_file(path: str | Path, expected: str, what: str) -> str:
    """``expected`` must be the sha256 of ``path`` (a regular file, not a symlink to elsewhere's bytes is fine)."""
    p = Path(path)
    need(HEX64.fullmatch(expected or "") is not None, f"{what}: pinned sha256 {expected!r} is not 64 hex")
    need(p.is_file(), f"{what}: {p} is missing")
    got = sha256_file(p)
    need(got == expected, f"{what}: {p} has sha256 {got}, pinned {expected}")
    return got


def check_adapter_dir(adir: str | Path) -> dict:
    """The adapter directory holds exactly the pinned bytes of both files."""
    return {f: check_file(Path(adir) / f, sha, f"adapter {f}") for f, sha in ADAPTER_FILES.items()}


def check_p1_dir(adir: str | Path) -> dict:
    return {f: check_file(Path(adir) / f, sha, f"adapter {P1_NAME} {f}") for f, sha in P1_FILES.items()}


def check_cal_file(path: str | Path) -> str:
    """The deduped cal records (sha256), with CAL_N distinct ids. Only counts are reported."""
    check_file(path, CAL_SHA256, CAL_NAME)
    ids = read_ids(path)
    need(len(ids) == CAL_N and len(set(ids)) == CAL_N, f"{CAL_NAME}: {len(ids)} rows / {len(set(ids))} ids, expected {CAL_N}")
    return CAL_SHA256


def specgate_pins() -> dict[str, str]:
    """{path in the inputs repo: sha256} of every input the specgate job needs."""
    pins = {f"{ADAPTER_DIR_IN_REPO}/{f}": s for f, s in ADAPTER_FILES.items()}
    pins.update({f"{P1_DIR_IN_REPO}/{f}": s for f, s in P1_FILES.items()})
    pins[CAL_IN_REPO] = CAL_SHA256
    return pins


def specdec_pins() -> dict[str, str]:
    """specgate's inputs plus the cal item rows the pilot grades with and the fresh set's ids."""
    return {**specgate_pins(), CALDATA_IN_REPO: CALDATA_SHA256, CALB_IN_REPO: CALB_SHA256}


def check_calb_file(path: str | Path) -> str:
    """The fresh set's ids file (sha256), CALB_N distinct ids, one per line."""
    check_file(path, CALB_SHA256, CALB_NAME)
    ids = [x.strip() for x in Path(path).read_text().splitlines() if x.strip()]
    need(len(ids) == CALB_N and len(set(ids)) == CALB_N, f"{CALB_NAME}: {len(ids)} ids / {len(set(ids))} distinct, expected {CALB_N}")
    return CALB_SHA256


def check_test_file(path: str | Path) -> str:
    """The sealed test file is the build's (sha256), with TEST_N distinct ids. Only counts are reported."""
    check_file(path, TEST_SHA256, TEST_NAME)
    ids = read_ids(path)
    need(len(ids) == TEST_N, f"{TEST_NAME}: {len(ids)} rows, expected {TEST_N}")
    need(len(set(ids)) == TEST_N, f"{TEST_NAME}: repeated ids")
    return TEST_SHA256


def read_ids(path: str | Path) -> list[str]:
    """The ``id`` of every row, in order (rows split on LF only; nothing else of a row is kept)."""
    out = []
    with open(path, "rb") as f:
        for line in f.read().split(b"\n"):
            if line.strip():
                out.append(str(json.loads(line)["id"]))
    return out


def manifest(root: str | Path, skip: tuple[str, ...] = ()) -> dict[str, str]:
    """``{relative path: sha256}`` of every regular file under ``root`` (sorted), except the names in ``skip``."""
    root = Path(root)
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if p.is_file() and rel not in skip:
            out[rel] = sha256_file(p)
    return out


def verify_manifest(root: str | Path, want: dict[str, str]) -> list[str]:
    """The paths whose local bytes differ from ``want`` (missing included)."""
    root = Path(root)
    bad = []
    for rel, sha in sorted(want.items()):
        p = root / rel
        if not p.is_file() or sha256_file(p) != sha:
            bad.append(rel)
    return bad


# ------------------------------------------------------------------------------------------------------- windows
def windows(n: int, k: int) -> list[tuple[int, int]]:
    """``k`` contiguous, near-equal windows ``[start, end)`` covering ``[0, n)`` (the first ``n % k`` one row longer)."""
    need(n > 0 and 0 < k <= n, f"cannot split {n} rows into {k} windows")
    base, extra = divmod(n, k)
    out, s = [], 0
    for i in range(k):
        e = s + base + (1 if i < extra else 0)
        out.append((s, e))
        s = e
    return out


def check_window(start: int, end: int, n: int = TEST_N) -> None:
    need(0 <= start < end <= n, f"window [{start},{end}) is not inside [0,{n})")


def window_dir(start: int, end: int) -> str:
    return f"w{start:03d}-{end:03d}"


def parse_window_dir(name: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"w(\d{3,})-(\d{3,})", name)
    return (int(m.group(1)), int(m.group(2))) if m else None


def plan(arm: str, start: int, end: int) -> dict:
    """The job's timeout and the estimate behind it: worst case = the MIG calibration rate (no H200 speedup) x the
    safety factor, plus setup, router features (mini) and the reserve."""
    need(arm in ARMS, f"ARM={arm} ({' | '.join(ARMS)})")
    check_window(start, end)
    n = end - start
    sec = CALIB_SEC_PER_ITEM[arm]
    rf = ROUTER_FEATURES_MIN if ARMS[arm]["router_features"] else 0
    worst_min = SETUP_MIN + rf + RESERVE_MIN + n * sec * TIMEOUT_SAFETY / 60
    timeout_min = max(MIN_TIMEOUT_MIN, int(-(-worst_min // 15) * 15))  # up to a quarter hour
    lo, hi = (n * sec / s / 3600 for s in reversed(SPEEDUP_RANGE))  # expected decode hours on a full H200
    return {"arm": arm, "start": start, "end": end, "items": n, "timeout_min": timeout_min,
            "timeout": f"{timeout_min}m", "expected_decode_h": [round(lo, 2), round(hi, 2)],
            "calib_sec_per_item": sec}  # fmt: skip


# --------------------------------------------------------------------------------------------------- hub (network)
def _api():
    from huggingface_hub import HfApi  # noqa: PLC0415

    return HfApi()


def is_private(kind: str, ident: str, api=None) -> bool | None:
    """``True`` / ``False`` from the Hub, ``None`` when it does not say (treated as not private)."""
    api = api or _api()
    if kind == "dataset":
        info = api.repo_info(ident, repo_type="dataset")
    elif kind == "bucket":
        info = api.bucket_info(ident)
    else:
        raise Refused(f"unknown destination kind {kind!r} (dataset | bucket)")
    p = getattr(info, "private", None)
    return p if isinstance(p, bool) else None


def check_private(targets: list[str], api=None) -> None:
    """Every ``kind:owner/name`` exists and is private; fails closed on public, missing or unknown."""
    bad = []
    for t in targets:
        kind, _, ident = t.partition(":")
        need(REPO_RE.fullmatch(ident) is not None, f"{t}: expected dataset:<owner>/<name> or bucket:<owner>/<name>")
        need(kind != "bucket" or ident.split("/", 1)[1] != "jobs-artifacts",
             f"{t} is the Hub client's implicit jobs-artifacts bucket: name a dedicated private bucket")
        try:
            ok = is_private(kind, ident, api)
        except Refused:
            raise
        except Exception as e:  # noqa: BLE001 - missing, no access: not private as far as we know
            bad.append(f"{t} ({type(e).__name__})")
            continue
        if ok is not True:
            bad.append(f"{t} (private={ok})")
    need(not bad, f"not private (refusing): {', '.join(bad)}")


def remote_digests(repo: str, revision: str, repo_type: str, api=None) -> dict[str, dict]:
    """``{path: {"sha256": ..} or {"git_sha1": ..}, "size": ..}`` of every file of ``repo`` at ``revision`` (the
    Hub's own record: the LFS / Xet sha256, or the git blob id of a small file stored in git)."""
    api = api or _api()
    out = {}
    for e in api.list_repo_tree(repo, revision=revision, repo_type=repo_type, recursive=True, expand=True):
        if not hasattr(e, "blob_id"):  # a folder
            continue
        lfs = getattr(e, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if sha is None and isinstance(lfs, dict):
            sha = lfs.get("sha256")
        out[e.path] = {"size": e.size, **({"sha256": sha} if sha else {"git_sha1": e.blob_id})}
    return out


def matches_remote(local: Path, rec: dict) -> bool:
    if "sha256" in rec:
        return sha256_file(local) == rec["sha256"]
    return git_blob_sha1(local) == rec["git_sha1"]


def verify_against_remote(root: str | Path, remote: dict[str, dict], paths: list[str] | None = None,
                          workers: int = 8) -> dict[str, str]:  # fmt: skip
    """Every path (default: every remote file) exists under ``root`` with the remote's digest. Returns the local
    sha256 of each verified file."""
    root = Path(root)
    paths = sorted(remote) if paths is None else paths
    missing = [p for p in paths if p not in remote]
    need(not missing, f"not in the remote listing: {missing[:5]}")

    def one(p: str) -> tuple[str, str | None]:
        f = root / p
        if not f.is_file():
            return p, None
        return p, (sha256_file(f) if matches_remote(f, remote[p]) else None)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        got = dict(ex.map(one, paths))
    bad = sorted(p for p, s in got.items() if s is None)
    need(not bad, f"{len(bad)} file(s) differ from the Hub's digests: {bad[:5]}")
    return {p: s for p, s in got.items() if s is not None}


# ------------------------------------------------------------------------------------------------------ commands
def cmd_check_local(a) -> None:
    """upload_inputs.sh: the local adapter and test file are the pinned bytes."""
    check_adapter_dir(a.adapter_dir)
    check_test_file(a.test_file)
    print(f"local inputs verified: adapter {ADAPTER_NAME} (2 files), {TEST_NAME} ({TEST_N} rows)")


def cmd_check_local_specgate(a) -> None:
    """upload_inputs.sh KIND=specgate: both adapters and the cal records are the pinned bytes."""
    check_adapter_dir(a.adapter_dir)
    check_p1_dir(a.p1_dir)
    check_cal_file(a.cal_file)
    print(f"local inputs verified: adapters {ADAPTER_NAME} + {P1_NAME} (4 files), {CAL_NAME} ({CAL_N} rows)")


def cmd_check_local_specdec(a) -> None:
    """upload_inputs.sh KIND=specdec: specgate's inputs plus the cal item rows and the fresh set's ids."""
    cmd_check_local_specgate(a)
    check_file(a.cal_data, CALDATA_SHA256, CALDATA_NAME)
    check_calb_file(a.ids_file)
    print(f"local inputs verified: + {CALDATA_NAME}, {CALB_NAME} ({CALB_N} ids)")


def cmd_check_private(a) -> None:
    check_private(a.targets)
    print("private:", " ".join(a.targets))


def cmd_verify_upload(a) -> None:
    """upload_inputs.sh, after `hf upload`: the repo's current revision holds the staged files byte for byte; prints
    the revision and writes the state file launch.sh reads."""
    api = _api()
    check_private([f"dataset:{a.repo}"], api)
    rev = api.repo_info(a.repo, repo_type="dataset").sha
    need(HEX40.fullmatch(rev or "") is not None, f"{a.repo}: no commit sha ({rev!r})")
    remote = remote_digests(a.repo, rev, "dataset", api)
    stage = Path(a.stage)
    paths = sorted(manifest(stage))
    shas = verify_against_remote(stage, remote, paths)
    check_private([f"dataset:{a.repo}"], api)  # still private after the upload
    tree = tree_in_repo(a.tree_commit)
    need(tree in shas, f"{tree} was not staged")
    state = {"inputs_repo": a.repo, "inputs_revision": rev, "tree_commit": a.tree_commit,
             "tree_sha256": shas[tree], "files": shas, "verified_at": _now()}  # fmt: skip
    Path(a.state).parent.mkdir(parents=True, exist_ok=True)
    Path(a.state).write_text(json.dumps(state, indent=1, sort_keys=True) + "\n")
    print(f"verified {len(shas)} files at {a.repo}@{rev}")
    print(f"INPUTS_REV={rev}")


def cmd_plan(a) -> None:
    p = plan(a.arm, a.start, a.end)
    print(json.dumps(p, sort_keys=True) if a.json else p["timeout"])


def cmd_windows(a) -> None:
    for s, e in windows(a.n, a.k):
        print(s, e)


def cmd_launch_args(a) -> None:
    """launch.sh: validated arguments as shell assignments (ARM, START, END, MODE, ARMS_ARG, RF, TIMEOUT)."""
    if a.arm == SPECDEC_ARM:  # launch.sh specdec [calB-]nN I K: shard I of K over the first N selected items
        m = re.fullmatch(SPECDEC_MODE_RE, a.mode or "")
        top = CALB_N if (m and m.group(1)) else CAL_N
        need(m is not None and 0 < int(m.group(2)) <= top,
             f"MODE={a.mode} (specdec takes nN (stored-record cal items) or calB-nN (the fresh set), N in 1..{top})")
        need(a.start is not None and a.end is not None and 0 <= a.start < a.end <= 16, "specdec takes shard I K (I < K <= 16)")
        arms = os.environ.get("SPEC_ARMS", "specp1:12:3.0")
        need(re.fullmatch(SPECDEC_ARMS_RE, arms) is not None, f"SPEC_ARMS={arms!r}")
        need(len(set(arms.split(","))) == len(arms.split(",")), f"SPEC_ARMS={arms!r} repeats an arm")
        decisions = os.environ.get("SPEC_DECISIONS", "all")
        need(decisions in SPECDEC_DECISIONS, f"SPEC_DECISIONS={decisions!r} ({' | '.join(SPECDEC_DECISIONS)})")
        for k, v in (("ARM", a.arm), ("MODE", f"specdec-{a.mode}"), ("START", a.start), ("END", a.end),
                     ("ARMS_ARG", arms), ("RF", 0), ("DECISIONS", decisions), ("PLAN_TIMEOUT", f"{SPECDEC_TIMEOUT_MIN}m"),
                     ("PLAN_TIMEOUT_MIN", SPECDEC_TIMEOUT_MIN), ("WINDOW", f"s{a.start:02d}of{a.end:02d}"),
                     ("FLAVOR", FLAVOR), ("IMAGE", IMAGE), ("MINI_REVISION", MINI_REVISION)):  # fmt: skip
            print(f"{k}={shlex.quote(str(v))}")
        return
    if a.arm == SPECGATE_ARM:
        need(a.mode in SPECGATE_MODES, f"MODE={a.mode} (specgate takes {' | '.join(SPECGATE_MODES)})")
        need(a.start is None and a.end is None, "specgate takes no window: smoke = 4 cal items, full = all 180")
        n = SPECGATE_MODES[a.mode]
        for k, v in (("ARM", a.arm), ("MODE", f"specgate-{a.mode}"), ("START", 0), ("END", n),
                     ("ARMS_ARG", "stock3,p2,p1"), ("RF", 0), ("PLAN_TIMEOUT", f"{SPECGATE_TIMEOUT_MIN}m"),
                     ("PLAN_TIMEOUT_MIN", SPECGATE_TIMEOUT_MIN), ("WINDOW", f"w000-{n:03d}"), ("FLAVOR", FLAVOR),
                     ("IMAGE", IMAGE), ("MINI_REVISION", MINI_REVISION)):  # fmt: skip
            print(f"{k}={shlex.quote(str(v))}")
        return
    need(a.arm in ARMS, f"ARM={a.arm} ({' | '.join(ARMS)} | {SPECGATE_ARM})")
    if a.mode == "pilot":
        need(a.start is None and a.end is None, "pilot takes no window: it runs rows [0,4)")
        start, end = 0, PILOT_N
    elif a.mode == "full":
        need((a.start is None) == (a.end is None), "full takes both START and END, or neither (all 300)")
        start, end = (0, TEST_N) if a.start is None else (a.start, a.end)
    else:
        raise Refused(f"MODE={a.mode} (pilot | full)")
    check_window(start, end)
    p = plan(a.arm, start, end)
    for k, v in (("ARM", a.arm), ("MODE", a.mode), ("START", start), ("END", end), ("ARMS_ARG", ARMS[a.arm]["arms"]),
                 ("RF", int(ARMS[a.arm]["router_features"])), ("PLAN_TIMEOUT", p["timeout"]),
                 ("PLAN_TIMEOUT_MIN", p["timeout_min"]), ("WINDOW", window_dir(start, end)),
                 ("FLAVOR", FLAVOR), ("IMAGE", IMAGE), ("MINI_REVISION", MINI_REVISION)):  # fmt: skip
        print(f"{k}={shlex.quote(str(v))}")


def cmd_state(a) -> None:
    """launch.sh: the upload's state file, validated, as shell assignments."""
    s = json.loads(Path(a.state).read_text())
    need(REPO_RE.fullmatch(s.get("inputs_repo", "")) is not None, "state: inputs_repo")
    need(HEX40.fullmatch(s.get("inputs_revision", "")) is not None, "state: inputs_revision is not a 40-hex commit")
    need(HEX40.fullmatch(s.get("tree_commit", "")) is not None, "state: tree_commit is not a 40-hex commit")
    need(HEX64.fullmatch(s.get("tree_sha256", "")) is not None, "state: tree_sha256")
    files = s.get("files", {})
    if a.kind in (SPECGATE_ARM, SPECDEC_ARM):
        for path, sha in (specdec_pins() if a.kind == SPECDEC_ARM else specgate_pins()).items():
            need(files.get(path) == sha, f"state: the uploaded {path} is not the pinned one")
    else:
        for f, sha in ADAPTER_FILES.items():
            need(files.get(f"{ADAPTER_DIR_IN_REPO}/{f}") == sha, f"state: the uploaded {f} is not the pinned one")
        need(files.get(TEST_IN_REPO) == TEST_SHA256, f"state: the uploaded {TEST_NAME} is not the pinned one")
    for k in ("inputs_repo", "inputs_revision", "tree_commit", "tree_sha256"):
        print(f"{k.upper()}={shlex.quote(s[k])}")


# --- in the job
def cmd_fetch_inputs(a) -> None:
    """Download the adapter and the test file from the private inputs repo at the pinned revision, check them against
    the Hub's digests and the pins; writes inputs.json (digests only)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    need(HEX40.fullmatch(a.revision) is not None, "INPUTS_REV must be a 40-hex commit")
    api = _api()
    check_private([f"dataset:{a.repo}"], api)
    if a.kind == SPECDEC_ARM:  # specgate's inputs + the cal item rows; never the sealed test
        paths = sorted(specdec_pins())
    elif a.kind == SPECGATE_ARM:  # both adapters and the cal records; never the sealed test
        paths = sorted(specgate_pins())
    else:
        paths = [f"{ADAPTER_DIR_IN_REPO}/{f}" for f in ADAPTER_FILES] + [TEST_IN_REPO]
    snapshot_download(a.repo, repo_type="dataset", revision=a.revision, local_dir=a.out, allow_patterns=paths)
    remote = remote_digests(a.repo, a.revision, "dataset", api)
    shas = verify_against_remote(a.out, remote, paths)
    check_adapter_dir(Path(a.out) / ADAPTER_DIR_IN_REPO)
    if a.kind in (SPECGATE_ARM, SPECDEC_ARM):
        check_p1_dir(Path(a.out) / P1_DIR_IN_REPO)
        check_cal_file(Path(a.out) / CAL_IN_REPO)
        if a.kind == SPECDEC_ARM:
            check_file(Path(a.out) / CALDATA_IN_REPO, CALDATA_SHA256, CALDATA_NAME)
            check_calb_file(Path(a.out) / CALB_IN_REPO)
    else:
        check_test_file(Path(a.out) / TEST_IN_REPO)
    rec = {"inputs_repo": a.repo, "inputs_revision": a.revision, "files": shas}
    Path(a.record).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"inputs verified at {a.repo}@{a.revision}: {len(shas)} files")


def cmd_fetch_model(a) -> None:
    """Download Mini at the pinned revision into HF_HOME and check EVERY file of the snapshot against the Hub's digest
    at that revision; writes model.json (path, revision, per-file sha256)."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    need(a.revision == MINI_REVISION, f"INKLING_REV={a.revision} is not the project's Mini {MINI_REVISION}")
    t0 = time.time()
    path = snapshot_download(MINI_REPO, revision=a.revision)
    t1 = time.time()
    remote = remote_digests(MINI_REPO, a.revision, "model")
    shas = verify_against_remote(path, remote, workers=16)
    need(Path(path).name == a.revision, f"snapshot dir {path} is not named by the pinned revision")
    rec = {"repo": MINI_REPO, "revision": a.revision, "path": path, "files": shas,
           "download_s": round(t1 - t0, 1), "verify_s": round(time.time() - t1, 1)}  # fmt: skip
    Path(a.record).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"Mini {a.revision}: {len(shas)} files verified against the Hub ({rec['download_s']}s download, "
          f"{rec['verify_s']}s verify)")  # fmt: skip


def cmd_records_progress(a) -> None:
    """Count-only progress of a journal (never a verdict): complete records and the time per record."""
    n, secs = 0, []
    p = Path(a.records)
    if p.is_file():
        for line in p.read_bytes().split(b"\n"):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            n += 1
            if isinstance(r.get("total_sec"), (int, float)):
                secs.append(float(r["total_sec"]))
    out = {"records": n, "expected": a.expected}
    if secs:
        s = sorted(secs)
        out.update(mean_sec=round(sum(s) / len(s), 1), p95_sec=round(s[min(len(s) - 1, int(0.95 * len(s)))], 1),
                   total_decode_s=round(sum(s), 1))  # fmt: skip
    print(json.dumps(out, sort_keys=True))


def cmd_write_manifest(a) -> None:
    """outputs.json: sha256 of every file under DEST except the manifest itself and the lease."""
    root = Path(a.root)
    m = manifest(root, skip=("outputs.json", "lease.json"))
    (root / "outputs.json").write_text(json.dumps({"files": m}, indent=1, sort_keys=True) + "\n")
    print(f"outputs.json: {len(m)} files")


def cmd_compare_dirs(a) -> None:
    """Every file of SRC is in DST with the same bytes (the bucket copy is the job's output)."""
    src = manifest(a.src)
    bad = verify_manifest(a.dst, src)
    need(not bad, f"the copy in {a.dst} differs from {a.src}: {bad[:5]}")
    print(f"copy verified: {len(src)} files")


# --- on the participant's machine, after fetch
def load_records(path: Path) -> list[dict]:
    out = []
    for i, line in enumerate(path.read_bytes().split(b"\n")):
        if line.strip():
            try:
                out.append(json.loads(line))
            except ValueError:
                raise Refused(f"{path}: line {i + 1} is not JSON (a torn journal: resume the window)") from None
    return out


def verify_window(wdir: Path) -> dict:
    """A fetched window: outputs.json matches the local files; status.json read."""
    mpath = wdir / "outputs.json"
    need(mpath.is_file(), f"{wdir}: no outputs.json (the job never finished a sync: resume the window)")
    want = json.loads(mpath.read_text())["files"]
    bad = verify_manifest(wdir, want)
    need(not bad, f"{wdir}: {len(bad)} file(s) differ from outputs.json: {bad[:5]}")
    status = json.loads((wdir / "status.json").read_text()) if (wdir / "status.json").is_file() else {}
    return {"files": len(want), "status": status}


def merge_run(run_dir: Path, test_file: str | None = None, n: int | None = None) -> dict:
    """Verify every window of every arm under ``run_dir`` and merge each arm's windows into
    ``merged/<arm>.records.jsonl`` (window order, journal order within). Refuses overlapping windows and repeated
    (arm, id); reports gaps. With ``test_file`` (the pinned sealed file), each arm's ids must be exactly the ids of its
    covered rows, in order. Returns the report (also written to merged/merge.json)."""
    run_dir = Path(run_dir)
    need(run_dir.is_dir(), f"{run_dir} does not exist (fetch first)")
    ids = None
    if test_file:
        check_test_file(test_file)
        ids = read_ids(test_file)
    report: dict = {"run": run_dir.name, "arms": {}, "complete": True}
    out_dir = run_dir / "merged"
    out_dir.mkdir(exist_ok=True)
    arms = sorted(d.name for d in run_dir.iterdir() if d.is_dir() and d.name in ARMS)
    need(bool(arms), f"{run_dir}: no arm directories ({' | '.join(ARMS)})")
    for arm in arms:
        wins = []
        for d in sorted((run_dir / arm).iterdir()):
            w = parse_window_dir(d.name) if d.is_dir() else None
            if w:
                wins.append((w, d))
        wins.sort()
        for (a0, a1), (b0, b1) in zip([w for w, _ in wins], [w for w, _ in wins][1:]):
            need(a1 <= b0, f"{arm}: windows [{a0},{a1}) and [{b0},{b1}) overlap")
        merged, seen, wrep, covered, modes = [], set(), [], [], set()
        harness_arm = ARMS[arm]["arms"]
        for (s, e), d in wins:
            v = verify_window(d)
            modes.add(v["status"].get("mode"))
            recs = load_records(d / "eval" / "records.jsonl") if (d / "eval" / "records.jsonl").is_file() else []
            recs = [r for r in recs if r.get("arm") == harness_arm]
            for r in recs:
                need((r["arm"], r["id"]) not in seen, f"{arm}: repeated record for id {r['id']}")
                seen.add((r["arm"], r["id"]))
            if ids is not None:
                want = ids[s:e]
                got = [r["id"] for r in recs]
                need(got == want[: len(got)], f"{arm} {d.name}: record ids are not the window's rows in order")
            complete = len(recs) == e - s and v["status"].get("eval_exit") == 0
            rf = d / "router_features" / "router_features.npz"
            entry = {"window": [s, e], "records": len(recs), "complete": complete, "files": v["files"],
                     "eval_exit": v["status"].get("eval_exit"), "attempt": v["status"].get("attempt"),
                     "timing": v["status"].get("timing")}  # fmt: skip
            if ARMS[arm]["router_features"]:
                entry["router_features"] = (rf.relative_to(run_dir).as_posix() if rf.is_file() else None)
                entry["router_features_sha256"] = sha256_file(rf) if rf.is_file() else None
                complete = complete and rf.is_file()
                entry["complete"] = complete
            wrep.append(entry)
            merged.extend(recs)
            covered.append((s, e))
        total = n if n is not None else (PILOT_N if modes == {"pilot"} else TEST_N)
        gaps, at = [], 0
        for s, e in covered:
            if s > at:
                gaps.append([at, s])
            at = max(at, e)
        if at < total:
            gaps.append([at, total])
        out = out_dir / f"{arm}.records.jsonl"
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in merged))
        arm_complete = not gaps and all(w["complete"] for w in wrep)
        report["arms"][arm] = {"harness_arm": harness_arm, "windows": wrep, "records": len(merged), "rows": total,
                               "gaps": gaps, "complete": arm_complete, "merged": out.relative_to(run_dir).as_posix(),
                               "merged_sha256": sha256_file(out)}  # fmt: skip
        report["complete"] = report["complete"] and arm_complete
    report["ids_checked_against"] = TEST_SHA256 if ids is not None else None
    (out_dir / "merge.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    return report


def verify_specgate_run(run_dir: Path) -> dict:
    """A fetched specgate run: every window matches its outputs.json; report status and the gate's summary (rates
    and counts only)."""
    run_dir = Path(run_dir)
    base = run_dir / SPECGATE_ARM
    need(base.is_dir(), f"{run_dir}: no {SPECGATE_ARM}/ directory (fetch first)")
    rep = {"run": run_dir.name, "windows": {}, "complete": True}
    wins = sorted(d for d in base.iterdir() if d.is_dir() and parse_window_dir(d.name))
    need(bool(wins), f"{base}: no window directory")
    for d in wins:
        v = verify_window(d)
        st = v["status"]
        out = d / "specgate"
        have = {f: (out / f).is_file() for f in ("teacher_forced.npz", "timings.json", "summary.json")}
        ok = st.get("eval_exit") == 0 and all(have.values())
        w = {"files": v["files"], "exit": st.get("eval_exit"), "outputs": have, "complete": ok,
             "timing": st.get("timing")}  # fmt: skip
        if have["summary.json"]:
            s = json.loads((out / "summary.json").read_text())
            tf = s.get("teacher_forcing") or {}
            w["items"] = tf.get("items")
            w["agree"] = {c: v2.get("agree") for c, v2 in (tf.get("configs") or {}).items()}
        rep["windows"][d.name] = w
        rep["complete"] = rep["complete"] and ok
    return rep


def verify_specdec_run(run_dir: Path) -> dict:
    """A fetched specdec run: every shard sIIofKK matches its outputs.json; report each shard's exit code, its
    journal's complete pairs and fingerprint (arms, mode, N); the shards must form one run (same K, same fingerprint
    except shard / selected ids). Counts only (pairs hold token ids, never text)."""
    run_dir = Path(run_dir)
    base = run_dir / SPECDEC_ARM
    need(base.is_dir(), f"{run_dir}: no {SPECDEC_ARM}/ directory (fetch first)")
    rep: dict = {"run": run_dir.name, "shards": {}, "complete": True}
    wins = sorted(d for d in base.iterdir() if d.is_dir() and re.fullmatch(r"s\d{2}of\d{2}", d.name))
    need(bool(wins), f"{base}: no shard directory")
    ks = {d.name[-2:] for d in wins}
    need(len(ks) == 1, f"{base}: shards of different K {sorted(ks)}")
    k = int(ks.pop())
    keys = ("mode", "ids_sha256", "arms", "n", "code_commit", "max_new_tokens", "arm_caps", "effort", "decisions",
            "spec_protocol")  # fmt: skip
    fps = []
    for d in wins:
        v = verify_window(d)
        out = d / SPECDEC_ARM
        fp = json.loads((out / "fingerprint.json").read_text()) if (out / "fingerprint.json").is_file() else {}
        fps.append({x: fp.get(x) for x in keys})
        pairs = (out / "pairs.jsonl").read_text().splitlines() if (out / "pairs.jsonl").is_file() else []
        summ = json.loads((out / "summary.json").read_text()) if (out / "summary.json").is_file() else {}
        ok = v["status"].get("eval_exit") == 0 and bool(summ.get("complete"))
        rep["shards"][d.name] = {"files": v["files"], "exit": v["status"].get("eval_exit"), "pairs": len(pairs),
                                 "selected": len(fp.get("selected_ids") or []), "complete": ok,
                                 "timing": v["status"].get("timing")}  # fmt: skip
        rep["complete"] = rep["complete"] and ok
    need(all(f == fps[0] for f in fps), "the shards are not one run (their fingerprints differ)")
    rep["fingerprint"] = fps[0]
    rep["shards_expected"] = k
    rep["complete"] = rep["complete"] and len(wins) == k
    return rep


def cmd_verify_specdec(a) -> None:
    rep = verify_specdec_run(Path(a.run_dir))
    print(json.dumps(rep, indent=1, sort_keys=True))
    if not rep["complete"]:
        print("INCOMPLETE: relaunch the incomplete shards with the same RUN_ID (they resume), then fetch again")
        sys.exit(3)


def cmd_verify_specgate(a) -> None:
    rep = verify_specgate_run(Path(a.run_dir))
    print(json.dumps(rep, indent=1, sort_keys=True))
    if not rep["complete"]:
        print("INCOMPLETE: see the windows' exit codes and outputs above")
        sys.exit(3)


def cmd_merge(a) -> None:
    rep = merge_run(Path(a.run_dir), a.test_file, a.n)
    for arm, r in rep["arms"].items():
        print(f"{arm}: {r['records']}/{r['rows']} records in {len(r['windows'])} window(s), gaps {r['gaps']}, "
              f"complete={r['complete']} -> {r['merged']}")  # fmt: skip
    if not rep["complete"]:
        print("INCOMPLETE: relaunch the incomplete windows with the same RUN_ID to resume, then fetch again")
        sys.exit(3)


def usage(run_dir: Path, price_per_h: float, windows_per_arm: int = 3) -> dict:
    """What a fetched run actually used, from every attempt the jobs recorded (attempts.jsonl: the job's own wall time
    from its start to its final sync; scheduling and image pull are not in it, see COST.md), and a projection of the
    full 300 rows from the measured setup and seconds per item."""
    run_dir = Path(run_dir)
    out: dict = {"run": run_dir.name, "price_per_h": price_per_h, "arms": {}}
    total_h = 0.0
    for arm in sorted(d.name for d in run_dir.iterdir() if d.is_dir() and d.name in ARMS):
        atts = []
        for f in sorted((run_dir / arm).glob("w*/attempts.jsonl")):
            atts += [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        secs = []
        for f in sorted((run_dir / arm).glob("w*/eval/records.jsonl")):
            secs += [r["total_sec"] for r in load_records(f) if isinstance(r.get("total_sec"), (int, float))]
        wall_h = sum((a.get("timing") or {}).get("wall_s") or 0 for a in atts) / 3600
        setup = [(a.get("timing") or {}).get("setup_s") for a in atts]
        setup = [x for x in setup if isinstance(x, (int, float))]
        a_rep = {"attempts": len(atts), "wall_h": round(wall_h, 3), "cost": round(wall_h * price_per_h, 2),
                 "items": len(secs)}  # fmt: skip
        if secs and setup:
            mean, su = sum(secs) / len(secs), sum(setup) / len(setup)
            proj_h = (windows_per_arm * su + TEST_N * mean) / 3600
            a_rep.update(mean_sec_per_item=round(mean, 1), mean_setup_s=round(su), projected_300_h=round(proj_h, 2),
                         projected_300_cost=round(proj_h * price_per_h, 2))  # fmt: skip
        out["arms"][arm] = a_rep
        total_h += wall_h
    out["wall_h"], out["cost"] = round(total_h, 3), round(total_h * price_per_h, 2)
    return out


def cmd_usage(a) -> None:
    print(json.dumps(usage(Path(a.run_dir), a.price, a.windows), indent=1, sort_keys=True))


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("check-local")
    s.add_argument("--adapter_dir", required=True)
    s.add_argument("--test_file", required=True)
    s.set_defaults(f=cmd_check_local)
    s = sub.add_parser("check-local-specgate")
    s.add_argument("--adapter_dir", required=True)
    s.add_argument("--p1_dir", required=True)
    s.add_argument("--cal_file", required=True)
    s.set_defaults(f=cmd_check_local_specgate)
    s = sub.add_parser("check-local-specdec")
    for k in ("adapter_dir", "p1_dir", "cal_file", "cal_data", "ids_file"):
        s.add_argument(f"--{k}", required=True)
    s.set_defaults(f=cmd_check_local_specdec)
    s = sub.add_parser("check-private")
    s.add_argument("targets", nargs="+", help="dataset:<owner>/<name> | bucket:<owner>/<name>")
    s.set_defaults(f=cmd_check_private)
    s = sub.add_parser("verify-upload")
    for k in ("repo", "stage", "tree_commit", "state"):
        s.add_argument(f"--{k}", required=True)
    s.set_defaults(f=cmd_verify_upload)
    s = sub.add_parser("plan")
    s.add_argument("arm")
    s.add_argument("start", type=int)
    s.add_argument("end", type=int)
    s.add_argument("--json", action="store_true")
    s.set_defaults(f=cmd_plan)
    s = sub.add_parser("windows")
    s.add_argument("n", type=int)
    s.add_argument("k", type=int)
    s.set_defaults(f=cmd_windows)
    s = sub.add_parser("launch-args")
    s.add_argument("arm")
    s.add_argument("mode")
    s.add_argument("start", type=int, nargs="?")
    s.add_argument("end", type=int, nargs="?")
    s.set_defaults(f=cmd_launch_args)
    s = sub.add_parser("state")
    s.add_argument("state")
    s.add_argument("--kind", default="eval", choices=["eval", SPECGATE_ARM, SPECDEC_ARM])
    s.set_defaults(f=cmd_state)
    s = sub.add_parser("fetch-inputs")
    for k in ("repo", "revision", "out", "record"):
        s.add_argument(f"--{k}", required=True)
    s.add_argument("--kind", default="eval", choices=["eval", SPECGATE_ARM, SPECDEC_ARM])
    s.set_defaults(f=cmd_fetch_inputs)
    s = sub.add_parser("fetch-model")
    s.add_argument("--revision", required=True)
    s.add_argument("--record", required=True)
    s.set_defaults(f=cmd_fetch_model)
    s = sub.add_parser("records-progress")
    s.add_argument("records")
    s.add_argument("--expected", type=int, default=0)
    s.set_defaults(f=cmd_records_progress)
    s = sub.add_parser("write-manifest")
    s.add_argument("root")
    s.set_defaults(f=cmd_write_manifest)
    s = sub.add_parser("compare-dirs")
    s.add_argument("src")
    s.add_argument("dst")
    s.set_defaults(f=cmd_compare_dirs)
    s = sub.add_parser("merge")
    s.add_argument("run_dir")
    s.add_argument("--test_file", default=None, help="the pinned sealed file: check ids per window (counts only)")
    s.add_argument("--n", type=int, default=None, help="rows the arms must cover (default 300; 4 for a pilot run)")
    s.set_defaults(f=cmd_merge)
    s = sub.add_parser("verify-specgate")
    s.add_argument("run_dir")
    s.set_defaults(f=cmd_verify_specgate)
    s = sub.add_parser("verify-specdec")
    s.add_argument("run_dir")
    s.set_defaults(f=cmd_verify_specdec)
    s = sub.add_parser("usage")
    s.add_argument("run_dir")
    s.add_argument("--price", type=float, default=5.0, help="USD per H200 hour (`hf jobs hardware`)")
    s.add_argument("--windows", type=int, default=3, help="windows per arm in the projected full run")
    s.set_defaults(f=cmd_usage)
    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
