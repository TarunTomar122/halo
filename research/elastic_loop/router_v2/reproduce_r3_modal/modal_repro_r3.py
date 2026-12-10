"""REPEATS=3 run of the published reproduce.sh (branch inkling-selfspec) on ONE Modal H200.

Code: `git archive <rev>` of the whole tree (as a judge's clean checkout), sent as a call argument.
Mini: read from the `halo-models` Volume cache at the pinned revision (HF_HOME there, so reproduce.sh's
snapshot_download finds it and downloads nothing); only the public p1 adapter (62 MB) downloads. No token is sent.
OUT is on Volume `halo-repro-r3-out` under <run>/, committed every 60 s, so each repeat's summary.json persists as it
finishes. Hard cap: timeout = budget / rate - STARTUP_S; the launcher kills reproduce.sh 60 s before it. No watchdog.
"""

from __future__ import annotations

import gzip
import io
import json
import os
import re
import subprocess
import tarfile
import threading
import time
from pathlib import Path

import modal

IMAGE = ("public.ecr.aws/whitecircle/halo:hopper-1.3.0"
         "@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5")
MINI_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
GPU, CPUS, MEM_GIB = "H200", 4, 96
RATE_GPU, RATE_CPU, RATE_MEM = 0.001386, 0.0000131, 0.00000222
RATE_PER_S = RATE_GPU + CPUS * RATE_CPU + MEM_GIB * RATE_MEM  # $5.95/h
STARTUP_S = 180
TASK_CAP_USD = 2.40
LEDGER = Path.home() / ".cache/halo/repro_r3_modal_spend.json"
WORKTREE = Path(__file__).resolve().parents[4]  # repository root (git archive source)
CODE, MODELS, OUT = "/code", "/models", "/out"

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env({
        "HF_HOME": f"{MODELS}/hf",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    })
)
app = modal.App("halo-repro-r3")
models = modal.Volume.from_name("halo-models")
out_vol = modal.Volume.from_name("halo-repro-r3-out", create_if_missing=True)


def timeout_for(budget_usd: float) -> int:
    return int(budget_usd / RATE_PER_S - STARTUP_S)


@app.function(image=image, gpu=GPU, cpu=(CPUS, CPUS), memory=(MEM_GIB * 1024, MEM_GIB * 1024), timeout=3600,
              single_use_containers=True, volumes={MODELS: models, OUT: out_vol})
def run_repro(run: str, archive_gz: bytes, revision: str, budget_usd: float, repeats: int) -> dict:
    t0 = time.time()
    deadline = t0 + timeout_for(budget_usd)
    run_dir = Path(OUT) / run
    out_vol.reload()
    run_dir.mkdir(parents=True, exist_ok=False)  # a replayed input stops here
    (run_dir / "CODE_COMMIT").write_text(revision + "\n")
    out_vol.commit()
    code = Path(CODE)
    code.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(gzip.decompress(archive_gz))) as bundle:
        bundle.extractall(code, filter="data")
    snap = Path(MODELS) / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / MINI_REV
    if not (snap / "model-00001-of-00001.safetensors").exists():
        raise SystemExit("FAILED: Mini is not cached on halo-models")
    cost = {"run": run, "revision": revision, "budget_usd": budget_usd, "rate_usd_per_s": RATE_PER_S,
            "timeout_s": timeout_for(budget_usd), "repeats": repeats}

    def write_cost(final=False, rc=None):
        el = time.time() - t0
        cost.update(elapsed_s=round(el, 1), est_usd=round((el + STARTUP_S) * RATE_PER_S, 3), final=final, exit=rc)
        (run_dir / "cost.json").write_text(json.dumps(cost, indent=1) + "\n")

    stop = threading.Event()

    def committer():
        while not stop.wait(60):
            write_cost()
            try:
                out_vol.commit()
            except Exception as exc:  # noqa: BLE001
                print(f"volume commit failed: {exc}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
    env.update(REPEATS=str(repeats), OUT=str(run_dir / "out"), HF_HOME=f"{MODELS}/hf", CUDA_VISIBLE_DEVICES="0")
    log_path = run_dir / "reproduce.log"
    with open(log_path, "w", buffering=1) as log:
        subprocess.run(["nvidia-smi", "-L"], stdout=log, stderr=subprocess.STDOUT, check=False)
        proc = subprocess.Popen(["bash", "research/elastic_loop/router_v2/reproduce.sh"], cwd=code, env=env,
                                stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(10)
            if time.time() > deadline - 60:
                print("deadline: killing reproduce.sh before the function timeout", file=log, flush=True)
                proc.kill()
                proc.wait()
        rc = proc.returncode
    stop.set()
    write_cost(final=True, rc=rc)
    out_vol.commit()
    summaries = sorted(str(p.relative_to(run_dir)) for p in run_dir.glob("out/run-*/summary.json"))
    return {"exit": rc, "cost": cost, "summaries": summaries,
            "log_tail": log_path.read_text().splitlines()[-40:]}


@app.local_entrypoint()
def main(run: str, budget_usd: float = 2.40, repeats: int = 3, revision: str = "HEAD"):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        raise ValueError("invalid run id")
    entries = json.loads(LEDGER.read_text()) if LEDGER.exists() else []
    spent = sum(e["est_usd"] if e.get("reconciled") else e["budget_usd"] for e in entries)
    if spent + budget_usd > TASK_CAP_USD + 1e-9:
        raise ValueError(f"spent ${spent:.2f} + budget ${budget_usd} exceeds the cap ${TASK_CAP_USD}")
    rev = subprocess.check_output(["git", "-C", str(WORKTREE), "rev-parse", revision], text=True).strip()
    archive = gzip.compress(subprocess.check_output(["git", "-C", str(WORKTREE), "archive", rev]))
    print(f"run {run}: {rev[:8]}, REPEATS={repeats}, budget ${budget_usd} -> timeout {timeout_for(budget_usd)} s "
          f"at ${RATE_PER_S * 3600:.2f}/h; archive {len(archive) / 1e6:.1f} MB gz", flush=True)
    t = time.time()
    entry = {"run": run, "revision": rev, "repeats": repeats, "budget_usd": budget_usd, "reserved_at": t}
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    LEDGER.write_text(json.dumps([*entries, entry], indent=1) + "\n")
    fn = run_repro.with_options(timeout=timeout_for(budget_usd), retries=0)
    try:
        res = fn.remote(run, archive, rev, budget_usd, repeats)
    except Exception as exc:  # timeout or crash: the whole budget stays reserved in the ledger
        print(f"call failed: {exc!r}")
        raise
    res["client_wall_s"] = round(time.time() - t, 1)
    entry.update(reconciled=True, est_usd=round(min(budget_usd, max(res["cost"]["est_usd"],
                                                                     res["client_wall_s"] * RATE_PER_S)), 3))
    LEDGER.write_text(json.dumps([*entries, entry], indent=1) + "\n")
    print(f"ledger: this call ${entry['est_usd']}")
    print("\n".join(res.pop("log_tail")))
    print(json.dumps(res, indent=1))
