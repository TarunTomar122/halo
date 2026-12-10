"""KV-bridge distillation (examples/distillation/inkling2/mini-kv-bridge.yaml) on ONE Modal H200.

The code is ``git archive`` of a committed revision (default HEAD), the data the files of
``scripts/before_training/prepare_kv_bridge_data.py`` (train, held-out 64, manifest); both go to the container as
call arguments. Mini (public, not gated: no token is sent anywhere) is read offline from the ``halo-models`` Volume at
the pinned revision. Outputs go to the Volume ``halo-kv-bridge-out`` under ``<run>/``: ``train/checkpoint-*/`` (the bridge
alone), ``trainer_state.json`` of each checkpoint, ``train.log``, ``recipe.yaml``, ``cost.json``.

Spend control: ``--budget_usd`` is a hard cap for this call. The function's timeout is derived from it at the listed
rates (H200 + CPU + memory, limits equal to requests) minus a reserved container start, set per call
(``with_options(timeout=..., retries=0)``). A local ledger (``~/.cache/halo/kv_bridge_modal_spend.json``) reserves each
call's whole budget before dispatch and reconciles it to the estimate after; ledger total (or ``--spent_usd``, the
larger) + ``--budget_usd`` must stay within the task cap of $8. A replayed input stops at once (the run directory
already exists on the volume). The trainer stops with a checkpoint save at ``HALO_STOP_AT_UNIX`` = timeout minus a save
margin (wall clock, so a slow load is counted); the launcher kills it 90 s before the timeout and when its log is silent
for ``--stall_min``. ``cost.json`` holds the billed-seconds estimate.

    # smoke: 2 steps, seq <= 1024, eval + save at step 2 (~10-15 min)
    PYTHONPATH=. modal run research/elastic_loop/loopthink/modal_kv_bridge.py --data DATA_DIR --run smoke1 \\
        --steps 2 --budget_usd 2.0
    # full (the ledger holds the smoke's spend)
    PYTHONPATH=. modal run research/elastic_loop/loopthink/modal_kv_bridge.py --data DATA_DIR --run full1 \\
        --steps 200 --budget_usd 6.0
    modal volume get halo-kv-bridge-out full1 LOCAL_DIR

v2 (continuation of a saved bridge; its own ledger and cap; steps and eval/save cadence from the config):
    PYTHONPATH=. modal run research/elastic_loop/loopthink/modal_kv_bridge.py --data DATA_DIR --run v2-SHA \
        --config examples/distillation/inkling2/mini-kv-bridge-v2.yaml --init_from V1_CHECKPOINT_DIR \
        --ledger ~/.cache/halo/kv_bridge_v2_modal_spend.json --task-cap-usd 6.8 --steps 0 --budget-usd 6.5
(Modal's CLI takes the entrypoint's options with hyphens: --init-from, --task-cap-usd, --budget-usd, --stall-min. A
budget below the cap leaves room for a container start slower than the reserved STARTUP_S.)

``--init_from`` sends the bridge files (``kv_bridge.safetensors`` + ``kv_bridge_config.json``) as call arguments; the
container checks their sha256 against the client's and points the recipe's ``init_bridge_from`` at its copy.
``--steps 0`` keeps the config's ``max_steps`` / ``save_steps`` / ``eval_steps`` / ``warmup_steps``.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import modal

IMAGE = ("public.ecr.aws/whitecircle/halo:hopper-1.3.0"
         "@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5")  # fmt: skip
MINI_REPO, MINI_REV = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
GPU, CPUS, MEM_GIB = "H200", 4, 96
# Modal list prices (USD per second): H200, per physical core, per GiB of memory. CPU and memory are requested with
# equal limits, so these quantities are what is billed.
RATE_GPU, RATE_CPU, RATE_MEM = 0.001386, 0.0000131, 0.00000222
RATE_PER_S = RATE_GPU + CPUS * RATE_CPU + MEM_GIB * RATE_MEM
STARTUP_S = 180  # billed container start (image load) before the function body runs, reserved from each budget
MAX_TIMEOUT_S = 2 * 3600  # never longer than 2 h, whatever the budget
TASK_CAP_USD = 8.0  # v1's cap (default ledger); a later task passes its own --ledger and --task_cap_usd
LOAD_ALLOWANCE_S = 8 * 60  # Mini load + label check before train begins (minimum timeout only: the stop is wall clock)
SAVE_MARGIN_S = 6 * 60  # after the trainer's stop time: the step in flight, a save, eval and the volume commit
LEDGER = Path.home() / ".cache/halo/kv_bridge_modal_spend.json"  # this task's reservations and estimated spend
CODE, MODELS, OUT = "/code", "/models", "/out"
ARCHIVE_PATHS = ["halo", "scripts", "examples", "competition", "research/elastic_loop/loopthink", "pyproject.toml"]
DATA_FILES = ("kv_bridge_train.jsonl", "kv_bridge_heldout64.jsonl", "manifest.json")
INIT_FILES = ("kv_bridge.safetensors", "kv_bridge_config.json")
INIT_DIR = "/tmp/kv_bridge_init"
DEFAULT_CONFIG = "examples/distillation/inkling2/mini-kv-bridge.yaml"

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "HF_HOME": f"{MODELS}/hf",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONDONTWRITEBYTECODE": "1",
            "WANDB_MODE": "disabled",
        }
    )  # fmt: skip
)
app = modal.App("halo-kv-bridge")
models = modal.Volume.from_name("halo-models")
out_vol = modal.Volume.from_name("halo-kv-bridge-out", create_if_missing=True)


def timeout_for(budget_usd: float) -> int:
    return int(min(MAX_TIMEOUT_S, budget_usd / RATE_PER_S - STARTUP_S))


def ledger_total(entries: list[dict]) -> float:
    """Spend counted against the task cap: a reconciled call's estimate, an unreconciled call's whole budget."""
    return sum(e["est_usd"] if e.get("reconciled") else e["budget_usd"] for e in entries)


def recipe_text(base: str, run_dir: str, data_dir: str, steps: int, time_budget_s: int, smoke: bool,
                init_dir: str | None = None) -> str:
    """The recipe with the data paths, output_dir, steps, cadence and time budget of this run (line edits, so every
    other line, comments included, stays as committed). ``steps`` 0 keeps the recipe's own ``max_steps``,
    ``save_steps``, ``eval_steps`` and ``warmup_steps``. With ``init_dir`` the recipe's ``init_bridge_from`` line
    (required) points there; without it the recipe must have none."""
    repl = {
        "eval_dataset": f"{data_dir}/kv_bridge_heldout64.jsonl",
        "output_dir": run_dir,
        "time_budget_s": str(time_budget_s),
        "dataset_num_proc": "4",
    }
    if steps:
        every = 2 if smoke else 50
        repl.update(max_steps=str(steps), save_steps=str(every), eval_steps=str(every),
                    warmup_steps="0" if smoke else "10")  # fmt: skip
    has_init = any(line.startswith("init_bridge_from:") for line in base.splitlines())
    if has_init != (init_dir is not None):
        raise ValueError("recipe init_bridge_from and --init_from must be given together")
    if init_dir is not None:
        repl["init_bridge_from"] = init_dir
    lines, seen = [], set()
    it = iter(base.splitlines())
    for line in it:
        key = line.split(":", 1)[0].strip()
        if line.startswith("dataset:"):
            lines += ["dataset:", f"- {data_dir}/kv_bridge_train.jsonl"]
            seen.add("dataset")
            nxt = next(it)
            if not nxt.startswith("- "):
                raise ValueError("recipe: dataset: is not followed by one list item")
            continue
        if not line.startswith(" ") and key in repl:
            lines.append(f"{key}: {repl[key]}  # set by modal_kv_bridge.py")
            seen.add(key)
            continue
        lines.append(line)
    missing = ({"dataset"} | set(repl)) - seen
    if missing:
        raise ValueError(f"recipe lacks {sorted(missing)}")
    return "\n".join(lines) + "\n"


@app.function(image=image, gpu=GPU, cpu=(CPUS, CPUS), memory=(MEM_GIB * 1024, MEM_GIB * 1024), timeout=MAX_TIMEOUT_S,
              single_use_containers=True, volumes={MODELS: models, OUT: out_vol})  # fmt: skip
def train(
    run: str, archive: bytes, data: dict, revision: str, steps: int, budget_usd: float, stall_min: float,
    config: str = DEFAULT_CONFIG, init: dict | None = None, init_sha: str | None = None,
) -> dict:
    t0 = time.time()
    deadline = t0 + timeout_for(budget_usd)
    run_dir = Path(OUT) / run
    out_vol.reload()
    run_dir.mkdir(parents=True, exist_ok=False)  # a replayed input finds the first attempt's directory and stops here
    (run_dir / "STARTED").write_text(f"{t0}\n")
    out_vol.commit()
    ckpt_dir = run_dir / "train"  # the trainer's output_dir: empty at start (Halo's fresh-run guard)
    code, data_dir = Path(CODE), Path("/tmp/kv_bridge_data")
    code.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir()
    with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
        bundle.extractall(code, filter="data")
    for name, blob in data.items():
        (data_dir / name).write_bytes(blob)
    manifest = json.loads(data["manifest.json"])
    for name, key in (("kv_bridge_train.jsonl", "train"), ("kv_bridge_heldout64.jsonl", "heldout")):
        got = hashlib.sha256(data[name]).hexdigest()
        if got != manifest[key]["sha256"]:
            raise SystemExit(f"FAILED: {name} sha256 {got[:16]} is not the manifest's")
    init_dir = None
    if init:
        init_dir = Path(INIT_DIR)
        init_dir.mkdir()
        for name in INIT_FILES:
            (init_dir / name).write_bytes(init[name])
        got = hashlib.sha256(init["kv_bridge.safetensors"]).hexdigest()
        if got != init_sha:
            raise SystemExit(f"FAILED: init bridge sha256 {got[:16]} is not the client's {str(init_sha)[:16]}")
    snap = Path(MODELS) / "hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots" / MINI_REV
    if not (snap / "config.json").is_file():
        raise SystemExit(f"FAILED: Mini {MINI_REV} is not in the halo-models volume")
    smoke = 0 < steps <= 4
    train_budget = int(deadline - time.time() - SAVE_MARGIN_S)
    if train_budget < LOAD_ALLOWANCE_S + 120:
        raise SystemExit(f"FAILED: budget ${budget_usd} leaves {train_budget}s for load and training")
    recipe = recipe_text((code / config).read_text(), str(ckpt_dir), str(data_dir), steps, train_budget, smoke,
                         None if init_dir is None else str(init_dir))  # fmt: skip
    (run_dir / "recipe.yaml").write_text(recipe)
    (run_dir / "CODE_COMMIT").write_text(revision + "\n")
    (run_dir / "data_manifest.json").write_text(data["manifest.json"].decode())
    cost = {"run": run, "revision": revision, "steps": steps, "budget_usd": budget_usd, "rate_usd_per_s": RATE_PER_S,
            "gpu": GPU, "cpus": CPUS, "mem_gib": MEM_GIB, "timeout_s": timeout_for(budget_usd),
            "train_budget_s": train_budget, "config": config, "init_sha256": init_sha}  # fmt: skip

    def write_cost(final=False, rc=None):
        el = time.time() - t0
        cost.update(elapsed_s=round(el, 1), est_usd=round((el + STARTUP_S) * RATE_PER_S, 3), final=final, exit=rc)
        (run_dir / "cost.json").write_text(json.dumps(cost, indent=1) + "\n")

    stop = threading.Event()

    def committer():
        while not stop.wait(120):
            write_cost()
            try:
                out_vol.commit()
            except Exception as exc:  # noqa: BLE001
                print(f"volume commit failed: {exc}", flush=True)

    threading.Thread(target=committer, daemon=True).start()
    env = dict(os.environ, PYTHONPATH=str(code), CUDA_VISIBLE_DEVICES="0",
               HALO_STOP_AT_UNIX=str(int(deadline - SAVE_MARGIN_S)))  # fmt: skip
    log_path = run_dir / "train.log"
    rc = None
    with open(log_path, "w", buffering=1) as log:
        subprocess.run(["nvidia-smi", "-L"], stdout=log, stderr=subprocess.STDOUT, check=False)
        proc = subprocess.Popen(
            [sys.executable, "-u", "scripts/training/distillation/inkling2_kv_bridge.py", str(run_dir / "recipe.yaml")],
            cwd=code, env=env, stdout=log, stderr=subprocess.STDOUT,
        )  # fmt: skip
        last_size, last_change = 0, time.time()
        while proc.poll() is None:
            time.sleep(15)
            size = log_path.stat().st_size
            if size != last_size:
                last_size, last_change = size, time.time()
            if time.time() - last_change > stall_min * 60:
                print(f"watchdog: no log output for {stall_min} min, killing the trainer", file=log, flush=True)
                proc.kill()
            if time.time() > deadline - 90:
                print("deadline: killing the trainer before the function timeout", file=log, flush=True)
                proc.kill()
        rc = proc.returncode
    stop.set()
    states = sorted(ckpt_dir.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    history = json.loads(states[-1].read_text())["log_history"] if states else []
    curve = {
        "train": [{k: r[k] for k in ("step", "loss", "kl", "kv_nmse") if k in r} for r in history if "loss" in r],
        "eval": [{k: r[k] for k in ("step", "eval_loss", "eval_kl", "eval_kv_nmse") if k in r}
                 for r in history if "eval_kl" in r],
    }  # fmt: skip
    (run_dir / "curve.json").write_text(json.dumps(curve, indent=1) + "\n")
    final_step = int(re.search(r"^max_steps: (\d+)", recipe, re.M).group(1))
    cost["reached_max_steps"] = any(p.parent.name == f"checkpoint-{final_step}" for p in states) and any(
        e.get("step") == final_step for e in curve["eval"])
    write_cost(final=True, rc=rc)
    out_vol.commit()
    tail = log_path.read_text().splitlines()[-40:]
    return {"exit": rc, "cost": cost, "curve_eval": curve["eval"], "checkpoints": [p.parent.name for p in states],
            "log_tail": tail}  # fmt: skip


@app.local_entrypoint()
def main(data: str, run: str, steps: int = 200, budget_usd: float = 6.0, spent_usd: float = 0.0,
         revision: str = "HEAD", stall_min: float = 20.0, config: str = DEFAULT_CONFIG, init_from: str = "",
         ledger: str = "", task_cap_usd: float = TASK_CAP_USD):  # fmt: skip
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run):
        raise ValueError("invalid run id")
    if steps < 0:
        raise ValueError("steps must be >= 0 (0: the config's)")
    ledger_path = Path(ledger).expanduser() if ledger else LEDGER
    entries = json.loads(ledger_path.read_text()) if ledger_path.exists() else []
    spent = max(spent_usd, ledger_total(entries))
    if budget_usd <= 0 or spent + budget_usd > task_cap_usd:
        raise ValueError(f"spent ${spent:.2f} + budget ${budget_usd} exceeds the task cap ${task_cap_usd}")
    if timeout_for(budget_usd) < LOAD_ALLOWANCE_S + SAVE_MARGIN_S + 120:
        raise ValueError(f"budget ${budget_usd} is too small for a load, a step and a save")
    rev = subprocess.check_output(["git", "rev-parse", revision], text=True).strip()
    dirty = subprocess.run(["git", "diff", "--quiet", rev, "--", *ARCHIVE_PATHS], check=False).returncode
    if dirty:
        print(f"note: the working tree differs from {rev[:8]} under the archived paths; the archive is {rev[:8]}")
    archive = subprocess.check_output(["git", "archive", rev, *ARCHIVE_PATHS])
    blobs = {name: (Path(data) / name).read_bytes() for name in DATA_FILES}
    init, init_sha = None, None
    if init_from:
        init = {name: (Path(init_from) / name).read_bytes() for name in INIT_FILES}
        init_sha = hashlib.sha256(init["kv_bridge.safetensors"]).hexdigest()
    committed = subprocess.check_output(["git", "show", f"{rev}:{config}"], text=True)
    recipe_text(committed, "/out/x", "/tmp/d", steps, 3600, 0 < steps <= 4, INIT_DIR if init else None)  # dry check
    print(f"run {run}: {rev[:8]}, steps {steps}, budget ${budget_usd} -> timeout {timeout_for(budget_usd)} s at "
          f"${RATE_PER_S * 3600:.2f}/h; archive {len(archive) / 1e6:.1f} MB; config {config}; init "
          f"{init_sha[:16] if init_sha else 'none'}; ledger {ledger_path} cap ${task_cap_usd}")  # fmt: skip
    t = time.time()
    entry = {"run": run, "revision": rev, "steps": steps, "budget_usd": budget_usd, "reserved_at": t,
             "config": config, "init_sha256": init_sha}  # fmt: skip
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(json.dumps([*entries, entry], indent=1) + "\n")  # reserved before dispatch
    fn = train.with_options(timeout=timeout_for(budget_usd), retries=0)
    res = fn.remote(run, archive, blobs, rev, steps, budget_usd, stall_min, config, init, init_sha)
    res["client_wall_s"] = round(time.time() - t, 1)
    # reconcile: the larger of the container's estimate and the client's wall clock (which includes queue time)
    entry.update(reconciled=True, est_usd=round(max(res["cost"]["est_usd"], res["client_wall_s"] * RATE_PER_S), 3))
    ledger_path.write_text(json.dumps([*entries, entry], indent=1) + "\n")
    print(
        f"ledger: this call ${entry['est_usd']}, task total ${ledger_total([*entries, entry]):.2f} of ${task_cap_usd}"
    )
    tail = res.pop("log_tail")
    print("\n".join(tail))
    print(json.dumps(res, indent=1))
    if res["exit"]:
        raise SystemExit(res["exit"])
