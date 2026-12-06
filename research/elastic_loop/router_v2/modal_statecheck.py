"""Partition check of the cal-B v3 state_mismatch flags (PREREG_v3_calB.md, addendum) on ONE Modal H200: the hardware
class of the cal-B run (HF ``h200`` = 1x H200 141 GB). Serial stock Mini, router v2 and router v3 on the 2 flagged ids
(fresh-set mode), every divergence decision followed by the untimed partition check (``specdec_smoke.py
--partition_check all``), exactly as ``halo-el-statecheck.sbatch`` runs it on a Slurm-cluster 3g slice.

The code and inputs are a local STAGE directory baked into the image (``git archive`` of the commit + ``CODE_COMMIT`` +
``_inputs/{loop1_p1r64_v2_anneal, statecheck_ids.txt, cal_mixed_360.jsonl}``); the job checks the pins below. Mini
(public, not gated: no token) is downloaded at the pinned revision into a Modal Volume. Outputs (no item text) go to the
Volume ``halo-statecheck-out`` under ``<commit8>/``:

    STATECHECK_STAGE=DIR modal run --detach research/elastic_loop/router_v2/modal_statecheck.py
    modal volume get halo-statecheck-out <commit8> LOCAL_DIR
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import time
from pathlib import Path

import modal

IMAGE = ("public.ecr.aws/whitecircle/halo:hopper-1.3.0"
         "@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5")  # fmt: skip
MINI_REPO, MINI_REV = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINS = {  # sha256 of the staged inputs
    "_inputs/cal_mixed_360.jsonl": "6d6f1b1fe01496b4252acff6dcd1c7021ce5e3e374448cd31696d1492a5596c0",
    "_inputs/statecheck_ids.txt": "9854f22e9a942ec067103bc823708b694c4ed62f06979606ab5a1900798bdc01",
}
ARMS = "specp1:12:3.0,specp1:12:3.0:look2x15"
GRADERS = "'lm-eval[ifeval]==0.4.13' sympy"
CODE, MODELS, OUT = "/code", "/models", "/out"
ENV = {
    "PYTHONPATH": CODE, "HF_HOME": f"{MODELS}/hf", "HF_HUB_DISABLE_TELEMETRY": "1", "HF_MODULES_CACHE": "/tmp/hf_modules",
    "INKLING_REPO": MINI_REPO, "INKLING_REV": MINI_REV, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "TOKENIZERS_PARALLELISM": "false", "NLTK_DATA": "/usr/local/share/nltk_data", "INKLING_EXPERTS_STRICT": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
}  # fmt: skip

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        "pip list --format=freeze --exclude-editable > /tmp/halo-constraints.txt",
        f"pip install -c /tmp/halo-constraints.txt {GRADERS}",
        "python -m nltk.downloader -d /usr/local/share/nltk_data punkt_tab",
    )
    .env(ENV)
)
STAGE = os.environ.get("STATECHECK_STAGE")
if STAGE:  # the local entrypoint's process: bake the staged tree in (the container sees it at /code)
    image = image.add_local_dir(STAGE, CODE, copy=True)

app = modal.App("halo-statecheck")
models = modal.Volume.from_name("halo-models", create_if_missing=True)
out_vol = modal.Volume.from_name("halo-statecheck-out", create_if_missing=True)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@app.function(image=image, gpu="H200", cpu=8, memory=160 * 1024, timeout=3 * 3600,
              volumes={MODELS: models, OUT: out_vol})  # fmt: skip
def statecheck(arms: str = ARMS) -> dict:
    t0 = time.time()
    code = Path(CODE)
    for rel, want in PINS.items():
        got = _sha(code / rel)
        if got != want:
            raise SystemExit(f"FAILED: {rel} sha256 {got[:16]} is not the pinned {want[:16]}")
    if not (code / "_inputs/loop1_p1r64_v2_anneal/adapter_model.safetensors").is_file():
        raise SystemExit("FAILED: no p1 adapter")  # specdec_smoke checks its sha256 pin
    commit = (code / "CODE_COMMIT").read_text().strip()
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = snapshot_download(MINI_REPO, revision=MINI_REV)  # public repo; a cached snapshot is reused
    if Path(path).name != MINI_REV:
        raise SystemExit(f"FAILED: snapshot {path} is not the pinned revision")
    models.commit()
    t_setup = time.time() - t0
    dest = Path(OUT) / commit[:8]
    dest.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    subprocess.run(["nvidia-smi", "-L"], check=False)
    cmd = ["python", "-u", "research/elastic_loop/router_v2/specdec_smoke.py", "--ids", f"{CODE}/_inputs/statecheck_ids.txt",
           "--data", f"{CODE}/_inputs/cal_mixed_360.jsonl", "--p1", f"{CODE}/_inputs/loop1_p1r64_v2_anneal",
           "--arms", arms, "--n", "0", "--max_new_tokens", "3072", "--effort", "high", "--experts", "grouped_mm",
           "--decisions", "all", "--partition_check", "all", "--out", str(dest)]  # fmt: skip
    with open(dest / "statecheck.log", "a") as log:
        rc = subprocess.run(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    out_vol.commit()
    return {"exit": rc, "out": f"{commit[:8]}", "setup_s": round(t_setup), "wall_s": round(time.time() - t0),
            "commit": commit}  # fmt: skip


@app.local_entrypoint()
def main(arms: str = ARMS):
    if not STAGE:
        raise SystemExit("set STATECHECK_STAGE to the staged tree")
    print(statecheck.remote(arms))
