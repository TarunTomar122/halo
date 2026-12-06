"""cal-B extension on Modal H200s (PREREG_v3_calB.md, extension addendum): serial stock Mini, router v2
(``specp1:12:3.0``) and router v3 (``specp1:12:3.0:look2x15``) on fresh cal-B items never run before (the 138 ids of
``calB_ids.txt`` outside the 42-item run: ``calB_rest_ids.txt``), ``--n 40`` (the script's deterministic
family-stratified selection), K shards in parallel, one H200 each, a time budget per shard (items in the fixed order;
an item not started within the budget is not run). Divergence replays for both arms; a state_mismatch decision gets the
partition check. Same code, image and inputs scheme as ``modal_statecheck.py``.

    STATECHECK_STAGE=DIR modal deploy research/elastic_loop/router_v2/modal_calb_ext.py
    python research/elastic_loop/router_v2/modal_calb_ext.py spawn 4      # prints the call ids
    modal volume get halo-statecheck-out calb-ext-<commit8> LOCAL_DIR
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path

import modal

IMAGE = ("public.ecr.aws/whitecircle/halo:hopper-1.3.0"
         "@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5")  # fmt: skip
MINI_REPO, MINI_REV = "thinkingmachines/Inkling-2-Mini", "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINS = {
    "_inputs/cal_mixed_360.jsonl": "6d6f1b1fe01496b4252acff6dcd1c7021ce5e3e374448cd31696d1492a5596c0",
    "_inputs/calB_rest_ids.txt": "740e573aa2e45530795d0af9b1619b46ecb592155f34860a3e170a5726395adf",
}
ARMS = "specp1:12:3.0,specp1:12:3.0:look2x15"
N_ITEMS = 40
BUDGET_MIN = 45  # per shard, from the script's start (after the model download)
TIMEOUT_MIN = 70  # the container's hard limit: setup + budget + one worst-case item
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
if STAGE:
    image = image.add_local_dir(STAGE, CODE, copy=True)

app = modal.App("halo-calb-ext")
models = modal.Volume.from_name("halo-models", create_if_missing=True)
out_vol = modal.Volume.from_name("halo-statecheck-out", create_if_missing=True)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@app.function(image=image, gpu="H200", cpu=4, memory=32 * 1024, timeout=TIMEOUT_MIN * 60,
              volumes={MODELS: models, OUT: out_vol})  # fmt: skip
def calb_ext(shard: int, k: int) -> dict:
    t0 = time.time()
    code = Path(CODE)
    for rel, want in PINS.items():
        got = _sha(code / rel)
        if got != want:
            raise SystemExit(f"FAILED: {rel} sha256 {got[:16]} is not the pinned {want[:16]}")
    commit = (code / "CODE_COMMIT").read_text().strip()
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    path = snapshot_download(MINI_REPO, revision=MINI_REV)
    if Path(path).name != MINI_REV:
        raise SystemExit(f"FAILED: snapshot {path} is not the pinned revision")
    models.commit()
    dest = Path(OUT) / f"calb-ext-{commit[:8]}" / f"s{shard:02d}of{k:02d}"
    dest.mkdir(parents=True, exist_ok=True)
    out_vol.commit()
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    cmd = ["python", "-u", "research/elastic_loop/router_v2/specdec_smoke.py", "--ids", f"{CODE}/_inputs/calB_rest_ids.txt",
           "--data", f"{CODE}/_inputs/cal_mixed_360.jsonl", "--p1", f"{CODE}/_inputs/loop1_p1r64_v2_anneal",
           "--arms", ARMS, "--n", str(N_ITEMS), "--shard", f"{shard}/{k}", "--max_new_tokens", "3072",
           "--effort", "high", "--experts", "grouped_mm", "--decisions", "all", "--partition_check", "mismatch",
           "--time_budget_min", str(BUDGET_MIN), "--out", str(dest)]  # fmt: skip
    with open(dest / "run.log", "a") as log:
        proc = subprocess.Popen(cmd, cwd=CODE, env=env, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:  # commit the journal every 2 min, so a killed container still leaves its pairs
            time.sleep(120)
            out_vol.commit()
    out_vol.commit()
    return {"shard": shard, "exit": proc.returncode, "wall_s": round(time.time() - t0), "commit": commit}


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "spawn":
    k = int(sys.argv[2])
    fn = modal.Function.from_name("halo-calb-ext", "calb_ext")
    for i in range(k):
        print(f"shard {i}/{k}: call {fn.spawn(i, k).object_id}")
