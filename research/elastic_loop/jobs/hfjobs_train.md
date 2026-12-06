# Elastic-Loop Step 4 training on HF Jobs

[NEON-compute-strategy.md](../NEON-compute-strategy.md) Decision 1 puts the timing-irrelevant work on the Slurm cluster and on
HF Jobs: an H200 (141 GB), or an RTX PRO 6000 (96 GB) as the fallback. That work is the `p2r32_v2` / `p1r64_v2` LoRA
pass distillation and any retrain contingency. This page covers the HF Jobs path. The training it runs is the cluster
job's: it uses the same job file (`halo-el-s4-train.sbatch` with `S4_SITE=hfjobs`), the same config bytes, the same
pinned Mini snapshot (`mini_path()` at `INKLING_REV`), and the same frozen corpus, verified by sha256 against
`freeze_ok.json`. Timed evaluations are not covered here: they go to Modal H100 under their own runbook.

Nothing on this page has been submitted. `hfjobs_train.sh` stages the files and prints the commands. It never calls
`hf`, never reads or prints a token, never uploads, and never creates anything on the Hub.

## What needs the participant's go-ahead

AGENTS.md lets nothing be published and no HuggingFace repository be created without the participant's word in the
same conversation. The stage holds **private data**: the private copy's code (`tree.tar`) and the frozen training
corpus. Each of the following needs that word first, naming the exact destination:

| Step | What it does on the Hub |
|---|---|
| `hf buckets create <owner>/<stage bucket> --private` and `hf buckets create <owner>/<output bucket> --private` | Creates the private Storage Buckets that receive the stage (`/stage`) and the outputs (`/outputs`). Personal buckets are public by default, so pass `--private` or run `hf buckets settings <owner>/<bucket> --private`. |
| Only with `CORPUS_SOURCE=dataset:…`: `hf repo create <owner>/<name> --repo-type dataset --private`, then `hf upload <owner>/<name> <files> --repo-type dataset` | Creates a **private** dataset repo holding `freeze_ok.json`, the merge stats and the adapter's corpus file(s). |
| `hf buckets sync <STAGE_DIR> hf://buckets/<owner>/<stage bucket>/halo-el-s4-stage/<key>` | Uploads the stage (tree archive, and with the default upload option the corpus) to the approved private stage bucket. |
| `hf jobs run --detach …` | Runs the job and bills HF credits: about 1.2–1.6 H200-h for both adapters (NEON-compute-strategy.md §3). |

The launcher never mounts a local directory. `hf jobs run -v <local dir>:/mnt` would upload it to the Hub client's
implicit `<namespace>/jobs-artifacts` bucket (client 2.5.0: `HfApi.sync_job_volume`), whose visibility the approval of
another bucket does not establish. The launcher refuses that bucket by name, and it requires every bucket and dataset
it names to be listed in `HF_PRIVATE_APPROVED`, the participant's approval of that exact private destination. The
printed submission chain first checks that each destination exists and is private (`bucket_info` /
`dataset_info`), and stops on a public, missing or unknown one before anything is uploaded. A private HF repo is not
readable by the judges. The public datasets and model for the final submission are a separate, later step that is
also the participant's call.

## Inputs

- **The freeze.** The cluster freeze writes `freeze_ok.json`, `verified_traces_s4p_all.jsonl`,
  `verified_traces_s4p_all.jsonl.stats.json` and `verified_traces_s4p_p1.jsonl` to `$D/traces/`, and prints
  `EXPECTED_FREEZE_OK_SHA256=<F>` as its last line. The participant copies the files to a local `FREEZE_DIR` and pins
  `F`. For the conditional `p2r32_v2_g20`, also copy `verified_traces_s4p_all_g20.jsonl` and its `.select.json`, and
  set `FALLBACK_FIRED=p2-regression` (it is forwarded to the job). The training preflight checks the files against the
  pinned record, so copy them byte for byte.
- **The tree.** `EXPECTED_TREE_COMMIT` is the reviewed `work` commit, the same one the cluster tree was synced from and
  the one `freeze_ok.json` records. The launcher packs it with `git archive`, makes its tree manifest from that
  archive, and pins both sha256 for the job.
- **The base.** `INKLING_REV` is the project's `thinkingmachines/Inkling-2-Mini` commit
  `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` ([PLAN.md](../PLAN.md) section 1), which the cluster `env.sh` exports and
  `freeze_ok.json` records. The launcher refuses any other revision, and so do the freeze and the training job. The bank, every eval and the Modal jobs
  load this snapshot. Each adapter's `provenance.json` and `selection.json` record it with the snapshot's
  `config.json` and index sha256, and the job refuses a snapshot whose digests differ from the freeze record's.
- **The build pin.** `EXPECTED_BUILD_ID=b45c170aa2e0a881`.

## Prepare and print

From the checkout, on the participant's machine. Nothing below contacts the network.

```bash
export ADAPTER=p2r32_v2                       # or p1r64_v2; the conditional p2r32_v2_g20 the same way
export EXPECTED_BUILD_ID=b45c170aa2e0a881
export EXPECTED_TREE_COMMIT=<reviewed work commit, 40 hex>
export INKLING_REV=fcd43a4241eb71e9f56f5f4d4bb125438cc613d9   # the project's Mini (PLAN.md section 1)
export FREEZE_DIR=<local copy of the cluster's $D/traces freeze files>
export EXPECTED_FREEZE_OK_SHA256=<F, the freeze job's last line>
export HF_STAGE_BUCKET=<owner>/<private stage bucket>     # created only on the participant's word
export HF_BUCKET=<owner>/<private output bucket>          # created only on the participant's word
export HF_PRIVATE_APPROVED="$HF_STAGE_BUCKET $HF_BUCKET"   # exactly what the participant approved as private
export CORPUS_SOURCE=upload                   # or dataset:<owner>/<private dataset repo> (also in HF_PRIVATE_APPROVED)
bash research/elastic_loop/jobs/hfjobs_train.sh
```

The script stops (exit 1, with the reason) in any of these cases:

- The build pin is not the reviewed one.
- The commit is not in this repo or predates the entry script.
- A revision or digest is not full-length hex.
- A bucket is missing, is `<owner>/jobs-artifacts`, or is not in `HF_PRIVATE_APPROVED`; so is a dataset source.
- `p2r32_v2_g20` without `FALLBACK_FIRED=p2-regression`.
- A frozen file is missing.
- The frozen files fail the training preflight (`s4_checks.py verify-freeze` from that commit). This checks the
  record's bytes against `EXPECTED_FREEZE_OK_SHA256`, its full check set, the merge stats, the commit's exclusion
  list, 541 → 536, the Mini revision, and the corpus bytes and rows.

Otherwise it prints a preview and a submission chain. Run each only on the participant's word.

```bash
hf jobs run --dry-run --name halo-el-s4-p2r32_v2 --flavor h200 --timeout 4h --secrets HF_TOKEN \
  -e ADAPTER=p2r32_v2 -e EXPECTED_BUILD_ID=b45c170aa2e0a881 -e EXPECTED_TREE_COMMIT=<C> \
  -e EXPECTED_TREE_TAR_SHA256=<sha> -e EXPECTED_TREE_MANIFEST_SHA256=<sha> -e EXPECTED_FREEZE_OK_SHA256=<F> \
  -e EXPECTED_CORPUS_SHA256=<sha> -e INKLING_REV=<rev> -e CORPUS_DIR=/stage/corpus \
  -e RESULTS=/outputs/halo-el-s4/runs -e RUN_PREFIX=s4-p2r32_v2-<C12> -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v hf://buckets/<owner>/<stage bucket>/halo-el-s4-stage/<key>:/stage:ro -v hf://buckets/<owner>/<output bucket>:/outputs \
  public.ecr.aws/whitecircle/halo:hopper-1.3.0 -- bash -c '<check tree.tar sha256, extract the entry script, run it>'

python3 -c '<every destination private, else exit 1>' bucket:<stage bucket> bucket:<output bucket> && \
hf buckets sync <STAGE_DIR> hf://buckets/<owner>/<stage bucket>/halo-el-s4-stage/<key> && \
hf jobs run --detach …                        # the preview's command with --detach
```

`--dry-run` uploads nothing (the client syncs volumes only on a real submission). `--secrets HF_TOKEN` reads the token
from the submitting shell's environment at submission. The token never appears in the command, the stage or the
repo. With `CORPUS_SOURCE=dataset:<owner>/<repo>` the corpus comes from `-v hf://datasets/<owner>/<repo>:/corpus:ro`,
and only `tree.tar` is staged.

## What the job does

`hfjobs_train_entry.sh` runs inside the image. These are its steps:

1. It generates its run id now, at execution time: `RUN_PREFIX-<UTC start>-<random>`. It claims
   `/outputs/halo-el-s4/runs/<run>/` with `mkdir` and refuses an existing one. A rerun of the same printed command
   therefore never writes into an earlier run's results.
2. It checks `tree.tar` against `EXPECTED_TREE_TAR_SHA256` and extracts it to `/job/halo-inkling/halo-mixed`. It makes
   the tree manifest from `tree.tar` into `/job/halo-inkling/tree_manifests/` (outside the tree) and checks it against
   `EXPECTED_TREE_MANIFEST_SHA256`. The job's `s4_tree` then checks the tree exactly as on the cluster.
3. It copies `freeze_ok.json`, the merge stats and the corpus file(s) to `/job/halo-inkling/data/elastic_loop/traces/`
   and makes them read-only. It checks the record and the corpus against the pinned sha256.
4. It downloads Mini at `INKLING_REV` into `/job/halo-inkling/hf`, then writes `setup/env.sh` (`HF_HOME`,
   `INKLING_REPO`, `INKLING_REV`). Training runs with `HF_HUB_OFFLINE=1`.
5. It runs `halo-el-s4-train.sbatch` with `S4_SITE=hfjobs`. Every cluster preflight applies:
   - the tree manifest pin and the build pin;
   - `freeze_ok.json` against `EXPECTED_FREEZE_OK_SHA256`: checks, stats, list, ids, 541 / 536, Mini base, corpus
     bytes;
   - the job-private corpus snapshot and config the trainer reads;
   - `mini_path()` at the pinned revision;
   - the recipe check;
   - the per-adapter lock;
   - label check and teacher parity in the trainer;
   - the write-once selection, published last and re-validated in full.

   The only differences from the cluster are `--report_to=none` and the output root on the container disk.
6. It copies the outputs (checkpoints, `provenance.json`, `selection.json`, `train.log` and the job-private
   `input/train_config.yaml`) into its fresh run directory, also after a failure. It does **not** copy the job-private
   corpus snapshot `input/corpus.jsonl`: that is the private training corpus, already in the stage bucket or the
   dataset, and `provenance.json` records its sha256. The output bucket therefore holds no corpus rows, only the
   adapters trained on them and their records. It compares every other copied file with the local bytes and checks
   that the snapshot is absent (`outcome.json` lists it under `not_exported`). After a successful run it checks the
   copy's `selection.json` against the copied `provenance.json`, the pinned freeze digest, and the selected adapter
   and `adapter_config.json`. It writes `outcome.json` last, with the train exit, the verification and `accepted`.
   Export only a run whose `outcome.json` says `"accepted": true`.

## Limits

- **No resume across HF jobs.** Checkpoints live on the container disk until the final copy. A job that times out or
  dies loses its epochs, and the copy step never runs if HF kills the container. `TIMEOUT=4h` is a timeout allowance
  of about 2.5× the ~1.5 h estimate, not a resume. A resubmission starts fresh in a new run directory.
- **One site per adapter.** Train each adapter on the cluster or on HF Jobs, not both. `provenance.json` records
  `site`. The bank must take the adapters, and their `selection.json`, from the run it accepts.
- **One job per adapter.** The per-adapter lock lives on the container disk, so it cannot see a second HF job. Check
  `hf jobs ls` before submitting the same `ADAPTER` again. Two such jobs still write to different run directories.
- **The tree's code, not the image's Halo.** The job imports `halo` from the extracted tree (`s4_tree` refuses
  otherwise), with the image's 1.3.0 dependency stack. `pyproject.toml` and `uv.lock` are unchanged since
  `base_commit`. Inkling-2-Mini needs transformers ≥ 5.24.0, and the image ships 5.24.1.
- **RTX PRO 6000** (`FLAVOR=rtx-pro-6000`, `halo:blackwell-1.3.0`) is the fallback only. Halo has validated nothing
  on the card, and Inkling's relative-attention kernel was not tried there.
- **The conditional p1 anneal** (`p1r64_v2_anneal`) is cluster-only: it warm-starts from the selected `p1r64_v2`
  checkpoint on the cluster, which no HF job receives, so `hfjobs_train.sh`, the job's entry script and the training
  job itself under `S4_SITE=hfjobs` refuse it. A `p1r64_v2` trained here can still be its parent: copy the accepted
  run to the cluster and name it with `PARENT_ROOT`
  ([STAGE4_RUNBOOK.md](STAGE4_RUNBOOK.md#the-concise-p1-anneal-conditional-cluster-only)).
