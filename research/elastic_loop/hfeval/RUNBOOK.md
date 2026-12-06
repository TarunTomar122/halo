# Sealed test_300 on HF Jobs: runbook

This runbook evaluates the 300-item sealed test `tier1_5/test_300.jsonl` (build `b45c170aa2e0a881`, sha256
`c9a85926…3700`) on two arms:

- **`p2r32_v2:2`**: the 2-pass LoRA `loop2_p2r32_v2_g20`, merged over Mini;
- **`mini:3`**: stock Inkling-2-Mini at `fcd43a42…`. Its jobs also compute router features for the same rows.

Decoding is greedy, effort high, `max_new_tokens` 3072, `--experts grouped_mm`, batch 1. Each arm runs in its own job,
on one H200 (`--flavor h200`), in the image `halo:hopper-1.3.0`, pinned by digest.

Everything stays **private**:
- the inputs (adapter, test file, code tree) go to a private dataset repo;
- the outputs go to a private Storage Bucket;
- each script checks that both are private and refuses otherwise.

The token stays in `~/.cache/huggingface/token`. `launch.sh` passes `--secrets HF_TOKEN`, and the `hf` client reads the
saved login and sends it as a Job secret. No script reads, prints or stores it. The job unsets it before the harness
runs.

Commands run from the checkout root. Placeholders: `<you>` is your HF username, `<tree12>` is the first 12 hex
characters of the commit that `upload_inputs.sh` shipped (`launch.sh` prints the run id).

## 0. Once: tools, login, tests

```bash
alias hf='uvx --from huggingface_hub==2.6.0 hf'      # the client the scripts use (no install into any env)
hf auth whoami                                       # the saved login works (prints your user, never the token)
hf jobs hardware                                     # h200 is listed; note its price for COST.md
uv run --no-project --with pytest python -m pytest tests/cpu/test_hfeval.py -q
```

## 1. The sealed test file, on this Mac

Copy `$H/data/elastic_loop/subsets/b45c170aa2e0a881/tier1_5/test_300.jsonl` from the cluster to a private local path
outside the repo, for example `~/hfeval-private/test_300.jsonl`. Check it, without printing it:

```bash
shasum -a 256 ~/hfeval-private/test_300.jsonl   # must be c9a859262f91ecad0706cd059d561c82edeef2de824b352871bd070217293700
```

## 2. The private output bucket

```bash
hf buckets create <you>/halo-hfeval-runs --private --exist-ok
hf buckets info <you>/halo-hfeval-runs           # check: private
```

Personal buckets are public by default, so pass `--private`. An existing bucket turns private with
`hf buckets settings <you>/halo-hfeval-runs --private`. `launch.sh` and `fetch.sh` refuse any bucket that is not
private.

## 3. Upload the inputs (private dataset repo)

Commit the launcher first: the job runs the **committed** tree, and `upload_inputs.sh` ships `HEAD` by default.

```bash
INPUTS_REPO=<you>/halo-hfeval-inputs TEST_FILE=~/hfeval-private/test_300.jsonl \
  bash research/elastic_loop/hfeval/upload_inputs.sh
```

The script runs these steps in order:

1. It checks the local adapter (`~/elastic-loop-weights/loop2_p2r32_v2_g20`, override with `ADAPTER_DIR`)
   and the test file against the pinned sha256s.
2. It packs `git archive HEAD`.
3. It runs `hf repos create --private --exist-ok`, then **refuses** unless the Hub reports the repo private.
4. It uploads the files.
5. It verifies every file at the new revision against the Hub's digests and checks that the repo is still private.
6. It prints `INPUTS_REV=<sha>` and writes `research/elastic_loop/hfeval/state/inputs.json`, which is gitignored and
   which `launch.sh` reads.

After a code change, commit it and run this step again: the new tree gets a new revision and a new default run id.

## 4. Pilot: 4 items per arm

Preview first. This submits nothing, but it does check privacy:

```bash
DRY_RUN=1 OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh mini pilot
```

Submit both arms. Each command submits one job:

```bash
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh p2r32_v2 pilot
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh mini pilot
```

Watch the jobs:

```bash
hf jobs ls --label hfeval_run=pilot-<tree12>
hf jobs logs <job_id>
```

The job log shows the steps, digests, counts and timing. It never shows item text or verdicts: those go to
`eval/eval_stdout.log` in the bucket.

Fetch, verify and read the timing:

```bash
OUT_BUCKET=<you>/halo-hfeval-runs TEST_FILE=~/hfeval-private/test_300.jsonl \
  bash research/elastic_loop/hfeval/fetch.sh pilot-<tree12>
```

The pilot passes when:
- both arms are `complete=True`;
- `merge.json` shows `eval_exit` 0, plus `router_features` for `mini`;
- `usage` prints the measured `mean_sec_per_item`, `mean_setup_s` and `projected_300_cost`.

Use the projection to confirm COST.md before the full run.

## 5. Full: 300 rows, 3 parallel windows per arm

```bash
python3 research/elastic_loop/hfeval/hfeval.py windows 300 3    # 0 100 / 100 200 / 200 300
for w in "0 100" "100 200" "200 300"; do
  OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh p2r32_v2 full $w
  OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh mini full $w
done
```

This makes 6 jobs, with outputs under `hf://buckets/<you>/halo-hfeval-runs/hfeval/full-<tree12>/<arm>/wSSS-EEE/`. Each
window's timeout is the uncalibrated worst case from `hfeval.py plan`. Override it with `TIMEOUT_MIN=<minutes>`.

Each window's harness gets a `--time_budget_min` equal to the timeout minus setup minus a 15-minute reserve. It starts
no item after that budget, so a window normally ends cleanly with exit 3 rather than being killed.

The windows must not overlap: `fetch.sh` refuses overlapping windows. Any split of `[0,300)` works, for example
`hfeval.py windows 300 6`.

## 6. Resume

A window whose job ended with exit 3 (budget used up), failed, or was cancelled continues from its journal. Run **the
same command** again; the same tree means the same default `RUN_ID`:

```bash
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh mini full 100 200
```

How the job resumes:
- It copies the window's `eval/records.jsonl` and `fingerprint.json` back from the bucket.
- The harness drops a torn final line and refuses a journal made under other inputs, weights or settings.
- It keeps router features that match the window.
- It syncs the journal to the bucket every 5 minutes, so a job killed at its timeout loses at most the items of those
  last minutes.

`launch.sh` refuses to start a window that already has a job RUNNING or SCHEDULING. The job itself also refuses a
window whose lease another job renewed within the last 15 minutes. For a fresh run of the same tree, set `RUN_ID=<new
id>`.

## 7. Fetch and merge the full run

```bash
OUT_BUCKET=<you>/halo-hfeval-runs TEST_FILE=~/hfeval-private/test_300.jsonl \
  bash research/elastic_loop/hfeval/fetch.sh full-<tree12>
```

The output lands in `research/elastic_loop/hfeval/runs/full-<tree12>/`, which is gitignored:

- `<arm>/wSSS-EEE/`: each window exactly as its job wrote it:
  - `eval/`: `records.jsonl`, `fingerprint.json`, `config.json`, `config_history.jsonl`, `summary.json`,
    `summary.txt`, `eval_stdout.log`;
  - `router_features/` (`mini` only): `router_features.npz`, `router_features.json`;
  - `inputs.json` and `model.json`: the digests of every input and every Mini file;
  - `status.json`, `attempts.jsonl` and `job-<attempt>.log`;
  - `outputs.json`: the sha256 of every file above, written last.
- `merged/<arm>.records.jsonl`: one records file per arm, in row order.
- `merged/merge.json`: per window, the counts, completeness, exit codes, timing, and the router-features file and its
  sha256; per arm, the gaps and the merged file's sha256.

`fetch.sh` checks that:
- every file matches its window's `outputs.json`;
- no windows overlap and no id repeats;
- with `TEST_FILE`, each window's ids are its rows' ids, in order (only counts are printed).

It exits 3 while any arm is incomplete. Resume the windows it names (step 6), then fetch again.

The router features stay one `.npz` per window. `merge.json` lists them in row order.

Scoring follows the sealed-handling rules of [STAGE4_RUNBOOK.md](../jobs/STAGE4_RUNBOOK.md) and is not part of this
runbook. Do not print per-item records.

## Pins

All pins live in [hfeval.py](hfeval.py) and are checked by `tests/cpu/test_hfeval.py`.

| What | Pin |
|---|---|
| Mini | `thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The job checks every snapshot file against the Hub's sha256 or git blob id at that revision. |
| Adapter | `adapter_model.safetensors` `7de52b56…99ff`, `adapter_config.json` `c9e1983e…78f8` |
| Test file | `test_300.jsonl` `c9a85926…3700`: 300 distinct ids |
| Code | `code/tree-<commit>.tar` in the inputs repo. Its sha256 is pinned in `state/inputs.json` and passed to the job, whose bootstrap checks it before running anything from it. |
| Image | `public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65b…25c5` |
| Graders | `lm-eval[ifeval]==0.4.13` and `sympy`, installed under the image's own package versions, plus NLTK `punkt_tab`, as in `cloud/modal_eval.py` |

## Router-v2 speculative gate (`specgate` mode)

One `h200` job runs [router_v2/spec_gate.py](../router_v2/spec_gate.py) on the 180 **calibration** items (never the
sealed test): teacher-forced agreement of p1 (1 pass) and p2 (2 passes) with stock Mini's greedy continuations, plus
target timings (decode step, verify width, catch-up prefill, bank switch). Its inputs are both adapters and the deduped
cal records; the job never fetches `data/test_300.jsonl`. Timeout 90 min.

```bash
# 0. tests (numpy + torch for the spec_gate parts)
uv run --no-project --with pytest --with numpy --with torch python -m pytest tests/cpu/test_hfeval.py tests/cpu/test_router_v2_spec_gate.py -q
# 1. the deduped cal records (must print sha256 e695a892...6050, the pin in hfeval.py)
python3 research/elastic_loop/router_v2/cal_records.py --arm mini:3 --expect 180 \
  --records '~/elastic-loop-data/cal_a1/s*/ckpt-*/records.jsonl' --out ~/hfeval-private/cal_a1_mini3.jsonl
# 2. upload (adds adapter/p1r64_v2/*, data/cal_a1_mini3.jsonl and the code tree; writes state/inputs_specgate.json)
KIND=specgate INPUTS_REPO=<you>/halo-hfeval-inputs CAL_FILE=~/hfeval-private/cal_a1_mini3.jsonl \
  bash research/elastic_loop/hfeval/upload_inputs.sh
# 3. launch: smoke = 4 items + timings (optional), full = 180 items + timings; RUN_ID = specgate-<mode>-<tree12>
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh specgate smoke
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/launch.sh specgate full
# 4. fetch -> research/elastic_loop/router_v2/runs/<RUN_ID>/ (gitignored), verified against outputs.json
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/fetch.sh specgate-full-<tree12>
```

Outputs, under `specgate/w000-NNN/specgate/`: `teacher_forced.npz` (per position: `{stock3,p2,p1}_{argmax,margin,
entropy,agree}`, flat over `offsets`; per item: `ids`, `family`, `prompt_len`, `y_len`, `y`, `stock_*_sec`),
`timings.json` (GPU, torch/CUDA, experts backend, every median and raw sample), `summary.json` (agreement per config
and family) and `spec_gate.log` (counts, ids and rates only). A rerun of the same run id recomputes from scratch.

## Router v3 live runs (`specdec` mode: lookup arms, per-arm caps, the fresh set)

One `h200` job per shard runs [router_v2/specdec_smoke.py](../router_v2/specdec_smoke.py): serial `mini:3` and every
arm of `SPEC_ARMS` per item, rotating the order, one process. Arm syntax
`specp1:K[:tau][:look<MIN_N>[-<MAX_N>]x<L>][@CAP]`: `look2x15` = prompt-lookup rounds (n = 4..2, up to 15 tokens,
`inkling2_specdec.Lookup`), `@4608` = that arm's max_new_tokens (serial stays at 3,072). `specp1:12:3.0` alone is the
frozen v2 arm, unchanged. Mode `calB-nN` runs the FRESH set: `calB_ids.txt` = the 180 `cal_mixed_360` ids without a
stored stock record (sha256 `f6fb4ed5…99d7`, same family mix as cal A); `nN` keeps the stored-record cal items.

```bash
# 0. tests (never -n)
set -o pipefail; uv run --no-project --with pytest --with numpy --with torch python -m pytest \
  tests/cpu/test_specdec.py tests/cpu/test_hfeval.py tests/cpu/test_router_v2_spec_gate.py -q
# 1. upload (ships HEAD; adds data/calB_ids.txt; rewrites state/inputs_specdec.json)
KIND=specdec INPUTS_REPO=<you>/halo-hfeval-inputs CAL_FILE=~/hfeval-private/cal_a1_mini3.jsonl \
  CAL_DATA=~/hfeval-private/cal_mixed_360.jsonl IDS_FILE=~/hfeval-private/calB_ids.txt \
  bash research/elastic_loop/hfeval/upload_inputs.sh
# 2. launch shard I of K (repeat for I = 0..K-1; set RUN_ID per arm set: a resume with other arms is refused)
RUN_ID=specdec-v3-calB OUT_BUCKET=<you>/halo-hfeval-runs SPEC_DECISIONS=first \
  SPEC_ARMS=specp1:12:3.0,specp1:12:3.0:look2x15,specp1:12:3.0:look2x15@4608 \
  bash research/elastic_loop/hfeval/launch.sh specdec calB-n180 0 4
# 3. fetch -> research/elastic_loop/router_v2/runs/<RUN_ID>/ (verify-specdec), then merge the shards
OUT_BUCKET=<you>/halo-hfeval-runs bash research/elastic_loop/hfeval/fetch.sh specdec-v3-calB
python3 research/elastic_loop/router_v2/specdec_smoke.py merge --ids ~/hfeval-private/calB_ids.txt \
  --data ~/hfeval-private/cal_mixed_360.jsonl --out research/elastic_loop/router_v2/runs/specdec-v3-calB/merged \
  research/elastic_loop/router_v2/runs/specdec-v3-calB/specdec/s*/specdec
```

`summary.json`: per arm vs serial (wall ratio raw and family-weighted, accuracy, only-spec / only-serial correct,
truncations, tokens per round, per-token wall ratio, `lookup`: share of rounds, accepted per lookup round, hits by n,
catch-up rounds / tokens / forwards) and `vs_first`: each later arm against the first spec arm (paired time ratio with
item-bootstrap and family-weighted intervals, accuracy, discordance, truncations, total tokens, token identity).
