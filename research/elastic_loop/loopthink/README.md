# KV bridge for Inkling-2-Mini

The KV bridge is a low-rank map (rank 64, 6,291,456 fp32 parameters) from a token's pass-1 keys and values to its
pass-2 and pass-3 keys and values in looped layers 6–17. Halo trains it by distillation against the stock 3-loop
model. A skip-verify decoder uses it to give tokens that the verifier ingests without needing their output rows 24
layer slots instead of 48.

- Model: [tarat122/inkling-selfspec-kv-bridge](https://huggingface.co/tarat122/inkling-selfspec-kv-bridge). v2 is at
  the root and v1 is in `v1/`.
- Data: [tarat122/inkling-selfspec-kv-bridge-data](https://huggingface.co/datasets/tarat122/inkling-selfspec-kv-bridge-data).

## Files

| Path | Role |
|---|---|
| `halo/models/kv_bridge.py` | `KVBridge` (the map, save/load, config check), the `KV_BRIDGE_ALL` cache write, training hooks with the exact-diagonal attention |
| `halo/trainers/distillation/kv_bridge_distillation.py` | `KVBridgeDistillationTrainer`: one resident Mini, frozen trunk, KL to the stock 3-pass teacher + 0.1 × normalized K/V MSE |
| `halo/configs/distillation.py` (`KVBridgeScriptArguments`) | recipe fields: `bridge_rank`, `substitute_rate`, `kv_mse_weight`, `kl_positions`, `init_bridge_from`, `eval_dataset`, ... |
| `scripts/training/distillation/inkling2_kv_bridge.py` | training entry point |
| `examples/distillation/inkling2/mini-kv-bridge.yaml`, `mini-kv-bridge-v2.yaml` | v1 and v2 recipes |
| `scripts/before_training/prepare_kv_bridge_data.py` | train/held-out split of the p1 traces, with cal-A, cal-B and test_300 exclusion and a manifest |
| `research/elastic_loop/loopthink/modal_kv_bridge.py` | launcher for one Modal H200, with a spend ledger and budget cap |
| `scripts/benchmarks/inkling2_skippld.py` | skip + prompt-lookup + bonus decoder (`skippld:<T>:look...`) |
| `scripts/benchmarks/inkling2_skippld_bridge.py` | `BridgeSkipBackend`: the same decoder, where the verifier's catch-up writes bridge K/V for tokens it does not need rows of (`skippld_bridge:<T>:look...`) |
| `research/elastic_loop/loopthink/loopthink_arms.py`, `loopthink_backend.py` | decode arms `STOCK`, `KV_COPY_ALL` and `KV_BRIDGE_ALL`, and their GPU backend |
| `research/elastic_loop/loopthink/kv_bridge_eval.py`, `skip_bridge_eval.py` | eval drivers: arm parsing, reference loading, gate and summary |
| `research/elastic_loop/loopthink/analyze_kv_bridge_v2.py`, `analyze_skip_bridge.py` | analyses that write the result JSONs below |
| `research/elastic_loop/loopthink/make_kv_bridge_fresh.py` | fresh templated-arithmetic eval items, screened against the cal pool, test_300 and the training traces |
| `research/elastic_loop/fresh/generators.py` | the pinned fresh-item generators it draws from (`arith` family) |
| `tests/cpu/test_kv_bridge.py`, `test_skippld_bridge_tiny.py`, `test_skip_bridge_eval.py` | CPU tests on a tiny Inkling-2 loop model |

The eval drivers' GPU jobs ran in the research harness's job runner (`loopthink_run.py`, model setup over two RTX
A6000 GPUs), at the commits named in each result folder. This branch carries the arm, backend, gate and summary code
those jobs call.

## Results

| Folder | Content |
|---|---|
| `results/kv_bridge_v2_dee2c3d8/` | v2 training run: recipe as run, loss/KL curve, cost, bridge config, weight sha256 |
| `results/kv_bridge_v2_eval_79a9c261/` | `KV_BRIDGE_ALL`: stock / v2 / v1 / pass-1 copy on cal-A 25 + fresh 25 (+ fresh2 25) |
| `results/skip_bridge_v2_79a9c261/` | skip-verify with the v2 bridge: stock 46/50, `skippld` 45/50, `skippld_bridge` 46/50; wall 0.501 of stock |
| `results/skip_bridge_5bd4fcdc/` | skip-verify with the v1 bridge: stock 46/50, `skippld` 45/50, `skippld_bridge` 45/50; wall 0.442 of stock |

## Commands

```bash
# data (needs the private eval files named in the script's docstring for the exclusion step)
python scripts/before_training/prepare_kv_bridge_data.py --traces p1_traces_1024.jsonl ... --out data/kv_bridge
# training on one Modal H200 (v1, then v2 from v1's checkpoint-200). Prerequisite: the Modal Volume `halo-models`
# holds the Mini snapshot at hf/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/<pinned revision>.
# Each run has its own spend ledger and task cap, as recorded for v1 and v2; one launch per ledger at a time.
# v1's recorded budget was $7.25 (its run took 3,137 s). A run is complete when train/checkpoint-200 exists and
# train.log shows its step-200 eval (cost.json "exit" 0 alone also covers a clean early stop on the budget).
PYTHONPATH=. modal run research/elastic_loop/loopthink/modal_kv_bridge.py --data data/kv_bridge --run full1 --steps 200 --budget-usd 7.25
PYTHONPATH=. modal run research/elastic_loop/loopthink/modal_kv_bridge.py --data data/kv_bridge --run v2 \
  --config examples/distillation/inkling2/mini-kv-bridge-v2.yaml --init-from V1_CHECKPOINT_DIR \
  --ledger ~/.cache/halo/kv_bridge_v2_modal_spend.json --task-cap-usd 6.8 --steps 0 --budget-usd 6.5
# or directly on one H200 (data at ../data/kv_bridge relative to the recipes' paths; v2 reads v1's checkpoint-200)
python scripts/training/distillation/inkling2_kv_bridge.py examples/distillation/inkling2/mini-kv-bridge.yaml
python scripts/training/distillation/inkling2_kv_bridge.py examples/distillation/inkling2/mini-kv-bridge-v2.yaml
# analyses (from the job journals; --expect_main 50: the pooled cal-A + fresh cohort a gate verdict needs)
python research/elastic_loop/loopthink/analyze_kv_bridge_v2.py CALA_DIR FRESH_DIR FRESH2_DIR --v1_journal V1_DIR --json out.json
python research/elastic_loop/loopthink/analyze_skip_bridge.py CALA_DIR FRESH_DIR --json out.json
# CPU tests (Linux, Halo image)
python -m pytest -q tests/cpu/test_kv_bridge.py tests/cpu/test_skippld_bridge_tiny.py tests/cpu/test_skip_bridge_eval.py \
  tests/cpu/test_skippld_tiny.py
```
