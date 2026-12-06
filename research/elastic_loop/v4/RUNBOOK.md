# Router v4 draft retrain: runbook

**Plan:** `router_v2/BRIEF-v4-draft-retrain.md` (on branch `work`), Astra GO option A. v4 is NOT OP1: it has its own rows, config, output dir and adapter.

- **Pre-registered values:** `recipe_v4.yaml`.
- **Code:**
  - `build_rows.py`: data;
  - `v4_checks.py`, `mask_audit_v4.py`, `job_train.sh`: training;
  - `gate_tf.py`, `gate_verdict.py`, `job_gate.sh`, plus `router_v2/pld_sim.py paired_adapters`: the gate.
- **Tests:** `tests/cpu/test_v4.py`.

## 1. Rows (laptop, CPU; done 2026-12-05)

```
D=~/elastic-loop-data/v4
python research/elastic_loop/v4/build_rows.py freeze --sets $D/op1/sets --attempts $D/op1/rollouts/attempts_op1R.jsonl --out $D/rows
python research/elastic_loop/v4/build_rows.py build --sets $D/op1/sets --attempts $D/op1/rollouts/attempts_op1R.jsonl \
  --partial $D/rows/op1R_partial_manifest.json --expected_partial_sha $EXPECTED_V4_PARTIAL_SHA256 \
  --verified $D/traces/verified_traces_s4p_p1.jsonl --cal ~/hfeval-private/cal_a1_mini3.jsonl --out $D/rows
```

- `EXPECTED_V4_PARTIAL_SHA256=e2dd1b8f06fba59a95cb32a04437942bafa2a8024f1f95e6a340847fd27760db`: 497 of 768 R attempts.
- `EXPECTED_V4_ROWS_SHA256=8391cac8fb9260d2b65e314480d9015c2543ae156e63308c66e8c74e5f1c07a1`: 944 rows, 472 rollouts and 472 verified.

## 2. Stage `/inputs` (private; never published)

```
IN=<staging dir>
mkdir -p $IN/op1/sets $IN/op1/rollouts $IN/traces $IN/parent/checkpoint-77 $IN/v4_rows
cp $D/op1/sets/{manifest.json,op1_R_768.jsonl} $IN/op1/sets/
cp $D/op1/rollouts/{attempts_op1R.jsonl,config_op1R.3774531.json} $IN/op1/rollouts/
cp $D/traces/verified_traces_s4p_p1.jsonl $IN/traces/
cp ~/hfeval-private/cal_a1_mini3.jsonl $IN/
cp ~/elastic-loop-weights/loop1_p1r64_v2_anneal/{adapter_model.safetensors,adapter_config.json} $IN/parent/checkpoint-77/
cp $D/rows/{op1R_partial_manifest.json,v4_train_rows.jsonl,v4_rows_manifest.json} $IN/v4_rows/
```

## 3. The tree

`/code` is an export of the reviewed commit:

```
git archive <commit> | tar -x -C $TREE
python research/elastic_loop/v4/v4_checks.py tree-digest $TREE   # -> EXPECTED_V4_TREE_SHA256
```

## 4. Train, then gate (one H200, halo container)

```
IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5
RUN="docker run --rm --gpus device=0 --ipc=host -e HF_HOME=/hf -v $HF_CACHE:/hf -v $TREE:/code:ro -v $IN:/inputs:ro -v $OUT:/outputs"
$RUN -e V4_ALLOW_DOWNLOAD=1 -e EXPECTED_V4_TREE_SHA256 -e EXPECTED_V4_PARTIAL_SHA256 -e EXPECTED_V4_ROWS_SHA256 \
  $IMAGE bash /code/research/elastic_loop/v4/job_train.sh      # prints EXPECTED_V4_ADAPTER_SHA256 / _CONFIG_SHA256
$RUN -e EXPECTED_V4_TREE_SHA256 -e EXPECTED_V4_ADAPTER_SHA256 -e EXPECTED_V4_ADAPTER_CONFIG_SHA256 \
  $IMAGE bash /code/research/elastic_loop/v4/job_gate.sh       # prints V4_GATE=GO | NO-GO
```

- **Gate smoke:** `-e V4_GATE_SMOKE=4` runs teacher forcing on 4 items and gives no verdict.
- **On NO-GO:** stop and report.
- **On GO:** the live test, per the brief §5.
