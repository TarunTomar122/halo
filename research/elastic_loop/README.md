# inkling-selfspec: the p1 draft and the router

Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini@fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`) runs its 12 looped layers
three times per token. The router decodes with Mini itself at one loop plus a LoRA ("p1") as the draft, adds
prompt-lookup copies, and has stock 3-loop Mini verify every token greedily (arm `specp1:12:3.0:look2x15`). This folder
holds the training path of p1, the router's evaluation and the records of every run. The submission summary is
[`competition/SUBMISSION.md`](../../competition/SUBMISSION.md).

## 1. Training data: grader-verified 3-loop traces

All traces are stock Mini's own answers (3 loops, effort high, greedy, max_new_tokens 1536) that the project's grader
marks correct. Prompts come only from training splits, and every eval split is screened out before generation and again
at the freeze.

| Step | Code | Output |
|---|---|---|
| Prompt pools: GSM8K train, MATH train, CRUXEval samples outside the eval ids, procedural programs of composition set A | `scripts/benchmarks/prepare_elastic_loop_data.py` (`competition/elastic_loop.py`: graders and the procedural generator) | `train_teacher_prompts_1200.jsonl` |
| Stage-3 traces (two shards, then the never-attempted rest) | `scripts/benchmarks/inkling2_elastic_eval.py --mode generate_traces` ([`jobs/halo-el-gen.sbatch`](jobs/halo-el-gen.sbatch), [`halo-el-gen2.sbatch`](jobs/halo-el-gen2.sbatch), [`tools/remaining_prompts.py`](tools/remaining_prompts.py)); frozen by [`regrade_records.py`](regrade_records.py) `traces` | `verified_traces_s3.jsonl`, 541 rows |
| General traces: Tülu-3 SFT mixture prompts (pinned revision), 8 filters, screened against IFEval, MMLU-Pro and BFCL | `scripts/benchmarks/prepare_general_traces_data.py`, [`jobs/halo-el-gen-general.sbatch`](jobs/halo-el-gen-general.sbatch) | 368 verified |
| Mixed eval build `b45c170aa2e0a881` (cal 360 / dev 160 / test 680) and 700 expansion prompts, with the near-copy screen | `scripts/benchmarks/prepare_mixed_workload_data.py`, [`jobs/halo-el-gen-expansion.sbatch`](jobs/halo-el-gen-expansion.sbatch) | expansion traces |
| Freeze: merge, exclusions, post-merge decontamination, the p1 subset (rows of at most 1,024 rendered tokens) | `inkling2_elastic_eval.py --mode merge_traces --check_merged --check_p1`, [`jobs/halo-el-s4-freeze.sbatch`](jobs/halo-el-s4-freeze.sbatch), [`jobs/s4_checks.py`](jobs/s4_checks.py), [`training_exclusions.json`](training_exclusions.json) | `verified_traces_s4p_all.jsonl` (1,465 rows), `verified_traces_s4p_p1.jsonl` (1,237 rows, sha256 `38b88332…`), `freeze_ok.json` |
| Concise subset for the anneal (rows of at most 512 tokens) | `jobs/s4_checks.py derive concise` | `verified_traces_s4p_p1_concise512.jsonl` (635 rows, sha256 `f2a987ba…`) |

Overlap with the evals: [`real_build_audit.md`](real_build_audit.md) records the exclusions (5 Stage-3 rows, 2 pool
rows), all 69 overlap checks at 0, and the similarity tail ([`near_copy_tail.py`](near_copy_tail.py)) with no copy.
The freeze record's post-merge decontamination has 0 hits ([`stage4_run_log.md`](stage4_run_log.md)).

## 2. Training p1

`scripts/training/distillation/inkling2_pass_distill.py` with `PassDistillationTrainer`
(`halo/trainers/distillation/pass_distillation.py`). One resident copy of Mini is used: the teacher is the
checkpoint at 3 loops with the adapter off and no gradient, and the student is the same weights at 1 loop with a LoRA
(r64 / alpha 128 on the 120 text-layer attention modules, `adapter_scope: text_tower`). The loss is forward KL to the
teacher (T 1.0) mixed 50/50 with the label cross-entropy, projected through the LM head 256 positions at a time.
Startup checks refuse mis-masked labels, and a parity callback proves the adapter-off teacher's logits never change.

1. [`configs/s4_pass1_r64_v2.yaml`](configs/s4_pass1_r64_v2.yaml): 3 epochs on the 1,237-row p1 subset, LR 1e-4,
   seed 42; the epoch with the lowest held-out KL (epoch 2) is selected.
2. [`configs/s4_pass1_r64_v2_anneal.yaml`](configs/s4_pass1_r64_v2_anneal.yaml): 1 epoch at LR 3e-5 on the 635-row
   concise subset, warm-started from step 1 (`init_adapter_from`). This is the released adapter
   ([tarat122/inkling-selfspec-p1-draft](https://huggingface.co/tarat122/inkling-selfspec-p1-draft)).

## Running the pipeline

`research/elastic_loop/jobs/p1_pipeline.sh` runs one stage per call and blocks until that stage's Slurm jobs end:

```bash
bash research/elastic_loop/jobs/p1_pipeline.sh traces   # prompt pools, teacher traces, the mixed eval build
bash research/elastic_loop/jobs/p1_pipeline.sh freeze   # merge, decontamination, the p1 subset (freeze_ok.json)
bash research/elastic_loop/jobs/p1_pipeline.sh train    # p1r64_v2 (configs/s4_pass1_r64_v2.yaml)
bash research/elastic_loop/jobs/p1_pipeline.sh anneal   # the released p1 (configs/s4_pass1_r64_v2_anneal.yaml)
```

| Variable | Stages | Meaning |
|---|---|---|
| `EL_HOME` | all | The site root. It holds `.venv` (Halo's locked environment), `setup/env.sh` (`HF_HOME`, `INKLING_REPO`, `INKLING_REV`), `data/`, `checkpoints/`, `results/` and the code trees. |
| `SBATCH_PARTITION`, optionally `SBATCH_NODELIST` | all | Read by `sbatch` itself. The job files pin no partition or node. |
| `TREE` | traces | The code tree the generation jobs run from (default `$EL_HOME/halo-gen`). |
| `EXPECTED_TREE_COMMIT`, `EXPECTED_TREE_MANIFEST_SHA256` | freeze, train, anneal | The reviewed commit and the sha256 of its tree manifest (STAGE4_RUNBOOK.md, "Setup"). |
| `EXPECTED_FREEZE_OK_SHA256` | train, anneal | The freeze job's last line. |
| `EXPECTED_FREEZE_TREE_COMMIT`, `EXPECTED_PARENT_SELECTION_SHA256`, `EXPECTED_P1_BAR_FAILURE_SHA256` | anneal | The anneal's pins (STAGE4_RUNBOOK.md, "The concise p1 anneal"). The job refuses to start without the p1-bar failure record. |

Training also runs on HF Jobs ([`jobs/hfjobs_train.sh`](jobs/hfjobs_train.sh), step 1 only).

Two caveats apply to a rerun.
- The CRUXEval eval split excludes every id an earlier experiment touched (`prepare_elastic_loop_data.py --scan_dirs`). A rerun without those files deals a different split.
- Generation is greedy, but batch-4 bf16 left padding can flip near ties. The frozen trace files that were trained
  on (sha256 `38b88332…` and `f2a987ba…`) are therefore the reference, not a regenerated copy.

## 3. The router and its evaluation

- `scripts/benchmarks/inkling2_specdec.py`: the decoder (lookup copies, the 1-loop draft with an early stop at a
  logit margin below tau, one verify forward of stock 3-loop Mini per round).
- [`router_v2/specdec_smoke.py`](router_v2/specdec_smoke.py): stock serial vs router arms in one process on one GPU,
  alternating per item, graded by the eval harness (`scripts/benchmarks/inkling2_elastic_eval.py`), with an untimed
  replay of every first divergence. [`router_v2/analyze_v3.py`](router_v2/analyze_v3.py): the paired bootstrap and
  McNemar test.
- Offline gate and simulators: [`router_v2/spec_gate.py`](router_v2/spec_gate.py) (teacher forcing and timings),
  [`spec_sim.py`](router_v2/spec_sim.py), [`pld_sim.py`](router_v2/pld_sim.py),
  [`cal_records.py`](router_v2/cal_records.py).
- Runners: [`hfeval/`](hfeval) (HF Jobs), [`router_v2/modal_calb_ext.py`](router_v2/modal_calb_ext.py) and
  [`modal_statecheck.py`](router_v2/modal_statecheck.py) (Modal), [`v4/`](v4) on [`op1/`](op1) (Nebius: the v4
  retrain, a pre-registered NO-GO), [`chat/build_chat.py`](chat/build_chat.py) (the 30 oasst2 chat prompts).
- **Reproduce** (one H200, Halo image, no token): `bash research/elastic_loop/router_v2/reproduce.sh`, on 6 public
  fresh items ([`router_v2/reproduce/`](router_v2/reproduce)).

## 4. Records

Pre-registrations: [`router_v2/PREREG_v3_calB.md`](router_v2/PREREG_v3_calB.md),
[`PREREG_v4.md`](router_v2/PREREG_v4.md), [`PREREG_router_test300.md`](router_v2/PREREG_router_test300.md) (the
sealed test, pending). Results, each with its pairs and summary: `router_v2/calB_v3/` (42 fresh items, HF Jobs),
`router_v2/calB_ext/` (33 fresh items, Modal; `pooled75/` pools both), `router_v2/chat_check/` (30 chat prompts,
Nebius), `router_v2/statecheck_modal/` (the flagged-divergence re-check), `router_v2/gate_result/` (offline gate),
`router_v2/v4_gate/` (v4 NO-GO) and `router_v2/pilot_n40/` (the first live pilot). Artifacts of the 4,608-token arm and
of the draft-only arm `specp1:12:3` stay in these records as they ran.
