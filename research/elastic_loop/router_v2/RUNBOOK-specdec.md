# Router v2, option A: live speculative pilot on the Slurm cluster (`specp1:K`)

**What it runs.** `specdec_smoke.py` runs stock serial `mini:3` and `specp1:K` alternately, in one process on one
h200_3g.71gb slice of the cluster's GPU node, over N family-stratified cal items:
- `specp1:K`: the p1 1-loop LoRA drafts K tokens at 1 pass, and pristine Mini verifies them at 3 passes in one forward of
  width K + 1. The decoder is `scripts/benchmarks/inkling2_specdec.py`, the same code the eval arm uses.
- **Per item** it reports:
  - token-id identity (the first divergence and, for a divergent item, the decision replay: see "Reading the result");
  - graded correctness for both arms;
  - the paired wall time, including prefills, bank switches and capped items.
- **Timing is the same for both arms.** One CUDA sync and the clock start before the arm selection (serial: bank to
  pristine + 3 passes; spec: the verifier switch), the cache construction and the prefill. One sync and the clock stop
  after the last token's stop check. The timed spec decode runs no per-phase sync and no non-finite scan. So
  `time_s` in a timed record holds only `total`, and `nonfinite_logits` is `null` (not measured). `DIAG=1` adds an
  UNTIMED diagnostics-mode spec pass per item. It records the per-phase split (draft, draft prefill, verify, verify
  prefill, switch, rollback, host), non-finite counts, and token / round-plan parity with the timed run. It costs
  about one more spec decode per item, so raise `-t`.
- **Item text is never printed or written.**

**Job setup.** The job, `halo-el-specdec.sbatch`, is standalone (it is not the registered A1 runtime):
- one 3g slice on the cluster's GPU node, with the model cache on node-local `EL_HF_HOME=$EL_HF_HOME`;
- the venv at `$EL_HOME/.venv`;
- `INKLING_EXPERTS_STRICT=1`, so the experts run `grouped_mm` or the job fails.

## 1. Stage the tree and inputs (local, then ONE rsync)
The tree is `git archive` of the commit to test. The p1 adapter and the deduped cal records go inside it under
`_inputs/`. The job checks both against their sha256 pins.

```bash
WT=${WT:?the repository checkout}
STAGE=$(mktemp -d)/halo-specdec && mkdir -p "$STAGE/_inputs"
git -C "$WT" archive HEAD | tar -x -C "$STAGE" && git -C "$WT" rev-parse HEAD > "$STAGE/CODE_COMMIT"
cp -R ~/elastic-loop-weights/loop1_p1r64_v2_anneal "$STAGE/_inputs/"
cp ~/hfeval-private/cal_a1_mini3.jsonl "$STAGE/_inputs/"   # sha256 e695a892... (cal_records.py, 180 ids)
rsync -a --delete --timeout=60 "$STAGE/" $CLUSTER:$EL_HOME/halo-specdec/
```

**About 150 MB:** the 87 MB tree plus the 59 MB adapter. The item rows used for grading are already on the cluster, at
`$EL_HOME/data/elastic_loop/mixed/cal_mixed_360.jsonl` (the cal parent; rows are matched by id). If they are
somewhere else, pass `CAL_DATA=...`. The script stops before the model loads if a cal id is missing there, or if a
rendered prompt differs from the cal record's `prompt_token_ids`.

## 2. Submit (ONE ssh)
```bash
# 40-item pilot, K = 5 (about 2.2 h with a warm node-local cache; -t 03:00:00)
ssh $CLUSTER 'cd $EL_HOME/halo-specdec && sbatch --export=ALL,N=40,ARMS=specp1:5 research/elastic_loop/router_v2/halo-el-specdec.sbatch'
# full cal (180 items) as 3 shards of 60 (about 3.2 h each), one per free 3g slice; divergent items add an untimed
# replay (about one serial + one spec decode up to the divergence)
ssh $CLUSTER 'cd $EL_HOME/halo-specdec && for s in 0 1 2; do sbatch -t 04:00:00 -J halo-el-specdec-s$s --export=ALL,N=0,ARMS=specp1:5,SHARD=$s/3 research/elastic_loop/router_v2/halo-el-specdec.sbatch; done'
```

**Other arms.** `ARMS` takes a comma list, e.g. `specp1:4,specp1:6:1.0`. Slurm splits `--export` values at commas, so
set a list in the submitting environment instead: `ARMS=specp1:4,specp1:6:1.0 sbatch --export=ALL,N=40 ...`. Each
extra arm adds about 0.8× of a serial decode per item, so raise `-t` to match.

**Output directory and resume.** The default `OUT` is `n<N>_<ARMS>_<SHARD>_<commit8>` (from the staged
`CODE_COMMIT`). It never collides with the 617cb118 pilot's `n40_specp1_5_0of1`. The run writes `fingerprint.json`:
the arms (canonical form), N, shard, selected ids, code commit, max_new_tokens, effort and spec protocol. A resume
whose fingerprint differs is refused with the differing keys. A directory with results but no fingerprint (an older
run) is refused too. On resume the journal is deduped by (id, arm). An item counts only with a complete pair (serial +
every arm). An item interrupted between its records and its pair reruns.

**Exit codes:**
- **0:** complete: exactly one complete pair per selected id.
- **3:** incomplete (the time budget was hit). Resubmit the same `N` / `ARMS` / `SHARD` on the same tree.
- **2:** non-finite logits, seen in a `DIAG=1` pass or a divergence replay (the timed path does not scan).

**Maintenance:** the GPU node is down from 2026-12-07 07:00 to 12-08 07:00 UTC. Never `scancel` a running halo 3g job to free
a slice.

## 3. Fetch (ONE rsync) and read
```bash
rsync -a --timeout=60 $CLUSTER:$EL_HOME/results/router_v2/specdec/ \
  $WT/research/elastic_loop/router_v2/runs/specdec/   # gitignored
python3 -c "import json,sys; s=json.load(open(sys.argv[1])); print(json.dumps({a: {**{k: v[k] for k in ('items','identical','accuracy','serial_accuracy_same_items','only_spec_correct','only_serial_correct','wall_ratio','wall_ratio_ci95','wall_ratio_identical_items','mean_tokens_per_round','nonfinite_logits','divergent')}, 'family_weighted': {k: v['wall_ratio_family_weighted'][k] for k in ('ratio','ci95','sampled','families_missing')}} for a, v in s['arms'].items()}, indent=1))" \
  research/elastic_loop/router_v2/runs/specdec/<OUT name>/summary.json
```

**Outputs, per run directory:**
- `pairs.jsonl`: one row per item, with:
  - the arm order and both arms' correct / truncated / time;
  - the spec counters: rounds, accepted per round, histograms, draft steps and verify widths (the per-phase split
    only under `DIAG=1`, in `spec.<arm>.diagnostics`);
  - identity with serial (with the decision replay for a divergent item) and with the stored cal record.
- `records.jsonl`: the harness records, with the text fields dropped.
- `fingerprint.json`, `summary.json` and `meta.json`.

For a sharded run, merge the shards. The merge checks that the fingerprints agree, that the shards cover 0..N-1 once
and that each shard is complete. It then writes one deduped `pairs.jsonl` and a `summary.json` with the family-weighted
estimate:
```bash
R=research/elastic_loop/router_v2/runs/specdec
python3 research/elastic_loop/router_v2/specdec_smoke.py merge --records ~/hfeval-private/cal_a1_mini3.jsonl \
  --out $R/n0_specp1_5_merged $R/n0_specp1_5_0of3_<c8> $R/n0_specp1_5_1of3_<c8> $R/n0_specp1_5_2of3_<c8>
```

## Reading the result
- **`wall_ratio`** is the raw paired ratio sum(spec) / sum(serial) over the OBSERVED items, with an item-bootstrap 95%
  interval (10,000 resamples). It describes this sample only.
- **`wall_ratio_family_weighted`** estimates the ratio for the full cal population (the 180 ids of the cal file;
  `population` per family). The selection is family-stratified round-robin, so a 40-item pilot over-represents the
  small families. Each family's serial and spec totals are therefore weighted population / sampled. The 95% interval
  resamples paired items within each family (10,000 resamples, seed 0). `families_missing` lists population families
  with no observed item; the estimate then covers the rest only. On the full 180 (merged) the weights are all 1 and it
  equals `wall_ratio`. **GO uses this number:** ≤ 0.80 with the upper bound below about 0.80 (Astra gate), with
  accuracy equal within noise.
- **`identical`** should be close to `items`. Each divergent item gets an UNTIMED decision replay at its first
  divergence d:
  - the serial path re-run token by token (`greedy_one`'s shape);
  - the spec path re-run on its ORIGINAL round plan (the same proposals, widths, switches, rollbacks and caps), up to
    the verify row that decided token d.

  Each path records its own token's and the other path's token's logits at its own decision (`serial` / `spec`:
  `margin` = own − other, `top2`, and for spec the `round` / `row` / `width`). The `verdict`:
  - `near_tie`: both margins within 4 bf16 ulps of the logit magnitude (`bf16_ulp`). Block vs serial numerics broke a
    tie; this is not a bug.
  - `state_mismatch`: a decisive margin on either path. The verifier saw a different state at the same position, so
    suspect the rollback / caches and **stop** (no GO until it is explained).
  - `nondeterministic`: a replay did not reproduce its path's original token. The kernels are run-to-run
    nondeterministic at this point; report it, and do not excuse it as a tie.
- **`serial_identical_to_stored_cal`** says whether this slice reproduces the cal journal's `mini:3` decode. It is a
  baseline check that is independent of the speculative decoder.

## Same arm in the eval harness
`--gpu_bank --merge_adapter --models p1=adapter:DIR --arms mini:3,specp1:5` runs the arm in a normal eval. Its records
carry every static field (`passes` = 3), so the existing graders and analysis read them unchanged. The fingerprint
gains `spec_arms` and `spec_protocol` only when a spec arm is present. The protocol is now `specdec-v2`, the
outer-timer-only timed mode. Its records carry `switch_sec: null` and `spec.time_s = {"total"}`, and their wall times
are not comparable to `specdec-v1` records, whose phase syncs ran inside the timer.
