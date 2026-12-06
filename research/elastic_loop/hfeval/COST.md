# Cost of the sealed test_300 evaluation on HF Jobs

Every figure here is an estimate. Nothing has run on HF Jobs yet. The pilot measures the real numbers, and
`fetch.sh` reports them ([Check real usage](#check-real-usage)).

## Inputs to the estimate

| | Value | Source |
|---|---|---|
| Price | about **$5 per H200 hour** (`h200`, 1× H200 141 GB) | the participant's figure; confirm with `hf jobs hardware` |
| Seconds per item, H200 3g.71gb MIG slice | `p2r32_v2:2` **71 s**, `mini:3` **97 s** | cluster calibration (greedy, effort high, `max_new_tokens` 3072, batch 1) |
| Full H200 versus the MIG slice | **1.5–2× faster** (assumed) | the MIG slice has 3/7 of the SMs; decoding at batch 1 is bandwidth-bound, so the gain is less than 7/3 |
| Setup per job | **10–20 min** (assumed) | image pull, tree, grader install, Mini download (~53 GB) with every file's sha256 checked, model load and warm-up |
| Router features (`mini` jobs only) | **5–10 min per job** (assumed) | a second Mini load plus one prelude probe per item |

Expected seconds per item on a full H200: `p2r32_v2:2` 36–47 s, `mini:3` 49–65 s.

## Estimate

| Run | Jobs | Decode GPU-h | Overhead GPU-h | Total GPU-h | Cost at $5/h | Wall clock |
|---|---|---|---|---|---|---|
| Pilot (4 items per arm) | 2 | 0.1 | 0.4–0.8 | **0.5–0.9** | **$2.5–4.5** | 20–35 min |
| Full, `p2r32_v2:2`, 3 windows × 100 | 3 | 3.0–3.9 | 0.5–1.0 | 3.5–4.9 | $17–25 | 1.2–1.6 h |
| Full, `mini:3` + router features, 3 windows × 100 | 3 | 4.0–5.4 | 0.75–1.5 | 4.8–6.9 | $24–35 | 1.6–2.3 h |
| **Full, both arms** | **6** | **7.0–9.3** | **1.25–2.5** | **8.3–11.8** | **$41–59** | **about 2–2.5 h** (all 6 jobs in parallel) |

- **If the H200 is no faster than the MIG slice**, decoding takes 14 GPU-h, the whole run about 16.5 GPU-h, and the cost
  is about **$83**.
- **The timeout caps the bill.** `hfeval.py plan` sets each job's timeout to the uncalibrated worst case: the MIG rate,
  ×1.25, plus setup, router features and the 15-minute reserve, rounded up to 15 minutes and never under 90.
  - Full windows: 195 min for a `p2r32_v2` window of 100 rows, 270 min for a `mini` window of 100 rows.
  - Six jobs that all ran to their timeout would cost at most 23.25 h, about **$116**.
  - The pilot cap is 2 × 90 min, about $15.
- **Splitting into windows costs only setup.** More windows shorten the wall clock but add 10–20 min of setup each: 6
  windows per arm instead of 3 adds about 1–2 GPU-h ($5–10).
- **A resume costs a new setup.** A window that exits 3, because its budget ran out, is rerun with the same command. The
  rerun pays setup again and keeps every record already written.

## Check real usage

1. **The jobs' wall time, as recorded by the jobs.** Run `bash research/elastic_loop/hfeval/fetch.sh <RUN_ID>`; at the
   end it prints `hfeval.py usage`. It reads every attempt the jobs recorded (`attempts.jsonl`), so reruns and failed
   attempts count too, and it reports:
   - per arm: attempts, wall hours and cost at `PRICE` (default 5, in $/h);
   - the measured mean seconds per item and setup seconds;
   - for a pilot run, a **projection of the full 300 rows**: 3 windows' setup + 300 × the measured mean.

   ```bash
   PRICE=<$/h from `hf jobs hardware`> OUT_BUCKET=<owner>/<bucket> bash research/elastic_loop/hfeval/fetch.sh pilot-<tree12>
   python3 research/elastic_loop/hfeval/hfeval.py usage research/elastic_loop/hfeval/runs/<RUN_ID> --price 5 --windows 3
   ```

   The job's own clock starts when its command starts. It leaves out scheduling and the image pull, and HF may bill
   those, so this is a lower bound.
2. **The jobs as HF records them.** These show the full billed span:
   - `hf jobs ls -a --label hfeval_run=<RUN_ID>` lists the run's jobs;
   - `hf jobs inspect <job_id>` gives each job's status, flavor and timestamps;
   - `hf jobs stats <job_id>` gives live GPU use while a job runs.
3. **The bill.** Run `hf billing credits info` before and after, and check https://huggingface.co/settings/billing,
   where Jobs usage is listed per job and flavor.
4. **The price.** `hf jobs hardware` lists the current price per hour of each flavor for the account.
