# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (revision fcd43a4241eb71e9f56f5f4d4bb125438cc613d9)
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius
- Team lead: @TarunTomar122 (solo)
- Branch of the public fork that holds the final code: inkling-selfspec

## What changed and why

Inkling-2-Mini runs its 12 looped layers three times for every token. We post-trained p1, a LoRA (r64 on the 120
text-layer attention modules) that makes Mini at one loop imitate stock 3-loop Mini. It is trained with a new Halo
trainer, `PassDistillationTrainer` (`halo/trainers/distillation/pass_distillation.py`,
`scripts/training/distillation/inkling2_pass_distill.py`), which keeps one resident copy of the model: the teacher is
the same weights at 3 loops with the adapter off. Training ran on 1,237 grader-verified 3-loop traces, then a 1-epoch
anneal on their 635 shortest. The router (`scripts/benchmarks/inkling2_specdec.py`) copies up to 15 tokens from
earlier text when the last 2–4 tokens recur, and otherwise drafts up to 12 tokens with p1. Stock 3-loop Mini verifies
each proposal in one forward and keeps only the tokens it would pick greedily. The released model is never modified
and no extra model is served. The pipeline is in [`research/elastic_loop/README.md`](../research/elastic_loop/README.md).

## Result

On 75 fresh items (GSM8K, MATH-500, CRUXEval, IFEval, MMLU-Pro, BFCL, procedural), stock Mini took **126.03 s** per
answer and the router took **65.31 s**. That is 48.2% less time, 95% CI [43.5, 52.4]. Accuracy was 84.0% for stock
and 85.3% for the router, a difference of +1.3 pts [−2.7, +5.3].

Conditions: one H200, Halo image hopper-1.3.0, eager transformers harness, batch 1, greedy, effort high,
max_new_tokens 3072. Stock and router answered each item in the same process, alternating which went first, and each
item was answered once per arm. The intervals come from a paired family-stratified bootstrap. p1's training seed was 42.

| Point | Stock | Router |
|---|---:|---:|
| Fresh batch 1 (42 items, HF Jobs), s per answer | 135.26 | 68.34 |
| Fresh batch 2 (33 items, Modal), s per answer | 114.28 | 61.45 |
| Fresh 75, accuracy % | 84.0 | 85.33 |
| Chat (30 oasst2 prompts, Nebius), s per answer | 172.03 | 111.78 |
| Fresh 75, draft-only arm (no copies), s per answer | 126.03 | 80.89 |
| Batch 1, router capped at 4,608 tokens, s per answer | 135.26 | 76.07 |
| Batch 1, router capped at 4,608 tokens, accuracy % | 80.95 | 80.95 |
| Chat, draft-only arm, s per answer | 172.03 | 134.44 |

## How to reproduce

```bash
bash research/elastic_loop/router_v2/reproduce.sh
```

The command needs one H200 inside the Halo image. It needs no token, installs nothing and writes only outside the
repository. It downloads public Mini (about 20 GB) and the public p1 adapter. It then runs stock and the router on 6
fresh public items and prints the time saved and the accuracy of both. This is a short check of the method; the
headline is the 75-item run, whose records are in `research/elastic_loop/router_v2/`.

## What it builds on

The participant has not confirmed this yet, so `builds_on` in the manifest is empty. The base model is
thinkingmachines/Inkling-2-Mini (Apache-2.0). The related prior work is cited in the writeup.

## Limits

- The sealed 300-item test run is pre-registered and has not run yet, so no number from it is reported.
- Speed was measured at batch 1 in an eager Hugging Face harness, not in an optimised server.
- The router matches stock's greedy choices up to bf16 numerics. The text is not bit-identical. All 4 flagged
  divergences were re-checked and found to be numeric.
- 7 of the 30 chat answers were slower than stock.
- A 4,608-token cap did not raise accuracy.
- A further distillation epoch (v4) failed its pre-registered gate.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @TarunTomar122, 2026-12-02. Confirmed: accepted to the Halo Competition and read the
  Competition Terms and this branch's README; the cutoff is Dec 10, 11:59 PM CET (10:59 PM UTC), the final code goes
  to the public fork before it and nothing pushed later counts, on GitHub or on HuggingFace; the `halo-competition`
  App is installed on the private copy (and the public fork) under "Only select repositories", it copies pushed
  branches about every 30 minutes and sends no reply; the submission is the final code in the public fork with
  `competition/submission.yaml` and `competition/SUBMISSION.md` filled in, and public code and a public writeup are
  conditions for a prize. Solo participant (no team).
