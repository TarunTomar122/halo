# Submission

## Track

- Track: ft-inkling
- Model: thinkingmachines/Inkling-2-Mini (revision fcd43a42)
- Best-use tracks: modal
- Team lead: @TarunTomar122 (solo)
- Branch of the public fork that holds the final code: inkling-selfspec

## What changed and why

Inkling-2-Mini runs its 12 looped layers three times per token. We post-trained p1, a LoRA (r64 on the 120 attention
modules) that makes Mini at one loop imitate stock 3-loop Mini. p1 is trained with a new Halo trainer,
`PassDistillationTrainer`, which keeps one resident model and uses the adapter-off 3-loop pass as its teacher. It was
trained on 1,237 grader-verified 3-loop traces, then annealed on their 635 shortest. The router
(`scripts/benchmarks/inkling2_specdec.py`) proposes copies of earlier text or p1 drafts. Stock 3-loop Mini verifies
each proposal in one forward and keeps only the tokens it would pick greedily. No extra model is served. The pipeline
is described in `research/elastic_loop/README.md`.

## Result

On the pre-registered 300-item sealed test, stock took 115.55 s per answer and the router 60.06 s: **1.92× faster**
[1.83, 2.03], 48.0% less time [45.3, 50.7]. Both answered 249 of 300 correctly (83.0%), with 8 discordant items each
way (exact McNemar p = 1.00), a paired difference of +0.0 pp [−2.7, +2.7]. The pre-registered rule labels accuracy
as held when the one-sided 95% lower bound is above −1.5 pp; the measured bound is −2.0 pp, so we report the equal
point accuracy with its interval. Records and analysis: `research/elastic_loop/router_v2/test300_v3/`.

On 75 fresh items, stock took 126.03 s per answer and the router 65.31 s, 48.2% less time [43.5, 52.4]. Correct
answers went from 63/75 to 64/75, a paired difference of +1.3 pp [−2.7, +5.3].

Before the test set was registered (2026-12-03 05:40 UTC), 10 of its items had been answered by stock Mini and a
2-loop adapter in capability smoke runs (their truncation rates informed the shared 3,072-token cap), and 49 by a
different model, TML-d24-varloop-research, in a loop-count study. The router's draft length, margin threshold and copy
rule were chosen on calibration items only. Without the 10 Mini items: 1.91× [1.82, 2.02] on 290 items, 84.5% correct
for both. Without all 58 items with earlier outputs: 1.90× [1.80, 2.00] on 242 items, 83.9% vs 83.1% correct.

Conditions: one H200, eager transformers, batch 1, greedy, effort high, max_new_tokens 3072, each item paired once
per arm in one process. Every measured point is in `submission.yaml`, including the draft-only arm, the 4,608-token
cap, the 40-item pilot and chat:

| Point | Stock | Router |
|---|---:|---:|
| Sealed test (300, H200 3g MIG), s | 115.55 | 60.06 |
| Sealed test, accuracy % | 83.0 | 83.0 |
| Fresh batch 1 (42, HF Jobs), s | 135.26 | 68.34 |
| Fresh batch 2 (33, Modal), s | 114.28 | 61.45 |
| Chat (30 oasst2), s | 172.03 | 111.78 |
| Chat, draft-only arm, s | 172.03 | 134.44 |
| Chat, draft-only arm, validity % | 90.0 | 86.67 |

## How to reproduce

```bash
bash research/elastic_loop/router_v2/reproduce.sh
```

This needs one H200 in the Halo image. It needs no token and installs nothing, and it writes only outside the repo.
It runs stock and the router on 6 fresh public items (about 8 minutes, including the download) and prints the time saved
and the accuracy of both. `REPEATS=3` runs the pair three times.

## What it builds on

- Halo (White Circle), the training framework this fork extends.
- `thinkingmachines/Inkling-2-Mini` (Apache-2.0), the public base model. The adapter is trained on its own 3-loop
  answers: the full training data is [tarat122/inkling-selfspec-p1-traces](https://huggingface.co/datasets/tarat122/inkling-selfspec-p1-traces).

## Limits

- Speed was measured in an eager harness at batch 1 with greedy decoding.
- The router keeps stock's greedy choices up to bf16 numerics, rather than bit-identical text; the first divergences
  are near or exact ties apart from 9 flagged decisions, all of which re-checked as numeric.
- On the sealed test, the one-sided 95% lower bound of the accuracy difference is −2.0 pp, beside the pre-registered
  −1.5 pp margin; the point difference is 0.0 pp.
- 58 sealed items had earlier model outputs before registration (disclosed above, with the 290- and 242-item results).
- Chat is scored for structural validity; 23 of its 30 answers finished sooner than stock.
- A 4,608-token cap keeps accuracy equal, so the router uses 3,072; the released draft is p1.

## Acknowledgment

- Rules read and accepted by: @TarunTomar122, 2026-12-02
