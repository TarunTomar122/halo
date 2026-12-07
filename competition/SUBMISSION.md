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

On 75 fresh items, stock took 126.03 s per answer and the router 65.31 s, 48.2% less time [43.5, 52.4]. Correct
answers went from 63/75 to 64/75, a paired difference of +1.3 pp [−2.7, +5.3].

Conditions: one H200, eager transformers, batch 1, greedy, effort high, max_new_tokens 3072, each item paired once
per arm in one process. Every measured point is in `submission.yaml`, including the draft-only arm, the 4,608-token
cap, the 40-item pilot and chat:

| Point | Stock | Router |
|---|---:|---:|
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

- The sealed 300-item test has not run yet.
- Speed was measured in an eager harness at batch 1.
- The router keeps stock's greedy choices up to bf16 numerics; the text is not bit-identical.
- 7 of the 30 chat answers were slower than stock.
- The 4,608-token cap did not raise accuracy.
- The v4 retrain failed its gate.

## Acknowledgment

- Rules read and accepted by: @TarunTomar122, 2026-12-02
