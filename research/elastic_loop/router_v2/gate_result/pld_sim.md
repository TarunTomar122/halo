# Prompt-lookup (n-gram) drafting + p1 hybrid: offline simulation on the 180 cal stock trajectories (2026-12-05 ~14:30 UTC)

- **Method.** Each round, look for the most recent earlier occurrence of the last n tokens (n = 4..min_n) in prompt + output. If there is one, propose up to L of the tokens that followed it, at zero draft cost, and verify with stock 3-loop. Otherwise run an adaptive p1 round (Kmax 12, tau 3.0).
- **Pricing.** The same timing model as `spec_sim.py` (H200 gate timings, 10 ms host overhead per forward, crops, switches). After the PLD rounds, the p1 cache catches up on the pending tokens in one forward.
- **Losslessness.** Every token is still verified by stock 3-loop, so the method stays lossless.

| Config | Savings (95% CI) | Tokens/round | PLD rounds | Accepted per PLD round |
|---|---|---|---|---|
| p1 only (gate winner) | 35.3% [34.3, 36.4] | 3.84 | 0% | n/a |
| PLD n ≥ 4, L 15 | 44.5% [41.8, 47.5] | 3.75 | 15.2% | 5.03 |
| PLD n ≥ 3, L 15 | 45.6% [42.9, 48.6] | 3.67 | 21.7% | 3.91 |
| **PLD n ≥ 2, L 15** | **47.6% [45.0, 50.4]** | 3.36 | 39.2% | 2.54 |
| PLD n ≥ 3, L 8 | 44.7% [42.2, 47.3] | 3.54 | 24.3% | 3.22 |
| PLD n ≥ 4, L 8 | 43.7% [41.1, 46.4] | 3.63 | 18.0% | 3.93 |

**Per family, PLD n ≥ 2 L 15 against p1 only:**

| Family | p1 only | PLD n ≥ 2 L 15 |
|---|---|---|
| bfcl | 33% | 37% |
| crux | 36% | 44% |
| gsm8k | 36% | 49% |
| ifeval | 36% | 56% |
| math | 34% | 40% |
| mmlu_pro | 29% | 41% |
| proc | 41% | 53% |

Selected on cal; it needs live confirmation on fresh items. For reference, the live pilot measured 38% against the 35% predicted for p1 only.

Reproduce:

```
uv run --no-project --with numpy python research/elastic_loop/router_v2/pld_sim.py
```
