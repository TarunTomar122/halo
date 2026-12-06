# specdec analysis: 30 items, serial accuracy 90.0%, serial truncated 1

| Arm | Time saved (95% CI) | Item ratio p50 / p90 | s/token ratio | Accuracy | Δ vs stock pp (95% CI) | +/− | Trunc | Verdicts |
|---|---|---|---|---|---|---|---|---|
| specp1:12:3 | 21.9% (14.2%, 28.6%) | 0.78 / 1.05 | 0.733 | 86.7% | -3.3 (-13.3, +6.7) | +1/−2 | 5 | {'near_tie': 15, 'ambiguous_tie': 14, 'state_mismatch': 1} |
| specp1:12:3:look2x15 | 35.0% (24.6%, 43.7%) | 0.71 / 1.05 | 0.639 | 90.0% | +0.0 (-10.0, +10.0) | +1/−1 | 2 | {'near_tie': 16, 'ambiguous_tie': 13, 'state_mismatch': 1} |

specp1:12:3:look2x15 vs the first spec arm: time ratio 0.831 [0.741, 0.949], accuracy Δ +3.3 pp
