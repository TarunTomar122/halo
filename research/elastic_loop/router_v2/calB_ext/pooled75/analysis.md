# specdec analysis: 75 items, serial accuracy 84.0%, serial truncated 7

| Arm | Time saved (95% CI) | Item ratio p50 / p90 | s/token ratio | Accuracy | Δ vs stock pp (95% CI) | +/− | Trunc | Verdicts |
|---|---|---|---|---|---|---|---|---|
| specp1:12:3 | 35.8% (30.4%, 42.1%) | 0.63 / 0.78 | 0.685 | 86.7% | +2.7 (+0.0, +6.7) | +2/−0 | 6 | {'near_tie': 42, 'ambiguous_tie': 17, 'identical': 16} |
| specp1:12:3:look2x15 | 48.2% (43.5%, 52.4%) | 0.57 / 0.72 | 0.568 | 85.3% | +1.3 (-2.7, +5.3) | +2/−1 | 5 | {'near_tie': 41, 'ambiguous_tie': 13, 'identical': 17, 'state_mismatch': 4} |

specp1:12:3:look2x15 vs the first spec arm: time ratio 0.807 [0.746, 0.876], accuracy Δ -1.3 pp
