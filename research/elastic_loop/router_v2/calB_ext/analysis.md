# specdec analysis: 33 items, serial accuracy 87.9%, serial truncated 2

| Arm | Time saved (95% CI) | Item ratio p50 / p90 | s/token ratio | Accuracy | Δ vs stock pp (95% CI) | +/− | Trunc | Verdicts |
|---|---|---|---|---|---|---|---|---|
| specp1:12:3 | 33.5% (28.6%, 37.6%) | 0.65 / 0.78 | 0.683 | 90.9% | +3.0 (+0.0, +9.1) | +1/−0 | 2 | {'identical': 10, 'near_tie': 15, 'ambiguous_tie': 8} |
| specp1:12:3:look2x15 | 46.2% (39.9%, 51.4%) | 0.57 / 0.72 | 0.588 | 90.9% | +3.0 (+0.0, +9.1) | +1/−0 | 1 | {'identical': 11, 'near_tie': 15, 'state_mismatch': 2, 'ambiguous_tie': 5} |

specp1:12:3:look2x15 vs the first spec arm: time ratio 0.808 [0.736, 0.887], accuracy Δ +0.0 pp
