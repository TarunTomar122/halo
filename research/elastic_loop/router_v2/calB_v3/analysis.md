# specdec analysis: 42 items, serial accuracy 81.0%, serial truncated 5

| Arm | Time saved (95% CI) | Item ratio p50 / p90 | s/token ratio | Accuracy | Δ vs stock pp (95% CI) | +/− | Trunc | Verdicts |
|---|---|---|---|---|---|---|---|---|
| specp1:12:3 | 37.4% (29.1%, 46.6%) | 0.61 / 0.77 | 0.687 | 83.3% | +2.4 (+0.0, +7.1) | +1/−0 | 4 | {'near_tie': 27, 'ambiguous_tie': 9, 'identical': 6} |
| specp1:12:3:look2x15 | 49.5% (42.8%, 55.3%) | 0.56 / 0.69 | 0.555 | 81.0% | +0.0 (-4.8, +4.8) | +1/−1 | 4 | {'near_tie': 26, 'ambiguous_tie': 8, 'identical': 6, 'state_mismatch': 2} |
| specp1:12:3:look2x15@4608 | 43.8% (36.4%, 51.6%) | 0.59 / 0.74 | 0.518 | 81.0% | +0.0 (-4.8, +4.8) | +1/−1 | 4 | {'near_tie': 26, 'ambiguous_tie': 8, 'identical': 6, 'state_mismatch': 2} |
|  ↳ equal-time claim | {'wall_upper_le_1': True, 'acc_lower_gt_0': False, 'holds': False} | | | | | | | |

specp1:12:3:look2x15 vs the first spec arm: time ratio 0.807 [0.719, 0.909], accuracy Δ -2.4 pp

specp1:12:3:look2x15@4608 vs the first spec arm: time ratio 0.898 [0.788, 1.006], accuracy Δ -2.4 pp
