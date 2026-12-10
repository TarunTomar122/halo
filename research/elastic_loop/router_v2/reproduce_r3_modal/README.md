# reproduce.sh, REPEATS=3, on one Modal H200

`bash research/elastic_loop/router_v2/reproduce.sh` with `REPEATS=3`, run on 2026-12-10 from a `git archive` of
commit `2c0589b4` (branch `inkling-selfspec`, [`CODE_COMMIT`](CODE_COMMIT)) in the Halo image `hopper-1.3.0`, on one
Modal H200. Launcher: [`modal_repro_r3.py`](modal_repro_r3.py). Mini (`fcd43a42`) was read from a Modal Volume cache
(`HF_HOME` on the volume, so the script's download step found every file cached); the p1 adapter (`a514a816`) was
downloaded from the Hub as the script does. No token was sent. Everything else is the script as committed.

| Repeat | Stock, s (6 items) | Router, s (6 items) | Speed-up | Time saved [95% CI] | Correct, stock / router | Token-identical |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 206.9 | 114.6 | 1.81x | 44.6% [38.5, 50.7] | 6/6 / 6/6 | 3/6 |
| 2 | 208.9 | 114.3 | 1.83x | 45.3% [37.8, 52.0] | 6/6 / 6/6 | 3/6 |
| 3 | 207.5 | 112.7 | 1.84x | 45.7% [39.4, 52.3] | 6/6 / 6/6 | 3/6 |

Mean time saved over the three repeats: 45.2%. Non-finite logits: 0 in every repeat. The script exited 0 (every
repeat paired every item). Whole run: 1,157 s of script wall clock, about $2.22 of Modal H200 time ([`cost.json`](cost.json)).

Files: `r1/`, `r2/`, `r3/` (the script's `summary.json`, `pairs.jsonl`, `records.jsonl`, `meta.json`,
`fingerprint.json` of each repeat) and [`reproduce.log`](reproduce.log) (the script's full output).
`fingerprint.json` shows `code_commit: unknown` because a `git archive` has no `.git`; `CODE_COMMIT` holds the commit.
