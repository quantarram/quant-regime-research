# Paper 4 pairwise calibration, re-run 2027-01-02

Published: gold signals (GC=F, GLD, IAU), January 2025 to June 2026, "97.0% came true against 93.0% claimed". Reproduced exactly with the paper's own functions
(154,725 signals, 103,983 resolved; 103,983 is all signals at 94.7%, the 97.0% is the 100,397 bullish ones).

**Look-ahead.** The signal table was built once, on data to 2026-06-05, which covers the test period. The paper's guard dates each row from `n_total`, which is the
engine's sample count, not a position in the price history. 95% of sampled rows reproduce exactly from data to 06-05, about 1% from data to the guard's date.

| Bullish signals | Resolved | Claimed | Came true | Any ordinary day |
|---|---|---|---|---|
| A as published | 100,397 | 93.0% | 97.0% | 92.9% |
| B + FX alignment | 99,963 | 93.0% | 97.1% | 92.9% |
| C + FX + own-period rule | 3,777 | 84.2% | 93.0% | 79.6% |
| E table built to 2024-12-31, both fixes | 1,945 | 84.2% | 76.6% | 89.6% |
| E with outcomes resolved to 2026-12-31 | 6,329 | 85.6% | 29.3% | 62.2% |

Bearish, version E: 42.5% against 22.7% any day (to June), 46.7% against 35.6% (to December), claimed 87%. By quarter there is no consistent edge; the pooled gap
comes from more signals firing in 2026 Q1, when gold fell.

A to C are still in-sample. Horizons are the paper's (union-calendar rows), not the own-trading-day horizons adopted in October 2026. Not re-run: the paper's joint
signals (99.5%) and portfolio tilt (+30.6% against +17.4%), which read tables built the same way.

Run from a folder holding these scripts plus `prices_raw.parquet` (dash_back prices), `prices_fx.parquet` (the same through `fx_align.realign_fx`),
`live.parquet` (origin/main live history) and `fx_align.py`: `engine_old.py` with `CPE_END`, `CPE_Y="GC=F,GLD,IAU"`, then `run.py`, then `more.py`.

## Data the table had never seen (signals from 2026-06-08, outcomes to 2026-12-31, `new.py`)

Published signals, bullish: 3,262 resolved, claimed 87.7%, came true 0.9%, any ordinary day 7.9%. Bitcoin ETF conditions are 3,135 of them. Gold fell over this stretch, and only the shorter horizons have resolved.
