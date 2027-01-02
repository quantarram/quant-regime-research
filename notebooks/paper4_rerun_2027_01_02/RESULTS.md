# Paper 4 re-run, 2027-01-02

Published figures reproduce exactly with the paper's own functions (154,725 pairwise signals, 103,983 resolved; joint 99.5%; gold replay +7.23% / +2.46%;
weekly tilt edge +0.097% / +0.855% / +1.207%). The cumulative +30.6% and Sharpe 1.43 are not produced by any saved script and do not reproduce.

**Look-ahead.** The signal tables were built once, on data to 2026-06-05, which covers the test period. The paper's guard dates each row from `n_total`, which is the
engine's sample count, not a position in the price history. 95% of sampled rows reproduce exactly from data to 06-05, about 1% from data to the guard's date.

## Bullish pairwise gold signals

| Version | Resolved | Claimed | Came true | Any ordinary day |
|---|---|---|---|---|
| A as published | 100,397 | 93.0% | 97.0% | 92.9% |
| B + FX alignment | 99,963 | 93.0% | 97.1% | 92.9% |
| C + FX + own-period rule | 3,777 | 84.2% | 93.0% | 79.6% |
| E table built to 2024-12-31, both fixes | 1,945 | 84.2% | 76.6% | 89.6% |
| E with outcomes resolved to 2026-12-31 | 6,542 | 85.6% | 26.0% | 60.5% |
| Published signals fired from 2026-06-08, outcomes to 2026-12-31 | 3,886 | 87.9% | 1.4% | 10.0% |

A to C are still in-sample. Bearish, version E: 42.5% against 22.7% any day (to June), claimed 87%; by quarter there is no consistent edge.

## Joint signals, gold dashboard, portfolio tilt (`rest.py`)

| | Published (in-sample) | Tables to 2024-12-31 |
|---|---|---|
| Joint gold signals came true | 99.5% (claimed 97.9%, any day 94.9%) | none fired (37 signals, each with a condition that never occurred) |
| Gold 63d average return: bullish / bearish / all days | +7.23 / +2.46 / +6.87% | +6.74 / +5.43 / +6.87% |
| Tilt minus neutral, 21 / 63 / 126 days | +0.10 / +0.86 / +1.21% | -0.07 / -0.25 / -0.59% |
| Weeks ahead of neutral | 36/73, 35/67, 37/58 | 24/73, 21/67, 19/58 |

Published tables on new weeks from June: joint 0.0% against 31.1% any day (168); gold bullish days -6.69% against -4.43% all days; tilt minus neutral
-0.15 / +0.18 / -0.55%.

An earlier version of this file gave 0.9% / 7.9% and 29.3% / 62.2% for the two post-June rows, from an error in joining the old and new price files; fixed in
`score.join_prices`.

Horizons are the paper's (union-calendar rows), not the own-trading-day horizons adopted in October 2026. To run: from a folder with these scripts,
`prices_raw.parquet` (dash_back prices), `prices_fx.parquet` (through `fx_align.realign_fx`), `live.parquet` (live history) and `fx_align.py`: `engine_old.py`
with `CPE_END` and `CPE_Y`, `joint_old.py` for joint tables, then `run.py`, `more.py`, `new.py`, `rest.py`.
