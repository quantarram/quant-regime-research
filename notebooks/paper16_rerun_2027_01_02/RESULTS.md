# Paper 16: instruments re-picked on earlier data (2027-01-02)

**What was wrong.** The five "predictable" instruments were picked with `03_correlated_decorrelated_decomposition.py` run on the whole price history, which covers the 2006–2026 test. The JPM and XLB results use Paper 12's model choice, made on its test years.

**What was done.** `rerun.py` uses the paper's own pocket measure and momentum code. With full history it reproduces the published list and figures. Then the list is rebuilt using only earlier data.

| 2006–2026 | Sharpe | Return %/yr | Worst fall | Periods ahead of no filter |
|---|---|---|---|---|
| All 12, no filter | 0.29 | 1.49 | -11.8% | – |
| Published pick (full history) | 0.32 | 1.86 | -16.2% | 3 of 5 |
| Picked once, before the test | 0.25 | 1.48 | -18.4% | 3 of 5 |
| Re-picked before each period | -0.10 | -0.73 | -40.9% | 1 of 5 |
| Published pick + crisis signal | 0.36 | 1.75 | -13.1% | 3 of 5 |
| Picked once + crisis signal | 0.28 | 1.45 | -15.0% | 3 of 5 |
| Re-picked + crisis signal | -0.05 | -0.32 | -34.3% | 2 of 5 |

Limits: before 2006, GLD and IWM had little history; re-picking leaves one instrument in two periods and none in one (counted as cash).

**Crisis signal** ([TLH, ^GVZ] → QQQ): it came from a screen on the full history, but on data before 2014 alone it had 37 signal days, all followed by an above-median rise (any day: 50%). Whether it would have been chosen from all candidates then was not tested.

| Average over buy and hold, 2022 on, %/yr | Published model | Model chosen before 2022 |
|---|---|---|
| JPM, master model | +0.78 | -3.44 |
| JPM, Kelly sizing (market exposure 1.8 → 1.9) | +27.81 | +22.49 |
| XLB, master model | +0.97 | +2.53 |
| XLB, Kelly sizing (market exposure 1.6 → 1.4) | +4.82 | +3.53 |

XLB's published model was the plain historical average.

**Not re-run:** the reinforcement-learning and genetic-algorithm search, the crisis-channel search, the crisis-episode comparison, and the block-count check (it uses the published pick).
