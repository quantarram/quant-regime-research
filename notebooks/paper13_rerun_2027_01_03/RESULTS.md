# Paper 13: training only on known outcomes (2027-01-03)

**What was wrong.** `64_good_vs_stale_test.py` trains on the rows just before each test window, whose labels are returns `horizon` (21–252) days ahead. Those were not known at the test date and overlap the test labels. The stale window has the same problem when the horizon is longer than its gap.

**What was done.** Same model, inputs, windows. Training rows end `horizon` rows before the test window; the older window ends a further 2 × τ* earlier. The first fold differs slightly because it needs more history.

| Mean absolute error of the return, % points, 12 instruments | Multifractal inputs | Past returns only |
|---|---|---|
| Fresh, as published | 4.04 | 5.54 |
| Older window, as published | 10.18 | 11.88 |
| Fresh, known outcomes only | 16.22 | 19.83 |
| Older window, known outcomes only | 16.46 | 20.33 |
| Predict no change | 14.03 | 15.97 |

Fresh is lower than older on 9 and 8 of 12 instruments, by very little. `rerun.py` reproduces this; per instrument in `results.csv`.
