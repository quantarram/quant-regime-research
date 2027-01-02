# Paper 15: training only on known outcomes (2027-01-03)

**What was wrong.** Scripts 73–78 train on the rows just before each test window, whose labels are returns `horizon` days ahead, not yet known and overlapping the test labels.

**What was done.** `78_fair_uncertainty_comparison.py` run as published (reproduces: downscaler loses to climatology's own spread on 7 of 12) and with training rows ending `horizon` rows earlier. Two plain baselines added on the same test windows.

| Mean over 12 instruments, % of price | Central, published | Central, known | Range (CRPS), published | Range, known |
|---|---|---|---|---|
| Climatology (training window) | 17.73 | 62.15 | 14.02 | 57.36 |
| Overfit tree | 19.03 | 62.64 | 19.03 | 62.64 |
| RL | 17.71 | 62.14 | 17.60 | 62.03 |
| GAN | 17.73 | 62.14 | 17.42 | 61.82 |
| VAE | 21.32 | 67.08 | 21.27 | 67.02 |
| Generative downscaler | 17.73 | 62.15 | 14.56 | 48.20 |
| Predict no change | – | 52.12 | – | – |
| Past returns, long history | – | – | – | **35.02** |

The downscaler beats the training-window climatology on 12 of 12 with known outcomes, and the long-history range on 1 of 12.

**Not re-run:** the quantile and Lq loss experiments (73, 74). `rerun.py` reproduces everything here.
