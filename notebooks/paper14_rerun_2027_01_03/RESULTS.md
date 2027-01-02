# Paper 14: window sweep with known outcomes only (2027-01-03)

**What was wrong.** Training rows just before each test window carry labels `horizon` days ahead, not yet known and overlapping the test labels. Short windows overlap most.

**What was done.** Climatology and tree from `66_window_sweep_bakeoff.py`, same windows; both versions scored on the same test rows.

| Mean price error %, by window (× τ*) | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 | 8 |
|---|---|---|---|---|---|---|---|---|
| Climatology, as published | 4.73 | 5.55 | 6.16 | 6.72 | 7.58 | 8.16 | 9.02 | 9.69 |
| Climatology, known outcomes | 16.21 | 16.01 | 15.87 | 15.76 | 15.60 | 15.48 | 15.24 | 15.08 |
| Tree, as published | 5.10 | 6.05 | 6.90 | 7.51 | 8.52 | 9.33 | 10.45 | 11.43 |
| Tree, known outcomes | 16.43 | 16.44 | 16.45 | 16.50 | 16.73 | 16.88 | 16.98 | 17.19 |

Predict no change: 13.55.

**Not re-run:** RL, GAN, VAE (linear and one-layer).
