Correction (3 January 2027): the generative downscaler's reported value does not hold, and the other figures are wrong.

Every model, including the plain average and the downscaler's central forecast, was trained on the days just before each test window, using returns 21 to 252 days ahead. Those outcomes were not known at that point and overlap the returns being predicted.

Re-run of the main comparison, training only on outcomes already known (average over 12 instruments, % of price; lower is better):

- Central forecast: every method about 62 (published about 18), against 52 for predicting no change.
- Range forecast (CRPS): downscaler 48, plain average of the training window 57.
- A plain range taken from past returns over the same long history the downscaler is calibrated on: 35. The downscaler beats it on 1 of 12 instruments.

So the downscaler adds nothing over using past returns directly. The loss-function experiments use the same training rows and were not re-run.

Code and results: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper15_rerun_2027_01_03
