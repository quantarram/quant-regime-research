Correction (3 January 2027): the main result of this paper does not hold.

The "fresh" model was trained on the days just before each test window, using returns 21 to 252 days ahead. Those outcomes were not known when the test window began and overlap the returns being predicted. The "stale" model was affected too.

Re-run with the same model, inputs and window sizes, training only on outcomes already known (average absolute error of the return over 12 instruments, percentage points; lower is better):

- Multifractal inputs: fresh 16.2 (published setup 4.0), older window 16.5, predicting no change 14.0.
- Past returns only: fresh 19.8 (published setup 5.5), older window 20.3, predicting no change 16.0.

Fresh and older training come out about equal and both do worse than predicting no change. The claims that a model trained within the predictability limit tracks the instrument closely, and that the limit gives a training-window rule, are withdrawn.

Code and results: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper13_rerun_2027_01_03
