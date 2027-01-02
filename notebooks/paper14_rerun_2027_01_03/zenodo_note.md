Correction (3 January 2027): the finding that error grows when the training window passes the predictability limit does not hold.

Every model was trained on the days just before each test window, using returns 21 to 252 days ahead. Those outcomes were not known at that point and overlap the returns being predicted. Shorter windows overlap more, which produced the pattern.

Re-run for the plain average (climatology) and the decision tree, training only on outcomes already known (average price error over 12 instruments, %):

- Training window of half the limit: average 16.2 (published setup 4.7), tree 16.4 (5.1).
- Training window of eight times the limit: average 15.1 (published setup 9.7), tree 17.2 (11.4).
- Predicting no change: 13.6.

The plain average improves with a longer window. The degradation claim and the claim of close tracking within the limit are withdrawn. The reinforcement-learning, GAN and VAE models were not re-run; the comparison between architectures was made with the same flawed training rows.

Code and results: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper14_rerun_2027_01_03
