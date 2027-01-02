Correction (2 January 2027): the results in this paper are in-sample, not out-of-sample.

The signal tables were built on data up to 5 June 2026, which covers the whole January 2025 to June 2026 evaluation period. The per-row filter described as preventing look-ahead read each row's sample count as a position in the price history, and did not prevent it. The statements below that the results are validated out of sample are withdrawn.

Re-run with tables built only to 31 December 2024 (also applying the later FX-alignment and own-period fixes), same evaluation period:

- Bullish pairwise gold signals: stated 84.2%, came true 76.6%; on any ordinary day, 89.6%. Published: 93.0%, 97.0%, 92.9%.
- Joint gold signals: none fired in the whole period, so there is no hit rate. Published: 99.5% (any day 94.9%).
- Gold dashboard, average 63-day return: bullish days +6.74%, bearish days +5.43%, all days +6.87%. Published: +7.23% and +2.46%.
- Portfolio tilt minus neutral at 21, 63 and 126 days: -0.07%, -0.25%, -0.59% per period, ahead of neutral in 24 of 73, 21 of 67 and 19 of 58 weeks. Published: +0.10%, +0.86%, +1.21%.

Published signals that fired after 5 June 2026 (new data, outcomes to 31 December 2026): stated 87.9%, came true 1.4%; on any ordinary day, 10.0%.

The cumulative return (+30.6%) and Sharpe ratio (1.43) cannot be reproduced from the saved code and should not be cited. The 103,983 resolved instances quoted include bullish and bearish signals together (94.7% came true).

Scripts and details: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper4_rerun_2027_01_02
