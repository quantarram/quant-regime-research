Correction (2 January 2027): the signals in this paper used data from its test year.

The pairwise signal tables behind the Section 16 and 17 results were built on price data to June 2026, not to 31 December 2024. Signal weights were also partly scored on 2025 returns. The statements below that everything was frozen on data through 2024-12-31, including in Sections 2.1 and 14.2, are not correct.

Re-run with the same code, tables built only to 31 December 2024 and weights scored on data to that date, over the same 2025 window (Sharpe ratios; published figures in brackets):

- Five-sleeve hold-to-horizon: 1.142 (1.224). Same sleeves with no tilt: 1.089.
- Cross-sectional, now 49 targets instead of 61: long-tilt 1.183 (1.397), top-quartile 1.311 (1.613), score-proportional 1.301 (1.435). Equal weight of the same targets: 1.114 (1.317).
- Rival strategies on the same targets: risk parity 1.373 (1.555), trend-following 0.677 (0.956), time-series momentum 0.657 (0.822), cross-sectional momentum 0.239 (0.757).

The strategy remains ahead of no tilt and equal weight, by less. It no longer beats risk parity, and that statement is withdrawn. The randomisation-test percentages (1.8%, 2.2%) and the words "statistically significant" refer to the old tables; they were not re-run and should not be cited. The original five-sleeve result (0.560 against 0.563) was not re-run. The abstract gives 1.224 for the 61-target strategy; it is the five-sleeve figure.

Most of the top-quartile gain over equal weight falls in March to June 2025, with about 1.19 times the benchmark's market exposure. Design choices made after 2025 results were visible are not undone by this re-run.

Scripts and details: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper3_rerun_2027_01_02
