# Paper 3 re-run with signal tables built to 31 December 2024 (2 January 2027)

Paper: https://zenodo.org/records/20815386 (v2). The paper states that every signal was built from data
to 2024-12-31. The pairwise tables behind its Section 16 and 17 results were built from data to June 2026:
they rebuild row for row from the full price file, and only 1-7% of sampled rows match data to 2024.
Episode weights were also partly scored on 2025 returns (episodes late in 2024).

## Method
Code and prices from commit 56c97f50.
1. Control: rebuilding from the full price file returns the committed tables row for row
   (10,673 and 650 at "standard"; 11,091 and 661 at "weak").
2. The price file is cut at 2024-12-31 and the same engines are run.
3. Episode weights are computed from the cut file. The walk-forward then runs over 2025.

## 2025 results: Sharpe (total return)

| | Published | Corrected |
|---|---|---|
| Five sleeves, hold-to-horizon | 1.224 (18.77%) | 1.142 (17.56%) |
| Five sleeves, no tilt | 1.089 (16.55%) | 1.089 (16.55%) |
| Cross-sectional, long-tilt | 1.397 (17.41%) | 1.183 (15.86%) |
| Cross-sectional, top quartile | 1.613 (24.58%) | 1.311 (21.32%) |
| Cross-sectional, score-proportional | 1.435 (22.09%) | 1.301 (21.03%) |
| Equal weight of the same targets | 1.317 (14.45%) | 1.114 (14.11%) |
| Risk parity, same targets | 1.555 (10.06%) | 1.373 (10.52%) |
| Trend-following, same targets | 0.956 (10.10%) | 0.677 (7.91%) |
| Time-series momentum, same targets | 0.822 (8.45%) | 0.657 (7.72%) |
| Cross-sectional momentum, same targets | 0.757 (11.24%) | 0.239 (2.76%) |
| SPY buy-and-hold | 0.955 (18.01%) | 0.955 (18.01%) |

The corrected target list has 49 names (published 61). The strategy stays ahead of no tilt and equal
weight by less, and **no longer beats risk parity**. Five-sleeve figures use the "standard" filter level
and cross-sectional figures "weak", as the published ones do; the other level gives similar numbers.
Top-quartile beta to its equal-weight benchmark: 1.26 published, 1.19 corrected. Most of the gain over
equal weight falls in March to June 2025.

With the later FX date alignment applied as well: five sleeves 1.142, top quartile 1.323, equal weight
1.106, risk parity 1.374.

## Not covered
- Design choices made after 2025 results were visible (economic prior, history floor, neutral weights).
- The shuffle-test percentages (1.8%, 2.2%): not re-run; they belong to the old tables.
- The original five-sleeve result (0.560 against 0.563): its tables were not saved.
- The August 2026 multi-year and breadth tests used a list built on full data and have not been re-run.

## Files
`setup.sh` rebuilds everything from the repository history. `recount.py` recounts sampled rows with
independent code (250 rows per table, 100% match). `cpe_results_cut_*` and `joint_cpe_results_cut_*`
are the corrected tables.
