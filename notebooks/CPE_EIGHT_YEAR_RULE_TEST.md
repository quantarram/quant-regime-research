# Test of the eight-year signal-picking rule (written and committed before any live outcome was scored for it)

**Rule (found 2026-12-11 on outcomes up to 2026-06-05).** Among pairwise CPE signals that already pass the own-period rule, keep a signal only if its
condition appeared (at least 5 days) in at least 8 separate calendar years, and in more than 85% of those years the move followed more often than on all
of that year's days. Computed on data to 2026-06-05, the production table's build date.

**Test.** The production table, thresholds as built. Entries after 2026-06-05, scored with the ledger's method on outcomes available now. Reported by
horizon: claimed, came true, and the any-day rate, for signals the rule keeps and drops. Overlapping windows are valid samples.

**Read as.** The rule helps if kept signals beat the any-day rate, and beat dropped signals, at the horizons with results. It does not make the claimed
figure right unless kept signals also come true near the claim.

**Forward list.** The kept signals are frozen in `cpe_eight_year_picks.parquet`, to be scored on entries from 2027-01-04 as a second, untouched test.

## Result, scored 2027-01-02 (prices to 2026-12-31): the rule did not help

| Horizon | Signals | Rows | Claimed | Came true | Any day |
|---|---|---|---|---|---|
| 63 days | kept | 195 | 83% | 24% | 30% |
| 63 days | dropped | 5,754 | 86% | 44% | 41% |
| 126 days | kept | 126 | 86% | 21% | 22% |
| 126 days | dropped | 4,701 | 87% | 38% | 38% |

21 days has only 10 kept rows. Same target and direction at 63 days: kept beat dropped in 12 of 42 cases. Kept entries beat the any-day rate in June and July
(45% against 33%) and fell well behind in August and September (14% and 11% against 26% and 32%). Gold-volatility conditions (all bullish) were the worst
(8% against 19%), but without them kept signals still trail (32% against 35%). Consistency across past years did not carry into a new market episode.
The rule is not applied to any dashboard. The frozen list is still to be scored on entries from 2027-01-04.
