# Test of the eight-year signal-picking rule (written and committed before any live outcome was scored for it)

**Rule (found 2026-12-11 on outcomes up to 2026-06-05).** Among pairwise CPE signals that already pass the own-period rule, keep a signal only if its
condition appeared (at least 5 days) in at least 8 separate calendar years, and in more than 85% of those years the move followed more often than on all
of that year's days. Computed on data to 2026-06-05, the production table's build date.

**Test.** The production table, thresholds as built. Entries after 2026-06-05, scored with the ledger's method on outcomes available now. Reported by
horizon: claimed, came true, and the any-day rate, for signals the rule keeps and drops. Overlapping windows are valid samples.

**Read as.** The rule helps if kept signals beat the any-day rate, and beat dropped signals, at the horizons with results. It does not make the claimed
figure right unless kept signals also come true near the claim.

**Forward list.** The kept signals are frozen in `cpe_eight_year_picks.parquet`, to be scored on entries from 2027-01-04 as a second, untouched test.
