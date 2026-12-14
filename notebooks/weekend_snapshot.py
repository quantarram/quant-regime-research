"""Drop weekend bars that are only a Sunday-evening futures snapshot.

Yahoo can return a bar dated Sunday for a futures contract: the first minutes of the Monday session, which opens at 18:00 New York time on Sunday.
It is not a close, and the stored panel keeps weekday-only markets empty on Saturdays and Sundays. A column that has weekend bars only now and then
(fewer than 3 in the whole download, where crypto has about 120) gets its weekend bars set to NaN before the download is merged into the history.
Added 2026-12-14: a Sunday bar for gold, silver, oil, copper, gas, platinum, the dollar index and three grains entered the history on 2026-12-14 and moved
the gold score from 49.5 to 38.3 with no market session behind it.
"""
import numpy as np


def drop_weekend_snapshots(raw):
    we = raw.index.dayofweek >= 5
    if not we.any():
        return raw
    raw = raw.copy()
    n_weekend = raw.loc[we].notna().sum()
    for col in raw.columns:
        if 0 < n_weekend[col] < 3:
            raw.loc[we, col] = np.nan
    return raw
