"""
Unbeaten Stock screen: the locked stock selection rule (frozen 2026-11-28). Engine only -- build_small_wins.py runs it
daily and applies the exit. The "match" below is how a stock's record is built; it is not how the paper trade is closed.

A "match": once a week, buy at the next day's close and hold 252 trading days. It is a WIN if the price (dividends
included) ends higher than the buy price after a 0.05% cost, otherwise a LOSS. Only finished matches count.

A stock is picked only when ALL THREE are true on the weekly signal day:
  1. stock record            : won >= 154 of its last 156 finished matches
  2. same-conditions record  : won >= 96 of its last 104 finished matches that began with SPY on today's side of its
                               200-day average
  3. market record           : SPY itself won >= 102 of its last 104 finished matches
Of those passing, the top combined rank (exact ties: alphabetical) that has no open pick is THE pick of the week.
Do not change these numbers: the live ledger is the test of this rule.
"""
import numpy as np
import pandas as pd

HOLD = 252
KNOWN_AFTER = int(np.ceil((HOLD + 1) / 5))      # weekly steps until a match result is known (51)
COST = 0.0005
N_STOCK, MIN_STOCK = 156, 154
N_SAME, MIN_SAME = 104, 96
N_MKT, MIN_MKT = 104, 102
ANCHOR_SIGNAL_DAY = pd.Timestamp("2026-11-24")  # weekly signal days are every 5th SPY trading day, counted from here


def _shift(a, k):
    out = np.full_like(a, np.nan)
    out[k:] = a[:-k]
    return out


def _wins(a, n):
    """Number of wins in the last n known matches (NaN unless all n exist)."""
    return pd.DataFrame(a).rolling(n, min_periods=n).sum().values


def signal_positions(spy):
    anchor = spy.index.get_loc(ANCHOR_SIGNAL_DAY)
    return np.arange(anchor % 5, len(spy), 5)


def compute(spy, adj, positions=None):
    """spy: adjusted close on SPY's trading days. adj: adjusted closes (same index, columns = tickers).
    Returns weekly matrices of win counts known on each signal day."""
    iw = signal_positions(spy) if positions is None else positions
    px, s = adj.values, spy.values
    n_w, n_s = len(iw), adj.shape[1]
    ent, ex = iw + 1, iw + 1 + HOLD
    ok = ex < len(spy)
    y = np.full((n_w, n_s), np.nan)
    ym = np.full(n_w, np.nan)
    r = px[ex[ok]] / px[ent[ok]] - 1 - COST
    y[ok] = np.where(np.isfinite(r), (r > 0).astype(float), np.nan)
    ym[ok] = (s[ex[ok]] / s[ent[ok]] - 1 - COST > 0).astype(float)
    up = (spy > spy.rolling(200).mean()).values[iw]
    k = KNOWN_AFTER
    stock = _wins(_shift(y, k), N_STOCK)
    market = _wins(_shift(ym[:, None], k), N_MKT)[:, 0]
    same = np.full((n_w, n_s), np.nan)
    for v in (True, False):
        ks = np.where(up == v)[0]
        m = _wins(y[ks], N_SAME)
        b = np.where(up == v)[0]
        pos = np.searchsorted(ks, b - k, side="right") - 1
        good = pos >= 0
        same[b[good]] = m[pos[good]]
    return dict(iw=iw, dates=spy.index[iw], stock=stock, same=same, market=market, up=up, y=y)


def qualify(M, eligible):
    """eligible: weeks x stocks bool. Returns (pass mask, ranking score)."""
    mkt_on = np.nan_to_num(M["market"], nan=-1) >= MIN_MKT
    mask = (eligible & (np.nan_to_num(M["stock"], nan=-1) >= MIN_STOCK)
            & (np.nan_to_num(M["same"], nan=-1) >= MIN_SAME) & mkt_on[:, None])
    score = 0
    for a in (M["same"] / N_SAME, M["stock"] / N_STOCK, np.repeat((M["market"] / N_MKT)[:, None], eligible.shape[1], 1)):
        score = score + np.nan_to_num(pd.DataFrame(np.where(eligible, a, np.nan)).rank(axis=1, pct=True).values)
    return mask, score


def ordered(mask_row, score_row):
    """Column indices of passing stocks, best first; exact ties keep column (alphabetical) order."""
    c = np.where(mask_row)[0]
    return c[np.lexsort((c, -score_row[c]))]
