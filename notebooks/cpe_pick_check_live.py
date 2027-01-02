"""Pick on data to a cut-off, check on cut-off..2026-06-05, score live from 2026-06-08.

usage (run from the notebooks folder):
  oos.py validate         live scorer on the production table must reproduce the performance monitor
  oos.py 2020 2018 2022   score the table built to 31 Dec of each year
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import cpe_own_period as op
import horizon_calendar as hc

OUT = os.path.dirname(os.path.abspath(__file__))
CHECK_END = pd.Timestamp("2026-06-05")
MIN_CHECK_DAYS = 30
COND = ["X", "tau_past", "q_X", "direction"]


class Series:
    """Own-day past and forward moves of one price panel, and thresholds taken from data to `thr_end`."""

    def __init__(self, prices, thr_end):
        self.p, self.thr_end = prices, thr_end
        self._i, self._f, self._q = {}, {}, {}

    def inc(self, t, tau):
        if (t, tau) not in self._i:
            self._i[(t, tau)] = hc.own_increment(self.p, t, tau)
        return self._i[(t, tau)]

    def fwd(self, t, tau):
        if (t, tau) not in self._f:
            self._f[(t, tau)] = hc.own_forward(self.p, t, tau)
        return self._f[(t, tau)]

    def thr(self, t, tau, q):
        k = (t, tau, round(q, 10))
        if k not in self._q:
            # thresholds use the move computed on data to thr_end only (a past move never looks forward)
            self._q[k] = self.inc(t, tau)[self.p.index <= self.thr_end].quantile(k[2])
        return self._q[k]


def check(table, s, cutoff):
    """Each picked row on the later stretch: share of tail days followed by the event, against all days."""
    window = np.asarray(s.p.index > cutoff)
    n = np.zeros(len(table), int)
    cpe, base = np.full(len(table), np.nan), np.full(len(table), np.nan)
    for (y, tf, tp, x, d), g in table.groupby(["Y", "tau_future", "tau_past", "X", "direction"], sort=False):
        f = s.fwd(y, int(tf)).values
        v = s.inc(x, int(tp)).values
        ok = window & ~np.isnan(f) & ~np.isnan(v)
        if not ok.any():
            continue
        f, v = f[ok], v[ok]
        for i, qx, qy in zip(g.index, g["q_X"], g["q_Y"]):
            if d == "bullish":
                tail, ev = v > s.thr(x, int(tp), qx), f > s.thr(y, int(tf), qy)
            else:
                tail, ev = v < s.thr(x, int(tp), 1 - qx), f < s.thr(y, int(tf), 1 - qy)
            n[i] = tail.sum()
            base[i] = ev.mean()
            if n[i]:
                cpe[i] = ev[tail].mean()
    return n, cpe, base


def live(table, s):
    """The ledger's method: each first day in the tail after CHECK_END, fanned out to every row of that condition."""
    events = []
    for (x, tp), grp in table[COND].drop_duplicates().groupby(["X", "tau_past"]):
        inc = s.inc(x, int(tp))
        if inc[s.p.index <= s.thr_end].notna().sum() < 100:
            continue
        for q, d in zip(grp["q_X"], grp["direction"]):
            fire = inc > s.thr(x, int(tp), q) if d == "bullish" else inc < s.thr(x, int(tp), 1 - q)
            fire = fire[inc.notna()]
            onset = fire & ~fire.shift(1, fill_value=False)
            for dt in onset[onset & (onset.index > CHECK_END)].index:
                events.append((dt, x, tp, q, d))
    ev = pd.DataFrame(events, columns=["entry_date"] + COND)
    rows = ev.merge(table.reset_index().rename(columns={"index": "row"}), on=COND)
    rows["event"], rows["live_base"] = np.nan, np.nan
    for (y, tf, qy, d), g in rows.groupby(["Y", "tau_future", "q_Y", "direction"], sort=False):
        tf = int(tf)
        own = s.p[y].dropna()
        fwd = s.fwd(y, tf)
        thr = s.thr(y, tf, qy if d == "bullish" else 1 - qy)
        pos = pd.Series(np.arange(len(own)), index=own.index).reindex(g["entry_date"]).values
        f = fwd.reindex(g["entry_date"]).values
        good = ~np.isnan(pos) & (pos + tf <= len(own) - 1) & ~np.isnan(f)
        if not good.any():
            continue
        w = fwd[fwd.index > CHECK_END].dropna().values
        hit = (f > thr) if d == "bullish" else (f < thr)
        rows.loc[g.index[good], "event"] = hit[good].astype(float)
        rows.loc[g.index[good], "live_base"] = (w > thr).mean() if d == "bullish" else (w < thr).mean()
    return rows[rows["event"].notna()]


def live_prices():
    p = pd.read_parquet("multiasset_prices_live_history.parquet")
    return p[p.index < pd.Timestamp("2026-12-10")]


def validate():
    t = pd.read_parquet("cpe_results.parquet")
    t = op.annotate(t, "pairwise")
    r = live(t, Series(live_prices(), CHECK_END))
    for tf in (21, 63, 126):
        for name, flag in (("kept", True), ("dropped", False)):
            g = r[(r["tau_future"] == tf) & (r["own_ok"] == flag)]
            print(f"{tf:>4}d {name:7} rows {len(g):>5}  came true {g['event'].mean():.4f}  any day {g['live_base'].mean():.4f}")


def run(year):
    cutoff = pd.Timestamp(f"{year}-12-31")
    table = pd.read_parquet(os.path.join(OUT, f"table_{year}.parquet")).reset_index(drop=True)
    # 1. pick: engine rule (already applied) plus the own-period rule, all on data to the cut-off
    base, cpe, n = op.pairwise_rows(op._Panel(cutoff), table)
    assert (n == table["n_condition"].values).mean() > 0.999 and (np.abs(cpe - table["CPE"]) < 5e-4).mean() > 0.999
    picked = table[table["CPE"] / base >= op.MIN_LIFT_OWN].reset_index(drop=True)
    picked["sel_base"] = base[table["CPE"] / base >= op.MIN_LIFT_OWN]
    # 2. check on the later stretch, outcomes ending by CHECK_END
    frozen = op._Panel(CHECK_END).prices
    s = Series(frozen, cutoff)
    picked["chk_n"], picked["chk_cpe"], picked["chk_base"] = check(picked, s, cutoff)
    lift = picked["chk_cpe"] / picked["chk_base"]
    picked["verdict"] = np.select(
        [picked["chk_n"] < MIN_CHECK_DAYS, (picked["chk_cpe"] >= 0.80) & (lift >= op.MIN_LIFT_OWN),
         picked["chk_cpe"] > picked["chk_base"]],
        ["not checkable", "held", "partly"], "failed")
    picked.to_parquet(os.path.join(OUT, f"picked_{year}.parquet"), index=False)
    # 3. live, with the thresholds as picked; and again with thresholds refreshed to CHECK_END
    for label, thr_end in (("as_picked", cutoff), ("refreshed", CHECK_END)):
        r = live(picked, Series(live_prices(), thr_end))
        r.to_parquet(os.path.join(OUT, f"live_{year}_{label}.parquet"), index=False)
    print(f"\n######## cut-off {year}: engine rows {len(table):,} -> picked {len(picked):,}")
    print(picked["verdict"].value_counts().to_string())


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate()
    else:
        for y in sys.argv[1:]:
            run(int(y))
