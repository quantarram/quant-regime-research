"""
Own-period base rate for every row of the frozen CPE tables.

The engines measure lift as CPE / (1 - q_Y): the event's frequency over Y's whole history. A predictor with a short
history (a crypto ETF, say) only exists in one stretch of that history, so a Y that simply did well during the stretch
clears the lift bar whatever the predictor does. Up to 2026-06-05 gold's 126-day move beat its long-run median on every
day on which IBIT existed, so "GC=F after an IBIT up-day: CPE 1.00, lift 2.0" says nothing about IBIT.

base_own = frequency of the same event over the same engine sample, on every date on which the predictor (all predictors,
           for a joint row) has a reading -- the engine's CPE without the tail condition.
lift_own = CPE / base_own, held to the same bar as lift (1.5).

This does not rewrite cpe_results.parquet / joint_cpe_results.parquet. It writes one sidecar per table, row-aligned and
stamped with the table's hash, and `keep()` drops the rows that fail. Run it after every table rebuild; keep() refuses a
sidecar that belongs to a different table.

  python cpe_own_period.py                 # (re)build both sidecars and check they reproduce the tables
"""
import hashlib
import os

import numpy as np
import pandas as pd

import fx_align
import horizon_calendar as hc

HERE = os.path.dirname(os.path.abspath(__file__))
PRICES_PATH = os.path.join(HERE, "multiasset_prices.parquet")
# last date each frozen table saw: the pairwise engine was run to 2026-06-05, the joint engine on the whole panel
TABLE_ENDS = {"pairwise": pd.Timestamp("2026-06-05"), "joint": None}
MIN_LIFT_OWN = 1.5
JOINT_TAU_LIST = [1, 5, 10, 21, 63, 126, 252, 300]   # joint_cpe_engine.TAU_LIST
TABLES = {"pairwise": "cpe_results.parquet", "joint": "joint_cpe_results.parquet"}


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()[:10]


def _sidecar(kind):
    return os.path.join(HERE, f"cpe_own_period_{kind}.parquet")


def annotate(table, kind="pairwise"):
    """A freshly loaded, unfiltered table with base_own, lift_own and own_ok (lift_own >= MIN_LIFT_OWN) added."""
    side = pd.read_parquet(_sidecar(kind))
    sha = _sha(os.path.join(HERE, TABLES[kind]))
    if side["table_sha"].iloc[0] != sha or len(side) != len(table):
        raise RuntimeError(f"{os.path.basename(_sidecar(kind))} does not belong to the current {TABLES[kind]}: "
                           "run `python cpe_own_period.py`")
    out = table.copy()
    out["base_own"] = side["base_own"].values
    out["lift_own"] = side["lift_own"].values
    out["own_ok"] = out["lift_own"] >= MIN_LIFT_OWN
    return out


def keep(table, kind="pairwise"):
    """The rows that pass: the signals the dashboards use."""
    out = annotate(table, kind)
    return out[out["own_ok"]].drop(columns="own_ok").reset_index(drop=True)


class _Panel:
    def __init__(self, end):
        # the panel the tables were built from: the frozen download with FX bars moved onto their own dates
        p = fx_align.apply_if_needed(pd.read_parquet(PRICES_PATH))
        self.prices = p[p.index <= end] if end is not None else p
        self._inc, self._fwd, self._thr_x, self._thr_y, self._any = {}, {}, {}, {}, {}

    def inc(self, tau):
        if tau not in self._inc:
            self._inc[tau] = pd.DataFrame({t: hc.own_increment(self.prices, t, tau) for t in self.prices.columns},
                                          index=self.prices.index)
            self._any[tau] = self._inc[tau].notna().any(axis=1).values
        return self._inc[tau]

    def x(self, name, tau):
        return self.inc(tau)[name].values

    def x_threshold(self, name, tau, q):
        k = (name, tau, q)
        if k not in self._thr_x:
            self._thr_x[k] = self.inc(tau)[name].quantile(q)
        return self._thr_x[k]

    def fwd(self, y, tau):
        if (y, tau) not in self._fwd:
            self._fwd[(y, tau)] = hc.own_forward(self.prices, y, tau)
        return self._fwd[(y, tau)]

    def y_threshold(self, y, tau, q):
        # the engine takes Y's threshold from the PAST-increment panel of the same tau
        return self.x_threshold(y, tau, q)

    def any_predictor(self, tau):
        self.inc(tau)
        return self._any[tau]


def _event(panel, y, tf, qy, direction, mask):
    f = panel.fwd(y, tf).values[mask]
    if direction == "bullish":
        return f > panel.y_threshold(y, tf, round(qy, 10))
    return f < panel.y_threshold(y, tf, round(1 - qy, 10))


def _tail(panel, x, tp, qx, direction, mask):
    v = panel.x(x, tp)[mask]
    if direction == "bullish":
        return v > panel.x_threshold(x, tp, round(qx, 10))
    return v < panel.x_threshold(x, tp, round(1 - qx, 10))


def pairwise_rows(panel, table):
    base, cpe, n = np.full(len(table), np.nan), np.full(len(table), np.nan), np.zeros(len(table), int)
    table = table.reset_index(drop=True)
    for (y, tf, tp), g in table.groupby(["Y", "tau_future", "tau_past"], sort=False):
        tf, tp = int(tf), int(tp)
        common = panel.fwd(y, tf).notna().values & panel.any_predictor(tp)
        for (qy, d, x), gg in g.groupby(["q_Y", "direction", "X"], sort=False):
            valid = ~np.isnan(panel.x(x, tp)[common])
            ev = _event(panel, y, tf, qy, d, common)
            base[gg.index] = ev[valid].mean()
            for i, qx in zip(gg.index, gg["q_X"]):
                cond = valid & _tail(panel, x, tp, qx, d, common)
                n[i] = cond.sum()
                cpe[i] = ev[cond].mean() if n[i] else np.nan
    return base, cpe, n


def joint_rows(panel, table):
    base, cpe, n = np.full(len(table), np.nan), np.full(len(table), np.nan), np.zeros(len(table), int)
    for i, r in enumerate(table.itertuples()):
        tps = [int(t) for t in r.tau_pasts]
        tf = int(r.tau_future)
        common = panel.fwd(r.Y, tf).notna().values.copy()
        for tau in JOINT_TAU_LIST:          # the joint engine intersects the sample over every tau it uses
            common &= panel.any_predictor(tau)
        valid = np.ones(common.sum(), bool)
        cond = np.ones(common.sum(), bool)
        for x, tp, qx in zip(r.predictors, tps, r.q_Xs):
            valid &= ~np.isnan(panel.x(x, tp)[common])
            cond &= _tail(panel, x, tp, qx, r.direction, common)
        cond &= valid
        ev = _event(panel, r.Y, tf, r.q_Y, r.direction, common)
        base[i] = ev[valid].mean()
        n[i] = cond.sum()
        cpe[i] = ev[cond].mean() if n[i] else np.nan
    return base, cpe, n


def build():
    for kind, name in TABLES.items():
        panel = _Panel(TABLE_ENDS[kind])
        table = pd.read_parquet(os.path.join(HERE, name))
        cpe_col, n_col, fn = ("CPE", "n_condition", pairwise_rows) if kind == "pairwise" else ("joint_CPE", "n_joint", joint_rows)
        base, cpe, n = fn(panel, table)
        same_n = float((n == table[n_col].values).mean())
        same_cpe = float((np.abs(cpe - table[cpe_col].values) < 5e-4).mean())
        side = pd.DataFrame({"base_own": base, "lift_own": table[cpe_col].values / base,
                             "table_sha": _sha(os.path.join(HERE, name))})
        if min(same_n, same_cpe) < 0.999:
            raise RuntimeError(f"{kind}: this panel does not reproduce {name} (n {same_n:.2%}, CPE {same_cpe:.2%})")
        side.to_parquet(_sidecar(kind), index=False)
        ok = side["lift_own"] >= MIN_LIFT_OWN
        print(f"{kind:8}: {len(table):,} rows | reproduces n {same_n:.2%}, CPE {same_cpe:.2%} | "
              f"pass own-period lift >= {MIN_LIFT_OWN}: {ok.sum():,} ({ok.mean():.1%})")


if __name__ == "__main__":
    build()
