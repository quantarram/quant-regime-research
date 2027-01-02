"""Recount a sample of rows of the rebuilt tables with code independent of the engines, using prices to 2024-12-31 only.
usage (from the repository root): python notebooks/paper3_rerun_2027_01_02/recount.py"""
import io, os, subprocess, warnings, numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); END = pd.Timestamp("2024-12-31")
RATE = {"^VIX","^VXN","^OVX","^GVZ","^EVZ","^VVIX","^SKEW","^TNX","^TYX","^FVX","^IRX"}
raw = subprocess.check_output(["git", "-C", HERE, "show", "56c97f50:notebooks/prior/files/multiasset_prices.parquet"])
p = pd.read_parquet(io.BytesIO(raw)).sort_index(); p = p[p.index <= END]
CACHE = {}
def inc(t):
    if t not in CACHE:
        CACHE[t] = pd.DataFrame({k: (p[k]-p[k].shift(t)) if k in RATE else np.log(p[k]/p[k].shift(t)) for k in p.columns}, index=p.index)
    return CACHE[t]
for level in ("std", "weak"):
    for name, joint in (("cpe_results", False), ("joint_cpe_results", True)):
        t = pd.read_parquet(f"{HERE}/{name}_cut_{level}.parquet"); s = t.sample(min(250, len(t)), random_state=7)
        okn = okc = 0
        for r in s.itertuples():
            legs = list(zip(r.predictors, r.tau_pasts, r.q_Xs)) if joint else [(r.X, r.tau_past, r.q_X)]
            bull = r.direction == "bullish"; tf = int(r.tau_future); f = inc(tf)[r.Y].shift(-tf)
            thr = lambda series, q: series.quantile(q if bull else round(1-q, 10))
            m = f.notna()
            for x, tp, qx in legs:
                if not joint: m &= inc(int(tp)).notna().any(axis=1)
                v = inc(int(tp))[x]; m &= v.notna() & ((v > thr(v, float(qx))) if bull else (v < thr(v, float(qx))))
            ev = (f > thr(inc(tf)[r.Y], r.q_Y)) if bull else (f < thr(inc(tf)[r.Y], r.q_Y))
            n = int(m.sum())
            okn += n == (r.n_joint if joint else r.n_condition)
            okc += bool(n) and abs(ev[m].mean() - (r.joint_CPE if joint else r.CPE)) < 5e-4
        print(f"{level:4} {name:18} {len(t):>6,} rows, {len(s)} recounted: count {okn/len(s):.0%}, hit rate {okc/len(s):.0%}")
