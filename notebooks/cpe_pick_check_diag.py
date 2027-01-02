import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import oos

def years(t, s):
    """Per picked signal, on picking data only: years in which the condition appeared (>=5 days), and in how many of them
    the move followed more often than on all that year's days."""
    ny, share = np.zeros(len(t), int), np.full(len(t), np.nan)
    yr = s.p.index.year.values
    for (y, tf, tp, x, d), g in t.groupby(["Y","tau_future","tau_past","X","direction"], sort=False):
        f, v = s.fwd(y,int(tf)).values, s.inc(x,int(tp)).values
        ok = ~np.isnan(f) & ~np.isnan(v)
        f, v, k = f[ok], v[ok], yr[ok] - yr[0]
        nk = int(k.max()) + 1
        days = np.bincount(k, minlength=nk)
        for i, qx, qy in zip(g.index, g["q_X"], g["q_Y"]):
            if d == "bullish": tail, ev = v > s.thr(x,int(tp),qx), f > s.thr(y,int(tf),qy)
            else: tail, ev = v < s.thr(x,int(tp),1-qx), f < s.thr(y,int(tf),1-qy)
            nt = np.bincount(k[tail], minlength=nk)
            hit = np.bincount(k[tail & ev], minlength=nk)
            all_ev = np.bincount(k[ev], minlength=nk)
            use = nt >= 5
            ny[i] = use.sum()
            if use.any(): share[i] = np.mean(hit[use]/nt[use] > all_ev[use]/days[use])
    return ny, share

for y in (2020, 2018, 2022):
    cut = pd.Timestamp(f"{y}-12-31")
    t = pd.read_parquet(f"{oos.OUT}/picked_{y}.parquet")
    t["years"], t["share"] = years(t, oos.Series(oos.op._Panel(cut).prices, cut))
    t.to_parquet(f"{oos.OUT}/picked_{y}.parquet", index=False)
    c = t[t.chk_n >= 30]
    def line(g): return f"claimed {g.CPE.mean():.1%}  later: came true {g.chk_cpe.mean():.1%}  any day {g.chk_base.mean():.1%}  edge {100*(g.chk_cpe-g.chk_base).mean():+5.1f}  ({len(g):,})"
    print(f"\n######## picked to end-{y}")
    print(" by number of separate years the condition appeared in:")
    for lab, lo, hi in (("1-3",0,3),("4-7",4,7),("8-14",8,14),("15+",15,999)):
        g = c[(c.years >= lo) & (c.years <= hi)]
        if len(g): print(f"   {lab:6} {line(g)}")
    print(" 8+ years, by share of those years in which it beat that year's own rate:")
    d = c[c.years >= 8]
    for lab, lo, hi in (("<50%",-1,.5),("50-70%",.5,.7),("70-85%",.7,.85),("85%+",.85,2)):
        g = d[(d.share > lo) & (d.share <= hi)]
        if len(g): print(f"   {lab:7} {line(g)}")
    print(" by direction:")
    for dname, g in c.groupby("direction"): print(f"   {dname:8} {line(g)}")
