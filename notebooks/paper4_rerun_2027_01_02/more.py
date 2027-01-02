from score import *
fx=pd.read_parquet("prices_fx.parquet"); live=pd.read_parquet("live.parquet").sort_index()
live=live[live.index<="2026-12-31"]
print("live history",live.index[0].date(),"to",live.index[-1].date(),live.shape,"| frozen to",fx.index[-1].date())
old=pd.read_parquet("cat_2024_fx.parquet"); oldo=own_period(old,fx,pd.Timestamp("2024-12-31")).reset_index(drop=True)
pub=pd.read_parquet(D+"/cpe_results.parquet"); pub=pub[pub.Y.isin(GOLD)].reset_index(drop=True)
s={y:pd.read_parquet("prices_raw.parquet")[y].dropna() for y in GOLD}
imp=[s[y].index[n-1] if n<=len(s[y]) else pd.NaT for y,n in zip(pub.Y,pub.n_total)]
# outcomes known by end-2026: frozen panel, extended with live rows after its last date (returns chained so there is no level jump)
ext=live.reindex(columns=fx.columns)
new=ext[ext.index>fx.index[-1]]
base=ext[ext.index<=fx.index[-1]]
scale=fx.ffill().iloc[-1]/base.ffill().iloc[-1]
rate=[c for c in fx.columns if c in ENGINE_RATES]; scale[rate]=1.0
full=pd.concat([fx,new*scale]); full=full[~full.index.duplicated()]
sx=Scorer(full)
days=sx.idx[(sx.idx>="2025-01-01")&(sx.idx<=fx.index[-1])]
for name,cat,im in (("published",pub,imp),("table to 2024 + both fixes",oldo,None)):
    o=sx.score(cat,im,signal_days=days)
    print(f"\n{name}: same signal dates, outcomes resolved to end-2026")
    for d in ("bullish","bearish"):
        m=summary(o,d); print(f"   {d:8} resolved {m['resolved']:>7,}  claimed {m['claimed']:.1%}  came true {m['true']:.1%}  any day {m['anyday']:.1%}")
# out-of-sample version by quarter of signal date and by horizon
for name,key in (("quarter",None),("horizon",None)):
    sx.hc={}
    print(f"\ntable to 2024 + both fixes, outcomes to end-2026, by {name}")
    groups={}
    if name=="quarter":
        for q,d in pd.Series(days,index=days).groupby(days.to_period("Q")):
            groups[str(q)]=sx.score(oldo,None,signal_days=pd.DatetimeIndex(d.values)); sx.hc={}
    else:
        for tf in sorted(oldo.tau_future.unique()): groups[f"{tf}d"]=sx.score(oldo[oldo.tau_future==tf],None,signal_days=days)
    for g,o in groups.items():
        line=[f"{g:7}"]
        for d in ("bullish","bearish"):
            m=summary(o,d)
            line.append(f"{d}: n {m['resolved']:>5} true {m['true']:.0%} any day {m['anyday']:.0%}" if m["resolved"] else f"{d}: none")
        print("  ".join(line))
