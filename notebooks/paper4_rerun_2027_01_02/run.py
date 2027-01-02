from score import *
raw=pd.read_parquet("prices_raw.parquet"); fx=pd.read_parquet("prices_fx.parquet")
pub=pd.read_parquet(D+"/cpe_results.parquet"); pub=pub[pub.Y.isin(GOLD)].reset_index(drop=True)
june=pd.read_parquet("cat_june_fx.parquet"); old=pd.read_parquet("cat_2024_fx.parquet")
def implied(cat,p):   # the paper's guard, reproduced
    s={y:p[y].dropna() for y in GOLD}
    return [s[y].index[n-1] if n<=len(s[y]) else pd.NaT for y,n in zip(cat.Y,cat.n_total)]
sr,sf=Scorer(raw),Scorer(fx)
juneo=own_period(june,fx,pd.Timestamp("2026-06-05")).reset_index(drop=True); oldo=own_period(old,fx,pd.Timestamp("2024-12-31")).reset_index(drop=True)
V=[("A as published",sr,pub,implied(pub,raw)),("B  + FX fix",sf,june,implied(june,fx)),("C  + FX + own-period",sf,juneo,implied(juneo,fx)),
   ("D table to 2024 + FX",sf,old,None),("E table to 2024 + both fixes",sf,oldo,None)]
res={}
for name,s,cat,imp in V:
    o=s.score(cat,imp); res[name]=o; o.to_parquet(f"score_{name[0]}.parquet")
    print(f"\n{name}  (table rows used {len(cat):,}; all signals {int(o.signals.sum()):,}; all resolved {int(o.n.sum()):,}; all came true {o.hits.sum()/o.n.sum():.1%})")
    for d in ("bullish","bearish"):
        m=summary(o,d)
        if m["resolved"]: print(f"   {d:8} resolved {m['resolved']:>7,}  claimed {m['claimed']:.1%}  came true {m['true']:.1%}  any day {m['anyday']:.1%}")
        else: print(f"   {d:8} none")
    g=o[(o.direction=='bullish')].groupby("X").n.sum().sort_values(ascending=False)
    if g.sum(): print("   bullish predictors:",len(g[g>0]),"| top 3 share",f"{g.head(3).sum()/g.sum():.0%}",list(g.head(3).index))
