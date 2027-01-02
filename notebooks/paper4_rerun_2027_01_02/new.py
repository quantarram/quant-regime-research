from score import *
fx=pd.read_parquet("prices_fx.parquet"); live=pd.read_parquet("live.parquet").sort_index()
ext=live[live.index<="2026-12-31"].reindex(columns=fx.columns)
scale=fx.ffill().iloc[-1]/ext[ext.index<=fx.index[-1]].ffill().iloc[-1]
scale[[c for c in fx.columns if c in ENGINE_RATES]]=1.0
full=pd.concat([fx,ext[ext.index>fx.index[-1]]*scale])
pub=pd.read_parquet(D+"/cpe_results.parquet"); pub=pub[pub.Y.isin(GOLD)].reset_index(drop=True)
s=Scorer(full,start="2026-06-08",end="2026-12-31")
o=s.score(pub)
print("signal days",s.days[0].date(),"to",s.days[-1].date())
for d in ("bullish","bearish"):
    m=summary(o,d)
    print(d,"signals",m["signals"],"resolved",m["resolved"],*( [f"claimed {m['claimed']:.1%} came true {m['true']:.1%} any day {m['anyday']:.1%}"] if m["resolved"] else []))
    g=o[(o.direction==d)&(o.n>0)].groupby("X")[["n","hits"]].sum().sort_values("n",ascending=False).head(6); print((g.assign(rate=g.hits/g.n)).to_string() if len(g) else "none")
print("Bitcoin ETF bullish resolved:",int(o[(o.direction=="bullish")&o.X.isin(["IBIT","BITB","FBTC"])].n.sum()),"fired:",int(o[(o.direction=="bullish")&o.X.isin(["IBIT","BITB","FBTC"])].signals.sum()))
