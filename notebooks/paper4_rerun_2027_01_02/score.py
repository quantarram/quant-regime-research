"""Paper 4 pairwise calibration re-run, using the original script's own firing and outcome functions."""
import sys, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import os
D=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","dash_back")
sys.path.insert(0,D); import cpe_proper_backtest as bt
GOLD=["GC=F","GLD","IAU"]; RATE=bt.RATE_TICKERS

def engine_inc(p,tau):   # the increments of the engine that built the table (union-calendar rows)
    return pd.DataFrame({t:(p[t]-p[t].shift(tau)) if t in ENGINE_RATES else np.log(p[t]/p[t].shift(tau)) for t in p.columns},index=p.index)
ENGINE_RATES={"^VIX","^VXN","^OVX","^GVZ","^EVZ","^VVIX","^SKEW","^TNX","^TYX","^FVX","^IRX"}

def own_period(cat,p,end):
    p=p[p.index<=end]; inc={t:engine_inc(p,t) for t in sorted(set(cat.tau_past)|set(cat.tau_future))}
    anyp={t:inc[t].notna().any(axis=1).values for t in inc}
    lift=np.full(len(cat),np.nan)
    for i,r in enumerate(cat.itertuples()):
        f=inc[r.tau_future][r.Y].shift(-r.tau_future).values; x=inc[r.tau_past][r.X].values
        m=~np.isnan(f)&anyp[r.tau_past]&~np.isnan(x)
        th=inc[r.tau_future][r.Y].quantile(r.q_Y if r.direction=="bullish" else round(1-r.q_Y,10))
        ev=f[m]>th if r.direction=="bullish" else f[m]<th
        lift[i]=r.CPE/ev.mean() if ev.mean()>0 else np.inf
    return cat[lift>=1.5]

class Scorer:
    def __init__(self,p,start="2025-01-01",end="2026-06-24"):
        self.p=p; self.idx=p.index
        a=bt.precompute_returns(p); self.rp,self.rr,self.ci,self.ri=a[0],a[1],a[4],a[5]
        self.days=self.idx[(self.idx>=start)&(self.idx<=end)]
        self.rows=self.idx.searchsorted(self.days,side="right")-1
        self.fc,self.hc={},{}
    def fired(self,k):
        if k not in self.fc: self.fc[k]=np.array([bt.condition_fired(*k,i,self.rp,self.rr,self.ci,self.ri) for i in self.rows])
        return self.fc[k]
    def hits(self,k,outcome_days):
        if k not in self.hc:
            Y,tf,qy,d=k
            h=[bt.outcome_hit(Y,tf,qy,d,i,self.idx,self.p,self.rp,self.rr,self.ci,self.ri)[0] for i in outcome_days]
            self.hc[k]=np.array([np.nan if v is None else float(v) for v in h])
        return self.hc[k]
    def score(self,cat,implied=None,signal_days=None,label=""):
        sd=self.days if signal_days is None else signal_days
        rows=self.idx.searchsorted(sd,side="right")-1
        out=[]
        for j,r in enumerate(cat.itertuples()):
            if r.X not in self.ci and r.X not in self.ri: continue
            key=(r.Y,int(r.tau_future),float(r.q_Y),r.direction)
            fired=self.fired((r.X,int(r.tau_past),float(r.q_X),r.direction))[self.days.get_indexer(sd)]
            h=self.hits(key,rows)
            elig=np.ones(len(sd),bool)
            if implied is not None and pd.notna(implied[j]): elig=np.asarray(implied[j]<sd)
            sel=fired&elig; res=sel&~np.isnan(h); anyd=elig&~np.isnan(h)
            out.append((r.direction,r.CPE,int(sel.sum()),int(res.sum()),np.nansum(h[res]),h[anyd].mean() if anyd.any() else np.nan,r.X))
        return pd.DataFrame(out,columns=["direction","CPE","signals","n","hits","anyday","X"])

def summary(o,d=None):
    g=o if d is None else o[o.direction==d]; g=g[g.n>0]; n=g.n.sum()
    return dict(signals=int(o.signals.sum()) if d is None else int(o[o.direction==d].signals.sum()), resolved=int(n),
                claimed=(g.CPE*g.n).sum()/n if n else np.nan, true=g.hits.sum()/n if n else np.nan, anyday=(g.anyday*g.n).sum()/n if n else np.nan)

def join_prices(fx,live,end="2026-12-31"):
    """Frozen panel, continued with the live history from each column's own last common date (level-matched there)."""
    live=live[live.index<=end].reindex(columns=fx.columns)
    idx=fx.index.union(live.index); out={}
    for c in fx.columns:
        a=fx[c].reindex(idx); b=live[c].reindex(idx); com=a.notna()&b.notna()
        if not com.any(): out[c]=a; continue
        d=idx[com.values][-1]
        k=1.0 if c in ENGINE_RATES else a[d]/b[d]
        out[c]=a.where(idx<=d,b*k)
    return pd.DataFrame(out,index=idx)
