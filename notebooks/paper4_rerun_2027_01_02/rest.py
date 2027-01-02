"""Paper 4 joint signals, gold replay and portfolio tilt: published tables vs tables built to 2024-12-31. Uses the original functions."""
import contextlib, io, sys
from score import *
def quiet(f,*a,**k):
    with contextlib.redirect_stdout(io.StringIO()): return f(*a,**k)

def joint_own(cat,p,end):
    p=p[p.index<=end]; inc={t:engine_inc(p,t) for t in (1,5,10,21,63,126,252,300)}
    ok=[]
    for r in cat.itertuples():
        f=inc[r.tau_future][r.Y].shift(-r.tau_future).values; m=~np.isnan(f)
        for x,tp in zip(r.predictors,r.tau_pasts): m&=~np.isnan(inc[int(tp)][x].values)
        th=inc[r.tau_future][r.Y].quantile(r.q_Y if r.direction=="bullish" else round(1-r.q_Y,10))
        ev=f[m]>th if r.direction=="bullish" else f[m]<th
        ok.append(ev.mean()==0 or r.joint_CPE/ev.mean()>=1.5)
    return cat[np.array(ok)]

def run(label,prices,cpe,jcpe,start,end,save):
    a=bt.precompute_returns(prices); rp,rr,ci,ri=a[0],a[1],a[4],a[5]; idx=prices.index
    days=idx[(idx>=start)&(idx<=end)]
    wk=days[days.dayofweek==0]
    joint=quiet(bt.run_joint_backtest,prices,jcpe,days,idx,rp,rr,ci,ri,focus_Y=bt.GOLD_Y)
    gold=quiet(bt.run_gold_dashboard_replay,prices,cpe,jcpe,days,idx,rp,rr,ci,ri)
    port=quiet(bt.run_portfolio_dashboard_replay,prices,cpe,wk,idx,rp,rr,ci,ri)
    for n,d in (("joint",joint),("gold",gold),("port",port)): d.to_csv(f"{save}_{n}.csv",index=False)
    print(f"\n######## {label}")
    report(prices,days,joint,gold,port)

def report(prices,days,joint,gold,port):
    s=Scorer(prices,start=days[0],end=days[-1])
    if len(joint):
        j=joint[joint.status=="RESOLVED"].copy()
        for c in ("outcome_hit","joint_CPE","q_Y","tau_future"): j[c]=pd.to_numeric(j[c])
        any_={k:np.nanmean(s.hits((k[0],int(k[1]),float(k[2]),k[3]),s.rows)) for k in set(zip(j.Y,j.tau_future,j.q_Y,j.direction))}
        j["anyday"]=[any_[k] for k in zip(j.Y,j.tau_future,j.q_Y,j.direction)]
        for d,g in j.groupby("direction"): print(f"joint {d:8} resolved {len(g):>6,}  claimed {g.joint_CPE.mean():.1%}  came true {g.outcome_hit.mean():.1%}  any day {g.anyday.mean():.1%}")
    else: print("joint: no signal fired")
    g=gold.copy(); g["r"]=pd.to_numeric(g.gcf_ret_63d,errors="coerce"); g=g.dropna(subset=["r"])
    by=g.groupby("signal").r.agg(["size","mean"])
    print("gold 63d average return by signal (%):",{k:(int(v["size"]),round(float(v["mean"]),2)) for k,v in by.iterrows()},"| all days",round(float(g.r.mean()),2))
    for h in (21,63,126):
        q=port[port[f"status_{h}d"]=="RESOLVED"]
        if len(q):
            e=pd.to_numeric(q[f"tilt_pnl_{h}d"])-pd.to_numeric(q[f"neutral_pnl_{h}d"])
            print(f"tilt {h:>3}d weeks {len(q):>3}  tilt minus neutral {e.mean():+.3f}%  beat neutral {int((e>0).sum())}/{len(q)}")
    q=port[port.status_63d=="RESOLVED"].iloc[::9]
    for c,n in (("tilt_pnl_63d","tilt"),("neutral_pnl_63d","neutral")):
        x=pd.to_numeric(q[c])/100
        if len(x)>1: print(f"cumulative {n:8} periods {len(x)}  simple-compounded {100*(np.prod(1+x)-1):+.1f}%  log-compounded {100*(np.exp(x.sum())-1):+.1f}%  sharpe {x.mean()/x.std()*2:.2f}")
    tl=[c for c in port.columns if c.endswith("_tilt")]
    print("weeks not neutral by sleeve:",{c[:-5]:int((port[c]!="NEUTRAL").sum()) for c in tl},"of",len(port))

if __name__=="__main__":
    bt.BASE_DIR=D
    P,cpe,jcpe=quiet(bt.load)
    fx=pd.read_parquet("prices_fx.parquet"); live=pd.read_parquet("live.parquet").sort_index()
    full=join_prices(fx,live)
    old=own_period(pd.read_parquet("all_2024_pair.parquet"),fx,pd.Timestamp("2024-12-31")).reset_index(drop=True)
    oj=joint_own(pd.read_parquet("all_2024_joint.parquet"),fx,pd.Timestamp("2024-12-31")).reset_index(drop=True)
    old["_implied"]=pd.NaT; oj["_implied"]=pd.NaT
    print("tables to 2024 after own-period rule: pairwise",len(old),"joint",len(oj))
    run("published tables, paper window",P,cpe,jcpe,"2025-01-01","2026-06-24","pub")
    run("tables to end-2024, paper window",fx,old,oj,"2025-01-01","2026-06-24","oos")
    run("published tables, new data from 8 June",full,cpe,jcpe,"2026-06-08","2026-12-31","new")
