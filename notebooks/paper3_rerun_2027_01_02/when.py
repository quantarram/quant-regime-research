import sys, os, io, contextlib, warnings, pandas as pd, numpy as np
warnings.filterwarnings("ignore")
S=os.path.dirname(os.path.abspath(__file__)); C=os.path.join(S,"..","code","notebooks","prior","files"); os.chdir(C); sys.path.insert(0,C)
import backtest_engine as be, run_crosssectional as rc
P=pd.read_parquet("multiasset_prices.parquet")
CUT=be.build_increments_for_episodes(P.loc[:"2024-12-31"],[5,21,63,126,252]); orig=be._episode_conviction_for_row
curves={}
for label,table,fn in (("published","full_weak",orig),("corrected","cut_weak",lambda r,i:orig(r,CUT))):
    be._episode_conviction_for_row=fn; rc._episode_conviction_for_row=fn
    with contextlib.redirect_stdout(io.StringIO()):
        d=P.index[(P.index>=be.EVAL_START)&(P.index<=be.EVAL_END)&P["SPY"].notna()]
        j=pd.read_parquet(f"j_{table}.parquet"); j=j[j.n_predictors<=6].copy()
        v,inc=rc.build_episode_validated_universe(j,P); t=sorted(v.Y.unique())
        _,th=be.build_increments_and_thresholds(P,be.Q_GRID if hasattr(be,"Q_GRID") else rc.Q_GRID)
        w=be.compute_quality_weights(v,P,precomputed_increments=inc)
        sc=rc.compute_daily_scores_crosssectional(v,w,d,inc,th)
        wd=rc.build_weights_top_quartile(sc)
        sim=rc.simulate_crosssectional(wd,P,d) ; ew=rc.run_equal_weight_benchmark(t,P,d)
    eq=lambda x: x["equity_curve"] if "equity_curve" in x else x["equity"]
    s=eq(sim).pct_change().fillna(0); b=eq(ew).pct_change().fillna(0)
    active=wd.sub(wd.mode().iloc[0],axis=1).abs().sum(axis=1)>1e-9
    beta=np.cov(s,b)[0,1]/b.var()
    print(f"\n{label}: final gain over equal-weight {((1+s).prod()-(1+b).prod())*100:+.2f} points; beta to equal-weight {beta:.2f}")
    m=pd.DataFrame({"active days":active.astype(int),"gain vs equal-weight (points)":(s-b)*100}).groupby(d.month).sum()
    print(m[(m["active days"]>0)].round(2).to_string())
