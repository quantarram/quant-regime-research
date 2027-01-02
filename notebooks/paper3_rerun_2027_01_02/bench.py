import sys, os, io, contextlib, warnings, pandas as pd, numpy as np
warnings.filterwarnings("ignore")
S=os.path.dirname(os.path.abspath(__file__)); C=os.path.join(S,"..","code","notebooks","prior","files"); os.chdir(C); sys.path.insert(0,C)
import backtest_engine as be, run_benchmarks as bm
P=pd.read_parquet("multiasset_prices.parquet")
CUT=be.build_increments_for_episodes(P.loc[:"2024-12-31"],[5,21,63,126,252]); orig=be._episode_conviction_for_row
rows=[]
for label,table,fn in (("published","full_weak",orig),("corrected","cut_weak",lambda r,i:orig(r,CUT)),("corrected-std","cut_std",lambda r,i:orig(r,CUT))):
    be._episode_conviction_for_row=fn
    with contextlib.redirect_stdout(io.StringIO()):
        t=bm.load_episode_validated_universe(f"j_{table}.parquet",P); d=bm.get_eval_dates(P)
    print(f"\n{label}: {len(t)} targets")
    for name,f,kw in (("Time-series momentum",bm.run_tsmom,{}),("Cross-sectional momentum",bm.run_xsmom,{}),("Trend-following",bm.run_trend,{}),("Risk parity",bm.run_risk_parity,{"vol_lookback":63})):
        with contextlib.redirect_stdout(io.StringIO()):
            r=f(t,P,d,**kw)
            w=r[0] if isinstance(r,tuple) else r
            if isinstance(w,pd.DataFrame): w=bm.simulate_portfolio(w,P,d)
        s=w.get("stats",w); print(f"   {name:26} return {float(s['total_return_pct']):6.2f}%  sharpe {float(s['sharpe']):.3f}")
