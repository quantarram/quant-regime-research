import sys, os, io, contextlib, warnings, pandas as pd, numpy as np
warnings.filterwarnings("ignore")
S=os.path.dirname(os.path.abspath(__file__)); C=os.path.join(S,"..","code","notebooks","prior","files")
os.chdir(C); sys.path.insert(0,C)
import backtest_engine as be, run_backtest as rb, run_crosssectional as rc
cutp=pd.read_parquet("multiasset_prices.parquet").loc[:"2024-12-31"]
CUT=be.build_increments_for_episodes(cutp,[5,21,63,126,252])
orig=be._episode_conviction_for_row
strict=lambda row,increments: orig(row,CUT)
out=[]
def run(mod,joint):
    sys.argv=[mod.__name__,"--joint",joint,"--skip-randomisation","--eval-year","2025"]
    b=io.StringIO()
    with contextlib.redirect_stdout(b): mod.main()
    return b.getvalue()
def parse(txt):
    t=txt.split("SUMMARY")[-1] if "SUMMARY" in txt else txt
    res={}
    for line in t.splitlines():
        p=line.rsplit(None,3)
        if len(p)==4 and p[0].strip() and p[0].strip()[0].isalpha():
            try: res[p[0].strip()]=(float(p[1]),float(p[2]),float(p[3]))
            except ValueError: pass
    return res
for weights,fn in (("as coded",orig),("pre-2025",strict)):
    be._episode_conviction_for_row=fn; rc._episode_conviction_for_row=fn
    for table in ("full_std","full_weak","cut_std","cut_weak"):
        j=f"j_{table}.parquet"
        for name,mod in (("5-asset",rb),("61-target",rc)):
            txt=run(mod,j)
            extra=[l.strip() for l in txt.splitlines() if "Holds opened" in l or "Targets in universe" in l or "non-uniform" in l.lower()]
            for k,v in parse(txt).items(): out.append((weights,table,name,k,*v))
            print(f"--- {weights} | {table} | {name} | {extra[:3]}")
            for k,v in parse(txt).items(): print(f"      {k:<34} return {v[0]:>7.2f}%  sharpe {v[2]:.3f}")
pd.DataFrame(out,columns=["weights","table","strategy","line","ret","vol","sharpe"]).to_csv(os.path.join(S,"results.csv"),index=False)
