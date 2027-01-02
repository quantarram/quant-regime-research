"""Eight-year rule on the production pairwise table. `pick` freezes the kept signals; `score` scores entries after 2026-06-05. See CPE_EIGHT_YEAR_RULE_TEST.md."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.getcwd())
import cpe_own_period as op
import cpe_pick_check_live as pc
KEY = ["Y", "X", "tau_past", "tau_future", "q_X", "q_Y", "direction"]
src = open("cpe_pick_check_diag.py").read()
ns = {"np": np, "pd": pd}
exec(src[src.index("def years("):src.index("for y in (2020")], ns)

def table():
    t = op.annotate(pd.read_parquet("cpe_results.parquet"), "pairwise")
    return t[t["own_ok"]].reset_index(drop=True)

if sys.argv[1] == "pick":
    t = table()
    s = pc.Series(op._Panel(pc.CHECK_END).prices, pc.CHECK_END)
    t["years"], t["share"] = ns["years"](t, s)
    t["keep"] = (t["years"] >= 8) & (t["share"] > 0.85)
    t[KEY + ["CPE", "years", "share", "keep"]].to_parquet("cpe_eight_year_picks.parquet", index=False)
    k = t[t["keep"]]
    print(f"signals passing own-period {len(t):,} | kept by the rule {len(k):,} | targets {k.Y.nunique()} | claimed {k.CPE.mean():.3f}")
    print("kept by horizon", k.tau_future.value_counts().sort_index().to_dict())
else:
    picks = pd.read_parquet("cpe_eight_year_picks.parquet")
    p = pd.read_parquet("multiasset_prices_live_history.parquet")
    pc.live_prices = lambda: p
    r = pc.live(picks, pc.Series(p, pc.CHECK_END))
    r.to_parquet(os.path.join(os.environ.get("OUT", "."), "eight_year_live.parquet"), index=False)
    print("last price", p.index.max().date(), "| resolved rows", len(r))
    for tf, h in r.groupby("tau_future"):
        for name, g in (("kept", h[h["keep"]]), ("dropped", h[~h["keep"]])):
            if len(g):
                print(f"{int(tf):>4}d {name:7} rows {len(g):>6}  claimed {g.CPE.mean():.1%}  came true {g.event.mean():.1%}  any day {g.live_base.mean():.1%}  edge {100*(g.event.mean()-g.live_base.mean()):+5.1f}  entry dates {g.entry_date.nunique():>3}  targets {g.Y.nunique():>3}  bullish {100*(g.direction=='bullish').mean():.0f}%")
