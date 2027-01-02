"""Paper 16 re-check: pick instruments and the crisis signal using only earlier data.
Same code as the paper (pocket measure from predictability_paper/03_*, TSMOM from
combined_pocket_tsmom_cpe_strategy.py). Run from anywhere: python rerun.py"""
import importlib.util, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.dirname(HERE)
os.chdir(NB)
sys.path.insert(0, os.path.join(NB, "files"))

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(NB, path))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

dec = load("dec", "predictability_paper/03_correlated_decorrelated_decomposition.py")
st = load("st", "combined_pocket_tsmom_cpe_strategy.py")

px = pd.read_parquet("multiasset_prices.parquet")
px[st.ALL_12_INSTRUMENTS] = px[st.ALL_12_INSTRUMENTS].mask(px[st.ALL_12_INSTRUMENTS] <= 0)

def pockets(before):
    """Instruments with a top-5 tradeable peak at 200-300 days, q=2 or q=4, on data before `before`."""
    out = []
    for t in st.ALL_12_INSTRUMENTS:
        s = px[t].dropna()
        if before is not None:
            s = s[s.index < before]
        f = np.abs(np.diff(s.values))
        if len(f) < 400:
            continue
        hit = False
        for q in (2, 4):
            D = np.array([dec.decorrelated_moment(f, x, q) for x in dec.TAUS])
            C = np.array([dec.correlated_moment(f, x, q) for x in dec.TAUS])
            hit |= any(200 <= tau <= 300 for tau, _ in dec.find_peaks(C - D, dec.TAUS, min_tau=dec.TRADEABLE_MIN_TAU)[:5])
        if hit:
            out.append(t)
    return out

first = max(px[t].dropna().index.min() for t in st.ALL_12_INSTRUMENTS)
start = first + pd.Timedelta(days=int(1.5 * (st.LOOKBACK + st.VOL_WINDOW)))
rebal = st.month_end_dates(px.index[px.index >= start])
idx = px.index[px.index >= rebal[0]]
base = st.build_tsmom(px, st.ALL_12_INSTRUMENTS, idx, rebal)
paper = st.build_tsmom(px, st.POCKET_INSTRUMENTS, idx, rebal)
edges = pd.date_range(idx.min(), idx.max(), periods=6)
masks = [(idx >= edges[i]) & ((idx < edges[i + 1]) if i < 4 else (idx <= edges[i + 1])) for i in range(5)]

full = pockets(None)
print("full history (published):", full, "| matches paper list:", sorted(full) == sorted(st.POCKET_INSTRUMENTS))

before_test = pockets(edges[0])
fixed = st.build_tsmom(px, before_test, idx, rebal) if before_test else base * np.nan
print("picked on data before", edges[0].date(), ":", before_test)

walk, picks = pd.Series(np.nan, index=idx), []
for i in range(5):
    chosen = pockets(edges[i])
    picks.append({"block_start": str(edges[i].date()), "instruments": chosen})
    walk[masks[i]] = st.build_tsmom(px, chosen, idx, rebal)[masks[i]] if chosen else 0.0
    print("re-picked before", edges[i].date(), ":", chosen)

def stats(r):
    eq = np.exp(r.fillna(0)).cumprod()
    return dict(sharpe=round(st.sharpe(r), 3), annual_pct=round(float(r.mean() * 252 * 100), 2),
                max_drawdown_pct=round(float((eq / eq.cummax() - 1).min() * 100), 2),
                blocks_beating_all12=int(sum(r[m].mean() > base[m].mean() for m in masks)))

rows = {"all 12, no filter": base, "published pick (full history)": paper,
        "picked once, before the test": fixed, "re-picked before each block": walk}
cpe = st.build_cpe_sleeve(px, idx)
for k in ("published pick (full history)", "picked once, before the test", "re-picked before each block"):
    rows[k + " + crisis sleeve"] = (1 - st.CPE_ALLOCATION) * rows[k] + st.CPE_ALLOCATION * cpe
res = {k: stats(v) for k, v in rows.items()}
for k, v in res.items():
    print("%-48s %s" % (k, v))

# Crisis sleeve: would [TLH, ^GVZ] -> QQQ have been selected on data before its 2014 test start?
import backtest_engine as be
be.TRAIN_CUTOFF = st.CPE_TRAIN_CUTOFF
inc, thr = be.build_increments_and_thresholds(px, st.Q_GRID)
days = px["QQQ"].dropna().index
fires = pd.Series([be.configuration_fires_on_date(st.CPE_CONFIG, d, inc, thr) for d in days], index=days)
fwd = np.log(px["QQQ"].dropna()).shift(-126) - np.log(px["QQQ"].dropna())
known = fwd[fwd.index <= days[days.searchsorted(st.CPE_TRAIN_CUTOFF) - 126]].dropna()
up = known > known.quantile(0.5)
f = fires.reindex(known.index).fillna(False).astype(bool)
sleeve = dict(signal_days_before_2014=int(f.sum()), hit_rate=round(float(up[f].mean()), 3) if f.sum() else None,
              any_day_rate=round(float(up.mean()), 3))
print("crisis sleeve on pre-2014 data:", sleeve)
json.dump({"picks": {"published": st.POCKET_INSTRUMENTS, "before_test": before_test, "by_block": picks},
           "results": res, "crisis_sleeve_pre2014": sleeve}, open(os.path.join(HERE, "results.json"), "w"), indent=1)

# JPM and XLB: Paper 12's model choice made before 2022 (paper12_rerun_2027_01_02/model_choice.csv)
import shutil, subprocess, tempfile
plot = load("ag", "alpha_generated_plot.py")
pub = json.load(open("predictor_v1/master_model_final_decision.json"))
choice = pd.read_csv("paper12_rerun_2027_01_02/model_choice.csv").set_index("ticker")["chosen_before_2022"]
fair = {t: dict(v, price_based_winner=choice.get(t, v["price_based_winner"])) for t, v in pub.items()}
two = {}
for label, decisions in (("published", pub), ("chosen before 2022", fair)):
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "predictor_v1", "pnl_plots"))
        for f in ("47_kelly_sized_strategy.py", "oos_predictions_all.parquet", "sector_proxy_cache.parquet"):
            shutil.copy(os.path.join("predictor_v1", f), os.path.join(tmp, "predictor_v1", f))
        shutil.copy("multiasset_prices.parquet", tmp)
        json.dump(decisions, open(os.path.join(tmp, "predictor_v1", "master_model_final_decision.json"), "w"))
        p = subprocess.run([sys.executable, "47_kelly_sized_strategy.py"], cwd=os.path.join(tmp, "predictor_v1"), capture_output=True, text=True)
        if p.returncode:
            sys.exit(p.stderr[-2000:])
        os.chdir(tmp)
        kelly = pd.read_parquet("predictor_v1/kelly_strategy_returns.parquet")
        for t in ("JPM", "XLB"):
            prices = pd.read_parquet("multiasset_prices.parquet")[t]
            net = kelly[t].dropna(); bh = prices.reindex(net.index).pct_change().fillna(0.0)
            json.dump({t: decisions[t]}, open("predictor_v1/master_model_final_decision.json", "w"))
            master = plot.master_model_mean_diff_alphas()[0]
            two["%s, %s" % (t, label)] = dict(model=decisions[t]["price_based_winner"], master_pct_per_year=round(master, 2),
                kelly_pct_per_year=round(float((net.mean() - bh.mean()) * 252 * 100), 2),
                kelly_beta=round(float(np.cov(net, bh)[0, 1] / np.var(bh, ddof=1)), 2))
        os.chdir(NB)
for k, v in two.items():
    print(k, v)
res_all = json.load(open(os.path.join(HERE, "results.json"))); res_all["jpm_xlb"] = two
json.dump(res_all, open(os.path.join(HERE, "results.json"), "w"), indent=1)
