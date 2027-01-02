"""Paper 12 re-check: choose each instrument's model from results known before 2022, then test from 2022.
Reads the repo's saved walk-forward predictions; fits no new models.
Run from anywhere: python rerun.py"""
import json, os, shutil, subprocess, sys, tempfile
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.dirname(HERE)
PV = os.path.join(NB, "predictor_v1")
H = pd.Timestamp("2022-01-01")

best = json.load(open(os.path.join(PV, "best_config_selection_holdout.json")))
pub = json.load(open(os.path.join(PV, "master_model_final_decision.json")))
oos = pd.read_parquet(os.path.join(PV, "oos_predictions_all.parquet"))
px = pd.read_parquet(os.path.join(NB, "multiasset_prices.parquet"))
pr = pd.read_parquet(os.path.join(PV, "sector_proxy_cache.parquet"))

def mape(sub, s, h, col):
    i = sub["date"].map(pd.Series(range(len(s)), index=s.index))
    ok = i.notna() & ((i + h) < len(s))
    sub, i = sub[ok], i[ok].astype(int)
    if len(sub) < 30:
        return None
    now, act = s.values[i.values], s.values[i.values + h]
    return float(np.mean(np.abs(act - now * np.exp(sub[col].values)) / act) * 100)

rows, fair = [], {}
for t in sorted(best):
    h = best[t]["horizon"]
    s = (pr[t] if t in ("IYR", "VOX") else px[t]).dropna()
    d = oos[(oos.ticker == t) & (oos.horizon == h)]
    vs = d.variant.unique().tolist()
    cand = {"climatology": (d[d.variant == ("both" if "both" in vs else vs[0])], "clim_q0.5")}
    for v in ("credit_only", "vix_only", "both"):
        if v in vs:
            cand[v] = (d[d.variant == v], "q0.5")
    # last prediction date whose outcome was already known on 2022-01-01
    end = s.index[s.index.searchsorted(H) - h - 1]
    sel = {k: mape(x[x.date <= end], s, h, c) for k, (x, c) in cand.items()}
    hold = {k: mape(x[x.date >= H], s, h, c) for k, (x, c) in cand.items()}
    sel = {k: v for k, v in sel.items() if v is not None}
    hold = {k: v for k, v in hold.items() if v is not None}
    w_pub, w_fair = min(hold, key=hold.get), min(sel, key=sel.get)
    assert w_pub == pub[t]["price_based_winner"], t
    fair[t] = dict(pub[t], price_based_winner=w_fair)
    rows.append(dict(ticker=t, horizon=h, published_choice=w_pub, chosen_before_2022=w_fair,
                     error_climatology=hold["climatology"], error_published=hold[w_pub], error_fair=hold[w_fair]))

r = pd.DataFrame(rows)
r.round(3).to_csv(os.path.join(HERE, "model_choice.csv"), index=False)
inf = r[r.chosen_before_2022 != "climatology"]
print("instruments", len(r))
print("published: informed model for", int((r.published_choice != "climatology").sum()))
print("fair: informed model for", len(inf), "| beats climatology", int((inf.error_fair < inf.error_climatology).sum()),
      "| worse", int((inf.error_fair > inf.error_climatology).sum()))
print("beats:", " ".join(inf[inf.error_fair < inf.error_climatology].ticker))
print("mean error pct: climatology %.2f, published %.2f, fair %.2f" % (r.error_climatology.mean(), r.error_published.mean(), r.error_fair.mean()))

# The error correction (script 56) on the published and on the fair model choice
for label, dec in (("published", pub), ("fair", fair)):
    with tempfile.TemporaryDirectory() as tmp:
        os.makedirs(os.path.join(tmp, "predictor_v1", "pnl_plots"))
        for f in ("56_rolling_postprocess.py", "oos_predictions_all.parquet", "sector_proxy_cache.parquet"):
            shutil.copy(os.path.join(PV, f), os.path.join(tmp, "predictor_v1", f))
        shutil.copy(os.path.join(NB, "multiasset_prices.parquet"), tmp)
        json.dump(dec, open(os.path.join(tmp, "predictor_v1", "master_model_final_decision.json"), "w"))
        p = subprocess.run([sys.executable, "56_rolling_postprocess.py"], cwd=os.path.join(tmp, "predictor_v1"), capture_output=True, text=True)
        if p.returncode:
            sys.exit(p.stderr[-2000:])
        res = json.load(open(os.path.join(tmp, "predictor_v1", "rolling_postprocess_results.json")))
    res = res.get("results", res)
    json.dump(res, open(os.path.join(HERE, "rolling_correction_%s.json" % label), "w"), indent=1)
    print("\n== correction,", label, "choice")
    for t in ("GLD", "JPM"):
        x = res[t]
        print("%s %s: 2024+ %.1f -> %.1f | all 2022+ %.1f -> %.1f" % (t, x["winner"], x["mape_raw_late"], x["mape_rolling_late"], x["mape_raw"], x["mape_rolling_corrected"]))
    print("improved 2024+:", [t for t, x in res.items() if x.get("improved_late")])
