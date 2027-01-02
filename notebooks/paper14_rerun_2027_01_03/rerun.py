"""Paper 14 re-check: does error still grow with the training window when models only see known outcomes?
Uses the data frame, models and windows of predictor_v1/66_window_sweep_bakeoff.py (climatology and tree). Run: python rerun.py"""
import importlib.util, os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.dirname(HERE)
spec = importlib.util.spec_from_file_location("p14", os.path.join(NB, "predictor_v1", "66_window_sweep_bakeoff.py"))
p14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p14)

prices = pd.read_parquet(os.path.join(NB, "multiasset_prices.parquet"))
tau = p14.load_tau_star()
rows = []
for t, h in p14.INSTRUMENTS.items():
    w = tau[t]; half = w // 2
    frame = p14.build_price_frame(prices[t].dropna(), h).reset_index(drop=True)
    windows = [max(int(round(m * w)), 4) for m in p14.SWEEP_MULTIPLES]
    start = max(windows) + half + h          # same test rows for both versions
    X, y = frame[p14.FEATURE_COLS].values, frame["fwd_ret"].values
    base, target = frame["base_price"].values, frame["target_price"].values
    for mult, tw in zip(p14.SWEEP_MULTIPLES, windows):
        err = {}
        p = start
        while p + half <= len(frame):
            te = slice(p, p + half)
            for label, end in (("as published", p), ("known outcomes only", p - h)):
                for name, make in (("climatology", p14.Climatology), ("tree", p14.OverfitTree)):
                    m = make(); m.fit(X[end - tw:end], y[end - tw:end])
                    err.setdefault((label, name), []).extend(np.abs(base[te] * np.exp(m.predict(X[te])) - target[te]))
            err.setdefault(("-", "no change"), []).extend(np.abs(base[te] - target[te]))
            mean_price = target[start:].mean()
            p += half
        for (label, name), v in err.items():
            rows.append(dict(ticker=t, multiple=mult, training=label, model=name, error_pct=float(np.mean(v) / mean_price * 100)))
    print(t, "done", flush=True)
r = pd.DataFrame(rows)
r.round(3).to_csv(os.path.join(HERE, "results.csv"), index=False)
g = r.groupby(["model", "training", "multiple"]).error_pct.mean().unstack("multiple")
print("\nMean price error, % (12 instruments), by training window as a multiple of the limit")
print(g.round(2).to_string())
