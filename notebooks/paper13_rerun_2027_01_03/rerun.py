"""Paper 13 re-check: the 'fresh' model may only train on outcomes already known when the test window starts.
Same model, features and windows as predictor_v1/64_good_vs_stale_test.py. Run: python rerun.py"""
import importlib.util, json, os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(NB, "predictor_v1"))
spec = importlib.util.spec_from_file_location("p13", os.path.join(NB, "predictor_v1", "64_good_vs_stale_test.py"))
p13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p13)

prices = pd.read_parquet(os.path.join(NB, "multiasset_prices.parquet"))
panel = pd.read_parquet(os.path.join(NB, "predictor_v1", "features_daily_panel.parquet"))
regimes = p13.build_regime_series(prices)
limits = p13.load_predictability_limits()

def run(frame, cols, pos, horizon, half, window):
    actual, fresh, clean, stale, naive, cstale = [], [], [], [], [], []
    p = half
    while p + half <= len(frame):
        test = frame.iloc[p:p + half]
        # rows whose outcome (pos + horizon) was already known on the first test day
        known = int(np.searchsorted(pos, pos[p] - horizon, side="right"))
        s_end = p - 2 * window
        k_end = known - 2 * window   # older window, also with known outcomes
        if s_end - half >= 0 and k_end - half >= 0:
            a = p13.fit_predict(frame.iloc[p - half:p], test, cols)
            b = p13.fit_predict(frame.iloc[known - half:known], test, cols)
            c = p13.fit_predict(frame.iloc[s_end - half:s_end], test, cols)
            actual.extend(test["fwd_ret"]); fresh.extend(a); clean.extend(b); stale.extend(c)
            naive.extend(np.zeros(len(test)))
            cstale.extend(p13.fit_predict(frame.iloc[k_end - half:k_end], test, cols))
        p += half
    y = np.array(actual)
    mae = lambda z: float(np.mean(np.abs(np.array(z) - y)) * 100)
    return dict(n=len(y), fresh_as_published=mae(fresh), fresh_known_only=mae(clean), stale=mae(stale), stale_known_only=mae(cstale), no_change=mae(naive))

rows = []
for t, cfg in p13.INSTRUMENTS.items():
    h, w = cfg["horizon"], limits[t]
    series = prices[t].dropna()
    where = pd.Series(range(len(series)), index=series.index)
    for name, (frame, cols) in (("features", p13.build_option_a_frame(t, h, cfg["winner"], panel, series, regimes)),
                                ("price only", p13.build_option_b_frame(h, series))):
        r = run(frame, cols, frame["date"].map(where).values, h, w // 2, w)
        rows.append(dict(ticker=t, inputs=name, horizon=h, window=w // 2, **r))
        print(t, name, "h", h, "w", w // 2, {k: round(v, 2) for k, v in r.items() if k != "n"}, flush=True)
r = pd.DataFrame(rows)
r.round(3).to_csv(os.path.join(HERE, "results.csv"), index=False)
for name, g in r.groupby("inputs"):
    print("\n==", name, "(mean absolute error of the return, % points, average over", len(g), "instruments)")
    print(g[["fresh_as_published", "stale", "fresh_known_only", "stale_known_only", "no_change"]].mean().round(2).to_string())
    print("fresh beats stale: as published", int((g.fresh_as_published < g.stale).sum()), "| known outcomes only", int((g.fresh_known_only < g.stale_known_only).sum()), "of", len(g))
