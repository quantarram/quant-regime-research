"""Paper 15 re-check. Runs predictor_v1/78_fair_uncertainty_comparison.py as published and with training limited to
outcomes known at each test window, then adds two plain baselines: no change, and the spread of past horizon returns
over the same long history the generator's spread is calibrated on. Run: python rerun.py"""
import importlib.util, json, os, shutil, subprocess, sys, tempfile, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NB = os.path.dirname(HERE)
SRC = open(os.path.join(NB, "predictor_v1", "78_fair_uncertainty_comparison.py")).read()
A = "            train_df = frame.iloc[p - half_window:p]\n"
B = '        mean_price = float(frame["base_price"].mean())\n'
assert SRC.count(A) == 1 and SRC.count(B) == 1
KNOWN = SRC.replace(A, "            train_df = frame.iloc[p - horizon - half_window:p - horizon]   # only outcomes known at p\n") \
           .replace(B, "        while p - horizon - half_window < 0:\n            p += half_window\n" + B)

results, procs = {}, []
tmps = {k: tempfile.mkdtemp() for k in ("published", "known")}
for k, code in (("published", SRC), ("known", KNOWN)):
    os.makedirs(os.path.join(tmps[k], "predictor_v1")); os.makedirs(os.path.join(tmps[k], "predictability_paper"))
    shutil.copy(os.path.join(NB, "multiasset_prices.parquet"), tmps[k])
    shutil.copy(os.path.join(NB, "predictability_paper", "results_correlated_decorrelated.json"), os.path.join(tmps[k], "predictability_paper"))
    open(os.path.join(tmps[k], "predictor_v1", "m.py"), "w").write(code)
    procs.append(subprocess.Popen([sys.executable, "m.py"], cwd=os.path.join(tmps[k], "predictor_v1"), stdout=subprocess.DEVNULL))
for p in procs:
    assert p.wait() == 0
for k in tmps:
    results[k] = json.load(open(os.path.join(tmps[k], "predictor_v1", "results_fair_uncertainty_comparison.json")))

spec = importlib.util.spec_from_file_location("p15", os.path.join(NB, "predictor_v1", "78_fair_uncertainty_comparison.py"))
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
prices = pd.read_parquet(os.path.join(NB, "multiasset_prices.parquet"))
tau = m.load_tau_star()
plain = {}
for t, h in m.INSTRUMENTS.items():
    half = tau[t] // 2
    f = m.build_price_frame(prices[t].dropna(), h).reset_index(drop=True)
    ret, base, target = f["fwd_ret"].values, f["base_price"].values, f["target_price"].values
    p = half
    while p < len(f) and f.loc[p, "base_date"] < pd.Timestamp(m.TRAIN_CUTOFF):
        p += half
    while p - h - half < 0:
        p += half
    flat, crps = [], []
    while p + half <= len(f):
        past = ret[max(0, p - h - max(252, 4 * h)):p - h]
        ens = np.quantile(past, np.linspace(0.0025, 0.9975, m.N_ENSEMBLE))
        for i in range(p, p + half):
            flat.append(abs(base[i] - target[i]))
            crps.append(m.energy_score_crps(base[i] * np.exp(ens), target[i]))
        p += half
    mp = base.mean()
    plain[t] = dict(no_change=float(np.mean(flat) / mp * 100), plain_history=float(np.mean(crps) / mp * 100))

names = ["climatology", "overfit tree", "RL (policy gradient)", "conditional GAN", "conditional VAE", "generative downscaler"]
out = {}
for k, d in results.items():
    out[k] = {n: dict(point=round(float(np.mean([d[t][n]["mae_pct"] for t in d])), 2), spread=round(float(np.mean([d[t][n]["crps_own_pct"] for t in d])), 2)) for n in names}
    out[k]["downscaler_beats_climatology_of_12"] = sum(d[t]["generative downscaler"]["crps_own_pct"] < d[t]["climatology"]["crps_own_pct"] for t in d)
out["no_change_point"] = round(float(np.mean([v["no_change"] for v in plain.values()])), 2)
out["plain_history_spread"] = round(float(np.mean([v["plain_history"] for v in plain.values()])), 2)
out["downscaler_beats_plain_history_of_12"] = sum(results["known"][t]["generative downscaler"]["crps_own_pct"] < plain[t]["plain_history"] for t in plain)
json.dump({"summary": out, "per_instrument": {"published": results["published"], "known": results["known"], "plain": plain}},
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
