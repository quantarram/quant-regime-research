# Paper 12: model choice re-done with pre-2022 results only (2027-01-02)

**What was wrong.** `41_final_decision_master_model.py` chose each instrument's final model by price error from 2022 onward, the same period the paper reports. The text says that period was never used for selection.

**What was done.** Same saved walk-forward predictions, no new model fits. Horizons as published. Model chosen using only predictions whose outcome was known on 2022-01-01, then tested from 2022. Then `56_rolling_postprocess.py` (the error correction the dashboard uses) re-run on that choice. The published figures reproduce exactly with the published choice.

| Mean price error from 2022, 22 instruments | % |
|---|---|
| Historical average | 9.97 |
| Published choice (made on the test years) | 9.20 |
| Choice made before 2022 | 10.22 |

- Stress model chosen for 19 of 22; beats the historical average on 8, worse on 11.
- On the paper's own skill score, the setting chosen before 2022 is positive from 2022 on 7 of 22.

| Error correction, 2024 onward | Published | Choice made before 2022 |
|---|---|---|
| GLD | 20.2 → 12.0 | 21.1 → 13.9 |
| JPM | 13.4 → 9.6 | 15.2 → 22.0 |
| GLD, all 2022 onward | 15.5 → 14.4 | 15.9 → 15.0 |
| JPM, all 2022 onward | 15.4 → 15.5 | 17.4 → 27.4 |

**Not re-run:** the five trading tests, the other four correction methods, and later work that uses the published JPM model (README August entries, Paper 16). The live predictor dashboard still uses the published choice and corrections.

Files: `rerun.py` (reproduces everything here), `model_choice.csv`, `rolling_correction_published.json`, `rolling_correction_fair.json`.
