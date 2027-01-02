Correction (2 January 2027): the instruments in this paper's central result were picked using the period it is tested on. The attached PDF has not been changed, and the description below is the original.

The five instruments (SPY, IWM, AAPL, MSFT, GLD) were chosen with a predictability measure computed on the whole price history, including the 2006-2026 test. Re-run with the same code, over the same test period:

- All 12 instruments, no filter: Sharpe 0.29, worst fall 12%.
- Published pick (full history): Sharpe 0.32.
- Picked once, on data before the test started (SPY, MSFT, JPM, EURUSD): Sharpe 0.25, worst fall 18%.
- Re-picked before each of the five test periods, on earlier data only: Sharpe -0.10, worst fall 41%, ahead of no filter in 1 of 5 periods.

The statement that filtering by predictability improves momentum is withdrawn. With the crisis signal added, the fair pick gives Sharpe 0.28 (published 0.36).

JPM and XLB rest on Paper 12's model choice, which was made on its test years (see the correction at https://zenodo.org/records/21454884). With the model chosen before 2022, JPM's figure is -3.44% a year (published +0.78%) and that claim is withdrawn; XLB's is +2.53% (published +0.97%), although its published model was the plain historical average, not a market-stress model.

The decision-layer search, the crisis-channel search and the crisis-episode comparison were not re-run.

Code and results: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper16_rerun_2027_01_02
