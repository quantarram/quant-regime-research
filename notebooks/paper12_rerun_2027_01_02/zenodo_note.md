CORRECTION (2 January 2027). The attached PDF has not been changed and still shows the earlier figures.

The paper says the years from 2022 were never used to choose anything. That is not so: each instrument's final model (historical average, credit, VIX or combined) was chosen by its price error in those same years. The forecast horizons were chosen on earlier data and are unchanged here.

Re-done with the model chosen only on results known before 2022, and tested from 2022:

- Average price error across 22 instruments: 10.22%, against 9.97% for the plain historical average (the paper's choice gave 9.20%).
- A market-stress model is chosen for 19 of 22 instruments. It beats the historical average on 8 (AAPL, GLD, XLE, XLI, XLP, XLU, XLV, XOM) and does worse on 11.
- So the statement that the market-stress information adds accuracy for half the instruments is not supported.
- Gold: the error correction still helps (2024 onward: 21.1% to 13.9%; published 20.2% to 12.0%).
- JPMorgan: the error correction makes forecasts worse (2024 onward: 15.2% to 22.0%; published 13.4% to 9.6%). That result is withdrawn.

The trading tests and the other four correction methods were not re-run. The finding of no demonstrated trading edge was obtained with the paper's choice, which had the advantage of the test years.

Code and tables: https://github.com/quantarram/quant-regime-research/tree/main/notebooks/paper12_rerun_2027_01_02

Summary

This study forecasts the price of 22 stocks, funds and currencies weeks to a year ahead, using two market-stress measures (corporate bond risk and VIX term structure) and a plain historical average. With the model choice made in advance, the stress measures do not improve average accuracy over the historical average, although they do on 8 of the 22 instruments. No trading edge was demonstrated for any instrument. An error correction improves the gold forecasts.
