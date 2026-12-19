# Predicting VOO's Daily Close with Technical Indicators, Bond Rates and Three Time-Series Models

**Data Bootcamp Final Project, NYU Stern (Fall 2026)**
Team: Veiom Guptaa, Thomas Wong, Soham Saha

## Repository

| File | What it does |
|---|---|
| `data_prep.py` | All the data code: loads VOO, builds our indicators (SMAs, RSI) and merges in the bond rates |
| `01_EDA.ipynb` | Exploratory data analysis: prices, indicators, bond rates, correlations, stationarity |
| `02_Modeling.ipynb` | The three models and their results |
| `data/` | Raw CSVs (VOO prices + Treasury yields) |
| `images/` | Plots used in this write-up |

To run: `pip install -r requirements.txt`, then open the notebooks (both import `data_prep.py`).

---

## 1. Introduction

**Predictive task:** predict **tomorrow's closing price of VOO**, Vanguard's S&P 500 ETF, using only information available today: technical indicators we built ourselves and US Treasury bond yields.

Instead of picking one model, we wanted to be creative and attack the same question from three different angles: a **structural time-series model** (Unobserved Components), a **machine-learning model** (Random Forest) and a **classic forecasting model** (ARIMA).

**Summary of findings:** all three models end up saying the same thing in different ways. The best guess for tomorrow's VOO price is roughly today's price. The structural model tracks the price closely but lags by a day and doesn't beat the naive "tomorrow = today" guess. The random forest breaks down because VOO hit new highs it had never seen in training. ARIMA picks a (1, 1, 1) model whose forecast is basically flat. Day-to-day, VOO behaves close to a **random walk**, even though the 5-year upward trend is real.

## 2. Data Description

| Data | Source | Details |
|---|---|---|
| VOO daily prices | Yahoo Finance | Open, High, Low, Close, Adj Close, Volume, Dec 7, 2021 to Dec 4, 2026 |
| Treasury yields | U.S. Department of the Treasury (daily par yield curve rates) | 1 month to 30 year yields; one file for 2020–2023 plus one each for 2024, 2025 and 2026 |

The bond files are merged with VOO on the date. The 2020–2023 file uses lowercase column names, so we standardise them first. The merged dataset has **1,245 trading days**.

**Features we engineered** ("the best people create their own data"):
- **15-day and 200-day simple moving averages**: short-term vs long-term trend
- **14-day RSI (Relative Strength Index)**, built from scratch: daily % change → split into gains and losses → 14-day average gain and loss → RS → RSI
- **1-year, 5-year and 10-year Treasury yields**
- **Volume**

**What the EDA showed** (`01_EDA.ipynb`):

![VOO price](images/voo_price.png)

- VOO went from about \$430 to about \$669, with a low of \$327.64 in the 2022 bear market and a high of \$716.20.
- The average daily change is only +0.038%, but its standard deviation is 1.09%, so day-to-day noise is about 30 times bigger than the drift. 53.1% of days were up days.
- RSI was "overbought" (above 70) on 229 days and "oversold" (below 30) on 76, which fits a mostly rising market.
- Yields rose from near 0% in late 2021 to about 5% in 2023, then eased.
- Correlation with the close: 15-day SMA 1.00, 200-day SMA 0.97, 10-year yield 0.58, 5-year yield 0.37, RSI 0.12, 1-year yield 0.01.
- **ADF test:** the price is non-stationary (p = 0.94), but the daily change is stationary (p < 0.001), and its ACF shows almost no autocorrelation.

## 3. Models and Methods

**Avoiding look-ahead:** every feature is shifted by one day, so each model only uses yesterday's information to predict today's close.

**Model 1: Unobserved Components (structural time series, `statsmodels`).** It models the price as a *smooth trend* plus the effect of the 15-day SMA, 200-day SMA, RSI and 5-year yield. We chose the smooth-trend level by looking at the price plot. We evaluate its one-step-ahead predictions against a naive baseline ("tomorrow's price = today's price").

**Model 2: Random Forest Regressor (`scikit-learn`).** Its inputs are Volume, both SMAs, RSI, and the 1, 5 and 10-year yields. We split the data 70/30 **without shuffling**: train on the first 731 days, test on the last 314 (from Sept 2025). That way the model never trains on the future.

**Model 3: ARIMA (`statsmodels`).** Because the ADF test showed the price is non-stationary, we let ARIMA difference the series. We searched every (p, d, q) with p and q from 0 to 3 and d from 0 to 2, kept the order with the lowest AIC, and forecast 10 days ahead.

## 4. Results and Interpretation

| Model | Metric | Result |
|---|---|---|
| 1. Unobserved Components | one-step-ahead RMSE | **\$5.70** (naive "tomorrow = today": \$5.29) |
| 2. Random Forest | test MSE / R² | **MSE 5,751.76, R² = -3.06** |
| 3. ARIMA | best order (AIC) | **ARIMA(1, 1, 1)**, AIC 7,624.8 |

**Model 1: close, but always a day late.**

![UC prediction](images/uc_prediction.png)

The predictions follow the actual price closely, but mostly by copying yesterday's move. Look at the sharp drop around day 50: the model only catches it a day later. Its error (\$5.70) is actually slightly *worse* than just assuming tomorrow equals today (\$5.29). The indicators didn't add real predictive power beyond the current price.

**Model 2: can't predict new highs.** This was the worst model, and the reason is the most interesting finding of the project. A random forest predicts by averaging prices it saw in training, so it can never predict a value higher than its training data. The highest close in the training period was \$596.52, but in the test period VOO climbed to \$716.20. The forest gets stuck below the real price, which makes R² negative (worse than predicting the average). It also relied almost entirely on the two moving averages (62% and 37% of feature importance). RSI, volume and the bond yields added almost nothing.

**Model 3: the random-walk answer.**

![ARIMA forecast](images/arima_forecast.png)

The best model by AIC was ARIMA(1, 1, 1). Its 10-day forecast barely moves from the last price (about \$669.55 rising to \$669.98). That matches the EDA: daily changes have almost no autocorrelation, so the best forecast is close to "no change".

**Interpretation:** the three models fail in different ways, but they agree that past prices and these indicators can't reliably predict tomorrow's move. That's consistent with the idea that stock prices move close to a random walk in the short run (weak-form market efficiency), even though VOO trended clearly upward over the five years.

## 5. Conclusion and Next Steps

We built our own features (SMAs, RSI, bond yields) and tested three very different models on five years of VOO data. All three models fit the *level* of the price well, but none of them predicts tomorrow better than "tomorrow = today". Predicting price levels is mostly predicting the trend, and the day-to-day moves look close to random.

**Next steps:**
- **Predict returns or direction (up/down) instead of price levels.** This fixes the random forest's extrapolation problem and turns the task into a classification problem we could evaluate with accuracy, recall and lift.
- **Add the VIX** (the market's "fear index") and other macro data, such as the yield curve slope (10-year minus 2-year).
- **Use a pretrained time-series model** like [Amazon Chronos](https://huggingface.co/amazon/chronos-t5-small) as a benchmark.
- **Use walk-forward (time series) cross-validation** instead of a single train/test split.
