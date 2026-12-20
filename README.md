# Daily Temperature Forecasting: ARIMA vs LSTM

One-day-ahead forecasting of daily minimum temperature in Melbourne, comparing a classical statistical model (ARIMA) with a deep learning model (LSTM) and a naive baseline.

## Problem

Predict tomorrow's minimum temperature from past observations, and check whether a deep learning model gives a real improvement over ARIMA.

## Data

- Source: [Daily minimum temperatures in Melbourne](https://github.com/jbrownlee/Datasets/blob/master/daily-min-temperatures.csv) (public dataset by Jason Brownlee)
- Size: 3,650 daily values, 1981 to 1990, no missing values
- Last 365 days are held out as the test set

## Approach

1. Explore the series: strong yearly seasonality, ADF test p-value 0.0002 (stationary)
2. Baseline: persistence (tomorrow = today)
3. ARIMA(2, 0, 1) fit on the training data, then one-step-ahead forecasts on the test set
4. LSTM (PyTorch): 30-day input window, 1 layer with 32 units, trained with Adam and early stopping on a validation split. Scaling uses training-set statistics only, so there is no data leakage
5. Evaluate all three with RMSE and MAE on the same test days

## Results

- Persistence: RMSE 2.582, MAE 2.025
- ARIMA(2,0,1): RMSE 2.290, MAE 1.767
- LSTM: RMSE 2.225, MAE 1.704

Both models beat the baseline clearly. The LSTM is slightly better than ARIMA, but the gap is small and I trained it with a single random seed, so I would not claim it is a significant difference without repeated runs.

![Results](images/results.png)

## Limitations and next steps

- Only the past temperature is used; adding other weather variables could help
- Only a one-day horizon is tested; multi-day forecasts would be harder
- Try SARIMA to model the yearly seasonality directly, and repeat the LSTM with several seeds

## How to run

```bash
git clone https://github.com/your-username/temperature-forecasting-arima-lstm.git
cd temperature-forecasting-arima-lstm
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

## Files

- `notebook.ipynb`: full analysis with outputs
- `data/daily-min-temperatures.csv`: dataset
- `images/`: saved plots
- `requirements.txt`: Python libraries

## Author

Amina Bibi, MS Data Science, Air University, Islamabad
