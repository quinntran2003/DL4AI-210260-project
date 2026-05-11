# DL4AI Final Project: Time-Series Data and Stock Market Prediction

This repository contains the Google Colab notebooks for the **DL4AI final project** on time-series data and stock market prediction. The project applies recurrent neural network models, mainly **GRU** and **LSTM**, to predict stock prices and identify possible trading signals using historical stock market data.

The project is divided into four main tasks:

1. Predict future **Open prices** using the NASDAQ dataset.
2. Predict future **Open prices** using the Vietnam stock dataset.
3. Identify potential **buying and selling signals**.
4. Predict 7-day stock movements and rank companies based on return and risk.

---

## Project Files

```text
.
├── DL4AI_210260_project_task1.ipynb   # NASDAQ stock price prediction
├── DL4AI_210260_project_task2.ipynb   # Vietnam stock price prediction
├── DL4AI_210260_project_task3.ipynb   # Buying and selling signal identification
├── DL4AI_210260_project_task4.ipynb   # 7-day prediction and stock ranking
└── README.md
```

---

## How to Run in Google Colab

1. Open the notebook in **Google Colab**.
2. Upload the required dataset `.zip` files to your Google Drive.
3. Mount Google Drive in Colab when prompted:

```python
from google.colab import drive
drive.mount('/content/drive')
```

4. Make sure the dataset paths in the notebooks match the location of your files in Google Drive.
5. Run the notebook cells from top to bottom.

---

## Required Datasets

The notebooks use two stock datasets:

### 1. NASDAQ Dataset

Used in **Task 1**.

Expected path in Google Drive:

```text
/content/drive/MyDrive/data_nasdaq_csv.zip
```

After extraction, the data is stored in:

```text
/content/nasdaq_data/csv
```

### 2. Vietnam Stock Dataset

Used in **Tasks 2, 3, and 4**.

Expected path in Google Drive:

```text
/content/drive/MyDrive/data-vn-20230228.zip
```

After extraction, the data is stored in:

```text
/content/data_vn/stock-historical-data
```

---

## Python Libraries

The notebooks use the following main libraries:

```python
import os
import zipfile
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from tqdm import tqdm
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
```

---

## General Workflow

Across the four tasks, the project follows this general workflow:

1. **Load and extract datasets** from Google Drive.
2. **Select relevant stock files** from the dataset.
3. **Preprocess the data** by preparing stock features such as Open, High, Low, Close, and Volume.
4. **Create time-window samples** so that past stock prices can be used to predict future values.
5. **Normalize the data** using Min-Max scaling.
6. **Train deep learning models**, mainly GRU and LSTM.
7. **Evaluate model performance** using regression or classification metrics.
8. **Visualize predictions** against actual values.
9. **Interpret results** and discuss limitations.

---

# Task 1: NASDAQ Stock Price Prediction

## Goal

Task 1 uses the NASDAQ dataset to predict future stock **Open prices**. The task is divided into three smaller prediction goals:

1. Predict the **next-day Open price**.
2. Predict the **Open price after 3 days**.
3. Predict the **Open prices of the next 3 consecutive days**.

## Dataset Selection

The notebook selects 30 technology-related NASDAQ stocks, including:

```text
INTC, TXN, ADSK, MPWR, SNPS, CDNS, QCOM, GRMN, MU, LRCX,
AAPL, PAYX, CSCO, TYL, ASML, ON, MCHP, NVDA, ADP, ADBE,
FTNT, ADI, NXPI, MSFT, MRVL, AMAT, MSTR, CTSH, AMD, INTU
```

## Input Features

Each time-window sample uses five stock features:

```text
Open, High, Low, Close, Volume
```

The main window size is:

```text
30 days
```

This means the models use the previous 30 days of stock data to predict future Open prices.

## Models Used

Two recurrent neural network models are used:

### GRU Model

```python
GRU(64, return_sequences=True)
Dropout(0.2)
GRU(64)
Dropout(0.2)
Dense(100, activation='relu')
Dense(output_units)
```

### LSTM Model

```python
LSTM(50, return_sequences=True)
Dropout(0.2)
LSTM(50)
Dropout(0.2)
Dense(100, activation='relu')
Dense(output_units)
```

## Task 1 Results

| Subtask | Model | Test MSE | Test MAE |
|---|---:|---:|---:|
| Next-day prediction | GRU | 0.0152 | 0.0917 |
| Next-day prediction | LSTM | 0.0103 | 0.0686 |
| 3-day ahead prediction | GRU | 0.0663 | 0.1900 |
| 3-day ahead prediction | LSTM | 0.0645 | 0.1870 |
| Next 3 consecutive days | GRU | 0.0389 | 0.1398 |
| Next 3 consecutive days | LSTM | 0.0406 | 0.1443 |

## Main Finding

For the NASDAQ dataset, the LSTM model performs better in the next-day prediction and the 3-day ahead prediction. However, the GRU model performs slightly better for predicting the next 3 consecutive days. This suggests that both models are useful, but their performance depends on the prediction task.

---

# Task 2: Vietnam Stock Price Prediction

## Goal

Task 2 applies the same time-series prediction approach to the Vietnam stock dataset. The main goal is to predict future **Open prices** using GRU and LSTM models.

The task includes:

1. Next-day Open price prediction.
2. 3-day ahead Open price prediction.
3. Next 3 consecutive days Open price prediction.

## Input Features

The models use the following five features:

```text
Open, High, Low, Close, Volume
```

The data is transformed into 30-day time windows.

## Models Used

Task 2 compares **GRU** and **LSTM** models using similar architectures to Task 1.

## Task 2 Results

| Subtask | Model | Test MSE | Test MAE |
|---|---:|---:|---:|
| Next-day prediction | GRU | 0.0163 | 0.0823 |
| Next-day prediction | LSTM | 0.0157 | 0.0757 |
| 3-day ahead prediction | GRU | 0.0174 | 0.0869 |
| 3-day ahead prediction | LSTM | 0.0178 | 0.0872 |
| Next 3 consecutive days | GRU | 0.0478 | 0.1311 |
| Next 3 consecutive days | LSTM | 0.0500 | 0.1343 |

## Main Finding

For the Vietnam stock dataset, LSTM performs slightly better for next-day prediction. However, GRU performs slightly better in the 3-day ahead and next 3 consecutive days tasks. This shows that GRU can be competitive with LSTM and may perform better in some prediction settings.

---

# Task 3: Buying and Selling Signal Identification

## Goal

Task 3 changes the problem from price prediction to **classification**. Instead of predicting the exact stock price, the model predicts whether a trading signal should be generated.

The task includes:

1. **Task 3.1:** Identify potential buying signals.
2. **Task 3.2:** Identify potential selling signals.

## Data Preparation

The notebook first creates time-window samples from historical stock data. Then, the target variable is converted into binary labels.

A binary label represents whether a stock movement can be treated as a signal:

```text
0 = No signal
1 = Signal
```

## Model Used

Task 3 uses a GRU-based binary classification model:

```python
GRU(64, return_sequences=True)
Dropout(0.2)
GRU(64)
Dropout(0.2)
Dense(100, activation='relu')
Dense(1, activation='sigmoid')
```

The model is compiled with:

```python
loss='binary_crossentropy'
optimizer='adam'
metrics=['accuracy']
```

Early stopping is also used to prevent overfitting.

## Task 3 Results

| Subtask | Signal Type | Test Loss | Test Accuracy |
|---|---|---:|---:|
| Task 3.1 | Buying signal | 0.2317 | 0.9112 |
| Task 3.2 | Selling signal | 0.1137 | 0.9602 |

## Main Finding

The GRU model achieves high accuracy in both buying and selling signal identification. However, the selling signal task may have a practical limitation because the dataset is strongly imbalanced. If most samples belong to class 0, the model can achieve high accuracy by predicting the majority class. Therefore, accuracy alone is not enough. Precision, recall, F1-score, confusion matrix, and ROC curve should also be considered.

---

# Task 4: 7-Day Prediction and Stock Ranking

## Goal

Task 4 predicts the stock price movement for the next **7 days** and then ranks companies based on a balanced score that combines predicted return and risk.

This task includes:

1. Predicting stock prices for the next 7 days.
2. Calculating projected percentage change.
3. Ranking companies using a return-risk score.

## Additional Technical Indicators

Unlike previous tasks, Task 4 adds more technical indicators as input features:

```text
Open, High, Low, Close, Volume,
SMA_20, SMA_50, EMA_12, EMA_26, MACD, RSI
```

The time-window size is:

```text
90 days
```

The prediction target is:

```text
Next 7 days
```

## Model Used

Task 4 uses a deeper GRU model:

```python
GRU(150, return_sequences=True, kernel_regularizer=l2(0.001))
Dropout(0.3)
GRU(150, return_sequences=True, kernel_regularizer=l2(0.001))
Dropout(0.3)
GRU(150, kernel_regularizer=l2(0.001))
Dropout(0.3)
Dense(7)
```

The output layer has 7 units because the model predicts the next 7 days.

## Task 4 Regression Results

| Metric | Result |
|---|---:|
| Test Loss / MSE | 0.0527 |
| Test RMSE | 0.2297 |
| Test MAE | 0.1372 |
| Test R-squared | 0.6767 |

## Percentage Change Formula

The notebook calculates percentage change using the latest true price and the predicted price on the 7th day:

```text
Percentage Change (%) = ((Predicted Price on Day 7 - Latest True Price) / Latest True Price) × 100
```

## Ranking Formula

Companies are ranked using a balanced score:

```text
Combined Score = (0.7 × Normalized Return) - (0.3 × Normalized Risk)
```

Where:

```text
Risk = Highest predicted price within 7 days - Lowest predicted price within 7 days
```

A higher combined score means the company has a better balance between predicted return and risk.

## Top Ranked Companies

The top 7 companies based on the balanced score are:

| Rank | Company | Percentage Change (%) | Risk | Combined Score |
|---:|---|---:|---:|---:|
| 1 | CMT | 272.38 | 0.0138 | 0.8799 |
| 2 | HIG | 208.79 | 0.0140 | 0.8189 |
| 3 | FPT | 125.68 | 0.0105 | 0.7934 |
| 4 | ELC | 118.48 | 0.0101 | 0.7921 |
| 5 | CMG | 191.93 | 0.0197 | 0.7226 |
| 6 | PMJ | 0.00 | 0.0086 | 0.5999 |
| 7 | PMT | 0.00 | 0.0108 | 0.5811 |

## Main Finding

Task 4 shows how model predictions can be used not only for price forecasting but also for investment-related ranking. The model ranks companies by considering both expected return and risk. However, the ranking should be interpreted carefully because the notebook assigns company names to prediction samples in a simplified way. In reality, each company has many samples, so the company name should be saved together with each sample during data preparation for more reliable ranking.

---

## Overall Results Summary

| Task | Dataset | Main Model(s) | Main Output |
|---|---|---|---|
| Task 1 | NASDAQ | GRU, LSTM | Future Open price prediction |
| Task 2 | Vietnam stock dataset | GRU, LSTM | Future Open price prediction |
| Task 3 | Vietnam stock dataset | GRU | Buying and selling signal classification |
| Task 4 | Vietnam stock dataset | GRU | 7-day prediction and company ranking |

---

## Key Findings

1. **LSTM and GRU are both suitable for stock price prediction.**
   LSTM performs better in some tasks, especially next-day NASDAQ prediction, while GRU performs better in some Vietnam stock prediction tasks.

2. **Prediction becomes more difficult when the time horizon increases.**
   Multi-day prediction tasks usually have higher error than next-day prediction because the model must predict further into the future.

3. **Classification accuracy can be misleading when data is imbalanced.**
   In Task 3, the model reaches high accuracy, but further evaluation is needed because class 1 signals are much fewer than class 0 samples.

4. **Adding technical indicators can improve the richness of input data.**
   Task 4 uses indicators such as SMA, EMA, MACD, and RSI to give the model more information about price trends.

5. **Stock ranking should be treated as experimental.**
   The ranking in Task 4 is based on predicted normalized prices and simplified company-sample matching, so it should not be used as real financial advice.

---

## Limitations

This project has several limitations:

1. **Predictions are based mainly on historical stock data.**
   The models do not consider external factors such as news, economic events, company reports, or investor sentiment.

2. **The output values are normalized.**
   Most evaluation metrics are calculated on normalized prices, so they do not directly represent real currency values.

3. **Trading signal classification may suffer from class imbalance.**
   High accuracy does not always mean the model identifies minority-class signals well.

4. **Task 4 company ranking has a sample-matching limitation.**
   The ranking assumes that selected company names match the first prediction samples, but each company actually has many samples.

5. **The models are experimental.**
   They are built for academic learning and should not be used for real investment decisions without further validation.

---

## Possible Improvements

Future versions of this project could improve the work by:

1. Saving the company name together with each time-window sample.
2. Evaluating models on real rescaled stock prices.
3. Using additional evaluation metrics such as MAPE and directional accuracy.
4. Handling class imbalance using class weights, resampling, or threshold tuning.
5. Adding external features such as market index, news sentiment, macroeconomic indicators, or sector-level information.
6. Comparing GRU and LSTM with other models such as CNN-LSTM, Transformer, XGBoost, or ARIMA.
7. Performing hyperparameter tuning for learning rate, batch size, number of layers, and dropout rate.

---

## Notes

This project is for educational purposes only. The stock predictions and rankings are generated by machine learning models and should not be considered financial advice.
