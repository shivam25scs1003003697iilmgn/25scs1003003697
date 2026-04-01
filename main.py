# Market Trend Analysis Using AI
# Author: Shivam Singh

import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt

from ta.momentum import RSIIndicator
from ta.trend import MACD, SMAIndicator
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def load_data(symbol="AAPL", start="2015-01-01", end="2023-01-01"):
    return yf.download(symbol, start=start, end=end)


def create_features(data):
    data['RSI'] = RSIIndicator(close=data['Close']).rsi()

    macd = MACD(close=data['Close'])
    data['MACD'] = macd.macd()

    data['SMA'] = SMAIndicator(close=data['Close'], window=14).sma_indicator()

    data['Return'] = data['Close'].pct_change()

    data.dropna(inplace=True)
    return data


def create_target(data):
    data['Target'] = np.where(data['Close'].shift(-1) > data['Close'], 1, 0)
    return data


def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    return predictions, accuracy


def generate_signals(data, predictions):
    data_test = data.iloc[-len(predictions):].copy()
    data_test['Prediction'] = predictions

    data_test['Signal'] = data_test['Prediction'].map({
        1: 'BUY',
        0: 'SELL'
    })

    return data_test


def plot_signals(data):
    plt.figure(figsize=(12, 6))
    plt.plot(data['Close'], label='Price')

    buy = data[data['Signal'] == 'BUY']
    sell = data[data['Signal'] == 'SELL']

    plt.scatter(buy.index, buy['Close'], marker='^')
    plt.scatter(sell.index, sell['Close'], marker='v')

    plt.title("Market Trend Prediction")
    plt.legend()
    plt.show()


def main():
    data = load_data()
    data = create_features(data)
    data = create_target(data)

    X = data[['RSI', 'MACD', 'SMA', 'Return']]
    y = data['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )

    model = train_model(X_train, y_train)
    predictions, accuracy = evaluate_model(model, X_test, y_test)

    print(f"Model Accuracy: {accuracy:.2f}")

    results = generate_signals(data, predictions)
    print(results[['Close', 'Signal']].tail())

    plot_signals(results)


if __name__ == "__main__":
    main()
