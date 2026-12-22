"""
DataProcessor - turns raw market ticks into the features used by the
Isolation Forest and LSTM Autoencoder: [price % change, volume, high-low spread].
"""
import numpy as np


class DataProcessor:
    @staticmethod
    def tick_features(tick, prev_price):
        pct = 0.0 if not prev_price else (tick["close"] - prev_price) / prev_price
        close = tick["close"]
        high = tick.get("high", close)
        low = tick.get("low", close)
        spread = (high - low) / close if close else 0.0
        return [pct, tick["volume"], spread]

    @staticmethod
    def window_features(ticks):
        rows, prev = [], None
        for t in ticks:
            rows.append(DataProcessor.tick_features(t, prev))
            prev = t["close"]
        return np.array(rows)

    @staticmethod
    def normalize(features, mean=None, std=None):
        features = np.asarray(features, dtype=float)
        if mean is None:
            mean = features.mean(0)
        if std is None:
            std = features.std(0) + 1e-6
        return (features - mean) / std, mean, std

    # Names used in the class diagram
    @staticmethod
    def create_features(tick, prev_price):
        return DataProcessor.tick_features(tick, prev_price)

    @staticmethod
    def preprocess(ticks):
        return DataProcessor.window_features(ticks)
    