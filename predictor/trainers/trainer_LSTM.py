import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from base_trainer import BaseModelTrainer
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.models import Sequential

from file_names import file_names


class LSTMTrainer(BaseModelTrainer):

    def create_model(self, X_train):
        model = Sequential()
        model.add(
            LSTM(
                units=self.config["hidden_units"],
                return_sequences=True,
                input_shape=(X_train.shape[1], 1),
            )
        )
        model.add(Dropout(0.3))
        for _ in range(1, self.config["number_of_layers"] - 1):
            model.add(
                LSTM(
                    units=self.config["hidden_units"],
                    return_sequences=True,
                )
            )
            model.add(Dropout(0.3))
        if self.config["number_of_layers"] > 1:
            model.add(
                LSTM(
                    units=self.config["hidden_units"],
                    return_sequences=False,
                )
            )
            model.add(Dropout(0.3))
        model.add(Dense(units=self.config["prediction_length"]))
        model.compile(optimizer="adam", loss="mean_squared_error")

        return model

    def fit_and_save_model(self, model, X_train, y_train, X_test: None, y_test: None):
        early_stopping = EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, mode="min"
        )

        os.makedirs(self.BASE_DIR, exist_ok=True)
        file_path = os.path.join(self.BASE_DIR, "model.keras")
        model_checkpoint = ModelCheckpoint(file_path, save_best_only=True, mode="min")
        reduce_lr = ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5
        )

        history = model.fit(
            X_train,
            y_train,
            epochs=self.config["epochs"],
            batch_size=self.config["batch_size"],
            validation_split=0.2,
            callbacks=[early_stopping, model_checkpoint, reduce_lr],
        )
        self.plot_training_curves(history, self.BASE_DIR)
        self.plot_prediction_errors(model, X_test, y_test, self.BASE_DIR)

    def preprocess_data(self):
        data = pd.read_csv(self.config["csv_file"], header=None)
        X, y = self.prepare_data(data)

        scaler_X = MinMaxScaler(feature_range=(0, 1))
        X_scaled = scaler_X.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        scaler_y = MinMaxScaler(feature_range=(0, 1))
        y_scaled = scaler_y.fit_transform(y)

        X_scaled = np.reshape(
            X_scaled, (X_scaled.shape[0], X_scaled.shape[1], 1)
        )  # Reshape for LSTM

        self.logger.info("Splitting data into training and testing sets")
        split_index = int(len(X_scaled) * self.config["split_ratio"])
        X_train, X_test = X_scaled[:split_index], X_scaled[split_index:]
        y_train, y_test = y_scaled[:split_index], y_scaled[split_index:]

        os.makedirs(self.BASE_DIR, exist_ok=True)
        file_path_X = os.path.join(self.BASE_DIR, "scaler_X.pkl")
        file_path_y = os.path.join(self.BASE_DIR, "scaler_y.pkl")

        joblib.dump(scaler_X, file_path_X)
        joblib.dump(scaler_y, file_path_y)

        return X_train, X_test, y_train, y_test
