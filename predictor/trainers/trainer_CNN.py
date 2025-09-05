import os
import pickle

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from base_trainer import BaseModelTrainer
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import Conv1D, Dense, Dropout, Flatten
from tensorflow.keras.models import Sequential


class Conv1DTrainer(BaseModelTrainer):
    def create_model(self, X_train):
        model = Sequential()

        for i in range(self.config["num_conv_layers"]):
            filters = self.config["filters"] // (i + 1)
            kernel_size = self.config["kernel_size"]
            model.add(
                Conv1D(
                    filters=filters,
                    kernel_size=kernel_size,
                    activation="relu",
                    input_shape=(X_train.shape[1], 1) if i == 0 else None,
                )
            )
            model.add(Dropout(self.config["dropout_rate"]))

        model.add(Flatten())
        model.add(Dense(units=100, activation="relu"))
        model.add(Dropout(self.config["dropout_rate"]))
        model.add(Dense(units=self.config["prediction_length"]))

        model.compile(optimizer="Adam", loss="mean_squared_error")
        return model

    def fit_and_save_model(self, model, X_train, y_train, X_test=None, y_test=None):
        early_stopping = EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True, mode="min"
        )

        os.makedirs(self.BASE_DIR, exist_ok=True)
        file_path = os.path.join(self.BASE_DIR, "model.keras")

        model_checkpoint = ModelCheckpoint(
            file_path,
            save_best_only=True,
            mode="min",
        )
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
        self.save_metrics_to_csv(history, model, X_test, y_test)

    def preprocess_data(self):
        data = pd.read_csv(self.config["csv_file"], header=None)
        X, y = self.prepare_data(data)

        scaler_X = MinMaxScaler(feature_range=(0, 1))
        X_scaled = scaler_X.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        scaler_y = MinMaxScaler(feature_range=(0, 1))
        y_scaled = scaler_y.fit_transform(y)

        X_scaled = np.reshape(X_scaled, (X_scaled.shape[0], X_scaled.shape[1], 1))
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
