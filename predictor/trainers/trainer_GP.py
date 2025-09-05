import joblib
import numpy as np
import pandas as pd
from base_trainer import BaseModelTrainer
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from file_names import file_names


class GaussianProcessTrainer(BaseModelTrainer):
    def create_model(self, X_train):
        kernel = 1.0 * RBF(length_scale=1.0)
        model = GaussianProcessRegressor(
            kernel=kernel, n_restarts_optimizer=10, random_state=2
        )
        return model

    def fit_and_save_model(self, model, X_train, y_train, X_test: None, y_test: None):
        self.logger.info("Fitting Gaussian Process model")
        # TODO: Error fitting model
        model.fit(X_train, y_train)

        self.logger.info("Saving Gaussian Process model")
        joblib.dump(model, file_names["MODEL_GP"])

    def preprocess_data(self):
        self.logger.info("Preprocessing data for Gaussian Process")

        data = pd.read_csv(self.csv_file, header=None)

        X, y = self.prepare_data(data)

        # X = self.add_time_features(X, period=self.sequence_length)

        # scaler_X = MinMaxScaler(feature_range=(0, 1))
        # X_scaled = scaler_X.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        # scaler_y = MinMaxScaler(feature_range=(0, 1))
        # y_scaled = scaler_y.fit_transform(y)
        X_scaled = X
        y_scaled = y

        self.logger.info("Splitting data into training and testing sets")
        split_index = int(len(X_scaled) * self.split_ratio)
        X_train, X_test = X_scaled[:split_index], X_scaled[split_index:]
        y_train, y_test = y_scaled[:split_index], y_scaled[split_index:]

        # joblib.dump(scaler_X, file_names["SCALER_X_GP"])
        # joblib.dump(scaler_y, file_names["SCALER_Y_GP"])

        return X_train, X_test, y_train, y_test

    def add_time_features(self, X, period):
        """
        Adds periodic time features to the data to account for seasonality.
        """
        num_samples = X.shape[0]
        time = np.arange(num_samples)

        X_sin = np.sin(2 * np.pi * time / period).reshape(-1, 1)
        X_cos = np.cos(2 * np.pi * time / period).reshape(-1, 1)

        X_with_time = np.hstack([X, X_sin, X_cos])

        return X_with_time
