import logging
import os
from abc import abstractmethod

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from file_names import file_names

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)


class BaseModelTrainer:
    def __init__(self, config_file):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(f"Initializing {self.__class__.__name__}")

        self.config = config_file
        self.validate_config()
        if type(self).__name__ == "LSTMTrainer":
            self.BASE_DIR = f"{file_names['MODEL_LSTM']}/model_units{self.config['hidden_units']}_epochs{self.config['epochs']}_seq{self.config['sequence_length']}_pred{self.config['prediction_length']}_dim{self.config['number_of_layers']}"
        elif type(self).__name__ == "Conv1DTrainer":
            self.BASE_DIR = f"{file_names['MODEL_CNN']}/model_filters{self.config['filters']}_kernel{self.config['kernel_size']}_seq{self.config['sequence_length']}_pred{self.config['prediction_length']}_conv{self.config['num_conv_layers']}"

        plt.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.size": 24,
                "axes.labelsize": 20,
                "axes.titlesize": 26,
                "xtick.labelsize": 16,
                "ytick.labelsize": 16,
                "legend.fontsize": 16,
            }
        )

    def validate_config(self):
        self.logger.info("Validating configuration")
        if not self.config["csv_file"] or self.config["sequence_length"] is None:
            self.logger.error(
                "Missing required configuration fields: csv_file or sequence_length"
            )
            raise ValueError(
                "Missing required configuration fields: csv_file or sequence_length"
            )
        self.logger.info("Configuration validation successful")

    def train_and_save_model(self):
        self.logger.info("Starting model training and saving process")
        X_train, X_test, y_train, y_test = self.preprocess_data()

        self.logger.info("Creating the model")
        model = self.create_model(X_train)

        self.logger.info("Training and saving the model")
        self.fit_and_save_model(model, X_train, y_train, X_test, y_test)

    def prepare_data(self, data):
        X, y = [], []
        for row in data.values:
            for i in range(
                len(row)
                - self.config["sequence_length"]
                - self.config["prediction_length"]
                + 1
            ):
                X.append(row[i : i + self.config["sequence_length"]])
                y.append(
                    row[
                        i
                        + self.config["sequence_length"] : i
                        + self.config["sequence_length"]
                        + self.config["prediction_length"]
                    ]
                )
        self.logger.info("Data prepared successfully")
        return np.array(X), np.array(y)

    def scale_data(self, X, y):
        self.logger.info("Scaling data")
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        X_scaled = scaler_X.fit_transform(X)

        scaler_y = MinMaxScaler(feature_range=(0, 1))
        y_scaled = scaler_y.fit_transform(y)

        self.logger.info("Data scaled successfully")
        return X_scaled, y_scaled, scaler_X, scaler_y

    @abstractmethod
    def create_model(self, X_train: None):
        self.logger.error("The create_model method must be implemented in subclasses")
        raise NotImplementedError("This method should be implemented in subclasses")

    @abstractmethod
    def fit_and_save_model(self, model, X_train, y_train, X_test: None, y_test: None):
        self.logger.error(
            "The fit_and_save_model method must be implemented in subclasses"
        )
        raise NotImplementedError("This method should be implemented in subclasses")

    @abstractmethod
    def preprocess_data(self):
        """
        Method to preprocess data. This method should be implemented in subclasses
        and should return preprocessed X, y, and scalers.
        """
        self.logger.error(
            "The preprocess_data method must be implemented in subclasses"
        )
        raise NotImplementedError("This method should be implemented in subclasses")

    def plot_training_curves(self, history, base_dir):
        plt.figure(figsize=(10, 6))
        plt.plot(history.history["loss"], label="Pérdida en entrenamiento")
        plt.plot(history.history["val_loss"], label="Pérdida en validación")
        plt.xlabel("Épocas")
        plt.ylabel("Pérdida")
        plt.title("Curva de Entrenamiento")
        plt.legend()
        plt.grid(True)

        plot_path = os.path.join(base_dir, "training_curve.png")
        plt.savefig(plot_path)
        plt.close()

        self.save_training_curve_to_csv(history)

    def plot_prediction_errors(self, model, X_test, y_test, base_dir):
        predictions = model.predict(X_test)

        residuals = y_test - predictions

        plt.figure(figsize=(10, 6))
        plt.hist(
            residuals.flatten(), bins=30, color="skyblue", edgecolor="black", alpha=0.7
        )
        plt.title("Distribución del Error de Predicción")
        plt.xlabel("Error")
        plt.ylabel("Frecuencia")
        plt.grid(True)

        plot_path = os.path.join(base_dir, "error_histogram.png")
        plt.savefig(plot_path)
        plt.close()

        self.save_error_histogram_to_csv(residuals)

    def save_metrics_to_csv(self, history, model, X_test, y_test):
        best_val_loss = min(history.history["val_loss"])
        best_epoch = history.history["val_loss"].index(best_val_loss) + 1

        metrics = {
            "epoch": [best_epoch],
            "best_val_loss": [best_val_loss],
        }
        df = pd.DataFrame(metrics)

        metrics_dir = os.path.join(self.BASE_DIR, "metrics")
        os.makedirs(metrics_dir, exist_ok=True)
        metrics_file_path = os.path.join(metrics_dir, "best_training_metrics.csv")

        df.to_csv(metrics_file_path, mode="w", header=True, index=False)

    def save_training_curve_to_csv(self, history):
        epochs = range(1, len(history.history["loss"]) + 1)
        loss = history.history["loss"]
        val_loss = history.history["val_loss"]

        df = pd.DataFrame({"epoch": epochs, "loss": loss, "val_loss": val_loss})

        curves_dir = os.path.join(self.BASE_DIR, "training_curves")
        os.makedirs(curves_dir, exist_ok=True)
        curves_file_path = os.path.join(curves_dir, "training_curve.csv")

        df.to_csv(curves_file_path, mode="w", header=True, index=False)

    def save_error_histogram_to_csv(self, residuals):
        residuals_flatten = residuals.flatten()

        df = pd.DataFrame({"error": residuals_flatten})

        error_dir = os.path.join(self.BASE_DIR, "errors")
        os.makedirs(error_dir, exist_ok=True)
        error_file_path = os.path.join(error_dir, "error_histogram.csv")

        df.to_csv(error_file_path, mode="w", header=True, index=False)
