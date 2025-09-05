import os

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from base_trainer import BaseModelTrainer
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

from file_names import file_names


class XGBoostTrainer(BaseModelTrainer):
    BASE_DIR = ""
    def create_model(
        self,
        X_train: None,
    ):
        self.logger.info("Creating XGBoost model")
        model = xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=self.config["n_estimators"],
            device="gpu",
            max_depth=self.config["max_depth"],
            learning_rate=self.config["learning_rate"],
            subsample=0.8,
            eval_metric=self.config["eval_metric"],
            verbosity=3,
        )
        self.logger.info("XGBoost model created successfully")
        return model

    def fit_and_save_model(self, model, X_train, y_train, X_test, y_test):
        self.logger.info("Starting model training with early stopping")
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test, label=y_test)
        params = {
            "objective": "reg:squarederror",
            "lambda": self.config['lambda'],
            "alpha": self.config['alpha'],
            "max_depth": self.config['max_depth'],
            "learning_rate": self.config['learning_rate'],
            "subsample": self.config['subsample'],
            "eval_metric": self.config['eval_metric'],
            "device": "cuda",
            "min_child_weight": self.config['min_child_weight'],
            "colsample_bytree": self.config['colsample_bytree'],
            "max_leaves": self.config['max_leaves'],
            "booster": self.config['booster'],
        }

        evals = [(dtrain, "train"), (dtest, "eval")]
        evals_result = {}

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=self.config['n_estimators'],
            evals=evals,
            early_stopping_rounds=self.config['early_stopping_rounds'],
            verbose_eval=True,
            evals_result=evals_result
        )
        base_dir = self.BASE_DIR
        os.makedirs(base_dir, exist_ok=True)
        file_path = os.path.join(base_dir, "model.json")

        self.logger.info(f"Saving model to {file_path}")
        model.save_model(file_path)
        self.logger.info("Model saved successfully")

        self.plot_training_curves(evals_result, base_dir)
        self.plot_prediction_errors(model, X_test, y_test, base_dir)

    def preprocess_data(self):
        self.logger.info(f"Loading data from {self.config['csv_file']}")
        data = pd.read_csv(self.config["csv_file"], header=None)
        self.logger.info("Preparing data")
        X, y = self.prepare_data(data)

        self.logger.info("Scaling data")
        scaler_X = MinMaxScaler(feature_range=(0, 1))
        X_scaled = scaler_X.fit_transform(X.reshape(-1, X.shape[-1])).reshape(X.shape)

        scaler_y = MinMaxScaler(feature_range=(0, 1))
        y_scaled = scaler_y.fit_transform(y)

        self.logger.info("Flattening data for XGBoost")
        X_scaled = np.reshape(X_scaled, (X_scaled.shape[0], -1))  # Flatten for XGBoost

        self.logger.info("Splitting data into training and testing sets")
        split_index = int(len(X_scaled) * self.config["split_ratio"])
        X_train, X_test = X_scaled[:split_index], X_scaled[split_index:]
        y_train, y_test = y_scaled[:split_index], y_scaled[split_index:]

        self.logger.info("Saving scalers and indices")
        base_dir = f"{file_names['MODEL_XGBOOST']}/model_n{self.config['n_estimators']}_md{self.config['max_depth']}_seq{self.config['sequence_length']}_lam{self.config['lambda']}_alp{self.config['alpha']}_ler{self.config['learning_rate']}_sub{self.config['subsample']}_mcw{self.config['min_child_weight']}_cbt{self.config['colsample_bytree']}_mle{self.config['max_leaves']}_bst{self.config['booster']}"
        self.BASE_DIR = base_dir
        os.makedirs(base_dir, exist_ok=True)
        file_path_X = os.path.join(base_dir, "scaler_X.pkl")
        file_path_y = os.path.join(base_dir, "scaler_y.pkl")

        joblib.dump(scaler_X, file_path_X)
        joblib.dump(scaler_y, file_path_y)

        self.logger.info("Data preprocessing completed")
        return X_train, X_test, y_train, y_test


    def plot_training_curves(self, evals_result, base_dir):

        plt.figure(figsize=(10, 6))
        train_metric = evals_result["train"]["rmse"]
        val_metric = evals_result["eval"]["rmse"]
        plt.plot(train_metric, label="Pérdida en entrenamiento")
        plt.plot(val_metric, label="Pérdida en validación")
        plt.xlabel("Épocas")
        plt.ylabel("Pérdida")
        plt.title("Curva de Entrenamiento")
        plt.legend()
        plt.grid(True)
        plot_path = os.path.join(base_dir, "training_curve.png")
        plt.savefig(plot_path)
        plt.close()

        self.save_training_curve_to_csv(evals_result)



    def plot_prediction_errors(self, model, X_test, y_test, base_dir):

        dtest = xgb.DMatrix(X_test)
        predictions = model.predict(dtest)
        residuals = np.array(y_test) - predictions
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

        super().save_error_histogram_to_csv(residuals)

    def save_training_curve_to_csv(self, evals_result):
        metric = self.config["eval_metric"]

        epochs = list(range(1, len(evals_result["train"][metric]) + 1))
        loss = evals_result["train"][metric]

        if "eval" in evals_result and metric in evals_result["eval"]:
            val_loss = evals_result["eval"][metric]
        else:
            val_loss = [None] * len(epochs)

        df = pd.DataFrame({
            "epoch": epochs,
            "loss": loss,
            "val_loss": val_loss
        })

        curves_dir = os.path.join(self.BASE_DIR, "training_curves")
        os.makedirs(curves_dir, exist_ok=True)
        curves_file_path = os.path.join(curves_dir, "training_curve.csv")
        df.to_csv(curves_file_path, mode="w", header=True, index=False)



