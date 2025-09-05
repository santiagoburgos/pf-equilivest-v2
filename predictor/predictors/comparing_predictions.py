import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from predictors.CNNPredictor import CNNPredictor
from predictors.LSTMPredictor import LSTMPredictor
from predictors.RegressionPredictor import RegressionPredictor
from predictors.XGBoostPredictor import XGBoostPredictor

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


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    correlation = np.corrcoef(y_true, y_pred)[0, 1]
    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R^2": r2,
        "Correlation": correlation,
    }


def load_csv_file(file_path):
    df = pd.read_csv(file_path, header=None)
    min_length = min(len(row) for row in df.values)
    truncated_data = [row[:min_length] for row in df.values]
    return pd.DataFrame(truncated_data)


def sliding_window(data, sequence_length, prediction_length):
    windows = []
    num_columns = data.shape[1]
    for i in range(num_columns - sequence_length - prediction_length + 1):
        input_sequence = data.iloc[:, i : i + sequence_length].values
        prediction_sequence = data.iloc[
            :, i + sequence_length : i + sequence_length + prediction_length
        ].values
        windows.append((input_sequence, prediction_sequence))
    return windows


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate models on multiple CSV files."
    )
    parser.add_argument(
        "--config_file", type=str, required=True, help="Path to the configuration file."
    )
    args = parser.parse_args()

    if not os.path.isfile(args.config_file):
        raise FileNotFoundError(f"Config file not found: {args.config_file}")

    with open(args.config_file, "r") as f:
        config = json.load(f)

    for model_name, model_config in config["compare"].items():
        if model_name == "CNN":
            predictor = CNNPredictor(model_config)
        elif model_name == "LSTM":
            predictor = LSTMPredictor(model_config)
        elif model_name == "XGBoost":
            predictor = XGBoostPredictor(model_config)
        elif model_name == "Regression":
            predictor = RegressionPredictor(model_config)
        elif model_name == "GP":
            pass  # TODO: Implement GP Predictor
        else:
            raise ValueError(f"Unknown model type: {model_name}")

        csv_data = load_csv_file(model_config["csv_file"])
        if csv_data.empty:
            raise ValueError(
                f"No valid CSV files found in {model_config['csv_folder']}."
            )

        sequence_length = model_config["sequence_length"]
        prediction_length = model_config["prediction_length"]

        windows = sliding_window(csv_data, sequence_length, prediction_length)

        metrics_accumulated = {
            "MAE": [],
            "MSE": [],
            "RMSE": [],
            "R^2": [],
            "Correlation": [],
        }

        for i, (input_seq, expected_output) in enumerate(windows):
            predictions = np.array([predictor.predict(row) for row in input_seq])

            for series_index, (expected, prediction) in enumerate(
                zip(expected_output, predictions)
            ):
                metrics = calculate_metrics(expected, prediction)
                print(f"  Métricas: {metrics}")
                print("-" * 50)
                for metric_name, value in metrics.items():
                    metrics_accumulated[metric_name].append(value)
                plt.figure(figsize=(10, 5))
                plt.plot(expected.flatten(), label="Expected", color="blue")
                plt.plot(prediction.flatten(), label="Predicted", color="red")
                plt.title(
                    f"Predicted vs Expected - Window {i} Series {series_index} - RMSE = {metrics['RMSE']:.4f}"
                )
                plt.xlabel("Time Step")
                plt.ylabel("Value")
                plt.legend()
                plt.savefig(
                    f"./images/predictions/prediction_comparison_window_{i}_series_{series_index}.png"
                )
                plt.close()

        metrics_final = {
            metric_name: np.mean(values)
            for metric_name, values in metrics_accumulated.items()
        }
        print(f"MAE promedio final: {metrics_final['MAE']:.4f}")
        print(f"MSE promedio final: {metrics_final['MSE']:.4f}")
        print(f"RMSE promedio final: {metrics_final['RMSE']:.4f}")
        print(f"R² promedio final: {metrics_final['R^2']:.4f}")
        print(f"Correlación promedio final: {metrics_final['Correlation']:.4f}")


if __name__ == "__main__":
    main()
