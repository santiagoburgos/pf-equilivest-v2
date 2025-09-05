import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_squared_error

from predictors.CNNPredictor import CNNPredictor
from predictors.LSTMPredictor import LSTMPredictor
from predictors.XGBoostPredictor import XGBoostPredictor

plt.rcParams.update(
    {
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
    }
)


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics including RMSE, slope, and curvature errors."""
    try:
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)

        slope_true, _, _, _, _ = stats.linregress(np.arange(len(y_true)), y_true)
        slope_pred, _, _, _, _ = stats.linregress(np.arange(len(y_pred)), y_pred)
        slope_error = np.abs(slope_true - slope_pred)

        curvature_true = np.gradient(np.gradient(y_true))
        curvature_pred = np.gradient(np.gradient(y_pred))
        curvature_error = np.mean(np.abs(curvature_true - curvature_pred))

        return {
            "RMSE": rmse,
            "Slope Error": slope_error,
            "Curvature Error": curvature_error,
        }
    except Exception as e:
        print(f"Error calculating metrics: {e}")
        return {
            "RMSE": np.nan,
            "Slope Error": np.nan,
            "Curvature Error": np.nan,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate models and generate RMSE, Slope, and Curvature errors."
    )
    parser.add_argument(
        "--config_file", type=str, required=True, help="Path to the config file."
    )
    args = parser.parse_args()

    if not os.path.isfile(args.config_file):
        raise FileNotFoundError(f"Config file not found: {args.config_file}")

    with open(args.config_file, "r") as f:
        config = json.load(f)

    model_classes = {
        "CNN": CNNPredictor,
        "LSTM": LSTMPredictor,
        "XGBoost": XGBoostPredictor,
    }

    metrics_data = {
        metric: {model: [] for model in model_classes}
        for metric in ["RMSE", "Slope Error", "Curvature Error"]
    }

    for model_name, model_config in config["compare_models"].items():
        predictor_class = model_classes.get(model_name)
        if predictor_class is None:
            print(f"Model {model_name} not recognized. Skipping.")
            continue

        predictor = predictor_class(model_config)
        csv_data = pd.read_csv(model_config["csv_file"], header=None)
        sequence_length = model_config["sequence_length"]
        prediction_length = model_config["prediction_length"]

        num_columns = csv_data.shape[1]
        for i in range(num_columns - sequence_length - prediction_length + 1):
            input_seq = csv_data.iloc[:, i : i + sequence_length].values
            expected_output = csv_data.iloc[
                :, i + sequence_length : i + sequence_length + prediction_length
            ].values

            if input_seq.size == 0 or expected_output.size == 0:
                print(f"Skipping empty sequence at index {i}.")
                continue

            predictions = np.array([predictor.predict(row) for row in input_seq])
            if predictions.size == 0 or np.isnan(predictions).any():
                print(f"Skipping invalid predictions at index {i}.")
                continue

            for expected, prediction in zip(expected_output, predictions):
                metrics = calculate_metrics(expected, prediction)
                for metric, value in metrics.items():
                    if not np.isnan(value):
                        metrics_data[metric][model_name].append(value)

    metrics_names = list(metrics_data.keys())
    os.makedirs("./images/comparing_models_custom", exist_ok=True)
    os.makedirs("./data/comparing_models_custom", exist_ok=True)

    for metric in metrics_names:
        plt.figure(figsize=(6, 6))
        metric_data = [metrics_data[metric][model] for model in model_classes]
        metric_data = [data for data in metric_data if len(data) > 0]
        if not metric_data:
            print(f"No data available for metric {metric}. Skipping.")
            continue

        plt.boxplot(
            metric_data,
            patch_artist=True,
            flierprops=dict(marker=".", color="red", markersize=3),
        )
        plt.title(f"Comparación de {metric}")
        plt.ylabel(f"Valores de {metric}")
        plt.xticks(range(1, len(model_classes) + 1), model_classes.keys())
        plt.tight_layout()

        image_path = f"./images/comparing_models_custom/{metric}_comparison.png"
        plt.savefig(image_path, dpi=300)
        plt.close()

        json_path = f"./data/comparing_models_custom/{metric}_data.json"
        with open(json_path, "w") as json_file:
            json.dump(metrics_data[metric], json_file, indent=4)


if __name__ == "__main__":
    main()
