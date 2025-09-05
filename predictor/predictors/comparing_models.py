import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from predictors.CNNPredictor import CNNPredictor
from predictors.LSTMPredictor import LSTMPredictor
from predictors.XGBoostPredictor import XGBoostPredictor


def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics."""
    try:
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
    except Exception as e:
        print(f"Error calculating metrics: {e}")
        return {
            "MAE": np.nan,
            "MSE": np.nan,
            "RMSE": np.nan,
            "R^2": np.nan,
            "Correlation": np.nan,
        }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate models and generate metrics plots."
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
        metric: {model: [] for model in model_classes.keys()}
        for metric in ["MAE", "MSE", "RMSE", "R^2", "Correlation"]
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

    data_dir = "./data/metric_comparison"
    os.makedirs(data_dir, exist_ok=True)
    json_path = os.path.join(data_dir, "metrics.json")
    csv_path = os.path.join(data_dir, "metrics.csv")

    with open(json_path, "w") as f:
        json.dump(metrics_data, f, indent=4)

    df_metrics = pd.DataFrame.from_dict(
        {
            (metric, model): values
            for metric, models in metrics_data.items()
            for model, values in models.items()
        },
        orient="index",
    ).transpose()
    df_metrics.to_csv(csv_path, index=False)

    print(f"Metrics saved to {json_path} and {csv_path}")

    images_dir = "./images/comparing_models"
    os.makedirs(images_dir, exist_ok=True)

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

    for metric in metrics_data.keys():
        metric_data = [metrics_data[metric][model] for model in model_classes.keys()]
        metric_data = [data for data in metric_data if len(data) > 0]
        if not metric_data:
            print(f"No data available for metric {metric}. Skipping.")
            continue

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.boxplot(
            metric_data,
            patch_artist=True,
            flierprops=dict(marker=".", color="red", markersize=3),
        )
        ax.set_title(f"Comparación de {metric}")
        ax.set_ylabel(f"Valores de {metric}")
        ax.set_xticks(range(1, len(model_classes.keys()) + 1))
        ax.set_xticklabels(model_classes.keys())
        plt.tight_layout()

        file_path = os.path.join(images_dir, f"{metric}.png")
        plt.savefig(file_path, bbox_inches="tight", dpi=300)
        plt.close()

        print(f"Saved {file_path}")


if __name__ == "__main__":
    main()
