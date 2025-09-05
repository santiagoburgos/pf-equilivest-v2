import argparse
import csv
import glob
import json
import os
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress
from sklearn.metrics import mean_squared_error

from predictors.predictors.CNNPredictor import CNNPredictor
from predictors.predictors.LSTMPredictor import LSTMPredictor
from predictors.predictors.RegressionPredictor import RegressionPredictor
from predictors.predictors.XGBoostPredictor import XGBoostPredictor
from sensor_data_handler import SensorDataHandler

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


def get_predictor(config):
    """Returns the specified predictor in the config file"""
    model_name = config["model"].upper()
    if model_name == "CNN":
        predictor = CNNPredictor(config)
    elif model_name == "LSTM":
        predictor = LSTMPredictor(config)
    elif model_name == "XGBOOST":
        predictor = XGBoostPredictor(config)
    elif model_name == "REGRESSION":
        predictor = RegressionPredictor(config)
    elif model_name == "GP":
        # TODO
        pass
    else:
        raise ValueError(f"Unknown model type: {model_name}")

    return predictor


def compute_rmse(real, pred):
    return np.sqrt(mean_squared_error(real, pred))


def compute_curvature(x, y):
    dx = np.gradient(x)
    dy = np.gradient(y)
    ddx = np.gradient(dx)
    ddy = np.gradient(dy)
    curvature = np.abs(ddx * dy - dx * ddy) / (dx**2 + dy**2) ** 1.5
    return curvature.mean()


def calculate_metrics(true_series, predicted_series):
    metrics_true = {
        "rmse": compute_rmse(true_series, predicted_series),
        "curvature": compute_curvature(np.arange(len(true_series)), true_series),
        "slope": linregress(np.arange(len(true_series)), true_series)[
            0
        ],  # [0] because we only want the slope
    }

    metrics_predicted = {
        "curvature": compute_curvature(
            np.arange(len(predicted_series)), predicted_series
        ),
        "slope": linregress(np.arange(len(predicted_series)), predicted_series)[
            0
        ],  # [0] because we only want the slope
    }

    return metrics_true, metrics_predicted


def determine_fall(
    metrics_true,
    metrics_predicted,
    threshold_rmse=2.0,
    threshold_slope=0.0,
    threshold_curvature=0.0,
    weight_rmse=0.2,
    weight_slope=0.5,
    weight_curvature=0.3,
):
    slope_diff = abs(metrics_true["slope"] - metrics_predicted["slope"])
    curvature_diff = abs(metrics_true["curvature"] - metrics_predicted["curvature"])

    weighted_rmse = (
        (metrics_true["rmse"] / threshold_rmse) * weight_rmse
        if threshold_rmse != 0
        else metrics_true["rmse"] * weight_rmse
    )
    weighted_slope = (
        (slope_diff / threshold_slope) * weight_slope
        if threshold_slope != 0
        else slope_diff * weight_slope
    )
    weighted_curvature = (
        (curvature_diff / threshold_curvature) * weight_curvature
        if threshold_curvature != 0
        else curvature_diff * weight_curvature
    )

    total_score = weighted_rmse + weighted_slope + weighted_curvature
    return total_score if total_score <= 1 else 1


def main():
    parser = argparse.ArgumentParser(description="Predictor for time series data.")
    parser.add_argument(
        "--config_file",
        type=str,
        required=True,
        help="Path to the JSON configuration file.",
    )
    args = parser.parse_args()
    if not os.path.isfile(args.config_file):
        raise FileNotFoundError(f"Config file not found: {args.config_file}")

    with open(args.config_file, "r") as f:
        config = json.load(f)
    config = config["predict_fall"]

    predictor = get_predictor(config)
    data_buffer = deque(maxlen=config["sequence_length"])
    prediction_buffer = deque(maxlen=config["prediction_length"])

    plot_index = 0
    output_dir = "./images/fall_prediction/"
    os.makedirs(output_dir, exist_ok=True)

    csv_files = glob.glob("./columns/validation/*.csv")

    for csv_file in csv_files:
        print(csv_file)
        data_handler = SensorDataHandler()
        data_buffer.clear()
        prediction_buffer.clear()
        fig, ax1 = plt.subplots(figsize=(10, 6))

        ax2 = ax1.twinx()
        x_data = []
        y_data = []
        y_fall_score = []

        while True:
            data = data_handler.simulate_data_reception(csv_file)
            if data is None:
                break
            data_buffer.append(float(data[config["column"]]))
            if len(data_buffer) >= config["sequence_length"]:
                prediction = predictor.predict(np.array(data_buffer))
                prediction_buffer.append(prediction)
            if len(prediction_buffer) >= config["prediction_length"]:
                true_series = list(data_buffer)[-config["prediction_length"] :]
                predicted_series = prediction_buffer[0]

                metrics_true, metrics_predicted = calculate_metrics(
                    true_series, predicted_series
                )
                print(metrics_true)
                print(metrics_predicted)
                fall_score = determine_fall(metrics_true, metrics_predicted)
                print(f"is fall? -> {fall_score}")

                x_data.append(len(x_data))
                y_data.append(float(data[config["column"]]))
                y_fall_score.append(fall_score)

        output_csv_file = os.path.join(output_dir, f"fall_data_{plot_index}.csv")
        with open(output_csv_file, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Índice", "score", "Data"])
            for x, score, data in zip(x_data, y_fall_score, y_data):
                writer.writerow([x, score, data])

        print(f"CSV guardado: {output_csv_file}")

        ax1.plot(x_data, y_data, label="Data", color="blue")
        ax1.set_xlabel("Índice")
        ax1.set_ylabel("Data", color="blue")
        ax1.tick_params(axis="y", labelcolor="blue")

        ax2.plot(x_data, y_fall_score, label="Riesgo de caida", color="red")
        ax2.set_ylabel("Riesgo de caida", color="red")
        ax2.tick_params(axis="y", labelcolor="red")
        ax2.set_ylim(0, 1)

        plt.title("Caminata y Riesgo de Caída")

        plt.tight_layout()

        output_file = os.path.join(output_dir, f"fall_score_{plot_index}.png")
        plt.savefig(output_file)
        plt.close()
        print(f"Plot saved: {output_file}")

        plot_index += 1


if __name__ == "__main__":
    main()
