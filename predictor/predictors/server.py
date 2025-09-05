import argparse
import json
import os
import socket
from collections import deque

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import linregress
from sklearn.metrics import mean_squared_error

from predictors.predictors.LSTMPredictor import LSTMPredictor
from predictors.predictors.XGBoostPredictor import XGBoostPredictor
from sensor_data_handler import SensorDataHandler


def get_predictor(config):
    """Returns the specified predictor in the config file"""
    model_name = config["model"]
    if model_name == "CNN":
        # TODO
        pass
    elif model_name == "LSTM":
        predictor = LSTMPredictor(config)
        pass
    elif model_name == "XGBoost":
        predictor = XGBoostPredictor(config)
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
    threshold_rmse=3.0,
    threshold_slope=0.0,
    threshold_curvature=0.0,
    weight_rmse=0.3,
    weight_slope=0.5,
    weight_curvature=0.2,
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
    parser = argparse.ArgumentParser(
        description="Server for real-time predictor for time series data."
    )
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
    config = config["server"]

    predictor = get_predictor(config)
    data_handler = SensorDataHandler()
    data_buffer = deque(maxlen=config["sequence_length"])
    prediction_buffer = deque(maxlen=config["prediction_length"])

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    output_dir = "./images/server/"
    os.makedirs(output_dir, exist_ok=True)

    # Data for plotting
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()
    ax1.set_xlabel("Índice")
    ax1.set_ylabel("Data", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")
    ax2.set_ylabel("Fall Score", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.set_ylim(0, 1)

    x_data = []
    y_data = []
    y_fall_score = []

    while True:
        data = data_handler.receive_udp(12345)
        # data = data_handler.simulate_data_reception("./columns/simulated.csv")
        fall_score = 0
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

            fall_score = determine_fall(metrics_true, metrics_predicted)
            sock.sendto(str(fall_score).encode(), (config["ip"], config["port"]))

            x_data.append(len(x_data))
            y_data.append(float(data[config["column"]]))
            print(y_data)

            y_fall_score.append(fall_score)
            ax2.plot(x_data, y_fall_score, label="Fall Score", color="red")

            ax1.plot(x_data, y_data, label="Data", color="blue")

            plt.title("Data y Fall Score por iteración")
            plt.tight_layout()

            output_file = os.path.join(output_dir, "fall_score.png")
            plt.savefig(output_file)
            plt.draw()
            plt.pause(0.01)


if __name__ == "__main__":
    main()
