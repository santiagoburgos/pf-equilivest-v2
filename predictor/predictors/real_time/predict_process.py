import csv
import socket
from collections import deque

import numpy as np

import utils
from predictors.real_time.predictors.LSTMPredictor import LSTMPredictor
from predictors.real_time.predictors.XGBoostPredictor import XGBoostPredictor


def calculate_metrics(true_series, predicted_series):
    metrics_true = {
        "rmse": utils.compute_rmse(true_series, predicted_series),
        "curvature": utils.compute_curvature(np.arange(len(true_series)), true_series),
        "slope": utils.compute_slope(true_series),
    }

    metrics_predicted = {
        "curvature": utils.compute_curvature(
            np.arange(len(predicted_series)), predicted_series
        ),
        "slope": utils.compute_slope(predicted_series),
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


def predict(received_filename, fall_score_filename, config, waiting_data_event):
    data_buffer = deque(maxlen=config["sequence_length"])
    # data_buffer.extend(np.zeros(config["sequence_length"]))
    prediction_buffer = deque(maxlen=config["prediction_length"])

    predictor = get_predictor(config)
    # sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    with open(fall_score_filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["y_data", "fall_score"])
        print(f"Opening CSV file: {received_filename}")
        with open(received_filename, "r") as data_file:
            csv_reader = csv.DictReader(data_file)
            count = 0
            while True:
                row = next(csv_reader, None)
                if row:
                    data = {key: value for key, value in row.items()}
                    count += 1

                else:
                    waiting_data_event.wait()
                    waiting_data_event.clear()
                    data_file.seek(0, 1)

                fall_score = 0
                if data is None:
                    break
                data_buffer.append(float(data[config["column"]]))
                if len(data_buffer) >= config["sequence_length"] and count % 20 == 0:
                    prediction = predictor.predict(np.array(data_buffer))
                    prediction_buffer.append(prediction)
                if len(prediction_buffer) >= config["prediction_length"]:
                    true_series = list(data_buffer)[-config["prediction_length"] :]
                    predicted_series = prediction_buffer[0]

                    metrics_true, metrics_predicted = calculate_metrics(
                        true_series, predicted_series
                    )

                    fall_score = determine_fall(metrics_true, metrics_predicted)
                    # sock.sendto(
                    #     str(fall_score).encode(), (config["ip"], config["port"])
                    # )
                    y_data = data[config["column"]]
                    print(f"{y_data}: {fall_score}\n", flush=True)
                    writer.writerow([y_data, fall_score])
