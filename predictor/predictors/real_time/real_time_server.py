import argparse
import json
import multiprocessing
import os
import socket
import time
from datetime import datetime

import matplotlib.pyplot as plt

import predictors.real_time.plot_process as plot_process_module
import predictors.real_time.predict_process as predict_process_module
import predictors.real_time.receive_process as receive_process_module
import predictors.real_time.utils as utils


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

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # Create CSV file to save the received data from IMU
    now = datetime.now()
    timestamp = now.strftime("%y%m%d%H%M%S")
    received_filename = f"received_data/sensor_data_{timestamp}.csv"
    fall_score_filename = f"fall_score_data/fall_score_{timestamp}.csv"
    os.makedirs(os.path.dirname(received_filename), exist_ok=True)
    os.makedirs(os.path.dirname(fall_score_filename), exist_ok=True)

    print("Creating receive_process")
    waiting_data_event = multiprocessing.Event()
    receive_process = multiprocessing.Process(
        target=receive_process_module.receive_udp,
        args=(received_filename, waiting_data_event),
    )
    print("Creating predict_process")
    predict_process = multiprocessing.Process(
        target=predict_process_module.predict,
        args=(received_filename, fall_score_filename, config, waiting_data_event),
    )
    # print("Creating plot_process")
    # plot_process = multiprocessing.Process(
    #     target=plot_process_module.plot, args=(fall_score_filename,)
    # )

    receive_process.start()
    print("receive process started")
    # time.sleep(3)
    predict_process.start()
    # plot_process.start()

    # for proc in [receive_process, predict_process, plot_process]:
    for proc in [receive_process, predict_process]:
        proc.join()


if __name__ == "__main__":
    main()
