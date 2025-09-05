import argparse
import os

from real_time_predictor_cnn import RealTimePredictorCNN
from real_time_predictor_lstm import RealTimePredictorLSTM
from real_time_predictor_xgboost import RealTimePredictorXGBoost

from sensor_data_handler import SensorDataHandler


def main():
    parser = argparse.ArgumentParser(
        description="Real-time predictor for time series data."
    )
    parser.add_argument(
        "--config_file",
        type=str,
        required=True,
        help="Path to the JSON configuration file.",
    )
    parser.add_argument(
        "--predictor",
        type=str,
        choices=["CNN", "LSTM", "XGBoost"],
        required=True,
        help="Specify which real-time predictor to use: CNN, LSTM, or XGBoost.",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["csv", "udp", "serial"],
        required=True,
        help="Specify the data source: 'csv', 'udp', or 'serial'.",
    )
    parser.add_argument(
        "--csv_file",
        type=str,
        help="Specify the csv file to simulate the data reception.",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.config_file):
        raise FileNotFoundError(f"Configuration file not found: {args.config_file}")

    match args.predictor:
        case "CNN":
            predictor = RealTimePredictorCNN(args.config_file)
        case "LSTM":
            predictor = RealTimePredictorLSTM(args.config_file)
        case "XGBoost":
            predictor = RealTimePredictorXGBoost(args.config_file)
        case _:
            raise ValueError("Invalid predictor specified.")

    data_handler = SensorDataHandler()

    match args.source:
        case "csv":
            if not args.csv_file or not os.path.isfile(args.csv_file):
                raise FileNotFoundError(f"CSV file not found: {args.csv_file}")
            while True:
                data = data_handler.simulate_data_reception(args.csv_file)
                predictor.update_buffer(data)
        case "udp":
            if not args.port:
                raise ValueError("Please provide a UDP port number.")
            while True:
                data = data_handler.receive_udp(args.port)
                predictor.update_buffer(data)
        case "serial":
            if not args.com_port:
                raise ValueError(
                    "Please provide a serial port (e.g., 'COM3' or '/dev/ttyUSB0')."
                )
            while True:
                data = data_handler.receive_serial(args.com_port)
                predictor.update_buffer(data)

        case _:
            raise ValueError("Invalid source specified.")


if __name__ == "__main__":
    main()
