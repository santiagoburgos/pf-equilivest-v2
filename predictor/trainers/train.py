import argparse
import json
import os

from trainer_CNN import Conv1DTrainer
from trainer_LSTM import LSTMTrainer
from trainer_XGBoost import XGBoostTrainer

from trainers.trainer_GP import GaussianProcessTrainer


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate models for time series data."
    )

    parser.add_argument(
        "--config_file",
        type=str,
        required=True,
        help="Path to the JSON configuration file.",
    )

    parser.add_argument(
        "--trainer",
        type=str,
        required=True,
        choices=["XGBoost", "LSTM", "CNN", "GP"],
        help="Specify the trainer type to use: XGBoost, LSTM, CNN, or GP.",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.config_file):
        raise FileNotFoundError(f"Configuration file not found: {args.config_file}")

    with open(args.config_file, "r") as f:
        config = json.load(f)

    if args.trainer not in config:
        raise ValueError(f"No configuration found for trainer type: {args.trainer}")

    model_configs = config[args.trainer]

    for i, model_config in model_configs.items():

        match args.trainer:
            case "XGBoost":
                trainer = XGBoostTrainer(model_config)
            case "LSTM":
                trainer = LSTMTrainer(model_config)
            case "CNN":
                trainer = Conv1DTrainer(model_config)
            case "GP":
                trainer = GaussianProcessTrainer(model_config)
            case _:
                raise ValueError(f"Unknown trainer type: {args.trainer}")

        trainer.train_and_save_model()


if __name__ == "__main__":
    main()
