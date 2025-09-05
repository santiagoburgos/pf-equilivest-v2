import json
import logging
from abc import abstractmethod
from collections import deque

import matplotlib.pyplot as plt


class BaseRealTimePredictor:
    def __init__(self, config):
        self.logger = self.setup_logger()
        self.logger.info("Initializing BaseRealTimePredictor")

        self.config = config
        self.model, self.scaler_X, self.scaler_y = self.load_model_and_scaler()
        self.sequence_length = self.config["sequence_length"]
        self.prediction_length = self.config["prediction_length"]
        self.data_buffer = deque(maxlen=self.sequence_length)
        self.predictions = []
        self.example_index = 0

        self.logger.info(f"Configuration loaded: {self.config}")
        self.logger.info(f"Sequence length set to: {self.sequence_length}")
        self.logger.info(f"Prediction length set to: {self.prediction_length}")

    def setup_logger(self):
        """
        Set up a logger that can be used by both the base and inherited classes.
        """
        logger = logging.getLogger(self.__class__.__name__)
        logger.setLevel(logging.INFO)
        if not logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(logging.INFO)
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        return logger

    def update_buffer(self, new_data):
        """
        Update the data buffer with new data and trigger prediction when buffer is full.
        """
        self.logger.info("Updating data buffer")
        try:
            self.data_buffer.append(new_data["pitch"])
            self.logger.info(
                f"New data appended to buffer. Buffer size: {len(self.data_buffer)}/{self.sequence_length}"
            )

            if len(self.data_buffer) == self.sequence_length:
                self.logger.info("Buffer is full. Making predictions.")
                self.make_predictions()
        except ValueError as e:
            self.logger.error(f"Error converting data to float: {e}")
        except KeyError as e:
            self.logger.error(f"Missing 'pitch' key in data: {e}")

    @abstractmethod
    def load_model_and_scaler(self):
        raise NotImplementedError("This method should be implemented in subclasses")

    @abstractmethod
    def make_predictions(self):
        """
        To be implemented in subclasses to make predictions based on the buffer.
        """
        raise NotImplementedError("This method should be implemented in subclasses")

    def plot_predictions(self, predictions_transformed):
        """
        Plot the real-time predictions.
        """
        self.logger.info(f"Plotting predictions for example {self.example_index}")
        try:
            plt.figure(figsize=(12, 6))
            plt.plot(
                range(self.prediction_length),
                predictions_transformed.flatten(),
                color="red",
                linestyle="dashed",
                label="Predicted Values",
            )
            plt.title(f"Predicted Values for Example {self.example_index}")
            plt.xlabel("Time Step")
            plt.ylabel("Value")
            plt.legend()
            plt.show()

            self.logger.info(
                f"Prediction plot for example {self.example_index} displayed successfully"
            )
            self.example_index += 1
        except Exception as e:
            self.logger.error(f"Error while plotting predictions: {e}")
