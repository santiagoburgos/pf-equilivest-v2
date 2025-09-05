import joblib
import numpy as np
from tensorflow.keras.models import load_model

from file_names import file_names

from .base_real_time_predictor import BaseRealTimePredictor


class RealTimePredictorLSTM(BaseRealTimePredictor):
    def load_model_and_scaler(self, config):
        """
        Load the LSTM predictor using a configuration dictionary.
        """
        self.config = config
        self.sequence_length = config["sequence_length"]
        self.prediction_length = config["prediction_length"]
        self.model, self.scaler_X, self.scaler_y = self.load_model_and_scaler()

    def load_model_and_scaler(self):
        model = load_model(f"{self.config['path']}/model.keras")
        scaler_X = joblib.load(f"{self.config['path']}/scaler_X.pkl")
        scaler_y = joblib.load(f"{self.config['path']}/scaler_y.pkl")

        return model, scaler_X, scaler_y

    def make_predictions(self):
        """
        Makes a prediction for a given input sequence.

        Args:
            input_sequence (np.ndarray): Input sequence with shape (sequence_length, ).

        Returns:
            np.ndarray: De-normalized prediction of length prediction_length.
        """
        self.logger.info("Making LSTM predictions")
        try:
            buffer_array = np.array(self.data_buffer).reshape(1, -1)
            self.logger.debug(f"Data buffer reshaped: {buffer_array.shape}")

            buffer_normalized = self.scaler_X.transform(buffer_array)
            self.logger.debug(f"Buffer normalized: {buffer_normalized}")

            X = buffer_normalized.reshape(1, self.sequence_length, 1)
            self.logger.debug(f"Input reshaped for LSTM model: {X.shape}")

            prediction = self.model.predict(X)
            self.logger.info(f"Prediction made: {prediction}")

            prediction_full = np.zeros((1, self.prediction_length))
            prediction_full[:, -self.prediction_length :] = prediction

            predictions_transformed = self.scaler_y.inverse_transform(prediction_full)[
                :, -self.prediction_length :
            ]

            self.predictions.append(predictions_transformed.flatten())
            self.logger.info("Prediction and actual values stored")
            # self.plot_predictions(predictions_transformed)
            # self.logger.info("Results plotted")

        except ValueError as e:
            self.logger.error(f"Error during LSTM prediction: {e}")
            exit(1)
        except Exception as e:
            self.logger.error(f"Unexpected error during prediction: {e}")
            exit(1)
