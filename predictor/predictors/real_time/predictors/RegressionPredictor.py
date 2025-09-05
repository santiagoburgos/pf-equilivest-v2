import joblib
import numpy as np


class RegressionPredictor:
    def __init__(self, config):
        """
        Initializes the regression predictor using a configuration dictionary.
        """
        self.config = config
        self.input_length = config["sequence_length"]
        self.prediction_length = config["prediction_length"]
        self.model, self.scaler_X, self.scaler_y = self.load_model_and_scaler()

    def load_model_and_scaler(self):
        """Loads the trained model and scalers."""
        model = joblib.load(f"{self.config['path']}/linear_model.pkl")
        scaler_X = joblib.load(f"{self.config['path']}/scaler_X.pkl")
        scaler_y = joblib.load(f"{self.config['path']}/scaler_y.pkl")
        return model, scaler_X, scaler_y

    def predict(self, input_sequence):
        """
        Makes a prediction for a given input sequence.

        Args:
            input_sequence (np.ndarray): Input sequence with shape (input_length, ).

        Returns:
            np.ndarray: De-normalized prediction of length prediction_length.
        """
        input_sequence = input_sequence.reshape(1, -1)
        input_sequence_normalized = self.scaler_X.transform(input_sequence)
        prediction_normalized = self.model.predict(input_sequence_normalized)
        prediction = self.scaler_y.inverse_transform(prediction_normalized).flatten()
        return prediction
