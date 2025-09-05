import joblib
from tensorflow.keras.models import load_model


class CNNPredictor:
    def __init__(self, config):
        """
        Initializes the CNN predictor using a configuration dictionary.
        """
        self.config = config
        self.sequence_length = config["sequence_length"]
        self.prediction_length = config["prediction_length"]
        self.model, self.scaler_X, self.scaler_y = self.load_model_and_scaler()

    def load_model_and_scaler(self):
        """
        Loads the pre-trained CNN model and associated scalers.
        """
        model = load_model(f"{self.config['path']}/model.keras")
        scaler_X = joblib.load(f"{self.config['path']}/scaler_X.pkl")
        scaler_y = joblib.load(f"{self.config['path']}/scaler_y.pkl")

        return model, scaler_X, scaler_y

    def predict(self, input_sequence):
        """
        Makes a prediction for a given input sequence using the CNN model.

        Args:
            input_sequence (np.ndarray): Input sequence with shape (sequence_length, ).

        Returns:
            np.ndarray: De-normalized prediction of length prediction_length.
        """
        input_sequence = input_sequence.reshape(1, self.sequence_length, 1)

        input_sequence_normalized = self.scaler_X.transform(
            input_sequence.reshape(1, -1)
        )
        input_sequence_normalized = input_sequence_normalized.reshape(
            1, self.sequence_length, 1
        )

        prediction_normalized = self.model.predict(input_sequence_normalized, verbose=0)
        prediction = self.scaler_y.inverse_transform(prediction_normalized).flatten()

        return prediction
