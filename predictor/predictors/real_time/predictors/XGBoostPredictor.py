import joblib
import xgboost as xgb


class XGBoostPredictor:
    def __init__(self, config):
        """
        Initializes the XGBoost predictor using a configuration dictionary.
        """
        self.config = config
        self.sequence_length = config["sequence_length"]
        self.prediction_length = config["prediction_length"]
        self.model, self.scaler_X, self.scaler_y = self.load_model_and_scaler()

    def load_model_and_scaler(self):
        model = xgb.Booster()
        model.load_model(f"{self.config['path']}/model.json")
        scaler_X = joblib.load(f"{self.config['path']}/scaler_X.pkl")
        scaler_y = joblib.load(f"{self.config['path']}/scaler_y.pkl")

        return model, scaler_X, scaler_y

    def predict(self, input_sequence):
        """
        Makes a prediction for a given input sequence.

        Args:
            input_sequence (np.ndarray): Input sequence with shape (sequence_length, ).

        Returns:
            np.ndarray: De-normalized prediction of length prediction_length.
        """

        input_sequence = input_sequence.reshape(1, -1)
        if input_sequence.shape[1] != self.sequence_length:
            raise ValueError(f"Input sequence must have length {self.sequence_length}")

        input_sequence_normalized = self.scaler_X.transform(input_sequence)

        dmatrix = xgb.DMatrix(input_sequence_normalized)
        prediction_normalized = self.model.predict(dmatrix)

        if prediction_normalized.ndim == 1:
            prediction_normalized = prediction_normalized.reshape(-1, 1)

        try:
            prediction = self.scaler_y.inverse_transform(prediction_normalized)
        except ValueError as e:
            print(f"Error during inverse transform: {e}")
            raise

        return prediction.flatten()
