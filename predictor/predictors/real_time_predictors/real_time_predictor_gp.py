import joblib
import numpy as np
from base_real_time_predictor import BaseRealTimePredictor
from sklearn.gaussian_process import GaussianProcessRegressor

from file_names import file_names


class RealTimePredictorGP(BaseRealTimePredictor):
    def load_model_and_scaler(self):
        """
        Load the Gaussian Process model and the scalers for X and y.
        """
        model = joblib.load(file_names["MODEL_GP"])
        scaler_X = joblib.load(file_names["SCALER_X_GP"])
        scaler_y = joblib.load(file_names["SCALER_Y_GP"])

        return model, scaler_X, scaler_y

    def make_predictions(self):
        """
        Make predictions using the Gaussian Process model based on the data buffer.
        """
        try:
            buffer_array = np.array(self.data_buffer).reshape(1, -1)

            buffer_normalized = self.scaler_X.transform(buffer_array)

            prediction, std_dev = self.model.predict(buffer_normalized, return_std=True)

            prediction_full = np.zeros((1, self.prediction_length))
            prediction_full[:, -self.prediction_length :] = prediction

            predictions_transformed = self.scaler_y.inverse_transform(prediction_full)[
                :, -self.prediction_length :
            ]

            # Store and plot the predictions
            self.predictions.append(predictions_transformed.flatten())
            self.plot_predictions(predictions_transformed)

        except ValueError as e:
            print(f"Error during GP prediction: {e}")
