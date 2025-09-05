import joblib
import numpy as np
from tensorflow.keras.models import load_model

from file_names import file_names

from .base_real_time_predictor import BaseRealTimePredictor


class RealTimePredictorCNN(BaseRealTimePredictor):
    def load_model_and_scaler(self):
        self.logger.info("Loading CNN model and scalers")
        try:
            model = load_model(file_names["MODEL_CNN"])
            scaler_X = joblib.load(file_names["SCALER_X_CNN"])
            scaler_y = joblib.load(file_names["SCALER_Y_CNN"])

            self.logger.info("CNN model and scalers loaded successfully")
            return model, scaler_X, scaler_y
        except Exception as e:
            self.logger.error(f"Error loading CNN model or scalers: {e}")
            raise

    def make_predictions(self):
        self.logger.info("Making CNN predictions")
        try:
            buffer_array = np.array(self.data_buffer).reshape(1, -1)
            self.logger.debug(f"Data buffer reshaped: {buffer_array.shape}")

            buffer_normalized = self.scaler_X.transform(buffer_array)
            self.logger.debug(f"Buffer normalized: {buffer_normalized}")

            X = buffer_normalized.reshape(1, self.sequence_length, 1)
            self.logger.debug(f"Input reshaped for CNN model: {X.shape}")

            prediction = self.model.predict(X)
            self.logger.info(f"Prediction made: {prediction}")

            prediction_full = np.zeros((1, self.prediction_length))
            prediction_full[:, -self.prediction_length :] = prediction

            predictions_transformed = self.scaler_y.inverse_transform(prediction_full)[
                :, -self.prediction_length :
            ]

            self.predictions.append(predictions_transformed.flatten())
            self.logger.info("Predictions stored successfully")

            self.plot_predictions(predictions_transformed)
            self.logger.info("Prediction results plotted")

        except ValueError as e:
            self.logger.error(f"Error during CNN prediction: {e}")
        except Exception as e:
            self.logger.error(f"Unexpected error during CNN prediction: {e}")
