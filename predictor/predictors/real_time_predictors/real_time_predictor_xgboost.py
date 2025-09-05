import joblib
import numpy as np
import xgboost as xgb

from .base_real_time_predictor import BaseRealTimePredictor


class RealTimePredictorXGBoost(BaseRealTimePredictor):
    def load_model_and_scaler(self):
        model = xgb.Booster()
        model.load_model(f"{self.config['path']}/model.json")
        scaler_X = joblib.load(f"{self.config['path']}/scaler_X.pkl")
        scaler_y = joblib.load(f"{self.config['path']}/scaler_y.pkl")

        return model, scaler_X, scaler_y

    def make_predictions(self):
        try:
            buffer_array = np.array(self.data_buffer).reshape(1, -1)
            buffer_normalized = self.scaler_X.transform(buffer_array)

            dmatrix = xgb.DMatrix(buffer_normalized)
            prediction = self.model.predict(dmatrix)
            prediction_full = np.zeros((1, self.prediction_length))

            prediction_full[:, -self.prediction_length :] = prediction

            predictions_transformed = self.scaler_y.inverse_transform(prediction_full)[
                :, -self.prediction_length :
            ]

            self.predictions.append(predictions_transformed.flatten())
            self.plot_predictions(predictions_transformed)

        except ValueError as e:
            print(f"Error during XGBoost prediction: {e}")
