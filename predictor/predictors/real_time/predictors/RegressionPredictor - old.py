import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 24,
        "axes.labelsize": 20,
        "axes.titlesize": 26,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 16,
    }
)


def create_sequences(data, input_length=200, prediction_length=50):
    X, y = [], []
    for i in range(len(data) - input_length - prediction_length + 1):
        X.append(data[i : i + input_length])
        y.append(data[i + input_length : i + input_length + prediction_length])
    return np.array(X), np.array(y)


model_path = "./saved_models/Regression/linear_model.pkl"
scaler_X_path = "./saved_models/Regression/scaler_X.pkl"
scaler_y_path = "./saved_models/Regression/scaler_y.pkl"
metrics_csv_path = "./metrics/regression_metrics.csv"
output_dir = "./images/regression/"

model = joblib.load(model_path)
scaler_X = joblib.load(scaler_X_path)
scaler_y = joblib.load(scaler_y_path)

data = pd.read_csv("./columns/validation_roll.csv", header=None)
walks = data.values

input_length = 200
prediction_length = 50

X, y = [], []
for walk in walks:
    X_walk, y_walk = create_sequences(walk, input_length, prediction_length)
    X.append(X_walk)
    y.append(y_walk)

X = np.concatenate(X, axis=0)
y = np.concatenate(y, axis=0)

if np.any(np.isnan(X)):
    X = X[~np.isnan(X).any(axis=1)]
if np.any(np.isnan(y)):
    y = y[~np.isnan(y).any(axis=1)]

X_scaled = scaler_X.transform(X)
y_scaled = scaler_y.transform(y.reshape(-1, prediction_length))

y_pred_scaled = model.predict(X_scaled)
y_pred = scaler_y.inverse_transform(y_pred_scaled)
y_real = scaler_y.inverse_transform(y_scaled)

rmse_values = [
    np.sqrt(mean_squared_error(y_real[:, i], y_pred[:, i]))
    for i in range(y_real.shape[1])
]
r2_values = [r2_score(y_real[:, i], y_pred[:, i]) for i in range(y_real.shape[1])]

os.makedirs(os.path.dirname(metrics_csv_path), exist_ok=True)
pd.DataFrame({"RMSE": rmse_values, "R2": r2_values}).to_csv(
    metrics_csv_path, index=False
)
print(f"Metrics saved to {metrics_csv_path}")

os.makedirs(output_dir, exist_ok=True)

plt.figure(figsize=(12, 6))


plt.subplot(1, 2, 1)
plt.boxplot(rmse_values, patch_artist=True)
plt.ylabel("RMSE")
plt.title("RMSE")

plt.subplot(1, 2, 2)
plt.boxplot(r2_values, patch_artist=True)
plt.ylabel("R²")
plt.title("R²")

graph_path = os.path.join(output_dir, "regression_metrics_boxplots.png")
plt.tight_layout()
plt.savefig(graph_path)
plt.close()
print(f"Graph saved to {graph_path}")
