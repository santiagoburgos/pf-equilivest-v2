import subprocess

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler


def create_sequences(data, input_length=800, prediction_length=400):
    X, y = [], []
    for i in range(len(data) - input_length - prediction_length + 1):
        X.append(data[i : i + input_length])
        y.append(data[i + input_length : i + input_length + prediction_length])
    return np.array(X), np.array(y)


data = pd.read_csv("./columns/roll.csv", header=None)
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

scaler_X = StandardScaler()
scaler_y = StandardScaler()

if np.any(np.isnan(X)):
    X = X[~np.isnan(X).any(axis=1)]
if np.any(np.isnan(y)):
    y = y[~np.isnan(y).any(axis=1)]

X_scaled = scaler_X.fit_transform(X)
y_scaled = scaler_y.fit_transform(y.reshape(-1, prediction_length))

joblib.dump(scaler_X, "./saved_models/Regression/scaler_X.pkl")
joblib.dump(scaler_y, "./saved_models/Regression/scaler_y.pkl")

split_ratio = 0.8
split_index = int(len(X_scaled) * split_ratio)
X_train, X_test = X_scaled[:split_index], X_scaled[split_index:]
y_train, y_test = y_scaled[:split_index], y_scaled[split_index:]

model = MultiOutputRegressor(LinearRegression())

model.fit(X_train, y_train)
joblib.dump(model, "./saved_models/Regression/linear_model.pkl", compress=3)

print(f"Model saved in ./saved_models/Regression/.")


LINEAR_MODEL_BIN = "./saved_models/Regression/linear_model.bin"
SCALER_X_BIN = "./saved_models/Regression/scaler_X.bin"
SCALER_Y_BIN = "./saved_models/Regression/scaler_y.bin"

LINEAR_MODEL_H = "./saved_models/Regression/linear_model.h"
SCALER_X_H = "./saved_models/Regression/scaler_X.h"
SCALER_Y_H = "./saved_models/Regression/scaler_y.h"

model = joblib.load("./saved_models/Regression/linear_model.pkl")
scaler_X = joblib.load("./saved_models/Regression/scaler_X.pkl")
scaler_y = joblib.load("./saved_models/Regression/scaler_y.pkl")


def save_as_binary(obj, filename):
    with open(filename, "wb") as f:
        joblib.dump(obj, f)


save_as_binary(model, LINEAR_MODEL_BIN)
save_as_binary(scaler_X, SCALER_X_BIN)
save_as_binary(scaler_y, SCALER_Y_BIN)


def convert_to_header(binary_file, header_file):
    command = f"xxd -i {binary_file} > {header_file}"
    subprocess.run(command, shell=True, check=True)


convert_to_header(LINEAR_MODEL_BIN, LINEAR_MODEL_H)
convert_to_header(SCALER_X_BIN, SCALER_X_H)
convert_to_header(SCALER_Y_BIN, SCALER_Y_H)

DECIMALS = 4
header_content = (
    f"#ifndef LINEAR_MODEL_H\n#define LINEAR_MODEL_H\n#include <Arduino.h>\n"
    f"const float mean_X[]={{"
    + ",".join(f"{x:.{DECIMALS}f}" for x in np.round(scaler_X.mean_, DECIMALS))
    + "};\nconst float scale_X[]={"
    + ",".join(f"{x:.{DECIMALS}f}" for x in np.round(scaler_X.scale_, DECIMALS))
    + "};\nconst float mean_y[]={"
    + ",".join(f"{y:.{DECIMALS}f}" for y in np.round(scaler_y.mean_, DECIMALS))
    + "};\nconst float scale_y[]={"
    + ",".join(f"{y:.{DECIMALS}f}" for y in np.round(scaler_y.scale_, DECIMALS))
    + "};\n"
)

for i, estimator in enumerate(model.estimators_):
    header_content += f"const float coefficients_{i+1}[]={{"
    header_content += ",".join(
        f"{x:.{DECIMALS}f}" for x in np.round(estimator.coef_.flatten(), DECIMALS)
    )
    header_content += "};\n"
    header_content += f"const float intercept_{i+1}={np.round(estimator.intercept_, DECIMALS):.{DECIMALS}f};\n"

header_content += "#endif\n"

with open("./saved_models/Regression/linear_model_final.h", "w") as header_file:
    header_file.write(header_content)

print("Header file generated successfully: linear_model_final.h")
