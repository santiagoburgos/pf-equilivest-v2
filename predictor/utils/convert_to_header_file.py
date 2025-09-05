import subprocess

import joblib
import numpy as np

DECIMALS = 4

model = joblib.load("./saved_models/Regression/linear_model.pkl")
scaler_X = joblib.load("./saved_models/Regression/scaler_X.pkl")
scaler_y = joblib.load("./saved_models/Regression/scaler_y.pkl")


def save_as_binary(obj, filename):
    with open(filename, "wb") as f:
        joblib.dump(obj, f)


save_as_binary(model, "linear_model.bin")
save_as_binary(scaler_X, "scaler_X.bin")
save_as_binary(scaler_y, "scaler_y.bin")


def convert_to_header(binary_file, header_file):
    command = f"xxd -i {binary_file} > {header_file}"
    subprocess.run(command, shell=True, check=True)


convert_to_header("linear_model.bin", "linear_model.h")
convert_to_header("scaler_X.bin", "scaler_X.h")
convert_to_header("scaler_y.bin", "scaler_y.h")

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

with open("linear_model_final.h", "w") as header_file:
    header_file.write(header_content)

print("Header file generated successfully: linear_model_final.h")
