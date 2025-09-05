import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, ExpSineSquared
from sklearn.metrics import mean_squared_error

data = pd.read_csv('./columns/pitch.csv')

nueva_serie_de_tiempo = data.iloc[0][:-1]

data = data.drop(0)

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

kernels = [
    ('RBF', 1.0 * RBF(length_scale=1.0)),
    ('Matern', 1.0 * Matern(length_scale=1.0)),
    ('RationalQuadratic', 1.0 * RationalQuadratic(length_scale=1.0, alpha=0.1)),
    # ('ExpSineSquared', 1.0 * ExpSineSquared(length_scale=1.0, periodicity=1.0)),      #TODO: Is not working, check the model parameters
]

for kernel_name, kernel in kernels:
    gp_model = GaussianProcessRegressor(kernel=kernel, random_state=42)

    gp_model.fit(X_train, y_train)

    y_pred, sigma = gp_model.predict(X_test, return_std=True)

    mse = mean_squared_error(y_test, y_pred)
    print(f"Kernel: {kernel_name}, Error cuadrático medio: {mse}")

    prediccion, sigma = gp_model.predict(nueva_serie_de_tiempo.values.reshape(1, -1), return_std=True)
    print(f"Predicción para la nueva serie de tiempo usando {kernel_name}:", prediccion)
