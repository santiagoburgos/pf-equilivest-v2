import pandas as pd
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
import numpy as np

data = pd.read_csv('./columns/pitch.csv')

nueva_serie_de_tiempo = data.iloc[0][:-1]

data = data.drop(0)

X = data.iloc[:, :-1]  
y = data.iloc[:, -1]   

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb_model = XGBRegressor(n_estimators=100, random_state=42)
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
print("Error cuadrático medio:", mse)

prediccion = xgb_model.predict(nueva_serie_de_tiempo.values.reshape(1, -1))
print("Predicción para la nueva serie de tiempo:", prediccion)
