import argparse
import os
import numpy as np
import pandas as pd
from pmdarima import auto_arima
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def train_auto_arima(data_folder):
    for file_name in ['pitch', 'roll']:
        file_path = f"{data_folder}/{file_name}.csv"

        df = pd.read_csv(file_path, header=None)  

        for i, row in df.iterrows():
            y = row.values

            model = auto_arima(y, start_p=2, start_q=2, max_p=10, max_q=10, m=30, start_P=1, seasonal=True,
                                d=0, D=1, trace=True, error_action='ignore', suppress_warnings=True)

            model.fit(y)

            forecast = model.predict(n_periods=len(y))
            forecast = pd.DataFrame(forecast, index=np.arange(len(y)), columns=['Prediction'])

            plt.figure(figsize=(10, 6))
            plt.plot(y, label='Actual')
            plt.plot(forecast, label='Prediction')
            plt.xlabel('Índice de la Muestra')
            plt.ylabel('Valor Original')
            plt.title(f'Comparación entre Valores Originales y Predicciones para Serie {i+1} en {file_name}')
            plt.legend()
            plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Entrenamiento de un modelo Auto-ARIMA para predecir valores en timeseries.')
    parser.add_argument('--data_folder', type=str, default='columns', help='Ubicación de la carpeta que contiene los archivos CSV.')

    args = parser.parse_args()
    train_auto_arima(args.data_folder)
