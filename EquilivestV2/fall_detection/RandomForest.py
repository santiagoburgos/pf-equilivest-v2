import argparse
import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

def train_random_forest(data_folder, n_estimators=100, n_splits=5):
    for file_name in ['pitch', 'roll']:
        file_path = f"{data_folder}/{file_name}.csv"

        df = pd.read_csv(file_path)
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for fold, (train_index, test_index) in enumerate(kf.split(X, y), 1):
            X_train, X_test = X.iloc[train_index], X.iloc[test_index]
            y_train, y_test = y.iloc[train_index], y.iloc[test_index]

            model = RandomForestRegressor(n_estimators=n_estimators, random_state=42)
            model.fit(X_train, y_train)

            predictions = model.predict(X_test)

            mse = mean_squared_error(y_test, predictions)
            print(f'Fold {fold} - Mean Squared Error:', mse)

            plt.figure(figsize=(10, 6))
            plt.plot(y_test, label='Actual')
            plt.plot(predictions, label='Predicted')
            plt.xlabel('Índice de la Muestra')
            plt.ylabel('Valor Original')
            plt.title(f'Comparación entre Valores Originales y Predicciones - Fold {fold}')
            plt.legend()
            plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Entrenamiento de un modelo de Random Forest para múltiples archivos CSV.')
    parser.add_argument('--n_estimators', type=int, default=100, help='Número de estimadores en el Random Forest.')
    parser.add_argument('--data_folder', type=str, default='columns', help='Ubicación de la carpeta que contiene los archivos CSV.')

    args = parser.parse_args()
    train_random_forest(args.data_folder, args.n_estimators)
