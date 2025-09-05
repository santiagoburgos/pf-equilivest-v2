import argparse
import os
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import KFold
import matplotlib.pyplot as plt

def train_rnn(data_folder, epochs, n_splits=5):
    for file_name in ['pitch', 'roll']:
        file_path = f"{data_folder}/{file_name}.csv"

        df = pd.read_csv(file_path)
        X = df.iloc[:, :-1].values.reshape(-1, df.shape[1] - 1, 1)
        y = df.iloc[:, -1].values

        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for fold, (train_index, test_index) in enumerate(kf.split(X, y), 1):
            X_train, X_test = X[train_index], X[test_index]
            y_train, y_test = y[train_index], y[test_index]

            model = tf.keras.Sequential([
                tf.keras.layers.SimpleRNN(units=64, input_shape=(X_train.shape[1], 1)),
                tf.keras.layers.Dense(units=1)
            ])

            model.compile(optimizer='adam', loss='mean_squared_error')

            model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_test, y_test), verbose=0)

            mse = model.evaluate(X_test, y_test)
            print(f'Fold {fold} - Mean Squared Error:', mse)

            predictions = model.predict(X_test)

            plt.figure(figsize=(10, 6))
            plt.plot(y_test, label='Valores Originales')
            plt.plot(predictions.flatten(), label='Predicciones')
            plt.xlabel('Índice de la Muestra')
            plt.ylabel('Valor Original')
            plt.title(f'Comparación entre Valores Originales y Predicciones - Fold {fold}')
            plt.legend()
            plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Entrenamiento de una Red Neuronal Recurrente (RNN) para múltiples archivos CSV.')
    parser.add_argument('--epochs', type=int, default=200, help='Número de épocas para entrenar el modelo.')
    parser.add_argument('--data_folder', type=str, default='columns', help='Ubicación de la carpeta que contiene los archivos CSV.')

    args = parser.parse_args()
    train_rnn(args.data_folder, args.epochs)
