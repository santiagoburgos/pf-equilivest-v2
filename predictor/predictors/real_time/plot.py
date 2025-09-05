import os
import time

import matplotlib.pyplot as plt
import pandas as pd


def plot(fall_score_filename, interval=0.01):
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax2 = ax1.twinx()

    ax1.set_xlabel("Índice")
    ax1.set_ylabel("Data", color="blue")
    ax1.tick_params(axis="y", labelcolor="blue")

    ax2.set_ylabel("Fall Score", color="red")
    ax2.tick_params(axis="y", labelcolor="red")
    ax2.set_ylim(0, 1)

    x_data = []
    y_data = []
    y_fall_score = []

    while True:
        try:
            df = pd.read_csv(fall_score_filename)

            x_data = list(df.index)
            y_data = df["y_data"].tolist()
            y_fall_score = df["fall_score"].tolist()
            ax1.clear()
            ax2.clear()
            ax1.set_xlabel("Índice")
            ax1.set_ylabel("Data", color="blue")
            ax1.tick_params(axis="y", labelcolor="blue")

            ax2.set_ylabel("Fall Score", color="red")
            ax2.tick_params(axis="y", labelcolor="red")
            ax2.set_ylim(0, 1)

            ax1.plot(x_data, y_data, label="Data", color="blue")
            ax2.plot(x_data, y_fall_score, label="Fall Score", color="red")

            plt.title("Data y Fall Score por iteración")
            plt.tight_layout()
            plt.legend()
            output_file = os.path.join(
                os.path.dirname(fall_score_filename), "fall_score.png"
            )
            plt.savefig(output_file)

            plt.show()
        except Exception as e:
            print(f"Error al leer el archivo: {e}")


plot("./fall_score_data/fall_score_250223175405.csv")
