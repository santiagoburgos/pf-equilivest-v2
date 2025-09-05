import os

import matplotlib.pyplot as plt
import pandas as pd


def plot_time_series(
    csv_path,
    output_folder,
    row_index=None,
    title="Time Series",
    xlabel="Time Step",
    ylabel="Value",
):
    try:
        data = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"Error reading the file: {e}")
        return

    os.makedirs(output_folder, exist_ok=True)

    plt.style.use("default")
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

    def save_plot(series, index):
        plt.figure(figsize=(12, 6))
        plt.plot(series, linewidth=2)
        plt.title(title)
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)
        plt.grid(True, linestyle="--", alpha=0.7)
        plot_path = os.path.join(output_folder, f"time_series_row_{index}.png")
        plt.savefig(plot_path, dpi=300)
        plt.close()
        print(f"Plot saved: {plot_path}")

    if row_index is not None:
        if row_index < 0 or row_index >= len(data):
            print(f"Row index {row_index} is out of bounds. Please choose a valid row.")
            return
        save_plot(data.iloc[row_index], row_index)
    else:
        for i, series in data.iterrows():
            save_plot(series, i)


csv_path = "./columns/roll.csv"
output_folder = "./images/walks/roll"
plot_time_series(
    csv_path, output_folder, title="Roll", xlabel="Serie de tiempo", ylabel="Valor"
)
