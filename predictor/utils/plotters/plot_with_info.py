import matplotlib.pyplot as plt
import pandas as pd


def plot_time_series_from_csv(
    csv_path,
    row_index,
    start=None,
    end=None,
    values_for_vertical_lines=None,
    title="Time Series Plot",
    xlabel="Serie de tiempo",
    ylabel="Valor",
    output_path="./images/step.jpg",
):
    try:
        data = pd.read_csv(csv_path, header=None)
    except Exception as e:
        print(f"Error reading the file: {e}")
        return

    if row_index < 0 or row_index >= len(data):
        print(f"Row index {row_index} is out of bounds. Please choose a valid row.")
        return

    time_series = data.iloc[row_index]
    data_to_plot = time_series[start:end]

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

    plt.figure(figsize=(12, 6))
    plt.plot(data_to_plot, linewidth=2)

    if values_for_vertical_lines is not None:
        for value in values_for_vertical_lines:
            if value < len(data_to_plot):
                plt.axvline(x=value, linestyle="--", color="red", alpha=0.7)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Plot saved: {output_path}")


if __name__ == "__main__":
    csv_path = "./columns/validation_roll.csv"
    output_path = "./images/step.jpg"

    plot_time_series_from_csv(
        csv_path,
        row_index=2,
        start=0,
        end=1400,
        values_for_vertical_lines=[184, 560, 930, 1295],
        title="Caminata con marchas de inicio y fin de paso",
        xlabel="Tiempo",
        ylabel="Amplitud",
        output_path=output_path,
    )
