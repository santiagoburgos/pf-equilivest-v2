import os

import matplotlib.pyplot as plt
import pandas as pd

input_folder = "received_data"
output_folder = "./images/walks_and_falls/"
os.makedirs(output_folder, exist_ok=True)


def plot_csv_data(file_path, file_name):
    df = pd.read_csv(file_path)

    plt.figure(figsize=(10, 5))
    plt.plot(df.index, df["pitch"], label="Pitch", color="red")
    plt.xlabel("Tiempo")
    plt.ylabel("Roll")
    plt.title(f"Roll")
    plt.legend()
    plt.savefig(os.path.join(output_folder, f"{file_name}.png"))
    plt.close()


for file in os.listdir(input_folder):
    if file.endswith(".csv"):
        file_path = os.path.join(input_folder, file)
        file_name = os.path.splitext(file)[0]
        plot_csv_data(file_path, file_name)

print("saved in ./images/walks_and_falls/")
