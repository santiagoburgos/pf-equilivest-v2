import os

import matplotlib.pyplot as plt
import pandas as pd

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

csv_path = "./saved_models/LSTM/model_units512_epochs50_seq800_pred400_dim4/training_curves/training_curve.csv"
data = pd.read_csv(csv_path)

plt.figure(figsize=(10, 6))

plt.plot(
    data["epoch"],
    data["loss"],
    label="Pérdida de entrenamiento",
    color="#1f77b4",
    linewidth=2,
)
plt.plot(
    data["epoch"],
    data["val_loss"],
    label="Pérdida de validación",
    color="#ff7f0e",
    linewidth=2,
)

plt.xlabel("Época")
plt.ylabel("Pérdida")
plt.title("Curva de Entrenamiento")

plt.legend()
plt.grid(True, alpha=0.6)

output_dir = "./images/training/"
os.makedirs(output_dir, exist_ok=True)
graph_path = os.path.join(output_dir, "training_curve.png")
plt.savefig(graph_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Gráfico guardado en {graph_path}")
