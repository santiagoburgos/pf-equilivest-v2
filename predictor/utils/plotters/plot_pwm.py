import os

import matplotlib.pyplot as plt
import numpy as np

os.makedirs("./images/pwm_signals/pwm/", exist_ok=True)

frequency = 1
duty_cycles = [10, 30, 50, 70, 90]
time_period = 1 / frequency

simulation_time = 5
time = np.linspace(0, simulation_time, 1000)

plt.style.use("default")
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 18,
        "axes.labelsize": 14,
        "axes.titlesize": 16,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
    }
)

for duty_cycle in duty_cycles:
    duty_cycle_fraction = duty_cycle / 100
    pwm_signal = (
        np.mod(time * frequency, time_period) < duty_cycle_fraction * time_period
    )

    plt.figure(figsize=(10, 4))
    plt.plot(time, pwm_signal, label=f"Ciclo de trabajo {duty_cycle}%", color="blue")
    plt.title(f"PWM con ciclo de trabajo {duty_cycle}%", fontsize=16)
    plt.xlabel("Tiempo (segundos)", fontsize=14)
    plt.ylabel("Amplitud", fontsize=14)
    plt.grid(True)

    plot_path = f"./images/pwm_signals/pwm/pwm_signal_{duty_cycle}.png"
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
