import os

import matplotlib.pyplot as plt
import numpy as np


def plot_square_wave(period_ms, amplitude, duration_ms):
    t = np.linspace(0, duration_ms, int(duration_ms * 10))

    signal = amplitude * np.sign(np.sin(2 * np.pi * t / period_ms))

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

    plt.figure(figsize=(10, 6))
    plt.plot(
        t, signal, label=f"Square Wave\nPeriod: {period_ms} ms, Amplitude: {amplitude}"
    )
    plt.xlabel("Tiempo (ms)")
    plt.ylabel("Amplitud")
    plt.title("Período de vibración")
    plt.grid(True)
    plt.savefig("./images/pwm_signals/plot_square_wave.jpg")


def plot_constant(amplitude, duration_ms):
    t = np.linspace(0, duration_ms, int(duration_ms * 10))

    signal = np.full_like(t, amplitude)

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

    plt.figure(figsize=(10, 6))
    plt.plot(t, signal, label=f"Constant Signal\nAmplitude: {amplitude}")
    plt.ylim(-5.5, 5.5)
    plt.xlabel("Tiempo (ms)")
    plt.ylabel("Amplitud")
    plt.title("Período de vibración")
    plt.grid(True)
    plt.savefig("./images/pwm_signals/plot_constant.jpg")


os.makedirs("./images/pwm_signals", exist_ok=True)
# plot_constant(amplitude=0, duration_ms=2000)
plot_square_wave(500, 5, 2000)
