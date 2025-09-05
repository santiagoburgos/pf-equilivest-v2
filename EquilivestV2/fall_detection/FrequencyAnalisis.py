import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

data = pd.read_csv('./columns/pitch.csv')

X = data.iloc[:, :-1]

dft_results = []
for i in range(len(X)):
    series = X.iloc[i]
    dft = np.fft.fft(series)
    dft_results.append(dft)

n = len(X.iloc[0])
frequencies = np.fft.fftfreq(n)

magnitudes = np.abs(dft_results)
phases = np.angle(dft_results)

dominant_frequencies = frequencies[np.argmax(magnitudes, axis=1)]
dominant_magnitudes = np.max(magnitudes, axis=1)

plt.figure(figsize=(10, 6))
for i in range(len(X)):
    plt.plot(frequencies, magnitudes[i], label=f'Serie de Tiempo {i+1}')
plt.title('Magnitud de la DFT para las Series de Tiempo')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Magnitud')
plt.legend()
plt.show()

plt.figure(figsize=(10, 6))
for i in range(len(X)):
    plt.plot(frequencies, phases[i], label=f'Serie de Tiempo {i+1}')
plt.title('Fase de la DFT para las Series de Tiempo')
plt.xlabel('Frecuencia (Hz)')
plt.ylabel('Fase')
plt.legend()
plt.show()

for i in range(len(X)):
    print(f'Serie de Tiempo {i+1}: Frecuencia Dominante = {dominant_frequencies[i]} Hz, Magnitud = {dominant_magnitudes[i]}')

