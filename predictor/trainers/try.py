import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import csv
import numpy as np
import matplotlib.pyplot as plt

def generar_onda(tiempo, amplitud, frecuencia, fase):
    """
    Genera una onda senoidal en función del tiempo, amplitud, frecuencia y fase.
    """
    return amplitud * np.sin(2 * np.pi * frecuencia * tiempo + fase)


def generar_csv(nombre_archivo, num_filas, num_puntos, tiempo_max):
    """
    Genera un archivo CSV con ondas distintas en cada fila.

    :param nombre_archivo: Nombre del archivo CSV a generar.
    :param num_filas: Número de filas (ondas distintas).
    :param num_puntos: Número de puntos por onda (cantidad de columnas).
    :param tiempo_max: Tiempo máximo para cada onda.
    """
    tiempo = np.linspace(0, tiempo_max, num_puntos)
    ondas = []

    with open(nombre_archivo, mode='w', newline='') as archivo_csv:
        escritor = csv.writer(archivo_csv)

        # Generar ondas distintas para cada fila
        for i in range(num_filas):
            amplitud = np.random.uniform(1, 10)  # Amplitud aleatoria entre 1 y 10
            frecuencia = np.random.uniform(0.1, 2)  # Frecuencia aleatoria entre 0.1 y 2 Hz
            fase = np.random.uniform(0, 2 * np.pi)  # Fase aleatoria entre 0 y 2π
            onda = generar_onda(tiempo, amplitud, frecuencia, fase)
            escritor.writerow(onda)  # Escribir la onda como fila en el CSV
            ondas.append((tiempo, onda))  # Guardar para graficar

    print(f"Archivo CSV generado: {nombre_archivo}")
    return ondas


def plotear_ondas(ondas):
    """
    Grafica las ondas generadas.

    :param ondas: Lista de tuplas (tiempo, onda) generadas.
    """
    plt.figure(figsize=(12, 8))
    for i, (tiempo, onda) in enumerate(ondas):
        plt.plot(tiempo, onda, label=f'Onda {i + 1}')
    plt.title("Ondas Generadas")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud")
    plt.legend(loc='upper right', fontsize='small', ncol=2)
    plt.grid(True)
    plt.show()


# Parámetros del script
nombre_archivo = "ondas.csv"
num_filas = 50  # Número de ondas diferentes
num_puntos = 1000  # Puntos en el tiempo (número de columnas en cada fila)
tiempo_max = 5  # Tiempo máximo en segundos

# Generar el CSV y obtener las ondas para graficar
ondas = generar_csv(nombre_archivo, num_filas, num_puntos, tiempo_max)

# Graficar las ondas
plotear_ondas(ondas)



def preparar_datos_xgboost(ondas, secuencia_entrada, secuencia_salida):
    """
    Prepara los datos para XGBoost, convirtiendo las secuencias en formato tabular.

    :param ondas: Lista de ondas.
    :param secuencia_entrada: Longitud de la secuencia de entrada.
    :param secuencia_salida: Longitud de la secuencia de salida.
    :return: Arrays de entrada (X) y salida (y).
    """
    X, y = [], []
    for _, onda in ondas:
        for i in range(len(onda) - secuencia_entrada - secuencia_salida + 1):
            X.append(onda[i:i + secuencia_entrada])
            y.append(onda[i + secuencia_entrada:i + secuencia_entrada + secuencia_salida])
    return np.array(X), np.array(y)


# Generar datos de ondas
nombre_archivo = "roll.csv"
num_filas = 50  # Número de ondas diferentes
num_puntos = 1000  # Puntos en el tiempo (número de columnas en cada fila)
tiempo_max = 10  # Tiempo máximo en segundos

# Reusar el script anterior para generar ondas
ondas = generar_csv(nombre_archivo, num_filas, num_puntos, tiempo_max)


# Parámetros de los datos
secuencia_entrada = 800  # Usar 80 puntos como entrada
secuencia_salida = 200  # Predecir 20 puntos

# Preparar datos
X, y = preparar_datos_xgboost(ondas, secuencia_entrada, secuencia_salida)

# Aplanar el vector de salida para trabajar con XGBoost
y = y.reshape(y.shape[0], -1)  # Convertir a una matriz (cada fila representa los valores a predecir)

# Dividir en datos de entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Crear el modelo XGBoost
modelo = xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.1)

# Entrenar el modelo
modelo.fit(X_train, y_train)

# Predicción en el conjunto de prueba
y_pred = modelo.predict(X_test)

# Evaluación del modelo
mse = mean_squared_error(y_test, y_pred)
print(f"Mean Squared Error: {mse}")

# Predicción de una onda nueva
onda_prueba = ondas[0][1]  # Tomamos la primera onda como ejemplo
entrada_prueba = onda_prueba[:secuencia_entrada]  # Usamos los primeros 80 puntos
prediccion = modelo.predict(entrada_prueba[np.newaxis, :])

# Mostrar resultados
tiempo_completo = np.linspace(0, tiempo_max, num_puntos)
plt.plot(tiempo_completo[:secuencia_entrada], entrada_prueba, label="Entrada (datos conocidos)")
plt.plot(tiempo_completo[secuencia_entrada:], prediccion.flatten(), label="Predicción", linestyle="dashed")
plt.legend()
plt.title("Predicción de Onda con XGBoost")
plt.xlabel("Tiempo (s)")
plt.ylabel("Amplitud")
plt.grid()
plt.show()