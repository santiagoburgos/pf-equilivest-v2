import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.model_selection import train_test_split

data = pd.read_csv('./columns/pitch.csv')

X = data.iloc[:, :-1]
y = data.iloc[:, -1]

X_train, _, _, _ = train_test_split(X, y, test_size=0.2, random_state=42)
X_train = (X_train - X_train.min()) / (X_train.max() - X_train.min()) * 2 - 1

generator = keras.Sequential([
    keras.layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dense(X_train.shape[1], activation='tanh')
])

discriminator = keras.Sequential([
    keras.layers.Dense(256, activation='relu', input_shape=(X_train.shape[1],)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.Dense(1, activation='sigmoid')
])

discriminator.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

discriminator.trainable = False

gan_input = keras.Input(shape=(X_train.shape[1],))
gan_output = discriminator(generator(gan_input))
gan = keras.models.Model(gan_input, gan_output)

gan.compile(optimizer='adam', loss='binary_crossentropy')

batch_size = 32
epochs = 100
for epoch in range(epochs):
    for _ in range(len(X_train) // batch_size):
        noise = np.random.normal(0, 1, size=(batch_size, X_train.shape[1]))
        
        generated_data = generator.predict(noise)
        
        idx = np.random.randint(0, X_train.shape[0], batch_size)
        real_data = X_train.iloc[idx]
        
        X_batch = np.concatenate([real_data, generated_data])
        y_batch = np.concatenate([np.ones((batch_size, 1)), np.zeros((batch_size, 1))])
        
        discriminator_loss = discriminator.train_on_batch(X_batch, y_batch)
        
        noise = np.random.normal(0, 1, size=(batch_size, X_train.shape[1]))
        
        y_gan = np.ones((batch_size, 1))
        
        gan_loss = gan.train_on_batch(noise, y_gan)
        
        print(f'Epoch {epoch + 1}/{epochs}, Discriminator Loss: {discriminator_loss[0]}, GAN Loss: {gan_loss}')

def generate_time_series(generator, num_samples):
    noise = np.random.normal(0, 1, size=(num_samples, X_train.shape[1]))
    generated_data = generator.predict(noise)
    return generated_data

num_generated_samples = 1  
generated_series = generate_time_series(generator, num_generated_samples)

for i in range(len(X_train)):
    plt.figure(figsize=(10, 6))
    plt.plot(X_train.iloc[i], label='Original', color='blue')
    plt.plot(generated_series[0], label='Generada', color='orange')
    plt.title(f'Serie de Tiempo Original y Generada')
    plt.xlabel('Tiempo')
    plt.ylabel('Valor')
    plt.legend()
    plt.tight_layout()
    plt.show()