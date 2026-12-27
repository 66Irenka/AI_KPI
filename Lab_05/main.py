import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import keras

os.makedirs("screenshots", exist_ok=True)

keras.utils.set_random_seed(11)

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print("=== Лабораторна робота №5 ===")
print("=== Дослідження датасету MNIST ===")

print("Навчальна вибірка:", x_train.shape)
print("Тестова вибірка:", x_test.shape)
print("Кількість навчальних зображень:", len(x_train))
print("Кількість тестових зображень:", len(x_test))
print("Розмір зображення:", x_train.shape[1:])
print("Класи:", np.unique(y_train))
print("Діапазон значень пікселів:",
      x_train.min(), "-", x_train.max())

fig, axes = plt.subplots(2, 5, figsize=(10, 5))

for i, ax in enumerate(axes.flat):
    ax.imshow(x_train[i], cmap="gray")
    ax.set_title(f"Цифра: {y_train[i]}")
    ax.axis("off")

fig.suptitle("Приклади зображень датасету MNIST")
plt.tight_layout()
plt.savefig("screenshots/01_mnist_examples.png", dpi=150)
plt.show()

x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = np.expand_dims(x_train, axis=-1)
x_test = np.expand_dims(x_test, axis=-1)

print("\n=== Підготовка вхідних даних ===")
print("Навчальна вибірка:", x_train.shape)
print("Тестова вибірка:", x_test.shape)
print("Тип даних:", x_train.dtype)
print("Діапазон після нормалізації:",
      x_train.min(), "-", x_train.max())
print("Кількість каналів:", x_train.shape[-1])

model = keras.Sequential([
    keras.layers.Input(shape=(28, 28, 1)),

    keras.layers.Conv2D(32, (3, 3), activation="relu"),
    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Conv2D(64, (3, 3), activation="relu"),
    keras.layers.MaxPooling2D((2, 2)),

    keras.layers.Flatten(),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(10, activation="softmax")
], name="CNN_MNIST")

print("\n=== Архітектура згорткової нейронної мережі ===")
model.summary()

# Компіляція моделі
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nМодель успішно скомпільовано.")
print("Оптимізатор: Adam")
print("Швидкість навчання: 0.001")
print("Функція втрат: sparse_categorical_crossentropy")
print("Метрика: accuracy")

# Навчання згорткової нейронної мережі
print("\n=== Навчання згорткової нейронної мережі ===")

history = model.fit(
    x_train,
    y_train,
    epochs=5,
    batch_size=64,
    validation_split=0.1,
    verbose=1
)

print("\nНавчання моделі завершено.")

print("Точність на навчальній вибірці:",
      f"{history.history['accuracy'][-1] * 100:.4f}%")

print("Точність на валідаційній вибірці:",
      f"{history.history['val_accuracy'][-1] * 100:.4f}%")

print("Функція втрат на навчальній вибірці:",
      f"{history.history['loss'][-1]:.6f}")

print("Функція втрат на валідаційній вибірці:",
      f"{history.history['val_loss'][-1]:.6f}")

epochs_range = range(1, len(history.history["accuracy"]) + 1)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Графік точності
axes[0].plot(
    epochs_range,
    history.history["accuracy"],
    marker="o",
    label="Навчальна вибірка"
)

axes[0].plot(
    epochs_range,
    history.history["val_accuracy"],
    marker="s",
    label="Валідаційна вибірка"
)

axes[0].set_title("Динаміка точності моделі")
axes[0].set_xlabel("Епоха")
axes[0].set_ylabel("Точність (Accuracy)")
axes[0].set_xticks(list(epochs_range))
axes[0].legend()
axes[0].grid(alpha=0.3)

# Графік функції втрат
axes[1].plot(
    epochs_range,
    history.history["loss"],
    marker="o",
    label="Навчальна вибірка"
)

axes[1].plot(
    epochs_range,
    history.history["val_loss"],
    marker="s",
    label="Валідаційна вибірка"
)

axes[1].set_title("Динаміка функції втрат")
axes[1].set_xlabel("Епоха")
axes[1].set_ylabel("Функція втрат (Loss)")
axes[1].set_xticks(list(epochs_range))
axes[1].legend()
axes[1].grid(alpha=0.3)

fig.suptitle("Результати навчання згорткової нейронної мережі")

plt.tight_layout()
plt.savefig("screenshots/02_training_history.png", dpi=150)
plt.show()

model.save("cnn_mnist.keras")
print("\nМодель збережено у файлі cnn_mnist.keras")

