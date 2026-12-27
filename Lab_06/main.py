
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path
from anfis import ANFIS

plt.rcParams["font.family"] = "DejaVu Sans"

tf.keras.utils.set_random_seed(11)

Path("models").mkdir(exist_ok=True)
Path("screenshots").mkdir(exist_ok=True)

# ==========================================
# Завантаження підготовлених даних
# ==========================================

data = np.load("data/prepared_data.npz")

X_train = data["X_train"]
y_train = data["y_train"].reshape(-1, 1)

X_val = data["X_val"]
y_val = data["y_val"].reshape(-1, 1)

# ==========================================
# Створення нейронечіткої мережі
# ==========================================

model = ANFIS(
    n_inputs=3,
    n_mfs=3
)

model(tf.zeros((1, 3)))

# Збереження початкових параметрів
np.savez(
    "models/initial_parameters.npz",
    centers=model.centers.numpy(),
    sigmas=np.exp(model.log_sigmas.numpy()) + 1e-6,
    consequents=model.consequents.numpy()
)

# ==========================================
# Налаштування навчання
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        )
    ]
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=30,
    min_delta=1e-8,
    restore_best_weights=True
)

print("=== НАВЧАННЯ МЕРЕЖІ ANFIS ===")
print("Варіант: 11")
print("Оптимізатор: Adam")
print("Швидкість навчання: 0.001")
print("Максимальна кількість епох: 300")
print("Розмір пакета: 32")
print("Функція втрат: MSE")
print("Метрика: MAE")
print("Кількість параметрів:", model.count_params())

# ==========================================
# Навчання мережі
# ==========================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=300,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=2
)

# ==========================================
# Збереження навченої моделі
# ==========================================

model.save_weights(
    "models/anfis.weights.h5"
)

np.savez(
    "models/trained_parameters.npz",
    centers=model.centers.numpy(),
    sigmas=np.exp(model.log_sigmas.numpy()) + 1e-6,
    consequents=model.consequents.numpy()
)

# Збереження історії навчання
history_df = pd.DataFrame(history.history)

history_df.index += 1
history_df.index.name = "epoch"

history_df.to_csv(
    "data/training_history.csv"
)

# ==========================================
# Аналіз результатів навчання
# ==========================================

best_epoch = np.argmin(
    history.history["val_loss"]
) + 1

train_mse, train_mae = model.evaluate(
    X_train,
    y_train,
    verbose=0
)

val_mse, val_mae = model.evaluate(
    X_val,
    y_val,
    verbose=0
)

print("\n=== РЕЗУЛЬТАТИ НАВЧАННЯ ===")

print(
    f"Виконано епох: "
    f"{len(history.history['loss'])}"
)

print(f"Найкраща епоха: {best_epoch}")

print(f"Навчальна MSE: {train_mse:.8f}")
print(f"Валідаційна MSE: {val_mse:.8f}")

print(f"Навчальна MAE: {train_mae:.8f}")
print(f"Валідаційна MAE: {val_mae:.8f}")

print(
    f"Середня абсолютна похибка "
    f"на навчальній вибірці: "
    f"{train_mae * 100:.4f} бала"
)

print(
    f"Середня абсолютна похибка "
    f"на валідаційній вибірці: "
    f"{val_mae * 100:.4f} бала"
)

print("\nНавчену модель збережено:")
print("models/anfis.weights.h5")

# ==========================================
# Візуалізація процесу навчання
# ==========================================

epochs = np.arange(
    1,
    len(history.history["loss"]) + 1
)

fig, axes = plt.subplots(
    1, 2,
    figsize=(14, 5)
)

# Графік MSE
axes[0].plot(
    epochs,
    history.history["loss"],
    label="Навчальна вибірка",
    color="steelblue",
    linewidth=2
)

axes[0].plot(
    epochs,
    history.history["val_loss"],
    label="Валідаційна вибірка",
    color="darkorange",
    linewidth=2
)

axes[0].set_title(
    "Середньоквадратична похибка (MSE)"
)

axes[0].set_xlabel("Епоха")
axes[0].set_ylabel("Значення MSE")
axes[0].set_yscale("log")

# Графік MAE
axes[1].plot(
    epochs,
    history.history["mae"],
    label="Навчальна вибірка",
    color="steelblue",
    linewidth=2
)

axes[1].plot(
    epochs,
    history.history["val_mae"],
    label="Валідаційна вибірка",
    color="darkorange",
    linewidth=2
)

axes[1].set_title(
    "Середня абсолютна похибка (MAE)"
)

axes[1].set_xlabel("Епоха")
axes[1].set_ylabel("Значення MAE")
axes[1].set_yscale("log")

for ax in axes:

    ax.axvline(
        best_epoch,
        color="seagreen",
        linestyle="--",
        label="Найкраща епоха"
    )

    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Динаміка навчання нейронечіткої мережі ANFIS",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "screenshots/05_training_history.png",
    dpi=200,
    bbox_inches="tight"
)

plt.show()
