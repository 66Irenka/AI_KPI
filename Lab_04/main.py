import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import keras

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from pathlib import Path

keras.utils.set_random_seed(11)

output_dir = Path(__file__).parent / "screenshots"
output_dir.mkdir(exist_ok=True)

# Варіант 11. Еталонні функції
x = np.linspace(0, 20, 1001)

y = np.sin((x - 2) / 2) * x * np.sin(x - 3)

z = np.cos(y + x / 2)

X = np.column_stack((x, y))
Y = z.reshape(-1, 1)

X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    random_state=11
)

scaler = MinMaxScaler(feature_range=(-1, 1))

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled = scaler.transform(X)

print("=== Варіант 11 ===")
print("Кількість вхідних ознак:", X.shape[1])
print("Кількість вихідних ознак:", Y.shape[1])
print("Загальна кількість зразків:", len(X))
print("Навчальна вибірка:", len(X_train))
print("Тестова вибірка:", len(X_test))

plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(x, y, color="royalblue", label="y(x)")
plt.title("Графік функції y(x)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(x, z, color="green", label="z(x, y)")
plt.title("Графік еталонної функції z(x, y)")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    output_dir / "reference_functions.png",
    dpi=300
)

plt.show()

# Мережа №1. Feed Forward (10 нейронів)

model_ff10 = keras.Sequential([
    keras.Input(shape=(2,)),
    keras.layers.Dense(10, activation="tanh"),
    keras.layers.Dense(1, activation="linear")
], name="Feed_Forward_10")

model_ff10.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse"
)

print("\n=== Мережа №1: Feed Forward 10 ===")

model_ff10.summary()

history_ff10 = model_ff10.fit(
    X_train_scaled,
    Y_train,
    epochs=500,
    batch_size=32,
    verbose=0
)

z_ff10 = model_ff10.predict(
    X_scaled,
    verbose=0
).flatten()

z_test_ff10 = model_ff10.predict(
    X_test_scaled,
    verbose=0
).flatten()

mse_ff10 = np.mean(
    (Y_test.flatten() - z_test_ff10) ** 2
)

relative_error_ff10 = np.mean(
    np.abs(Y_test.flatten() - z_test_ff10)
    / np.abs(Y_test.flatten() + 2)
) * 100

print(f"Кількість епох: {len(history_ff10.history['loss'])}")
print(f"Середньоквадратична похибка: {mse_ff10:.6f}")
print(f"Середня відносна похибка: {relative_error_ff10:.4f}%")

plt.figure(figsize=(12, 6))

plt.plot(x, z, label="Еталонна функція", color="blue")

plt.plot(
    x,
    z_ff10,
    label="Feed Forward (10 нейронів)",
    color="red",
    linestyle="--"
)

plt.title("Моделювання функції мережею Feed Forward")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "feed_forward_10.png",
    dpi=300
)

plt.show()

# Мережа №2. Feed Forward (20 нейронів)

keras.utils.set_random_seed(11)

model_ff20 = keras.Sequential([
    keras.Input(shape=(2,)),
    keras.layers.Dense(20, activation="tanh"),
    keras.layers.Dense(1, activation="linear")
], name="Feed_Forward_20")

model_ff20.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse"
)

print("\n=== Мережа №2: Feed Forward 20 ===")

model_ff20.summary()

history_ff20 = model_ff20.fit(
    X_train_scaled,
    Y_train,
    epochs=500,
    batch_size=32,
    verbose=0
)

z_ff20 = model_ff20.predict(
    X_scaled,
    verbose=0
).flatten()

z_test_ff20 = model_ff20.predict(
    X_test_scaled,
    verbose=0
).flatten()

mse_ff20 = np.mean(
    (Y_test.flatten() - z_test_ff20) ** 2
)

relative_error_ff20 = np.mean(
    np.abs(Y_test.flatten() - z_test_ff20)
    / np.abs(Y_test.flatten() + 2)
) * 100

print(f"Кількість епох: {len(history_ff20.history['loss'])}")
print(f"Середньоквадратична похибка: {mse_ff20:.6f}")
print(f"Середня відносна похибка: {relative_error_ff20:.4f}%")

plt.figure(figsize=(12, 6))

plt.plot(
    x, z,
    label="Еталонна функція",
    color="blue"
)

plt.plot(
    x,
    z_ff20,
    label="Feed Forward (20 нейронів)",
    color="red",
    linestyle="--"
)

plt.title("Моделювання функції мережею Feed Forward (20 нейронів)")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "feed_forward_20.png",
    dpi=300
)

plt.show()

# Мережа №3. Cascade Forward (20 нейронів)

keras.utils.set_random_seed(11)

inputs = keras.Input(shape=(2,))

hidden = keras.layers.Dense(
    20, activation="tanh"
)(inputs)

cascade = keras.layers.Concatenate()([
    inputs, hidden
])

outputs = keras.layers.Dense(
    1, activation="linear"
)(cascade)

model_cf20 = keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="Cascade_Forward_20"
)

model_cf20.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse"
)

print("\n=== Мережа №3: Cascade Forward 20 ===")

model_cf20.summary()

history_cf20 = model_cf20.fit(
    X_train_scaled,
    Y_train,
    epochs=500,
    batch_size=32,
    verbose=0
)

z_cf20 = model_cf20.predict(
    X_scaled,
    verbose=0
).flatten()

z_test_cf20 = model_cf20.predict(
    X_test_scaled,
    verbose=0
).flatten()

mse_cf20 = np.mean(
    (Y_test.flatten() - z_test_cf20) ** 2
)

relative_error_cf20 = np.mean(
    np.abs(Y_test.flatten() - z_test_cf20)
    / np.abs(Y_test.flatten() + 2)
) * 100

print(f"Кількість епох: {len(history_cf20.history['loss'])}")
print(f"Середньоквадратична похибка: {mse_cf20:.6f}")
print(f"Середня відносна похибка: {relative_error_cf20:.4f}%")

plt.figure(figsize=(12, 6))

plt.plot(
    x, z,
    label="Еталонна функція",
    color="blue"
)

plt.plot(
    x,
    z_cf20,
    label="Cascade Forward (20 нейронів)",
    color="red",
    linestyle="--"
)

plt.title("Моделювання функції мережею Cascade Forward")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "cascade_forward_20.png",
    dpi=300
)

plt.show()

# Мережа №4. Cascade Forward (2 шари по 10 нейронів)

keras.utils.set_random_seed(11)

inputs = keras.Input(shape=(2,))

hidden1 = keras.layers.Dense(
    10, activation="tanh"
)(inputs)

cascade1 = keras.layers.Concatenate()([
    inputs, hidden1
])

hidden2 = keras.layers.Dense(
    10, activation="tanh"
)(cascade1)

cascade2 = keras.layers.Concatenate()([
    inputs, hidden1, hidden2
])

outputs = keras.layers.Dense(
    1, activation="linear"
)(cascade2)

model_cf2x10 = keras.Model(
    inputs=inputs,
    outputs=outputs,
    name="Cascade_Forward_2x10"
)

model_cf2x10.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse"
)

print("\n=== Мережа №4: Cascade Forward 2x10 ===")

model_cf2x10.summary()

history_cf2x10 = model_cf2x10.fit(
    X_train_scaled,
    Y_train,
    epochs=500,
    batch_size=32,
    verbose=0
)

z_cf2x10 = model_cf2x10.predict(
    X_scaled,
    verbose=0
).flatten()

z_test_cf2x10 = model_cf2x10.predict(
    X_test_scaled,
    verbose=0
).flatten()

mse_cf2x10 = np.mean(
    (Y_test.flatten() - z_test_cf2x10) ** 2
)

relative_error_cf2x10 = np.mean(
    np.abs(Y_test.flatten() - z_test_cf2x10)
    / np.abs(Y_test.flatten() + 2)
) * 100

print(f"Кількість епох: {len(history_cf2x10.history['loss'])}")
print(f"Середньоквадратична похибка: {mse_cf2x10:.6f}")
print(f"Середня відносна похибка: {relative_error_cf2x10:.4f}%")

plt.figure(figsize=(12, 6))

plt.plot(
    x, z,
    label="Еталонна функція",
    color="blue"
)

plt.plot(
    x,
    z_cf2x10,
    label="Cascade Forward (2 шари по 10 нейронів)",
    color="red",
    linestyle="--"
)

plt.title("Моделювання функції мережею Cascade Forward 2x10")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "cascade_forward_2x10.png",
    dpi=300
)

plt.show()

# Мережа №5. Elman (15 нейронів)

keras.utils.set_random_seed(11)

sequence_length = 5

X_padded = np.pad(
    X_scaled,
    ((sequence_length - 1, 0), (0, 0)),
    mode="edge"
)

X_sequences = np.array([
    X_padded[i:i + sequence_length]
    for i in range(len(X_scaled))
])

train_indices, test_indices = train_test_split(
    np.arange(len(X)),
    test_size=0.2,
    random_state=11
)

X_train_rnn = X_sequences[train_indices]
X_test_rnn = X_sequences[test_indices]

model_elman15 = keras.Sequential([
    keras.Input(shape=(sequence_length, 2)),
    keras.layers.SimpleRNN(
        15,
        activation="tanh"
    ),
    keras.layers.Dense(
        1,
        activation="linear"
    )
], name="Elman_15")

model_elman15.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse"
)

print("\n=== Мережа №5: Elman 15 ===")
print("Довжина послідовності:", sequence_length)

model_elman15.summary()

history_elman15 = model_elman15.fit(
    X_train_rnn,
    Y_train,
    epochs=500,
    batch_size=32,
    verbose=0
)

z_elman15 = model_elman15.predict(
    X_sequences,
    verbose=0
).flatten()

z_test_elman15 = model_elman15.predict(
    X_test_rnn,
    verbose=0
).flatten()

mse_elman15 = np.mean(
    (Y_test.flatten() - z_test_elman15) ** 2
)

relative_error_elman15 = np.mean(
    np.abs(Y_test.flatten() - z_test_elman15)
    / np.abs(Y_test.flatten() + 2)
) * 100

print(f"Кількість епох: {len(history_elman15.history['loss'])}")
print(f"Середньоквадратична похибка: {mse_elman15:.6f}")
print(f"Середня відносна похибка: {relative_error_elman15:.4f}%")

plt.figure(figsize=(12, 6))

plt.plot(
    x, z,
    label="Еталонна функція",
    color="blue"
)

plt.plot(
    x,
    z_elman15,
    label="Elman (15 нейронів)",
    color="red",
    linestyle="--"
)

plt.title("Моделювання функції нейронною мережею Elman")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "elman_15.png",
    dpi=300
)

plt.show()

# Мережа №6. Elman (3 шари по 5 нейронів)

keras.utils.set_random_seed(11)

model_elman3x5 = keras.Sequential([
    keras.Input(shape=(sequence_length, 2)),

    keras.layers.SimpleRNN(
        5,
        activation="tanh",
        return_sequences=True
    ),

    keras.layers.SimpleRNN(
        5,
        activation="tanh",
        return_sequences=True
    ),

    keras.layers.SimpleRNN(
        5,
        activation="tanh"
    ),

    keras.layers.Dense(
        1,
        activation="linear"
    )
], name="Elman_3x5")

model_elman3x5.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse"
)

print("\n=== Мережа №6: Elman 3x5 ===")
print("Довжина послідовності:", sequence_length)

model_elman3x5.summary()

history_elman3x5 = model_elman3x5.fit(
    X_train_rnn,
    Y_train,
    epochs=500,
    batch_size=32,
    verbose=0
)

z_elman3x5 = model_elman3x5.predict(
    X_sequences,
    verbose=0
).flatten()

z_test_elman3x5 = model_elman3x5.predict(
    X_test_rnn,
    verbose=0
).flatten()

mse_elman3x5 = np.mean(
    (Y_test.flatten() - z_test_elman3x5) ** 2
)

relative_error_elman3x5 = np.mean(
    np.abs(Y_test.flatten() - z_test_elman3x5)
    / np.abs(Y_test.flatten() + 2)
) * 100

print(f"Кількість епох: {len(history_elman3x5.history['loss'])}")
print(f"Середньоквадратична похибка: {mse_elman3x5:.6f}")
print(f"Середня відносна похибка: {relative_error_elman3x5:.4f}%")

plt.figure(figsize=(12, 6))

plt.plot(
    x, z,
    label="Еталонна функція",
    color="blue"
)

plt.plot(
    x,
    z_elman3x5,
    label="Elman (3 шари по 5 нейронів)",
    color="red",
    linestyle="--"
)

plt.title("Моделювання функції нейронною мережею Elman 3x5")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    output_dir / "elman_3x5.png",
    dpi=300
)

plt.show()

# Порівняльний аналіз нейронних мереж

model_names = [
    "Feed Forward 10",
    "Feed Forward 20",
    "Cascade Forward 20",
    "Cascade Forward 2x10",
    "Elman 15",
    "Elman 3x5"
]

models = [
    model_ff10,
    model_ff20,
    model_cf20,
    model_cf2x10,
    model_elman15,
    model_elman3x5
]

mse_values = [
    mse_ff10,
    mse_ff20,
    mse_cf20,
    mse_cf2x10,
    mse_elman15,
    mse_elman3x5
]

relative_errors = [
    relative_error_ff10,
    relative_error_ff20,
    relative_error_cf20,
    relative_error_cf2x10,
    relative_error_elman15,
    relative_error_elman3x5
]

predictions = [
    z_ff10,
    z_ff20,
    z_cf20,
    z_cf2x10,
    z_elman15,
    z_elman3x5
]

full_errors = [
    np.mean(
        np.abs(z - prediction) / np.abs(z + 2)
    ) * 100
    for prediction in predictions
]

# Підсумкова таблиця
print("\n=== ПОРІВНЯННЯ НЕЙРОННИХ МЕРЕЖ ===")

print("-" * 95)

print(
    f"{'Модель':<25}"
    f"{'Параметри':>12}"
    f"{'MSE':>12}"
    f"{'Тестова, %':>16}"
    f"{'Повна, %':>16}"
)

print("-" * 95)

for i, name in enumerate(model_names):
    print(
        f"{name:<25}"
        f"{models[i].count_params():>12}"
        f"{mse_values[i]:>12.6f}"
        f"{relative_errors[i]:>16.4f}"
        f"{full_errors[i]:>16.4f}"
    )

print("-" * 95)

best_index = np.argmin(relative_errors)

print("\nНайкраща модель за тестовою похибкою:")
print(model_names[best_index])
print(f"Похибка: {relative_errors[best_index]:.4f}%")

# Порівняльна діаграма
plt.figure(figsize=(13, 7))

colors = [
    "royalblue",
    "royalblue",
    "darkorange",
    "darkorange",
    "seagreen",
    "seagreen"
]

bars = plt.bar(
    model_names,
    relative_errors,
    color=colors,
    edgecolor="black",
    alpha=0.85
)

for bar, error in zip(bars, relative_errors):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{error:.2f}%",
        ha="center",
        va="bottom"
    )

plt.title(
    "Порівняння середніх відносних похибок нейронних мереж"
)

plt.xlabel("Архітектура нейронної мережі")
plt.ylabel("Середня відносна похибка, %")
plt.xticks(rotation=15)
plt.ylim(0, max(relative_errors) * 1.2)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "comparison_errors.png",
    dpi=300
)

plt.show()


