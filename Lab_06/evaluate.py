
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score
)

from anfis import ANFIS

plt.rcParams["font.family"] = "DejaVu Sans"

# Завантаження незалежної тестової вибірки
data = np.load("data/prepared_data.npz")

X_test = data["X_test"]
y_test = data["y_test"].reshape(-1)

# Відновлення навченої моделі
model = ANFIS()

model(tf.zeros((1, 3)))

model.load_weights(
    "models/anfis.weights.h5"
)

# Прогнозування
y_pred = model.predict(
    X_test,
    verbose=0
).reshape(-1)

# Перехід до шкали 0–100 балів
y_true = y_test * 100
y_pred = y_pred * 100

# Розрахунок метрик
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_true, y_pred)

mape = mean_absolute_percentage_error(
    y_true, y_pred
) * 100

r2 = r2_score(y_true, y_pred)

errors = y_true - y_pred
abs_errors = np.abs(errors)

max_error = abs_errors.max()

print("=== ПЕРЕВІРКА АДЕКВАТНОСТІ ANFIS ===")

print(f"Варіант: 11")
print(f"Кількість тестових записів: {len(y_true)}")

print("\n=== МЕТРИКИ ЯКОСТІ МОДЕЛІ ===")

print(f"MSE: {mse:.8f} бала²")
print(f"RMSE: {rmse:.6f} бала")
print(f"MAE: {mae:.6f} бала")
print(f"MAPE: {mape:.6f}%")
print(f"R²: {r2:.8f}")

print(
    f"Максимальна абсолютна похибка: "
    f"{max_error:.6f} бала"
)

print(
    f"Середня знакова похибка: "
    f"{errors.mean():.6f} бала"
)

print(
    f"Прогнозів за межами [0; 100]: "
    f"{np.sum((y_pred < 0) | (y_pred > 100))}"
)

# Формування таблиці результатів
results = pd.DataFrame({
    "Критичність": X_test[:, 0] * 10,
    "Кількість користувачів": np.rint(
        X_test[:, 1] * 1000
    ).astype(int),
    "Тривалість": X_test[:, 2] * 48,
    "Еталонний пріоритет": y_true,
    "Прогноз ANFIS": y_pred,
    "Абсолютна похибка": abs_errors
})

print("\n=== ПЕРШІ 10 ТЕСТОВИХ ПРОГНОЗІВ ===")

print(
    results.head(10)
    .round(4)
    .to_string(index=False)
)

print("\n=== П'ЯТЬ НАЙБІЛЬШИХ ПОХИБОК ===")

print(
    results.nlargest(
        5, "Абсолютна похибка"
    ).round(4).to_string(index=False)
)

results.to_csv(
    "data/test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

metrics = pd.DataFrame({
    "Метрика": [
        "MSE", "RMSE", "MAE",
        "MAPE", "R2", "Max Error"
    ],
    "Значення": [
        mse, rmse, mae,
        mape, r2, max_error
    ]
})

metrics.to_csv(
    "data/test_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# Візуалізація результатів тестування
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(16, 11),
    constrained_layout=True
)

indices = np.argsort(y_true)

axes[0, 0].plot(
    y_true[indices],
    label="Еталонні значення",
    color="steelblue",
    linewidth=2.5
)

axes[0, 0].plot(
    y_pred[indices],
    label="Прогноз ANFIS",
    color="darkorange",
    linestyle="--",
    linewidth=2
)

axes[0, 0].set_title(
    "Порівняння еталонних і прогнозних значень"
)

axes[0, 0].set_xlabel(
    "Номер запису після сортування"
)

axes[0, 0].set_ylabel("Пріоритет, бали")
axes[0, 0].legend()

axes[0, 1].scatter(
    y_true,
    y_pred,
    color="steelblue",
    alpha=0.7
)

lower = min(y_true.min(), y_pred.min())
upper = max(y_true.max(), y_pred.max())

axes[0, 1].plot(
    [lower, upper],
    [lower, upper],
    color="firebrick",
    linestyle="--",
    label="Ідеальний прогноз"
)

axes[0, 1].set_title(
    f"Відповідність прогнозу еталону (R² = {r2:.6f})"
)

axes[0, 1].set_xlabel("Еталонний пріоритет, бали")
axes[0, 1].set_ylabel("Прогноз ANFIS, бали")
axes[0, 1].legend()

axes[1, 0].hist(
    errors,
    bins=20,
    color="seagreen",
    edgecolor="black",
    alpha=0.8
)

axes[1, 0].axvline(
    0,
    color="firebrick",
    linestyle="--"
)

axes[1, 0].set_title(
    "Розподіл похибок прогнозування"
)

axes[1, 0].set_xlabel("Похибка, бали")
axes[1, 0].set_ylabel("Частота")

axes[1, 1].bar(
    np.arange(1, len(abs_errors) + 1),
    abs_errors,
    color="steelblue"
)

axes[1, 1].axhline(
    mae,
    color="firebrick",
    linestyle="--",
    label=f"MAE = {mae:.4f}"
)

axes[1, 1].set_title(
    "Абсолютні похибки тестових прогнозів"
)

axes[1, 1].set_xlabel("Номер тестового запису")
axes[1, 1].set_ylabel("Абсолютна похибка, бали")
axes[1, 1].legend()

for ax in axes.ravel():
    ax.grid(alpha=0.25)

fig.suptitle(
    "Перевірка адекватності нейронечіткої мережі ANFIS",
    fontsize=17,
    fontweight="bold"
)

plt.savefig(
    "screenshots/08_test_results.png",
    dpi=200,
    bbox_inches="tight"
)

print("\n=== ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ ===")

print("data/test_predictions.csv")
print("data/test_metrics.csv")
print("screenshots/08_test_results.png")

plt.show()
