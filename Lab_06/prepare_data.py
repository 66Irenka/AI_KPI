
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

plt.rcParams["font.family"] = "DejaVu Sans"

df = pd.read_csv("data/support_dataset.csv")

X = df[
    ["severity", "affected_users", "duration"]
].to_numpy(dtype=np.float32)

X = X / np.array(
    [10, 1000, 48],
    dtype=np.float32
)

y = df["priority"].to_numpy(dtype=np.float32)
y = y / 100

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=11
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=11
)

np.savez(
    "data/prepared_data.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

print("=== ПІДГОТОВКА ДАНИХ ===")
print("Варіант: 11")
print(f"Загальна кількість записів: {len(X)}")

print("\n=== РОЗПОДІЛ ВИБІРКИ ===")
print(f"Навчальна вибірка: {X_train.shape}")
print(f"Валідаційна вибірка: {X_val.shape}")
print(f"Тестова вибірка: {X_test.shape}")

print("\n=== НОРМАЛІЗАЦІЯ ===")

names = [
    "Критичність проблеми",
    "Кількість користувачів",
    "Тривалість проблеми"
]

for i, name in enumerate(names):
    print(
        f"{name}: "
        f"min = {X[:, i].min():.4f}, "
        f"max = {X[:, i].max():.4f}"
    )

print(
    f"Пріоритет: "
    f"min = {y.min():.4f}, "
    f"max = {y.max():.4f}"
)

print("\n=== ПЕРШІ 5 НОРМАЛІЗОВАНИХ ЗАПИСІВ ===")

normalized_df = pd.DataFrame(
    X,
    columns=names
)

normalized_df["Пріоритет"] = y

print(normalized_df.head().round(4).to_string(index=False))

labels = [
    "Навчальна",
    "Валідаційна",
    "Тестова"
]

sizes = [
    len(X_train),
    len(X_val),
    len(X_test)
]

colors = [
    "steelblue",
    "seagreen",
    "darkorange"
]

plt.figure(figsize=(8, 6))

plt.pie(
    sizes,
    labels=labels,
    autopct="%1.0f%%",
    colors=colors,
    startangle=90,
    explode=(0.03, 0.03, 0.03)
)

plt.title("Розподіл даних для навчання нейронечіткої мережі")

plt.tight_layout()

plt.savefig(
    "screenshots/02_dataset_split.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nПідготовку даних завершено.")
print("Файл: data/prepared_data.npz")

plt.show()
