import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz
from sklearn.datasets import make_blobs
from pathlib import Path

# Каталог для збереження графіків
output_dir = Path(__file__).parent / "screenshots"
output_dir.mkdir(exist_ok=True)

# Генерація синтетичних даних
centers = [[15, 2], [40, 5], [75, 8]]

data, _ = make_blobs(
    n_samples=400,
    centers=centers,
    cluster_std=1.0,
    random_state=11
)

# Масштабування розкиду часу
data[:, 0] += np.random.default_rng(11).normal(
    0, 7, len(data)
)

# Обмеження допустимих значень
data[:, 0] = np.clip(data[:, 0], 1, None)
data[:, 1] = np.clip(data[:, 1], 0, 10)

print("=== Вхідні дані ===")
print("Кількість звернень:", len(data))
print("Кількість ознак:", data.shape[1])
print("\nПерші 10 звернень:")
print(np.round(data[:10], 2))

# Візуалізація вхідних даних
plt.figure(figsize=(10, 6))
plt.scatter(
    data[:, 0],
    data[:, 1],
    color="steelblue",
    alpha=0.7
)

plt.title("Згенеровані дані звернень до техпідтримки")
plt.xlabel("Час опрацювання, хв")
plt.ylabel("Рівень технічної складності")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "initial_data.png",
    dpi=200
)

plt.show()

# Нормалізація вхідних даних
from sklearn.preprocessing import MinMaxScaler

scaler = MinMaxScaler()
normalized_data = scaler.fit_transform(data)

# Параметри алгоритму FCM
n_clusters = 3
m = 3
error = 0.005
maxiter = 100

# Нечітка кластеризація
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    normalized_data.T,
    c=n_clusters,
    m=m,
    error=error,
    maxiter=maxiter,
    seed=11
)

# Повернення центрів до початкового масштабу
cluster_centers = scaler.inverse_transform(cntr)

# Визначення кластера за максимальною приналежністю
labels = np.argmax(u, axis=0)

print("\n=== Результати нечіткої кластеризації ===")
print("Кількість кластерів:", n_clusters)
print("Кількість ітерацій:", p)
print(f"Коефіцієнт FPC: {fpc:.4f}")

print("\nЦентри кластерів:")
for i, center in enumerate(cluster_centers):
    print(
        f"Кластер {i + 1}: "
        f"час = {center[0]:.2f} хв, "
        f"складність = {center[1]:.2f}"
    )

print("\nМатриця приналежності перших 10 звернень:")
print(np.round(u[:, :10].T, 4))


# Візуалізація результатів кластеризації
plt.figure(figsize=(10, 6))

colors = ["green", "orange", "red"]

cluster_names = [
    "Прості звернення",
    "Звернення середньої складності",
    "Складні звернення"
]

for i in range(n_clusters):
    cluster_points = data[labels == i]

    plt.scatter(
        cluster_points[:, 0],
        cluster_points[:, 1],
        color=colors[i],
        label=cluster_names[i],
        alpha=0.7
    )

# Відображення центрів кластерів
plt.scatter(
    cluster_centers[:, 0],
    cluster_centers[:, 1],
    color="black",
    marker="*",
    s=300,
    label="Центри кластерів",
    zorder=5
)

plt.title("Результати нечіткої кластеризації FCM")
plt.xlabel("Час опрацювання, хв")
plt.ylabel("Рівень технічної складності")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "fuzzy_clusters.png",
    dpi=200
)

plt.show()

# Дослідження зміни цільової функції
iterations = np.arange(1, len(jm) + 1)

print("\n=== Зміна цільової функції ===")
print("Ітерація | Значення цільової функції")

for i, value in enumerate(jm, start=1):
    print(f"{i:8d} | {value:.6f}")

print(f"\nПочаткове значення: {jm[0]:.6f}")
print(f"Кінцеве значення: {jm[-1]:.6f}")

reduction = (jm[0] - jm[-1]) / jm[0] * 100
print(f"Зменшення цільової функції: {reduction:.2f}%")

# Побудова графіка
plt.figure(figsize=(10, 6))

plt.plot(
    iterations,
    jm,
    marker="o",
    color="royalblue",
    linewidth=2
)

plt.title("Динаміка зміни цільової функції FCM")
plt.xlabel("Номер ітерації")
plt.ylabel("Значення цільової функції")
plt.xticks(iterations)
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "objective_function.png",
    dpi=200
)

plt.show()
