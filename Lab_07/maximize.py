
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from functions import function_2d
from genetic_algorithm import GeneticAlgorithm


# Параметри генетичного алгоритму
ga = GeneticAlgorithm(
    function=function_2d,
    bounds=[(-4, 1), (-4, 1)],
    population_size=10,
    generations=100,
    crossover_rate=0.8,
    mutation_rate=0.1,
    maximize=True,
    seed=11
)

# Запуск алгоритму
best_individual, best_value, history = ga.run()
best_x, best_y = best_individual

# Теоретична перевірка
reference_value = 1.0
error = abs(best_value - reference_value)

# Виведення результатів
print("=" * 55)
print("МАКСИМІЗАЦІЯ ФУНКЦІЇ ДВОХ ЗМІННИХ")
print("=" * 55)

print("Варіант: 11")
print("Область пошуку: x, y належать [-4; 1]")
print("Розмір популяції: 10")
print("Кількість поколінь: 100")

print("\nРезультати генетичного алгоритму:")
print(f"x = {best_x:.8f}")
print(f"y = {best_y:.8f}")
print(f"f(x, y) = {best_value:.10f}")

print("\nТеоретична перевірка:")
print(f"Максимальне значення: {reference_value:.10f}")
print(f"Абсолютна похибка: {error:.12f}")
print(f"Відносна похибка: {error * 100:.10f}%")

# Збереження історії поколінь
df = pd.DataFrame({
    "generation": [h["generation"] for h in history],
    "best_value": [h["best_value"] for h in history],
    "mean_value": [h["mean_value"] for h in history],
    "best_x": [h["best_individual"][0] for h in history],
    "best_y": [h["best_individual"][1] for h in history],
    "diversity": [h["diversity"] for h in history]
})

df.to_csv("data/maximization_history.csv", index=False)

plt.rcParams["font.family"] = "DejaVu Sans"

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10),
    constrained_layout=True
)

fig.suptitle(
    "Максимізація функції двох змінних",
    fontsize=18,
    fontweight="bold"
)

# Формування координатної сітки
x = np.linspace(-4, 1, 200)
y = np.linspace(-4, 1, 200)

X, Y = np.meshgrid(x, y)
Z = function_2d(X, Y)

# Контурний графік
contour = axes[0, 0].contourf(
    X, Y, Z,
    levels=30,
    cmap="viridis"
)

axes[0, 0].scatter(
    best_x, best_y,
    color="red",
    s=90,
    edgecolors="white",
    label="Знайдений максимум"
)

axes[0, 0].set_title("Контурний графік цільової функції")
axes[0, 0].set_xlabel("Змінна x")
axes[0, 0].set_ylabel("Змінна y")
axes[0, 0].legend()

fig.colorbar(
    contour,
    ax=axes[0, 0],
    label="Значення функції"
)

# Динаміка цільової функції
axes[0, 1].plot(
    df["generation"], df["best_value"],
    color="green",
    label="Найкраще значення"
)

axes[0, 1].plot(
    df["generation"], df["mean_value"],
    color="orange",
    label="Середнє значення"
)

axes[0, 1].axhline(
    1,
    color="red",
    linestyle="--",
    label="Теоретичний максимум"
)

axes[0, 1].set_title("Динаміка цільової функції")
axes[0, 1].set_xlabel("Номер покоління")
axes[0, 1].set_ylabel("Значення функції")
axes[0, 1].legend()

# Динаміка координат найкращої особини
axes[1, 0].plot(
    df["generation"], df["best_x"],
    color="royalblue",
    label="Координата x"
)

axes[1, 0].plot(
    df["generation"], df["best_y"],
    color="purple",
    label="Координата y"
)

axes[1, 0].set_title("Динаміка найкращої особини")
axes[1, 0].set_xlabel("Номер покоління")
axes[1, 0].set_ylabel("Значення координат")
axes[1, 0].legend()

# Різноманітність популяції
axes[1, 1].plot(
    df["generation"], df["diversity"],
    color="teal"
)

axes[1, 1].set_title("Різноманітність популяції")
axes[1, 1].set_xlabel("Номер покоління")
axes[1, 1].set_ylabel("Середня відстань між особинами")

for ax in axes.flat:
    ax.grid(True, alpha=0.3)

fig.savefig(
    "screenshots/03_maximization.png",
    dpi=200,
    bbox_inches="tight"
)

# Побудова тривимірної поверхні
fig3d = plt.figure(figsize=(12, 9))
ax = fig3d.add_subplot(111, projection="3d")

surface = ax.plot_surface(
    X, Y, Z,
    cmap="viridis",
    alpha=0.85
)

ax.scatter(
    best_x, best_y, best_value,
    color="red",
    s=100,
    depthshade=False,
    label="Знайдений максимум"
)

ax.set_title(
    "Поверхня цільової функції двох змінних",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Змінна x")
ax.set_ylabel("Змінна y")
ax.set_zlabel("Значення f(x, y)")
ax.legend()
ax.view_init(elev=30, azim=135)

fig3d.colorbar(
    surface,
    ax=ax,
    shrink=0.6,
    label="Значення функції"
)

fig3d.savefig(
    "screenshots/04_surface.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nІсторію збережено: data/maximization_history.csv")
print("Графіки збережено: screenshots/03_maximization.png")
print("Поверхню збережено: screenshots/04_surface.png")

plt.show()
