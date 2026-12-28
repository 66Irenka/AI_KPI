
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import minimize_scalar
from functions import function_1d
from genetic_algorithm import GeneticAlgorithm


# Параметри генетичного алгоритму
ga = GeneticAlgorithm(
    function=function_1d,
    bounds=[(-4, 1)],
    population_size=10,
    generations=100,
    crossover_rate=0.8,
    mutation_rate=0.1,
    maximize=False,
    seed=11
)

# Запуск алгоритму
best_individual, best_value, history = ga.run()
best_x = best_individual[0]

# Незалежна чисельна перевірка
grid = np.linspace(-4, 1, 10001)
index = np.argmin(function_1d(grid))

left = grid[max(0, index - 1)]
right = grid[min(len(grid) - 1, index + 1)]

reference = minimize_scalar(
    function_1d,
    bounds=(left, right),
    method="bounded"
)

reference_x = min(
    [-4, 1, reference.x],
    key=function_1d
)

reference_value = function_1d(reference_x)
error = abs(best_value - reference_value)

# Виведення результатів
print("=" * 55)
print("МІНІМІЗАЦІЯ ФУНКЦІЇ ОДНІЄЇ ЗМІННОЇ")
print("=" * 55)

print("Варіант: 11")
print("Область пошуку: [-4; 1]")
print("Розмір популяції: 10")
print("Кількість поколінь: 100")

print("\nРезультати генетичного алгоритму:")
print(f"x = {best_x:.8f}")
print(f"f(x) = {best_value:.8f}")

print("\nРезультати чисельної перевірки:")
print(f"x = {reference_x:.8f}")
print(f"f(x) = {reference_value:.8f}")
print(f"Абсолютна похибка: {error:.8f}")

# Збереження історії поколінь
df = pd.DataFrame({
    "generation": [h["generation"] for h in history],
    "best_value": [h["best_value"] for h in history],
    "mean_value": [h["mean_value"] for h in history],
    "best_x": [h["best_individual"][0] for h in history],
    "diversity": [h["diversity"] for h in history]
})

df.to_csv("data/minimization_history.csv", index=False)

# Побудова графіків
plt.rcParams["font.family"] = "DejaVu Sans"

fig, axes = plt.subplots(
    2, 2,
    figsize=(15, 10),
    constrained_layout=True
)

fig.suptitle(
    "Мінімізація функції однієї змінної",
    fontsize=18,
    fontweight="bold"
)

# Графік цільової функції
x = np.linspace(-4, 1, 1000)

axes[0, 0].plot(
    x, function_1d(x),
    color="royalblue",
    label="Цільова функція"
)

axes[0, 0].scatter(
    best_x, best_value,
    color="red",
    s=80,
    zorder=5,
    label="Знайдений мінімум"
)

axes[0, 0].set_title("Графік цільової функції")
axes[0, 0].set_xlabel("Змінна x")
axes[0, 0].set_ylabel("Значення f(x)")
axes[0, 0].legend()

# Динаміка цільової функції
axes[0, 1].plot(
    df["generation"], df["best_value"],
    color="green",
    label="Найкраще значення"
)

axes[0, 1].plot(
    df["generation"], df["mean_value"],
    color="orange",
    alpha=0.8,
    label="Середнє значення"
)

axes[0, 1].set_title("Динаміка цільової функції")
axes[0, 1].set_xlabel("Номер покоління")
axes[0, 1].set_ylabel("Значення функції")
axes[0, 1].legend()

# Динаміка найкращої особини
axes[1, 0].plot(
    df["generation"], df["best_x"],
    color="purple"
)

axes[1, 0].axhline(
    reference_x,
    color="red",
    linestyle="--",
    label="Чисельний розв'язок"
)

axes[1, 0].set_title("Динаміка найкращої особини")
axes[1, 0].set_xlabel("Номер покоління")
axes[1, 0].set_ylabel("Значення x")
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

plt.savefig(
    "screenshots/02_minimization.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nІсторію збережено: data/minimization_history.csv")
print("Графіки збережено: screenshots/02_minimization.png")

plt.show()
