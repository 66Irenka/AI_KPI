
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from matplotlib.patches import FancyBboxPatch
from anfis import ANFIS

plt.rcParams["font.family"] = "DejaVu Sans"

tf.keras.utils.set_random_seed(11)

model = ANFIS()

model(tf.zeros((1, 3)))

# ==========================================
# Візуалізація архітектури ANFIS
# ==========================================

fig, ax = plt.subplots(figsize=(16, 9))

ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")

layers = [
    (0.2, "Вхідні\nзмінні", 3, "#607D8B"),
    (2.5, "Фазифікація", 9, "#4682B4"),
    (4.8, "Нечіткі\nправила", 27, "#2E8B57"),
    (7.1, "Нормалізація\nваг", 27, "#20B2AA"),
    (9.4, "Функції\nСугено", 27, "#9370DB"),
    (11.7, "Агрегація", 1, "#DAA520"),
    (14.0, "Пріоритет\nзвернення", 1, "#CD5C5C")
]

for i, (x, title, count, color) in enumerate(layers):

    box = FancyBboxPatch(
        (x, 3.5),
        1.8,
        3,
        boxstyle="round,pad=0.08",
        facecolor=color,
        edgecolor="black",
        alpha=0.85
    )

    ax.add_patch(box)

    ax.text(
        x + 0.9,
        5.5,
        title,
        ha="center",
        va="center",
        fontsize=11,
        color="white",
        fontweight="bold"
    )

    ax.text(
        x + 0.9,
        4.3,
        str(count),
        ha="center",
        va="center",
        fontsize=18,
        color="white",
        fontweight="bold"
    )

    if 1 <= i <= 5:

        ax.text(
            x + 0.9,
            7,
            f"Шар {i}",
            ha="center",
            fontsize=12,
            fontweight="bold"
        )

    if i < len(layers) - 1:

        next_x = layers[i + 1][0]

        ax.annotate(
            "",
            xy=(next_x, 5),
            xytext=(x + 1.8, 5),
            arrowprops=dict(
                arrowstyle="->",
                lw=2,
                color="black"
            )
        )

ax.text(
    8,
    2,
    "3 входи | 9 функцій приналежності | "
    "27 правил | 126 навчальних параметрів",
    ha="center",
    fontsize=13
)

ax.set_title(
    "Архітектура гібридної нейронечіткої мережі ANFIS",
    fontsize=18,
    fontweight="bold",
    pad=20
)

plt.tight_layout()

plt.savefig(
    "screenshots/03_anfis_architecture.png",
    dpi=200,
    bbox_inches="tight"
)

# ==========================================
# Початкові функції приналежності
# ==========================================

centers = model.centers.numpy()

sigmas = (
    np.exp(model.log_sigmas.numpy()) + 1e-6
)

x = np.linspace(0, 1, 500)

titles = [
    "Критичність проблеми",
    "Кількість постраждалих користувачів",
    "Тривалість проблеми"
]

labels = [
    "Низька",
    "Середня",
    "Висока"
]

colors = [
    "steelblue",
    "seagreen",
    "firebrick"
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

for i, ax in enumerate(axes):

    for j in range(3):

        mu = np.exp(
            -0.5 * (
                (x - centers[i, j])
                / sigmas[i, j]
            ) ** 2
        )

        ax.plot(
            x,
            mu,
            label=labels[j],
            color=colors[j],
            linewidth=2.5
        )

    ax.set_title(titles[i], fontsize=12)

    ax.set_xlabel(
        "Нормалізоване значення"
    )

    ax.set_ylabel(
        "Ступінь приналежності"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)

    ax.legend()
    ax.grid(alpha=0.3)

fig.suptitle(
    "Початкові гаусові функції приналежності",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

plt.savefig(
    "screenshots/04_initial_membership_functions.png",
    dpi=200,
    bbox_inches="tight"
)

print("=== ВІЗУАЛІЗАЦІЯ ANFIS ===")

print("\nПочаткові центри функцій:")
print(centers)

print("\nПочаткові параметри ширини:")
print(sigmas.round(4))

print("\nСтруктуру мережі збережено:")
print("screenshots/03_anfis_architecture.png")

print("\nФункції приналежності збережено:")
print("screenshots/04_initial_membership_functions.png")

plt.show()
