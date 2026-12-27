
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"

initial = np.load("models/initial_parameters.npz")
trained = np.load("models/trained_parameters.npz")

initial_centers = initial["centers"]
initial_sigmas = initial["sigmas"]

trained_centers = trained["centers"]
trained_sigmas = trained["sigmas"]

names = [
    "Критичність проблеми",
    "Кількість користувачів",
    "Тривалість проблеми"
]

terms = [
    "Низька",
    "Середня",
    "Висока"
]

colors = [
    "steelblue",
    "seagreen",
    "firebrick"
]
rows = []

for i in range(3):

    for j in range(3):

        rows.append({
            "Змінна": names[i],
            "Терм": terms[j],
            "Початковий центр": initial_centers[i, j],
            "Навчений центр": trained_centers[i, j],
            "Початкова ширина": initial_sigmas[i, j],
            "Навчена ширина": trained_sigmas[i, j]
        })

df = pd.DataFrame(rows)

print("=== АНАЛІЗ ФУНКЦІЙ ПРИНАЛЕЖНОСТІ ===")

print(
    df.round(4).to_string(index=False)
)

df.to_csv(
    "data/membership_parameters.csv",
    index=False,
    encoding="utf-8-sig"
)

center_change = np.abs(
    trained_centers - initial_centers
)

sigma_change = np.abs(
    trained_sigmas - initial_sigmas
)

print("\n=== ЗМІНИ ПАРАМЕТРІВ ===")

print(
    f"Середня абсолютна зміна центрів: "
    f"{center_change.mean():.6f}"
)

print(
    f"Максимальна зміна центрів: "
    f"{center_change.max():.6f}"
)

print(
    f"Середня абсолютна зміна ширини: "
    f"{sigma_change.mean():.6f}"
)

print(
    f"Максимальна зміна ширини: "
    f"{sigma_change.max():.6f}"
)

def gaussian(x, center, sigma):

    return np.exp(
        -0.5 * ((x - center) / sigma) ** 2
    )


x = np.linspace(0, 1, 500)

fig, axes = plt.subplots(
    2, 3,
    figsize=(18, 11),
    constrained_layout=True
)

for i in range(3):

    for j in range(3):

        axes[0, i].plot(
            x,
            gaussian(
                x,
                initial_centers[i, j],
                initial_sigmas[i, j]
            ),
            label=terms[j],
            color=colors[j],
            linewidth=2.5
        )

        axes[1, i].plot(
            x,
            gaussian(
                x,
                trained_centers[i, j],
                trained_sigmas[i, j]
            ),
            label=terms[j],
            color=colors[j],
            linewidth=2.5
        )

    axes[0, i].set_title(
        f"{names[i]}\nДо навчання"
    )

    axes[1, i].set_title(
        f"{names[i]}\nПісля навчання"
    )

for ax in axes.ravel():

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
    "Порівняння функцій приналежності "
    "до та після навчання ANFIS",
    fontsize=17,
    fontweight="bold"
)

plt.savefig(
    "screenshots/06_membership_comparison.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nРезультати збережено:")
print("data/membership_parameters.csv")
print("screenshots/06_membership_comparison.png")

plt.show()
