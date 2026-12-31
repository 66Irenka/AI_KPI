import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from matplotlib.patches import Rectangle

from components import (
    BOARD_WIDTH,
    BOARD_HEIGHT,
    COMPONENTS,
    CONNECTIONS,
    WIDTHS,
    HEIGHTS
)

from fitness import (
    fitness,
    total_overlap,
    total_wire_length
)

from genetic_algorithm import GeneticAlgorithm


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"

DATA_DIR.mkdir(exist_ok=True)
SCREENSHOTS_DIR.mkdir(exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"

COLORS = plt.get_cmap("tab10").colors


def draw_layout(ax, positions, title):
    """Побудова схеми розміщення радіоелементів."""

    ax.add_patch(Rectangle(
        (0, 0),
        BOARD_WIDTH,
        BOARD_HEIGHT,
        facecolor="#f1f5f2",
        edgecolor="black",
        linewidth=2
    ))

    # Візуалізація зв'язків
    for i, j, weight in CONNECTIONS:

        x1, y1 = positions[i - 1]
        x2, y2 = positions[j - 1]

        ax.plot(
            [x1, x2],
            [y1, y2],
            color="gray",
            linewidth=0.5 + weight * 0.2,
            alpha=0.6,
            linestyle="--",
            zorder=2
        )

    # Візуалізація компонентів
    for i, (x, y) in enumerate(positions):

        width = WIDTHS[i]
        height = HEIGHTS[i]

        ax.add_patch(Rectangle(
            (x - width / 2, y - height / 2),
            width,
            height,
            facecolor=COLORS[i],
            edgecolor="black",
            alpha=0.8,
            linewidth=1.2,
            zorder=3
        ))

        ax.text(
            x, y,
            COMPONENTS[i][0],
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            zorder=4
        )

    ax.set_xlim(-2, BOARD_WIDTH + 2)
    ax.set_ylim(-2, BOARD_HEIGHT + 2)

    ax.set_aspect("equal")
    ax.set_xlabel("Координата X, мм")
    ax.set_ylabel("Координата Y, мм")

    ax.set_title(
        f"{title}\n"
        f"Перекриття: {total_overlap(positions):.4f} мм²\n"
        f"Довжина з'єднань: "
        f"{total_wire_length(positions):.2f} мм"
    )

    ax.grid(alpha=0.2)


def plot_layouts(initial, best):
    """Порівняння схем до та після оптимізації."""

    fig, axes = plt.subplots(
        1, 2,
        figsize=(15, 7)
    )

    draw_layout(
        axes[0],
        initial,
        "Початкове розміщення"
    )

    draw_layout(
        axes[1],
        best,
        "Оптимізоване розміщення"
    )

    fig.suptitle(
        "Оптимізація розміщення радіоелементів",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        SCREENSHOTS_DIR / "01_layout_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )


def plot_history(history_df):
    """Аналіз динаміки генетичного алгоритму."""

    generations = history_df["generation"]

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10)
    )

    # Цільова функція
    axes[0, 0].plot(
        generations,
        history_df["best_fitness"],
        label="Найкраще значення",
        color="blue"
    )

    axes[0, 0].plot(
        generations,
        history_df["mean_fitness"],
        label="Середнє значення",
        color="orange",
        alpha=0.7
    )

    axes[0, 0].set_title("Динаміка цільової функції")
    axes[0, 0].set_ylabel("Значення цільової функції")
    axes[0, 0].legend()

    # Площа перекриттів
    axes[0, 1].plot(
        generations,
        history_df["overlap"],
        color="red"
    )

    axes[0, 1].set_title("Зменшення площі перекриттів")
    axes[0, 1].set_ylabel("Площа перекриттів, мм²")

    # Довжина з'єднань
    axes[1, 0].plot(
        generations,
        history_df["wire_length"],
        color="green"
    )

    axes[1, 0].set_title("Динаміка довжини з'єднань")
    axes[1, 0].set_ylabel("Довжина з'єднань, мм")

    # Різноманітність популяції
    axes[1, 1].plot(
        generations,
        history_df["diversity"],
        color="purple"
    )

    axes[1, 1].set_title("Різноманітність популяції")
    axes[1, 1].set_ylabel("Різноманітність, мм")

    for ax in axes.flat:
        ax.set_xlabel("Номер покоління")
        ax.grid(alpha=0.3)

    fig.suptitle(
        "Динаміка процесу генетичної оптимізації",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        SCREENSHOTS_DIR / "02_optimization_history.png",
        dpi=200,
        bbox_inches="tight"
    )


def plot_comparison(initial, best):
    """Порівняння показників ефективності."""

    metrics = [
        (
            "Площа перекриттів",
            "Площа, мм²",
            total_overlap(initial),
            total_overlap(best)
        ),
        (
            "Довжина з'єднань",
            "Довжина, мм",
            total_wire_length(initial),
            total_wire_length(best)
        ),
        (
            "Цільова функція",
            "Значення",
            fitness(initial),
            fitness(best)
        )
    ]

    fig, axes = plt.subplots(
        1, 3,
        figsize=(15, 5)
    )

    for ax, (title, ylabel, before, after) in zip(
        axes, metrics
    ):

        bars = ax.bar(
            ["До", "Після"],
            [before, after],
            color=["#d97757", "#39966d"]
        )

        ax.bar_label(
            bars,
            fmt="%.4f",
            padding=4
        )

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(before, after) * 1.2)
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Порівняльний аналіз результатів оптимізації",
        fontsize=16,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        SCREENSHOTS_DIR / "03_metrics_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )


def save_results(initial, best, history_df):
    """Збереження результатів у CSV-файли."""

    history_df.to_csv(
        DATA_DIR / "optimization_history.csv",
        index=False,
        encoding="utf-8-sig"
    )

    positions_df = pd.DataFrame({
        "Позначення": [c[0] for c in COMPONENTS],
        "Назва": [c[1] for c in COMPONENTS],
        "Ширина": WIDTHS,
        "Висота": HEIGHTS,
        "Початкова X": initial[:, 0],
        "Початкова Y": initial[:, 1],
        "Оптимізована X": best[:, 0],
        "Оптимізована Y": best[:, 1]
    })

    positions_df.to_csv(
        DATA_DIR / "component_positions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = pd.DataFrame({
        "Показник": [
            "Площа перекриттів",
            "Довжина з'єднань",
            "Цільова функція"
        ],
        "До оптимізації": [
            total_overlap(initial),
            total_wire_length(initial),
            fitness(initial)
        ],
        "Після оптимізації": [
            total_overlap(best),
            total_wire_length(best),
            fitness(best)
        ]
    })

    summary["Зменшення, %"] = (
        (
            summary["До оптимізації"]
            - summary["Після оптимізації"]
        )
        / summary["До оптимізації"] * 100
    )

    summary.to_csv(
        DATA_DIR / "optimization_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return summary


def main():

    print("=" * 65)
    print("ОПТИМІЗАЦІЯ РОЗМІЩЕННЯ РАДІОЕЛЕМЕНТІВ")
    print("=" * 65)

    ga = GeneticAlgorithm(
        population_size=100,
        generations=500,
        crossover_rate=0.9,
        mutation_rate=0.2,
        tournament_size=3,
        elite_size=2,
        patience=100,
        seed=11
    )

    initial, best, history, reason = ga.run()

    history_df = pd.DataFrame(history)

    summary = save_results(
        initial,
        best,
        history_df
    )

    plot_layouts(initial, best)
    plot_history(history_df)
    plot_comparison(initial, best)

    print("\nПІДСУМКОВІ РЕЗУЛЬТАТИ")
    print("=" * 65)

    print(f"Кількість поколінь: {len(history)}")
    print(f"Причина зупинки: {reason}")

    print(summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}"
    ))

    feasible = (
        total_overlap(best) <= 1e-9
        and np.isfinite(fitness(best))
    )

    print(
        "\nДопустиме розміщення:",
        "Так" if feasible else "Ні"
    )

    print("\nCSV-файли збережено в папці data.")
    print("Графіки збережено в папці screenshots.")

    plt.show()


if __name__ == "__main__":
    main()
