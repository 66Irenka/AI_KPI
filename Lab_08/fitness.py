import numpy as np

from components import (
    BOARD_WIDTH,
    BOARD_HEIGHT,
    WIDTHS,
    HEIGHTS,
    N_COMPONENTS,
    CONNECTION_MATRIX
)

# Індекси унікальних пар компонентів
I, J = np.triu_indices(N_COMPONENTS, k=1)

# Ваги зв'язків
WEIGHTS = CONNECTION_MATRIX[I, J]

# Верхня межа сумарної довжини з'єднань
L_MAX = np.hypot(BOARD_WIDTH, BOARD_HEIGHT) * WEIGHTS.sum()

# Площа монтажного простору
BOARD_AREA = BOARD_WIDTH * BOARD_HEIGHT

# Ваговий коефіцієнт штрафу за перекриття
PENALTY_WEIGHT = 100.0


def repair_positions(positions):
    """Обмеження координат межами корпусу."""
    positions = np.asarray(positions, dtype=float).copy()

    positions[:, 0] = np.clip(
        positions[:, 0],
        WIDTHS / 2,
        BOARD_WIDTH - WIDTHS / 2
    )

    positions[:, 1] = np.clip(
        positions[:, 1],
        HEIGHTS / 2,
        BOARD_HEIGHT - HEIGHTS / 2
    )

    return positions


def total_wire_length(positions):
    """Сумарна зважена довжина з'єднань."""
    positions = np.asarray(positions)

    distances = np.linalg.norm(
        positions[I] - positions[J],
        axis=1
    )

    return float(np.sum(distances * WEIGHTS))


def total_overlap(positions):
    """Сумарна площа попарних перекриттів."""
    positions = np.asarray(positions)

    left = positions[:, 0] - WIDTHS / 2
    right = positions[:, 0] + WIDTHS / 2

    bottom = positions[:, 1] - HEIGHTS / 2
    top = positions[:, 1] + HEIGHTS / 2

    overlap_x = np.maximum(
        0,
        np.minimum(right[I], right[J])
        - np.maximum(left[I], left[J])
    )

    overlap_y = np.maximum(
        0,
        np.minimum(top[I], top[J])
        - np.maximum(bottom[I], bottom[J])
    )

    return float(np.sum(overlap_x * overlap_y))



def fitness(positions):
    """Цільова функція, яку необхідно мінімізувати."""
    positions = np.asarray(positions)

    if not np.allclose(
        positions,
        repair_positions(positions),
        rtol=0,
        atol=1e-9
    ):
        return float("inf")

    length = total_wire_length(positions)
    overlap = total_overlap(positions)

    normalized_length = length / L_MAX
    normalized_overlap = overlap / BOARD_AREA

    return (
    normalized_length
    + PENALTY_WEIGHT * normalized_overlap
    + (1.0 if overlap > 1e-9 else 0.0)
)


if __name__ == "__main__":

    # Тестове розміщення з перекриттями
    overlapping = np.tile(
        [50.0, 40.0],
        (N_COMPONENTS, 1)
    )

    # Тестове розміщення без перекриттів
    non_overlapping = np.array([
        [10, 10],
        [35, 10],
        [60, 10],
        [80, 10],
        [10, 35],
        [30, 35],
        [55, 35],
        [80, 35],
        [10, 60],
        [35, 60]
    ], dtype=float)

    tests = [
        ("Розміщення з перекриттями", overlapping),
        ("Розміщення без перекриттів", non_overlapping)
    ]

    print("=" * 60)
    print("ПЕРЕВІРКА ФУНКЦІЇ ПРИСТОСОВАНОСТІ")
    print("=" * 60)

    for name, positions in tests:
        print(f"\n{name}:")
        print(
            f"Площа перекриттів: "
            f"{total_overlap(positions):.4f} мм²"
        )
        print(
            f"Довжина з'єднань: "
            f"{total_wire_length(positions):.4f} мм"
        )
        print(
            f"Значення цільової функції: "
            f"{fitness(positions):.6f}"
        )

    print("\nПеревірку завершено.")
