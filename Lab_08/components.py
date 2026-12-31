import numpy as np
import pandas as pd
from pathlib import Path

# Розміри монтажного простору, мм
BOARD_WIDTH = 100
BOARD_HEIGHT = 80

# Позначення, назва, ширина та висота радіоелементів
COMPONENTS = [
    ("E1", "Мікроконтролер", 20, 20),
    ("E2", "Блок живлення", 25, 20),
    ("E3", "Модуль пам'яті", 15, 10),
    ("E4", "Конденсатор", 10, 10),
    ("E5", "Резисторний блок", 12, 8),
    ("E6", "Транзисторний модуль", 15, 12),
    ("E7", "Роз'єм живлення", 18, 10),
    ("E8", "Інтерфейсний модуль", 20, 15),
    ("E9", "Датчик", 10, 8),
    ("E10", "Стабілізатор напруги", 15, 15),
]

N_COMPONENTS = len(COMPONENTS)

WIDTHS = np.array([c[2] for c in COMPONENTS], dtype=float)
HEIGHTS = np.array([c[3] for c in COMPONENTS], dtype=float)

# Зв'язки між компонентами:
# номер першого елемента, номер другого, кількість зв'язків
CONNECTIONS = [
    (1, 2, 4),
    (1, 3, 6),
    (1, 4, 2),
    (1, 5, 3),
    (1, 6, 4),
    (1, 8, 5),
    (1, 9, 3),
    (2, 4, 3),
    (2, 7, 5),
    (2, 10, 4),
    (3, 8, 2),
    (4, 10, 2),
    (5, 6, 3),
    (6, 10, 2),
    (8, 9, 3),
    (7, 10, 3),
]

# Формування симетричної матриці зв'язків
CONNECTION_MATRIX = np.zeros(
    (N_COMPONENTS, N_COMPONENTS), dtype=int
)

for i, j, weight in CONNECTIONS:
    CONNECTION_MATRIX[i - 1, j - 1] = weight
    CONNECTION_MATRIX[j - 1, i - 1] = weight


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)

    components_df = pd.DataFrame(
        COMPONENTS,
        columns=["Позначення", "Назва", "Ширина", "Висота"]
    )

    components_df["Площа"] = WIDTHS * HEIGHTS

    labels = [c[0] for c in COMPONENTS]

    matrix_df = pd.DataFrame(
        CONNECTION_MATRIX,
        index=labels,
        columns=labels
    )

    board_area = BOARD_WIDTH * BOARD_HEIGHT
    components_area = np.sum(WIDTHS * HEIGHTS)
    density = components_area / board_area * 100

    print("=" * 60)
    print("ВИХІДНІ ДАНІ ЗАДАЧІ РОЗМІЩЕННЯ РАДІОЕЛЕМЕНТІВ")
    print("=" * 60)

    print(f"Розміри корпусу: {BOARD_WIDTH} x {BOARD_HEIGHT} мм")
    print(f"Кількість радіоелементів: {N_COMPONENTS}")
    print(f"Площа монтажного простору: {board_area} мм²")
    print(f"Загальна площа елементів: {components_area:.2f} мм²")
    print(f"Щільність заповнення: {density:.2f}%")
    print(f"Кількість зв'язаних пар: {len(CONNECTIONS)}")
    print(f"Загальна кількість зв'язків: {CONNECTION_MATRIX.sum() // 2}")

    print("\nХарактеристики радіоелементів:")
    print(components_df.to_string(index=False))

    print("\nМатриця зв'язків:")
    print(matrix_df)

    components_df.to_csv(
        data_dir / "components.csv",
        index=False,
        encoding="utf-8-sig"
    )

    matrix_df.to_csv(
        data_dir / "connection_matrix.csv",
        encoding="utf-8-sig"
    )

    print("\nВихідні дані успішно збережено.")
