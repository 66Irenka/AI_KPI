import os
import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz

os.makedirs("screenshots", exist_ok=True)

# Варіант 11. Еталонні функції

x = np.linspace(0, 20, 1001)

y = np.sin((x - 2) / 2) * x * np.sin(x - 3)

z = np.cos(y + x / 2)

# Побудова графіків еталонних функцій

plt.figure(figsize=(12, 8))

plt.subplot(2, 1, 1)
plt.plot(x, y, label="y(x)")
plt.title("Графік функції y(x)")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(x, z, label="z(x, y)")
plt.title("Графік еталонної функції z(x, y)")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("screenshots/reference_functions.png", dpi=300)
plt.show()

# Побудова трикутних функцій приналежності

x_range = np.linspace(0, 20, 1001)
y_range = np.linspace(y.min(), y.max(), 1001)
z_range = np.linspace(-1, 1, 1001)


def create_triangular_mfs(universe, count):
    centers = np.linspace(universe.min(), universe.max(), count)
    step = centers[1] - centers[0]

    membership_functions = []

    for center in centers:
        mf = fuzz.trimf(
            universe,
            [center - step, center, center + step]
        )
        membership_functions.append(mf)

    return membership_functions


x_tri = create_triangular_mfs(x_range, 6)
y_tri = create_triangular_mfs(y_range, 6)
z_tri = create_triangular_mfs(z_range, 9)

# Графічне представлення функцій приналежності

plt.figure(figsize=(12, 10))

plt.subplot(3, 1, 1)

for i, mf in enumerate(x_tri):
    plt.plot(x_range, mf, label=f"X{i + 1}")

plt.title("Трикутні функції приналежності змінної x")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 2)

for i, mf in enumerate(y_tri):
    plt.plot(y_range, mf, label=f"Y{i + 1}")

plt.title("Трикутні функції приналежності змінної y")
plt.xlabel("y")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)

for i, mf in enumerate(z_tri):
    plt.plot(z_range, mf, label=f"Z{i + 1}")

plt.title("Трикутні функції приналежності змінної z")
plt.xlabel("z")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("screenshots/triangular_mfs.png", dpi=300)
plt.show()

# Формування бази нечітких правил

x_centers = np.linspace(x_range.min(), x_range.max(), 6)
y_centers = np.linspace(y_range.min(), y_range.max(), 6)

rule_table = np.zeros((6, 6), dtype=int)

for i, xc in enumerate(x_centers):
    for j, yc in enumerate(y_centers):

        z_value = np.cos(yc + xc / 2)

        degrees = [
            fuzz.interp_membership(z_range, mf, z_value)
            for mf in z_tri
        ]

        rule_table[i, j] = np.argmax(degrees) + 1

# Виведення таблиці правил

print("\n=== Таблиця нечітких правил ===\n")

print("     " + "  ".join(f"Y{j+1}" for j in range(6)))

for i in range(6):
    row = "  ".join(f"Z{value}" for value in rule_table[i])
    print(f"X{i+1}   {row}")

print("\nЗагальна кількість правил:", rule_table.size)


# Нечітке виведення за алгоритмом Мамдані

def fuzzy_model(x_value, y_value, x_mfs, y_mfs,
                z_mfs, diagonal_only=False):

    x_degrees = [
        fuzz.interp_membership(x_range, mf, x_value)
        for mf in x_mfs
    ]

    y_degrees = [
        fuzz.interp_membership(y_range, mf, y_value)
        for mf in y_mfs
    ]

    aggregated = np.zeros_like(z_range)

    for i in range(6):
        for j in range(6):

            if diagonal_only and i != j:
                continue

            activation = min(x_degrees[i], y_degrees[j])

            output_index = rule_table[i, j] - 1

            activated_mf = np.fmin(
                activation, z_mfs[output_index]
            )

            aggregated = np.fmax(
                aggregated, activated_mf
            )

    if np.max(aggregated) == 0:
        return np.nan

    return fuzz.defuzz(z_range, aggregated, "centroid")


# Моделювання з трикутними функціями

z_tri_model = np.array([
    fuzzy_model(xi, yi, x_tri, y_tri, z_tri)
    for xi, yi in zip(x, y)
])

# Порівняння еталонної та нечіткої моделей

plt.figure(figsize=(12, 6))

plt.plot(x, z, label="Еталонна функція")
plt.plot(
    x, z_tri_model, "--",
    label="Нечітка модель (трикутні функції)"
)

plt.title("Моделювання функції за алгоритмом Мамдані")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/triangular_model.png", dpi=300)
plt.show()

# Побудова трапецієподібних функцій приналежності

def create_trapezoidal_mfs(universe, count):
    centers = np.linspace(
        universe.min(), universe.max(), count
    )
    step = centers[1] - centers[0]

    membership_functions = []

    for center in centers:
        mf = fuzz.trapmf(
            universe,
            [
                center - step,
                center - step / 4,
                center + step / 4,
                center + step
            ]
        )
        membership_functions.append(mf)

    return membership_functions


x_trap = create_trapezoidal_mfs(x_range, 6)
y_trap = create_trapezoidal_mfs(y_range, 6)
z_trap = create_trapezoidal_mfs(z_range, 9)

# Графічне представлення функцій приналежності

plt.figure(figsize=(12, 10))

plt.subplot(3, 1, 1)

for i, mf in enumerate(x_trap):
    plt.plot(x_range, mf, label=f"X{i + 1}")

plt.title("Трапецієподібні функції приналежності змінної x")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 2)

for i, mf in enumerate(y_trap):
    plt.plot(y_range, mf, label=f"Y{i + 1}")

plt.title("Трапецієподібні функції приналежності змінної y")
plt.xlabel("y")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)

for i, mf in enumerate(z_trap):
    plt.plot(z_range, mf, label=f"Z{i + 1}")

plt.title("Трапецієподібні функції приналежності змінної z")
plt.xlabel("z")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("screenshots/trapezoidal_mfs.png", dpi=300)
plt.show()

# Моделювання з трапецієподібними функціями

z_trap_model = np.array([
    fuzzy_model(xi, yi, x_trap, y_trap, z_trap)
    for xi, yi in zip(x, y)
])

# Порівняння еталонної та нечіткої моделей

plt.figure(figsize=(12, 6))

plt.plot(x, z, label="Еталонна функція")

plt.plot(
    x, z_trap_model, "--",
    label="Нечітка модель (трапецієподібні функції)"
)

plt.title("Моделювання з трапецієподібними функціями")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/trapezoidal_model.png", dpi=300)
plt.show()

# Побудова функцій приналежності Гауса

def create_gaussian_mfs(universe, count):
    centers = np.linspace(
        universe.min(), universe.max(), count
    )

    step = centers[1] - centers[0]
    sigma = step / 2

    membership_functions = []

    for center in centers:
        mf = fuzz.gaussmf(universe, center, sigma)
        membership_functions.append(mf)

    return membership_functions


x_gauss = create_gaussian_mfs(x_range, 6)
y_gauss = create_gaussian_mfs(y_range, 6)
z_gauss = create_gaussian_mfs(z_range, 9)

# Графічне представлення функцій приналежності

plt.figure(figsize=(12, 10))

plt.subplot(3, 1, 1)

for i, mf in enumerate(x_gauss):
    plt.plot(x_range, mf, label=f"X{i + 1}")

plt.title("Функції приналежності Гауса змінної x")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 2)

for i, mf in enumerate(y_gauss):
    plt.plot(y_range, mf, label=f"Y{i + 1}")

plt.title("Функції приналежності Гауса змінної y")
plt.xlabel("y")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(3, 1, 3)

for i, mf in enumerate(z_gauss):
    plt.plot(z_range, mf, label=f"Z{i + 1}")

plt.title("Функції приналежності Гауса змінної z")
plt.xlabel("z")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("screenshots/gaussian_mfs.png", dpi=300)
plt.show()

# Моделювання з функціями приналежності Гауса

z_gauss_model = np.array([
    fuzzy_model(xi, yi, x_gauss, y_gauss, z_gauss)
    for xi, yi in zip(x, y)
])

# Порівняння еталонної та нечіткої моделей

plt.figure(figsize=(12, 6))

plt.plot(x, z, label="Еталонна функція")

plt.plot(
    x, z_gauss_model, "--",
    label="Нечітка модель (функції Гауса)"
)

plt.title("Моделювання з функціями приналежності Гауса")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/gaussian_model.png", dpi=300)
plt.show()

# Розрахунок середньої відносної похибки

def calculate_error(reference, predicted):
    relative_error = (
        np.abs(reference - predicted)
        / np.abs(reference + 2)
    ) * 100

    return np.mean(relative_error)


error_tri = calculate_error(z, z_tri_model)
error_trap = calculate_error(z, z_trap_model)
error_gauss = calculate_error(z, z_gauss_model)

print("\n=== Порівняння похибок моделювання ===\n")

print(f"Трикутні функції:         {error_tri:.4f}%")
print(f"Трапецієподібні функції:  {error_trap:.4f}%")
print(f"Функції Гауса:           {error_gauss:.4f}%")

# Визначення найточнішої моделі

errors = {
    "Трикутні функції": error_tri,
    "Трапецієподібні функції": error_trap,
    "Функції Гауса": error_gauss
}

best_model = min(errors, key=errors.get)

print(f"\nНайточніша модель: {best_model}")

# Графічне порівняння похибок

plt.figure(figsize=(10, 6))

names = ["Трикутні", "Трапецієподібні", "Гауса"]
values = [error_tri, error_trap, error_gauss]

bars = plt.bar(
    names, values,
    color=["steelblue", "orange", "seagreen"]
)

plt.bar_label(bars, fmt="%.2f%%", padding=3)

plt.title("Порівняння середніх відносних похибок")
plt.ylabel("Середня відносна похибка, %")
plt.ylim(0, max(values) * 1.2)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("screenshots/error_comparison.png", dpi=300)
plt.show()

# Моделювання зі скороченою базою правил

z_diagonal_model = np.array([
    fuzzy_model(
        xi, yi, x_tri, y_tri, z_tri,
        diagonal_only=True
    )
    for xi, yi in zip(x, y)
])

# Перевірка покриття вхідних значень

valid = np.isfinite(z_diagonal_model)

coverage = np.mean(valid) * 100

print("\n=== Скорочена база нечітких правил ===")
print("Повна кількість правил: 36")
print("Скорочена кількість правил: 6")
print(f"Покриття вхідних значень: {coverage:.2f}%")

if np.any(valid):
    error_diagonal = calculate_error(
        z[valid], z_diagonal_model[valid]
    )

    error_full_valid = calculate_error(
        z[valid], z_tri_model[valid]
    )

    print(f"Похибка повної моделі на спільних точках: {error_full_valid:.4f}%")
    print(f"Похибка скороченої моделі: {error_diagonal:.4f}%")

# Порівняння повної та скороченої моделей

plt.figure(figsize=(12, 6))

plt.plot(x, z, label="Еталонна функція")

plt.plot(
    x, z_tri_model, "--",
    label="Повна база (36 правил)"
)

plt.plot(
    x, z_diagonal_model, "-.",
    label="Скорочена база (6 правил)"
)

plt.title("Дослідження скороченої бази нечітких правил")
plt.xlabel("x")
plt.ylabel("z")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/diagonal_model.png", dpi=300)
plt.show()


