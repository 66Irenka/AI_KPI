import os
import numpy as np
import matplotlib.pyplot as plt
import skfuzzy as fuzz

# Автоматичне створення папки для збереження графіків
os.makedirs("screenshots", exist_ok=True)

# Завдання 1. Трикутна та трапецієподібна функції

x = np.linspace(0, 10, 1001)

triangle = fuzz.trimf(x, [2, 5, 8])
trapezoid = fuzz.trapmf(x, [2, 4, 6, 9])

plt.figure(figsize=(10, 5))

plt.plot(x, triangle, label="Трикутна функція")
plt.plot(x, trapezoid, label="Трапецієподібна функція")

plt.title("Функції приналежності")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/task_01.png", dpi=300)
plt.show()


# Завдання 2. Функції приналежності Гауса

gaussian = fuzz.gaussmf(x, 5, 1.5)

gaussian_double = fuzz.gauss2mf(x, 3, 1, 7, 1.5)

plt.figure(figsize=(10, 5))

plt.plot(x, gaussian, label="Проста функція Гауса")
plt.plot(x, gaussian_double, label="Двостороння функція Гауса")

plt.title("Функції приналежності Гауса")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/task_02.png", dpi=300)
plt.show()

# Завдання 3. Узагальнений дзвін

bell = fuzz.gbellmf(x, 2, 3, 5)

plt.figure(figsize=(10, 5))

plt.plot(x, bell, label="Узагальнений дзвін")

plt.title("Функція приналежності «Узагальнений дзвін»")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/task_03.png", dpi=300)
plt.show()

# Завдання 4. Сигмоїдальні функції приналежності

sigmoid = fuzz.sigmf(x, 5, 2)

double_sigmoid = fuzz.dsigmf(x, 3, 3, 7, 3)

asymmetric_sigmoid = fuzz.psigmf(x, 3, 4, 7, -1.5)

plt.figure(figsize=(10, 5))

plt.plot(x, sigmoid, label="Одностороння функція")
plt.plot(x, double_sigmoid, label="Двостороння функція")
plt.plot(x, asymmetric_sigmoid, label="Несиметрична функція")

plt.title("Сигмоїдальні функції приналежності")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/task_04.png", dpi=300)
plt.show()

# Завдання 5. Поліноміальні функції приналежності

z_function = fuzz.zmf(x, 2, 5)
pi_function = fuzz.pimf(x, 2, 4, 6, 8)
s_function = fuzz.smf(x, 5, 8)

plt.figure(figsize=(10, 5))

plt.plot(x, z_function, label="Z-функція")
plt.plot(x, pi_function, label="PI-функція")
plt.plot(x, s_function, label="S-функція")

plt.title("Поліноміальні функції приналежності")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/task_05.png", dpi=300)
plt.show()

# Завдання 6. Мінімаксна інтерпретація

A = fuzz.gaussmf(x, 4, 1.5)
B = fuzz.gaussmf(x, 6, 1.5)

intersection = np.fmin(A, B)
union = np.fmax(A, B)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x, A, "--", label="Множина A")
plt.plot(x, B, "--", label="Множина B")
plt.plot(x, intersection, label="Перетин (MIN)")
plt.title("Кон'юнкція (І)")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(x, A, "--", label="Множина A")
plt.plot(x, B, "--", label="Множина B")
plt.plot(x, union, label="Об'єднання (MAX)")
plt.title("Диз'юнкція (АБО)")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("screenshots/task_06.png", dpi=300)
plt.show()

# Завдання 7. Імовірнісна інтерпретація

prob_intersection = A * B
prob_union = A + B - A * B

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x, A, "--", label="Множина A")
plt.plot(x, B, "--", label="Множина B")
plt.plot(x, prob_intersection, label="Імовірнісний перетин")
plt.title("Кон'юнкція (І)")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(x, A, "--", label="Множина A")
plt.plot(x, B, "--", label="Множина B")
plt.plot(x, prob_union, label="Імовірнісне об'єднання")
plt.title("Диз'юнкція (АБО)")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("screenshots/task_07.png", dpi=300)
plt.show()

# Завдання 8. Доповнення нечіткої множини

complement = 1 - A

plt.figure(figsize=(10, 5))

plt.plot(x, A, "--", label="Множина A")
plt.plot(x, complement, label="Доповнення множини A")

plt.title("Доповнення нечіткої множини")
plt.xlabel("x")
plt.ylabel("Ступінь приналежності")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("screenshots/task_08.png", dpi=300)
plt.show()

