import numpy as np


# Варіант 11. Функція однієї змінної
def function_1d(x):
    return np.sin((x - 2) / 2) * x * np.sin(x - 3)


# Варіант 11. Функція двох змінних
def function_2d(x, y):
    return np.cos(y + x / 2)


if __name__ == "__main__":
    print("Варіант 11")
    print("Перевірка цільових функцій:")
    print(f"f(0) = {function_1d(0):.6f}")
    print(f"f(1) = {function_1d(1):.6f}")
    print(f"f(0, 0) = {function_2d(0, 0):.6f}")
    print(f"f(1, 1) = {function_2d(1, 1):.6f}")
    
    