import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import keras

from PIL import Image, ImageOps
from scipy.ndimage import label, center_of_mass, shift

os.makedirs("screenshots", exist_ok=True)

# Завантаження навченої моделі
model = keras.models.load_model("cnn_mnist.keras")


# Удосконалена підготовка зображення
def preprocess_image(path):
    image = Image.open(path).convert("L")

    # Інвертування кольорів
    image = ImageOps.invert(image)
    image = ImageOps.autocontrast(image)

    pixels = np.array(image)

    # Видалення слабких фонових пікселів
    pixels[pixels < 100] = 0

    # Виділення зв'язних компонентів
    labeled, num_features = label(
        pixels > 0,
        structure=np.ones((3, 3))
    )

    if num_features == 0:
        raise ValueError(f"Порожнє зображення: {path}")

    # Збереження найбільшої зв'язної компоненти
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0

    largest_component = np.argmax(sizes)
    pixels[labeled != largest_component] = 0

    image = Image.fromarray(pixels)

    # Обрізання зайвих полів
    image = image.crop(image.getbbox())

    # Масштабування зі збереженням пропорцій
    scale = 20 / max(image.size)

    new_width = max(1, round(image.width * scale))
    new_height = max(1, round(image.height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    # Створення полотна 28x28
    canvas = Image.new("L", (28, 28), 0)

    offset_x = (28 - image.width) // 2
    offset_y = (28 - image.height) // 2

    canvas.paste(image, (offset_x, offset_y))

    # Нормалізація значень пікселів
    data = np.array(canvas).astype("float32") / 255.0

    # Центрування за центром мас
    cy, cx = center_of_mass(data)

    data = shift(
        data,
        shift=(13.5 - cy, 13.5 - cx),
        order=1,
        mode="constant",
        cval=0
    )

    data = np.clip(data, 0, 1)

    # Формування обробленого зображення
    processed = Image.fromarray(
        (data * 255).astype("uint8")
    )

    return data.reshape(1, 28, 28, 1), processed


print("=== Розпізнавання власноруч написаних цифр ===")
print("Удосконалений алгоритм попередньої обробки")
print("Навчену модель успішно завантажено.")

files = [
    "digit_1.png",
    "digit_2.png",
    "digit_3.png"
]

# Справжні значення цифр
true_digits = [4, 3, 5]

correct = 0

fig, axes = plt.subplots(2, 3, figsize=(10, 7))

for i, filename in enumerate(files):
    path = os.path.join("custom_digits", filename)

    original = Image.open(path)

    # Попередня обробка зображення
    data, processed = preprocess_image(path)

    # Розпізнавання цифри
    prediction = model.predict(data, verbose=0)[0]

    digit = int(np.argmax(prediction))
    confidence = prediction[digit] * 100

    is_correct = digit == true_digits[i]

    if is_correct:
        correct += 1

    result = "Правильно" if is_correct else "Помилка"

    print(f"\nФайл: {filename}")
    print(f"Справжня цифра: {true_digits[i]}")
    print(f"Розпізнана цифра: {digit}")
    print(f"Впевненість моделі: {confidence:.2f}%")
    print(f"Результат: {result}")

    # Початкове зображення
    axes[0, i].imshow(original, cmap="gray")
    axes[0, i].set_title(
        f"Оригінал №{i + 1}\n"
        f"Справжня цифра: {true_digits[i]}"
    )
    axes[0, i].axis("off")

    # Оброблене зображення
    axes[1, i].imshow(processed, cmap="gray")
    axes[1, i].set_title(
        f"Прогноз: {digit}\n"
        f"Впевненість: {confidence:.2f}%\n"
        f"{result}",
        color="darkgreen" if is_correct else "darkred"
    )
    axes[1, i].axis("off")

# Підсумкові результати
accuracy = correct / len(files) * 100

print("\n=== Підсумкові результати ===")
print("Кількість зображень:", len(files))
print("Правильно розпізнано:", correct)
print("Неправильно розпізнано:", len(files) - correct)
print(f"Точність розпізнавання: {accuracy:.2f}%")

# Збереження графічних результатів
fig.suptitle(
    "Розпізнавання власноруч написаних цифр\n"
    "Після вдосконалення попередньої обробки",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    "screenshots/06_custom_predictions_after.png",
    dpi=150
)

plt.show()