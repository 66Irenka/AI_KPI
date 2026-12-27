import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import matplotlib.pyplot as plt
import keras

os.makedirs("screenshots", exist_ok=True)

# Завантаження навченої моделі
model = keras.models.load_model("cnn_mnist.keras")

print("=== Тестування згорткової нейронної мережі ===")
print("Навчену модель успішно завантажено.")

# Завантаження тестової вибірки MNIST
(_, _), (x_test, y_test) = keras.datasets.mnist.load_data()

# Підготовка тестових даних
x_test = x_test.astype("float32") / 255.0
x_test = np.expand_dims(x_test, axis=-1)

# Оцінювання моделі
test_loss, test_accuracy = model.evaluate(
    x_test,
    y_test,
    verbose=0
)

# Прогнозування класів
predictions = model.predict(x_test, verbose=0)
y_pred = np.argmax(predictions, axis=1)

correct = np.sum(y_pred == y_test)
incorrect = np.sum(y_pred != y_test)

print("\n=== Результати тестування ===")
print("Кількість тестових зображень:", len(y_test))
print("Точність моделі:", f"{test_accuracy * 100:.4f}%")
print("Функція втрат:", f"{test_loss:.6f}")
print("Правильно розпізнано:", correct)
print("Неправильно розпізнано:", incorrect)
print("Частка помилок:",
      f"{incorrect / len(y_test) * 100:.4f}%")

# Побудова матриці помилок
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)

print("\n=== Матриця помилок ===")
print(cm)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

display.plot(
    ax=ax,
    cmap="Blues",
    values_format="d",
    colorbar=True
)

ax.set_title("Матриця помилок згорткової нейронної мережі")
ax.set_xlabel("Розпізнана цифра")
ax.set_ylabel("Справжня цифра")

plt.tight_layout()
plt.savefig("screenshots/03_confusion_matrix.png", dpi=150)
plt.show()

# Аналіз найпоширеніших помилок
cm_errors = cm.copy()
np.fill_diagonal(cm_errors, 0)

print("\n=== Найпоширеніші помилки розпізнавання ===")

for _ in range(5):
    true_digit, predicted_digit = np.unravel_index(
        np.argmax(cm_errors),
        cm_errors.shape
    )

    count = cm_errors[true_digit, predicted_digit]

    if count == 0:
        break

    print(
        f"Цифра {true_digit} розпізнана як "
        f"{predicted_digit}: {count} разів"
    )

    cm_errors[true_digit, predicted_digit] = 0
    
    # Візуалізація неправильно розпізнаних цифр
error_indices = np.where(y_pred != y_test)[0]

print("\n=== Аналіз неправильно розпізнаних зображень ===")
print("Загальна кількість помилок:", len(error_indices))

fig, axes = plt.subplots(3, 5, figsize=(13, 8))

for i, ax in enumerate(axes.flat):
    if i < len(error_indices):
        idx = error_indices[i]

        confidence = predictions[idx, y_pred[idx]] * 100

        ax.imshow(x_test[idx].squeeze(), cmap="gray")

        ax.set_title(
            f"Справжня: {y_test[idx]}\n"
            f"Прогноз: {y_pred[idx]}\n"
            f"Впевненість: {confidence:.2f}%",
            color="darkred",
            fontsize=10
        )

    ax.axis("off")

fig.suptitle(
    "Приклади неправильно розпізнаних рукописних цифр",
    fontsize=15
)

plt.tight_layout()
plt.savefig("screenshots/04_misclassified_digits.png", dpi=150)
plt.show()

# Оцінювання якості класифікації
from sklearn.metrics import classification_report

print("\n=== Звіт про якість класифікації ===")

report = classification_report(
    y_test,
    y_pred,
    labels=np.arange(10),
    digits=4
)

print(report)

# Збереження результатів класифікації
with open("classification_report.txt", "w",
          encoding="utf-8") as file:
    file.write(report)

print("Звіт збережено у classification_report.txt")