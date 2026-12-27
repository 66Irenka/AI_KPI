
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"

data = np.load("models/trained_parameters.npz")

centers = data["centers"]
sigmas = data["sigmas"]
consequents = data["consequents"]

severity_terms = ["низька", "середня", "висока"]
users_terms = ["мала", "середня", "велика"]
duration_terms = ["коротка", "середня", "тривала"]

rules = list(
    itertools.product(range(3), repeat=3)
)

rows = []
text_rules = []

print("=== БАЗА НЕЧІТКИХ ПРАВИЛ СУГЕНО ===")
print(f"Кількість правил: {len(rules)}\n")

for i, (a, b, c) in enumerate(rules):

    p, q, r, bias = consequents[i]

    rule_text = (
        f"Правило {i + 1:02d}: "
        f"ЯКЩО критичність {severity_terms[a]}, "
        f"І кількість користувачів {users_terms[b]}, "
        f"І тривалість {duration_terms[c]}, "
        f"ТО f = {p:.4f}*s "
        f"{q:+.4f}*u "
        f"{r:+.4f}*d "
        f"{bias:+.4f}"
    )

    print(rule_text)
    text_rules.append(rule_text)

    rows.append({
        "Правило": i + 1,
        "Критичність": severity_terms[a],
        "Кількість користувачів": users_terms[b],
        "Тривалість": duration_terms[c],
        "p": p,
        "q": q,
        "r": r,
        "b": bias
    })

df = pd.DataFrame(rows)

df.to_csv(
    "data/fuzzy_rules.csv",
    index=False,
    encoding="utf-8-sig"
)

with open(
    "data/fuzzy_rules.txt",
    "w",
    encoding="utf-8"
) as file:

    file.write("\n".join(text_rules))


def fuzzy_inference(x):

    x = np.asarray(x, dtype=np.float64)

    memberships = np.exp(
        -0.5 * (
            (x[:, None] - centers) / sigmas
        ) ** 2
    )

    weights = np.array([
        memberships[0, a]
        * memberships[1, b]
        * memberships[2, c]
        for a, b, c in rules
    ])

    normalized_weights = (
        weights / weights.sum()
    )

    extended_x = np.append(x, 1)

    rule_outputs = consequents @ extended_x

    result = np.sum(
        normalized_weights * rule_outputs
    )

    return result, normalized_weights


severity = 8
affected_users = 600
duration = 24

x = np.array([
    severity / 10,
    affected_users / 1000,
    duration / 48
])

prediction, weights = fuzzy_inference(x)

s, u, d = x

expected = 100 * (
    0.45 * s
    + 0.25 * u
    + 0.15 * d
    + 0.10 * s * u
    + 0.05 * s * d
)

print("\n=== ПРИКЛАД НЕЧІТКОГО ВИВЕДЕННЯ ===")

print(f"Критичність: {severity}/10")
print(f"Кількість користувачів: {affected_users}")
print(f"Тривалість проблеми: {duration} год")

print(f"\nЕталонний пріоритет: {expected:.4f}")
print(f"Прогноз ANFIS: {prediction * 100:.4f}")

print(
    f"Абсолютна похибка: "
    f"{abs(expected - prediction * 100):.4f} бала"
)

print(
    f"Сума нормалізованих ваг: "
    f"{weights.sum():.6f}"
)

top_indices = np.argsort(weights)[-5:][::-1]

print("\n=== П'ЯТЬ НАЙАКТИВНІШИХ ПРАВИЛ ===")

for idx in top_indices:

    print(
        f"Правило {idx + 1:02d}: "
        f"вага = {weights[idx]:.6f}"
    )

fig, ax = plt.subplots(
    figsize=(13, 6),
    constrained_layout=True
)

colors = [
    "seagreen" if i in top_indices
    else "steelblue"
    for i in range(27)
]

ax.bar(
    np.arange(1, 28),
    weights,
    color=colors,
    edgecolor="black",
    alpha=0.85
)

ax.set_title(
    "Активність нечітких правил Сугено",
    fontsize=16,
    fontweight="bold"
)

ax.set_xlabel("Номер нечіткого правила")
ax.set_ylabel("Нормалізована вага правила")

ax.set_xticks(np.arange(1, 28))
ax.grid(axis="y", alpha=0.3)

plt.savefig(
    "screenshots/07_rule_activation.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nБазу нечітких правил збережено:")
print("data/fuzzy_rules.csv")
print("data/fuzzy_rules.txt")

plt.show()
