
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Reproducibility (variant 11)
np.random.seed(11)

N = 1000

Path("data").mkdir(exist_ok=True)
Path("screenshots").mkdir(exist_ok=True)

severity = np.random.uniform(0, 10, N)
affected_users = np.random.randint(1, 1001, N)
duration = np.random.uniform(0, 48, N)

s = severity / 10
u = affected_users / 1000
d = duration / 48

priority = 100 * (
    0.45 * s
    + 0.25 * u
    + 0.15 * d
    + 0.10 * s * u
    + 0.05 * s * d
)

priority = np.clip(priority, 0, 100)

df = pd.DataFrame({
    "severity": np.round(severity, 4),
    "affected_users": affected_users,
    "duration": np.round(duration, 4),
    "priority": np.round(priority, 4)
})

df.to_csv("data/support_dataset.csv", index=False)

np.savetxt(
    "data/support_dataset.dat",
    df.to_numpy(),
    fmt="%.4f"
)

print("=== ANFIS TRAINING DATASET ===")
print(f"Variant: 11")
print(f"Number of samples: {len(df)}")
print(f"Input variables: 3")
print(f"Output variables: 1")

print("\n=== FIRST 10 SAMPLES ===")
print(df.head(10).to_string(index=False))

print("\n=== DESCRIPTIVE STATISTICS ===")
print(df.describe().round(4))

print("\n=== MISSING VALUES ===")
print(df.isnull().sum())

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

columns = [
    "severity",
    "affected_users",
    "duration",
    "priority"
]

titles = [
    "Problem severity",
    "Affected users",
    "Problem duration",
    "Ticket priority"
]

colors = [
    "steelblue",
    "seagreen",
    "darkorange",
    "mediumpurple"
]

for ax, column, title, color in zip(
    axes.ravel(), columns, titles, colors
):
    ax.hist(
        df[column],
        bins=25,
        color=color,
        edgecolor="black",
        alpha=0.8
    )
    ax.set_title(title)
    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")
    ax.grid(alpha=0.2)

fig.suptitle("ANFIS Dataset Distributions", fontsize=15)

plt.tight_layout()

plt.savefig(
    "screenshots/01_dataset_distribution.png",
    dpi=200,
    bbox_inches="tight"
)

print("\nDataset saved successfully.")
print("CSV: data/support_dataset.csv")
print("DAT: data/support_dataset.dat")
print("Plot: screenshots/01_dataset_distribution.png")

plt.show()

