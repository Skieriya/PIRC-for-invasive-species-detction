import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# CONFUSION MATRIX FROM REPORTED METRICS
# ==========================================================

TP = 7
FP = 0
FN = 0
TN = 0  # not reported in logs

cm = np.array([
    [TP, FN],
    [FP, TN]
])

labels = [
    ["TP\n7", "FN\n0"],
    ["FP\n0", "TN\n0"]
]

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=np.array(labels),
    fmt="",
    cmap="Greens",
    cbar=True,
    linewidths=2,
    square=True,
    xticklabels=["Alert", "No Alert"],
    yticklabels=["Alert", "No Alert"]
)

plt.title(
    "Carp prediction matrix",
    fontsize=16,
    fontweight="bold"
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.tight_layout()
plt.show()

print("\nPrecision :", TP/(TP+FP))
print("Recall    :", TP/(TP+FN))
print("F1 Score  :", 2*TP/(2*TP+FP+FN))