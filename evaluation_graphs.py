import numpy as np
import matplotlib.pyplot as plt
import os

# Create results folder
os.makedirs("results", exist_ok=True)

# Load Confusion Matrix
cm = np.load("evaluation/confusion_matrix.npy")

# Plot
plt.figure(figsize=(12,10))

plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.title("Confusion Matrix", fontsize=18)

plt.colorbar()

plt.xlabel("Predicted Label", fontsize=14)
plt.ylabel("True Label", fontsize=14)

plt.tight_layout()

plt.savefig(
    "results/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Confusion Matrix saved successfully.")