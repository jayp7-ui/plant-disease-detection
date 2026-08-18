import pandas as pd
import matplotlib.pyplot as plt

# Load classification report
report = pd.read_csv("evaluation/classification_report.csv", index_col=0)

# Keep only class rows
report = report.iloc[:-3]

# Keep only important metrics
metrics = report[["precision", "recall", "f1-score"]]

plt.figure(figsize=(8, 14))

plt.imshow(metrics.values, aspect="auto", cmap="YlGnBu")

plt.colorbar()

plt.xticks(range(len(metrics.columns)), metrics.columns, fontsize=12)
plt.yticks(range(len(metrics.index)), metrics.index, fontsize=8)

plt.title("Classification Report Heatmap", fontsize=16)

plt.tight_layout()

plt.savefig(
    "results/classification_report_heatmap.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Classification Report Heatmap saved.")