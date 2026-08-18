import pandas as pd
import matplotlib.pyplot as plt

# Load classification report
report = pd.read_csv("evaluation/classification_report.csv", index_col=0)

# Remove average rows
report = report.iloc[:-3]

# Sort by F1-score
report = report.sort_values("f1-score")

plt.figure(figsize=(12,10))

plt.barh(report.index, report["f1-score"])

plt.xlabel("F1 Score")
plt.ylabel("Disease Class")
plt.title("Per-Class F1 Score")

plt.xlim(0, 1)

plt.tight_layout()

plt.savefig(
    "results/per_class_f1_score.png",
    dpi=300
)

plt.show()

print("Per-class F1 score graph saved.")