import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Load report
report = pd.read_csv("evaluation/classification_report.csv", index_col=0)

# Remove average rows
report = report.iloc[:-3]

x = np.arange(len(report.index))
width = 0.35

plt.figure(figsize=(16,8))

plt.bar(x - width/2, report["precision"], width, label="Precision")
plt.bar(x + width/2, report["recall"], width, label="Recall")

plt.xticks(x, report.index, rotation=90, fontsize=8)

plt.ylabel("Score")
plt.title("Precision vs Recall for Each Disease Class")

plt.legend()

plt.tight_layout()

plt.savefig("results/precision_vs_recall.png", dpi=300)

plt.show()

print("Precision vs Recall graph saved.")