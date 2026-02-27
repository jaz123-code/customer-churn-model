import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve , auc 
import numpy as np
from day50_tree_models import y_proba2,y_test

precision, recall, thresholds= precision_recall_curve(y_test, y_proba2)
pr_auc= auc(recall, precision)
print("PR-AUC:", pr_auc)

plt.figure(figsize=(8,6))
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title('Precsision-Recall Curve')
plt.savefig('precision_recall_curve.png')
plt.close()

f1_scores=2*(precision*recall)/(precision+recall+1e-10)

optimal_index=np.argmax(f1_scores)
optimal_threshold = thresholds[optimal_index]

print("Optimal Threshold (by F1):", optimal_threshold)
print("Precision at optimal:", precision[optimal_index])
print("Recall at optimal:", recall[optimal_index])
