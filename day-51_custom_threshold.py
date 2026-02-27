import numpy as np
from day50_tree_models import y_proba2,y_test
from sklearn.metrics import confusion_matrix, classification_report

threshold=0.35

y_pred_custom=(y_proba2>=threshold).astype(int)

print("Threshold:", threshold)
print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred_custom))
print("classification report:")
print(classification_report(y_test, y_pred_custom))
