from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from day50_tree_models import X, y
import numpy as np

# Assuming X_train and y_train are defined
rf_cv=RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

#ROC-AUC cross-validation
cv_scores=cross_val_score(
    rf_cv,
    X,
    y,
    cv=5,
    scoring="roc_auc"  
)

print("Cross-validated ROC-AUC scores:", cv_scores)
print("Mean ROC-AUC:", np.mean(cv_scores))
print("Standard Deviation:", np.std(cv_scores))

