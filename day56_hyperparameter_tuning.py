from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from day50_tree_models import X_train, y_train, X_test, y_test





param_grid={
    "n_estimators": [100, 200, 300],
    "max_depth": [4,6,8],
    "min_samples_split": [2,5,10],
    "min_samples_leaf": [1,2,4]
}

rf=RandomForestClassifier(
    class_weight="balanced",
    random_state=42
)
grid_search=GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1
)
grid_search.fit(X_train, y_train)
print("Best Parameters:", grid_search.best_params_)
print("Best CV ROC-AUC:", grid_search.best_score_)

best_model=grid_search.best_estimator_

y_pred_best=best_model.predict(X_test)
y_proba_best=best_model.predict_proba(X_test)[:,-1]

from sklearn.metrics import roc_auc_score, classification_report

print("Test ROC-AUC:", roc_auc_score(y_test, y_proba_best))
print("Classification Report:", classification_report(y_test, y_pred_best))