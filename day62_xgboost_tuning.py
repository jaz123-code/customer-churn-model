from xgboost import XGBClassifier as xg
from sklearn.model_selection import GridSearchCV
from day50_tree_models import X_train, y_train, X_test, y_test

xgb=xg(
    random_state=42,
    scale_pos_weight=5,
    use_label_encoder=False,
    eval_metrics="logloss"
)

param_grid={
    "n_estimators": [200, 300],
    "max_depth": [4,5,6],
    "learning_rate": [0.03,0.05, 0.1],
    "colsample_bytree": [0.8,1]
}

grid=GridSearchCV(
    estimator=xgb,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)
print("Best ROC-AUC:", grid.best_score_)
#evaluate 

best=grid.best_estimator_
y_proba_best=best.predict_proba(X_test)[:,1]
y_pred_best=(y_proba_best>=0.4).astype(int)
print("predict_proba: ", y_proba_best)
print("predict: ", y_pred_best)
from sklearn.metrics import roc_auc_score, classification_report

print("test roc-auc:", roc_auc_score(y_test, y_pred_best))
print("Classification Report:", classification_report(y_test, y_pred_best))
