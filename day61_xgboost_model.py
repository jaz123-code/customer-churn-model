from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, classification_report 
from day50_tree_models import X_train, y_train,X_test, y_test
xgb=XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    scale_pos_weight=5,
    random_state=42
)

xgb.fit(X_train, y_train)
y_proba_xgb=xgb.predict_proba(X_test)[:,1]
print(y_proba_xgb)
y_pred_xgb=(y_proba_xgb>=0.4).astype(int)
print(y_pred_xgb)

print("ROC-AUC:", roc_auc_score(y_test, y_proba_xgb))
print('Classification Report:', classification_report(y_test,y_pred_xgb))