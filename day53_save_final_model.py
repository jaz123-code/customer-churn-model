from day50_tree_models import rf
from day50_tree_models import X_test, y_test
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
import joblib
import numpy as np

#save model
joblib.dump(rf, "churn_random_forest_model.pkl")

print("Model saved successfully.")

model=joblib.load("churn_random_forest_model.pkl")

# lets test the model
def predict_churn(input_data, model, threshold=0.4):
    probability=model.predict_proba(input_data)[0][1]

    if probability>=threshold:
        return 1, probability
    else:
        return 0, probability

sample_cust=X_test.iloc[[0]].values
print(sample_cust)
prediction, prob= predict_churn(sample_cust, rf)

print("prediction:", prediction)
print("probability:", prob)
