import joblib
import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score
from day50_tree_models import X_train, y_train, X_test, y_test, X, y

class ChurnModel:
    def __init__(self):
        self.model=XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            scale_pos_weight=5,
            random_state=42,
            eval_metric="logloss"
        )
        self.threshold=0.4
    def preprocess(self,df):
        df=df.copy()
        df["Intl_Plan"] = df["Int'l Plan"].map({"no": 0, "yes": 1})
        df["VMail_Plan"] = df["VMail Plan"].map({"no": 0, "yes": 1})
        df.drop(columns=[
            "State", "Phone", "Area Code",
            "Int'l Plan", "VMail Plan",
            "Day Charge", "Eve Charge",
            "Night Charge", "Intl Charge"
        ], inplace=True, errors="ignore")
        
        return df
    def train(self, X,y):
        self.model.fit(X,y)
    def evaluate(self,X,y):
        probs=self.model.predict_proba(X)[:,1]
        auc=roc_auc_score(y, probs)
        return auc
    def predict(self,X):
       probs=self.model.predict_proba(X)[:,1]
       preds=(probs>=self.threshold).astype(int)
       return preds,probs
    def save(self, path):
        joblib.dump(self,path)
    @staticmethod
    def load(path):
        return joblib.load(path)

churn_model=ChurnModel()
churn_model.train(X_train, y_train)
auc_score = churn_model.evaluate(X_test, y_test)
print("ROC-AUC:", auc_score)
churn_model.save("churn_model.pkl2")
load_model=ChurnModel.load("churn_model.pkl2")