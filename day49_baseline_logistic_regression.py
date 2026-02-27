import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

#load_data
df=pd.read_csv("customer_churn/data/churn.csv")

# Feature Engineering
df.drop(columns=["Phone", "State", "Area Code"], inplace=True)
df["Churn"] = df["Churn?"].map({"False.": 0, "True.": 1})
df.drop(columns=["Churn?"], inplace=True)
df["Intl_Plan"]=df["Int'l Plan"].map({"no": 0, "yes":1})
df["VMail_Plan"]=df["VMail Plan"].map({"no":0, "yes":1})
df.drop(columns=["Int'l Plan", "VMail Plan"], inplace=True)
df.drop(columns=["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"], inplace=True)


X=df.drop(columns=["Churn"])
y=df["Churn"]

X_train, X_test, y_train, y_test= train_test_split(
    X,y, test_size=0.25, stratify=y, random_state=42 
)
model= LogisticRegression(
    max_iter=1000, class_weight="balanced"
)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
y_proba=model.predict_proba(X_test)[:,1]

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassfification Report:")
print(classification_report(y_test, y_pred))

print("\nROC AUC Score:")
print(roc_auc_score(y_test, y_proba))