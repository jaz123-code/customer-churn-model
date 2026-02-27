from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
import pandas as pd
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
dt=DecisionTreeClassifier(max_depth=5,
                          class_weight="balanced",
                          random_state=42)

dt.fit(X_train,y_train)
y_pred=dt.predict(X_test)
y_proba=dt.predict_proba(X_test)[:,1]

print("Decision Tree Results:")
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
print("\nclassification Report:")
print(classification_report(y_test, y_pred))

print("\nROC AUC Score:", roc_auc_score(y_test, y_proba))

rf=RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    class_weight="balanced",
    random_state=42
)
rf.fit(X_train,y_train)
y_pred2=rf.predict(X_test)
y_proba2=rf.predict_proba(X_test)[:,1]

print("\n Random forest results:")
print("\n Condusion Matrix:")
print(confusion_matrix(y_test, y_pred2))

print("\n Classification Report:")
print(classification_report(y_test, y_pred2))

print("\n ROC AUC Score:", roc_auc_score(y_test, y_proba2))
