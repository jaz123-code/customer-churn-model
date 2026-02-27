import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df=pd.read_csv("data/churn.csv")

sns.countplot(x="Churn?", data=df)
plt.title("Churn Distribution")
plt.show()
numerical_features=[
    "Day Mins", "Eve Mins", "Night Mins", "Intl Mins", "CustServ Calls"
]

for col in numerical_features:
    sns.boxplot(x="Churn?", y=col, data=df)
    plt.title(f"{col} vs Churn")
    plt.show()

categorical_features=[
    "Int'l Plan", "VMail Plan"
]
for col in categorical_features:
    sns.countplot(x=col, hue="Churn?", data=df)
    plt.title(f"{col} vs Churn")
    plt.show()
plt.figure(figsize=(12,8))
sns.heatmap(df[numerical_features].corr(), annot=True, cmap="coolwarm")
plt.title('Correlation Heatmap')
plt.show()
