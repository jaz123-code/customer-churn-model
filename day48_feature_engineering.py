import pandas as pd

df=pd.read_csv("customer_churn/data/churn.csv")
#drop non informative columns (fixing typos in column names and comments)
df.drop(columns=["Phone", "State", "Area Code"], inplace=True)

print(df.head())
df["Churn"] = df["Churn?"].map({"False.": 0, "True.": 1})
df.drop(columns=["Churn?"], inplace=True)

print(df["Churn"].value_counts())
df["Intl_Plan"]=df["Int'l Plan"].map({"no": 0, "yes":1})
df["VMail_Plan"]=df["VMail Plan"].map({"no":0, "yes":1})

df.drop(columns=["Int'l Plan", "VMail Plan"], inplace=True)

df.drop(columns=["Day Charge", "Eve Charge", "Night Charge", "Intl Charge"], inplace=True)
print(df.columns)
print(df.shape)
print(df.dtypes)
