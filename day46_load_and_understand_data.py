import pandas as pd

#load data
df=pd.read_csv("data/churn.csv")

#basic info
print(df.shape)
print(df.head())
print(df.info())


# Print the value counts of the churn column
print(df["Churn?"].value_counts())
print(df["Churn?"].value_counts(normalize=True)*100)
print(df.isnull().sum())
categorical_cols=df.select_dtypes(include=["O", "str"]).columns
numerical_cols=df.select_dtypes(exclude=["O", "str"]).columns

print("\nCategorical columns:")
print(categorical_cols)

print("\nNumerical columns:")
print(numerical_cols)


