import pandas as pd

# Load training data snapshot
train_data = pd.read_csv("customer_churn/data/churn.csv")

# Simulate new incoming data
new_data = train_data.sample(200)

for col in train_data.columns:
    if col != "Churn" and pd.api.types.is_numeric_dtype(train_data[col]):
        train_mean = train_data[col].mean()
        new_mean = new_data[col].mean()

        print(f"{col}: Train Mean={train_mean:.2f}, New Mean={new_mean:.2f}")
