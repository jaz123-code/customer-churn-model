import joblib 
import pandas as pd

model=joblib.load("churn_random_forest_model.pkl")

def preprocess_input(df):
    df=df.copy()
    df.drop(columns=["Phone", "State", "Area Code"], inplace=True, errors="ignore")

    #encode binary categorical
    df["Intl_Plan"] = df["Int'l Plan"].map({"no": 0, "yes": 1})
    df["VMail_Plan"] = df["VMail Plan"].map({"no": 0, "yes": 1})
    
    
    df.drop(columns=["Int'l Plan", "VMail Plan", "Churn?"], inplace=True, errors="ignore")

    # Ensure Churn column is not in the features passed to the model


    #Drop redundant charge columns
    df.drop(columns=["Day Charge",
        "Eve Charge",
        "Night Charge",
        "Intl Charge"], inplace=True, errors="ignore")
    return df

def predict_churn(df, threshold=0.4):
    proccessed_df=preprocess_input(df)
    probability=model.predict_proba(proccessed_df)[:, 1]
    prediction=(probability>=threshold).astype(int)

    result=df.copy()
    result["Churn_Probability"]=probability
    result["Churn_Prediction"]=prediction
    return result

#test on new data
new_data=pd.read_csv("customer_churn/data/churn.csv").sample(5)

output=predict_churn(new_data)
print(output)
