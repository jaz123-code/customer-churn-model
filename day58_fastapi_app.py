from fastapi import FastAPI
import joblib
import numpy as np
from pydantic import BaseModel, Field

app=FastAPI(title="Churn predition api")

#Load model
model=joblib.load("churn_random_forest_model.pkl")

class Features(BaseModel):
    account_length: float = Field(..., alias="Account Length")
    vmail_message: float = Field(..., alias="VMail Message")
    day_mins: float = Field(..., alias="Day Mins")
    day_calls: float = Field(..., alias="Day Calls")
    eve_mins: float = Field(..., alias="Eve Mins")
    eve_calls: float = Field(..., alias="Eve Calls")
    night_mins: float = Field(..., alias="Night Mins")
    night_calls: float = Field(..., alias="Night Calls")
    intl_mins: float = Field(..., alias="Intl Mins")
    intl_calls: float = Field(..., alias="Intl Calls")
    cust_serv_calls: float = Field(..., alias="CustServ Calls")
    intl_plan: float = Field(..., alias="Intl_Plan")
    vmail_plan: float = Field(..., alias="VMail_Plan")

    class Config:
        populate_by_name = True

@app.post("/predict/")
def predict(data: Features):
    #Convert
    features=np.array([[
        data.account_length,
        data.vmail_message,
        data.day_mins,
        data.day_calls,
        data.eve_mins,
        data.eve_calls,
        data.night_mins,
        data.night_calls,
        data.intl_mins,
        data.intl_calls,
        data.cust_serv_calls,
        data.intl_plan,
        data.vmail_plan
    ]])
    probability=model.predict_proba(features)[0][1]
    prediction=(1 if probability >= 0.4 else 0)

    return {
        "churn_probability": float(probability),
        "churn_prediction": int(prediction)
    }
