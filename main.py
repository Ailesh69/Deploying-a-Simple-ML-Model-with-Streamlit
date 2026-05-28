import joblib
import pandas as pd 
import numpy as np 
from fastapi import FastAPI
from pydantic import BaseModel 

app = FastAPI()

loaded_model = joblib.load("lr_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

class pred_req(BaseModel):
    Hours: float

@app.get("/")
def Welcome():
    return{"message":"Here is Basic ML modeel to predict score on the basis of hours studied"}

@app.post("/predict")
def  prediction( input : pred_req):
    hrs = input.Hours 
    data = pd.DataFrame([[hrs]],columns=["Hours_Studied"])
    scaled_data = loaded_scaler.transform(data)
    prediction = loaded_model.predict(scaled_data)
    return {"predicted_Score": prediction[0]}