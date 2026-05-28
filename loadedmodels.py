import joblib 
import numpy as np
import pandas as pd

loaded_model = joblib.load("lr_model.pkl")
loaded_scaler = joblib.load("scaler.pkl")

new_data = np.array([[6]])
new_data_df = pd.DataFrame(new_data,columns=["Hours_Studied"])
new_data_scaled = loaded_scaler.transform(new_data_df)
single_pred = loaded_model.predict(new_data_scaled)
print(f"Predicted marks for 6 hours of study: {single_pred[0]}")
