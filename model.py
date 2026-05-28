import numpy as np 
import matplotlib.pyplot as plt
import pandas as pd 
from  sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score , mean_squared_error
import joblib

np.random.seed(42)

#generating synthetic data 
n_samples = 500 
x1 = np.random.uniform(0, 10, n_samples)
noise = np.random.normal(0, 1, n_samples)
y = 10 * x1 + noise # linear relationship with  noise

#creating dataframe 
data = pd.DataFrame({"Hours_Studied":x1 , "Marks_Scored":y})
print(data.head())

#scatter plot the data with matplotlib
plt.scatter(data["Hours_Studied"],data["Marks_Scored"])
plt.title("Hours Studied vs Marks Scored")
plt.xlabel("Hours Studied")
plt.ylabel("Marks Scored")
plt.show()

#spilt the data 
x=data[["Hours_Studied"]]
y=data["Marks_Scored"]
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

#scaling the features using standard scaler
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

#importind LR model 
lr = LinearRegression()
lr.fit(x_train_scaled,y_train)
print("Model Coefficients:",lr.coef_)
print("Model Intercept:",lr.intercept_)

#example data point for prediction
new_data = np.array([[6]])
new_data_df = pd.DataFrame(new_data,columns=["Hours_Studied"])
new_data_scaled = scaler.transform(new_data_df)
single_pred = lr.predict(new_data_scaled)
print(f"Predicted Marks for 6 hours of study: {single_pred[0]:.2f}")

#calculating predictions and evaluating the model
y_pred = lr.predict(x_test_scaled)
mse = mean_squared_error(y_test,y_pred)
r2 = r2_score(y_test,y_pred)
print(f"Mean Squared Error: {mse:.2f}")
print(f"R^2 Score: {r2:.2f}")

#saving the model and scaler 
joblib.dump(lr,"lr_model.pkl")
joblib.dump(scaler,"scaler.pkl")
