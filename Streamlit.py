import streamlit as st 
import joblib 

Loaded_model = joblib.load("lr_model.pkl")
Loaded_scaler = joblib.load("scaler.pkl")

#giving title to our app 
st.title("AI Predicted Student Marks🫨")
st.write("Enter the number of hours studied to predict the marks scored by a student.")

#taking input 
Hours = st.number_input("Hours Studied", min_value = 0.0 , max_value = 24.0 , steps= 0.1)
if st.button("Predict Marks"):
    try:
        data = [[Hours]]
        scaled_data = Loaded_scaler.transform(data)
        pred = Loaded_model.predict(scaled_data)
        st.write(f"predicted marks for {Hours} hours of study: {pred[0]:.2f}")
    except Exception as e:
        st.error(f"Error occurred: {e}")
