
import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(
    os.path.dirname(__file__),
    "best_tourism_model_v1.joblib"
)
model = joblib.load(model_path)

st.title("Tourism Purchase Prediction App")

st.write("""
This application predicts whether a customer will purchase
a tourism product based on their personal and travel details.
Enter the customer information below to get a prediction.
""")

age = st.number_input("Age", 18, 100, 35)
type_of_contact = st.selectbox(
    "Type of Contact", ["Self Enquiry", "Company Invited"]
)
city_tier = st.selectbox("City Tier", [1, 2, 3])
duration_of_pitch = st.number_input("Duration of Pitch", 0, 200, 15)
occupation = st.selectbox(
    "Occupation",
    ["Salaried", "Free Lancer", "Small Business", "Large Business"]
)
gender = st.selectbox("Gender", ["Male", "Female"])
number_of_person = st.number_input(
    "Number of Persons Visiting", 1, 20, 2
)
number_of_followups = st.number_input(
    "Number of Followups", 0, 20, 3
)
product_pitched = st.selectbox(
    "Product Pitched",
    ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"]
)
preferred_property_star = st.selectbox(
    "Preferred Property Star", [3, 4, 5]
)
marital_status = st.selectbox(
    "Marital Status", ["Single", "Married", "Divorced"]
)
number_of_trips = st.number_input("Number of Trips", 0, 30, 2)
passport = st.selectbox("Passport", [0, 1])
pitch_satisfaction = st.selectbox(
    "Pitch Satisfaction Score", [1, 2, 3, 4, 5]
)
own_car = st.selectbox("Own Car", [0, 1])
number_of_children = st.number_input(
    "Number of Children Visiting", 0, 10, 0
)
designation = st.selectbox(
    "Designation",
    ["Executive", "Manager", "Senior Manager", "AVP", "VP"]
)
monthly_income = st.number_input(
    "Monthly Income", 0, 1000000, 25000
)

input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": number_of_person,
    "NumberOfFollowups": number_of_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": preferred_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": number_of_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": number_of_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income
}])

if st.button("Predict Purchase"):
    probability = model.predict_proba(input_data)[0, 1]
    prediction = int(probability >= 0.45)

    result = "Product Purchased" if prediction == 1 else "Product Not Purchased"

    st.subheader("Prediction Result:")
    st.success(f"The model predicts: **{result}**")
