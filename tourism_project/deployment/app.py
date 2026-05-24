import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Wellness Tourism Predictor", page_icon="🌿", layout="wide")
st.title("🌿 Wellness Tourism Package — Purchase Predictor")
st.markdown("Predict whether a customer will purchase the **Wellness Tourism Package**.")

HF_MODEL_REPO = "YOUR_HF_USERNAME/wellness-tourism-model"  # ← update this

@st.cache_resource
def load_artifacts():
    model  = joblib.load(hf_hub_download(HF_MODEL_REPO, "best_model.pkl"))
    scaler = joblib.load(hf_hub_download(HF_MODEL_REPO, "scaler.pkl"))
    return model, scaler

model, scaler = load_artifacts()

st.sidebar.header("Customer Profile")
age                    = st.sidebar.slider("Age", 18, 70, 35)
city_tier              = st.sidebar.selectbox("City Tier", [1, 2, 3])
monthly_income         = st.sidebar.number_input("Monthly Income (INR)", 5000, 100000, 23000, step=1000)
number_of_trips        = st.sidebar.slider("Annual Trips", 1, 10, 3)
number_person_visiting = st.sidebar.slider("Number of Persons Visiting", 1, 6, 2)
number_children        = st.sidebar.slider("Children (< 5 yrs)", 0, 3, 1)
passport               = st.sidebar.selectbox("Has Passport?", [0, 1], format_func=lambda x: "Yes" if x else "No")
own_car                = st.sidebar.selectbox("Owns Car?", [0, 1], format_func=lambda x: "Yes" if x else "No")
pitch_score            = st.sidebar.slider("Pitch Satisfaction Score (1-5)", 1, 5, 3)
duration_pitch         = st.sidebar.slider("Duration of Pitch (mins)", 5, 60, 15)
followups              = st.sidebar.slider("Number of Follow-ups", 1, 6, 3)
preferred_star         = st.sidebar.selectbox("Preferred Property Stars", [3.0, 4.0, 5.0])
type_of_contact        = st.sidebar.selectbox("Type of Contact", ["Company Invited", "Self Enquiry"])
occupation             = st.sidebar.selectbox("Occupation", ["Salaried", "Free Lancer", "Small Business", "Large Business"])
gender                 = st.sidebar.selectbox("Gender", ["Male", "Female"])
marital_status         = st.sidebar.selectbox("Marital Status", ["Single", "Married", "Divorced"])
designation            = st.sidebar.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
product_pitched        = st.sidebar.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])

input_data = {
    "Age": age,
    "TypeofContact": {"Company Invited": 0, "Self Enquiry": 1}[type_of_contact],
    "CityTier": city_tier,
    "DurationOfPitch": duration_pitch,
    "Occupation": {"Free Lancer": 0, "Large Business": 1, "Salaried": 2, "Small Business": 3}[occupation],
    "Gender": {"Female": 0, "Male": 1}[gender],
    "NumberOfPersonVisiting": number_person_visiting,
    "NumberOfFollowups": followups,
    "ProductPitched": {"Basic": 1, "Standard": 2, "Deluxe": 3, "Super Deluxe": 4, "King": 5}[product_pitched],
    "PreferredPropertyStar": preferred_star,
    "MaritalStatus": {"Divorced": 0, "Married": 1, "Single": 2}[marital_status],
    "NumberOfTrips": number_of_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_score,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": number_children,
    "Designation": {"Executive": 1, "Manager": 2, "Senior Manager": 3, "AVP": 4, "VP": 5}[designation],
    "MonthlyIncome": monthly_income,
}

input_df = pd.DataFrame([input_data])

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Customer Input Summary")
    st.dataframe(input_df, use_container_width=True)

with col2:
    if st.button("Predict Purchase", use_container_width=True, type="primary"):
        X_scaled = scaler.transform(input_df)
        pred = model.predict(X_scaled)[0]
        prob = model.predict_proba(X_scaled)[0][1]
        st.markdown("---")
        if pred == 1:
            st.success("✅ Likely to Purchase")
        else:
            st.error("❌ Unlikely to Purchase")
        st.metric("Purchase Probability", f"{prob:.1%}")
        st.progress(float(prob))
        if prob >= 0.7:
            st.info("🎯 High-priority lead — recommend immediate outreach.")
        elif prob >= 0.4:
            st.warning("📋 Moderate interest — worth a follow-up call.")
        else:
            st.info("💤 Low propensity — lower priority for campaign.")

st.markdown("---")
st.caption("Wellness Tourism Package Predictor | Visit with Us™ | Built with Streamlit + HuggingFace")
