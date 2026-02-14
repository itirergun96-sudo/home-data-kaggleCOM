import streamlit as st
import pandas as pd
import joblib

# Model yükle
model = joblib.load("house_price_model.pkl")

st.title("🏠 House Price Prediction")
st.write("Enter house features to predict price.")

# Örnek input alanları (dataset’teki önemli numeric feature’lar)
overall_qual = st.slider("Overall Quality (1-10)", 1, 10, 5)
gr_liv_area = st.number_input("Living Area (sq ft)", 500, 5000, 1500)
garage_cars = st.slider("Garage Capacity", 0, 4, 1)
total_bsmt = st.number_input("Basement Area", 0, 3000, 800)
year_built = st.number_input("Year Built", 1900, 2025, 2000)

input_data = pd.DataFrame([{
    "OverallQual": overall_qual,
    "GrLivArea": gr_liv_area,
    "GarageCars": garage_cars,
    "TotalBsmtSF": total_bsmt,
    "YearBuilt": year_built
}])

# Eksik kolonları modele uydur
model_features = model.feature_names_in_
for col in model_features:
    if col not in input_data.columns:
        input_data[col] = 0

input_data = input_data[model_features]

if st.button("Predict Price"):
    prediction = model.predict(input_data)[0]
    st.success(f"Estimated Price: ${prediction:,.0f}")
