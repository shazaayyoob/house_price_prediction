import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="House Price Predictor", page_icon="🏠")


@st.cache_resource
def load_bundle():
    return joblib.load("model.pkl")


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("model.pkl not found. Run `python3 train_model.py` first.")
    st.stop()

model = bundle["model"]
ranges = bundle["numeric_ranges"]
cats = bundle["categories"]

st.title("🏠 House Price Predictor")
st.write(
    "Enter the house details below and the trained "
    f"**{bundle['model_name']}** model will estimate the price."
)


def num_input(label, col, default):
    lo, hi = ranges[col]
    return st.number_input(
        label, min_value=int(lo), max_value=int(hi * 2), value=int(default), step=1
    )


col1, col2 = st.columns(2)
with col1:
    area = num_input("Area (sq ft)", "area", 3000)
    bedrooms = num_input("Bedrooms", "bedrooms", 3)
    bathrooms = num_input("Bathrooms", "bathrooms", 2)
    stories = num_input("Stories (floors)", "stories", 2)
    parking = num_input("Parking spaces", "parking", 1)
with col2:
    mainroad = st.selectbox("Main road access", cats["mainroad"], index=cats["mainroad"].index("yes"))
    guestroom = st.selectbox("Guest room", cats["guestroom"])
    basement = st.selectbox("Basement", cats["basement"])
    hotwater = st.selectbox("Hot water heating", cats["hotwaterheating"])
    aircon = st.selectbox("Air conditioning", cats["airconditioning"])
    prefarea = st.selectbox("Preferred area", cats["prefarea"])
    furnishing = st.selectbox("Furnishing status", cats["furnishingstatus"])

if st.button("Predict price", type="primary"):
    row = pd.DataFrame(
        [
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "stories": stories,
                "mainroad": mainroad,
                "guestroom": guestroom,
                "basement": basement,
                "hotwaterheating": hotwater,
                "airconditioning": aircon,
                "parking": parking,
                "prefarea": prefarea,
                "furnishingstatus": furnishing,
            }
        ]
    )[bundle["feature_columns"]]
    price = float(model.predict(row)[0])
    st.success(f"Predicted house price: ₹ {price:,.0f}")

with st.expander("Model performance (test set)"):
    m = bundle["metrics"][bundle["model_name"]]
    st.write(f"R²: **{m['R2']:.3f}**")
    st.write(f"MAE: **{m['MAE']:,.0f}**")
    st.write(f"RMSE: **{m['RMSE']:,.0f}**")
