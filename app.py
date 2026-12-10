
import streamlit as st
import pandas as pd
import joblib
import os

# PAGE CONFIG
st.set_page_config(
    page_title="Royal Estate | AI Predictor",
    page_icon="👑",
    layout="wide"
)

# ROYAL GOLD CSS
st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080808, #17130B, #080808);
    color: #F5E6C8;
}

header {
    background: transparent !important;
}

h1, h2, h3, p, label {
    color: #F5E6C8 !important;
}

.main-title {
    text-align: center;
    font-size: 43px;
    font-weight: 900;
    color: #D4AF37;
    letter-spacing: 3px;
    padding: 15px;
}

.subtitle {
    text-align: center;
    font-size: 16px;
    color: #C6A96B;
    letter-spacing: 2px;
}

.gold-line {
    border: 1px solid #B8860B;
    margin: 20px 0;
}

div[data-testid="stForm"] {
    background: linear-gradient(145deg, #211B10, #100E09);
    padding: 30px;
    border: 1px solid #B8860B;
    border-radius: 18px;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #29200F, #15110A);
    padding: 25px;
    border: 1px solid #D4AF37;
    border-radius: 16px;
}

[data-testid="stMetricLabel"] {
    color: #D4AF37 !important;
}

[data-testid="stMetricValue"] {
    color: #FFE5A0 !important;
}

.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(90deg, #A67C00, #FFD700, #B8860B);
    color: #080808 !important;
    font-weight: 900;
    border: 1px solid #F5D76E;
    border-radius: 12px;
    height: 52px;
    width: 100%;
    transition: 0.3s;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #FFE5A0;
    color: black !important;
    transform: scale(1.02);
}

input, textarea {
    background-color: #211B10 !important;
    color: white !important;
}

div[data-baseweb="input"] {
    border: 1px solid #9C792D;
    border-radius: 8px;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #17130B, #080808);
    border-right: 1px solid #B8860B;
}

section[data-testid="stSidebar"] * {
    color: #E6C875 !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #B8860B;
}

</style>
""", unsafe_allow_html=True)


# LOAD MODEL
@st.cache_resource
def load_model():
    path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "house_price_model.pkl"
    )
    return joblib.load(path)


try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    st.error(f"Model loading error: {e}")


# HEADER
st.markdown(
    '<div class="main-title">👑 ROYAL ESTATE</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">LUXURY AI HOUSE PRICE PREDICTION</div>',
    unsafe_allow_html=True
)

st.markdown('<hr class="gold-line">', unsafe_allow_html=True)


# SIDEBAR
st.sidebar.markdown(
    "<h2 style='text-align:center;color:#D4AF37;'>👑 ROYAL ESTATE</h2>",
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "NAVIGATION",
    ["🏡 Price Prediction", "📊 About Model"]
)

st.sidebar.markdown("---")
st.sidebar.info("Premium AI Real Estate System")
st.sidebar.caption("Powered by Machine Learning")


# PRICE PREDICTION
if page == "🏡 Price Prediction":

    st.markdown("## ✨ Property Details")
    st.write("Enter your property information to discover its estimated market value.")

    with st.form("royal_prediction"):

        col1, col2 = st.columns(2)

        with col1:
            area = st.number_input(
                "📐 Property Area (SqFt)",
                min_value=1.0,
                value=1200.0,
                step=50.0
            )

            bedrooms = st.number_input(
                "🛏 Bedrooms",
                min_value=0,
                value=2
            )

            bathrooms = st.number_input(
                "🚿 Bathrooms",
                min_value=0,
                value=2
            )

            location_code = st.number_input(
                "📍 Location Code",
                min_value=0,
                value=1
            )

        with col2:
            age = st.number_input(
                "🏠 Property Age (Years)",
                min_value=0,
                value=5
            )

            distance = st.number_input(
                "🌆 Distance to City (Km)",
                min_value=0.0,
                value=5.0,
                step=0.5
            )

            area_code = st.number_input(
                "🗺 Area Code",
                min_value=0,
                value=1
            )

        st.write("")

        predict = st.form_submit_button(
            "👑  PREDICT PROPERTY VALUE  👑"
        )


    # RESULT
    if predict:

        if not model_loaded:
            st.error("Model file not found. Check house_price_model.pkl")

        else:
            try:
                input_data = pd.DataFrame([{
                    'Area_SqFt': area,
                    'Bedrooms': bedrooms,
                    'Bathrooms': bathrooms,
                    'Location_Code': location_code,
                    'Age_Years': age,
                    'Distance_to_City_Km': distance,
                    'Area_Code': area_code
                }])

                expected = list(model.feature_names_in_)
                input_data = input_data[expected]

                prediction = float(
                    model.predict(input_data)[0]
                )

                st.markdown("---")
                st.markdown("## 👑 Royal Prediction Result")

                if prediction >= 0:

                    st.success("Property valuation generated successfully!")

                    c1, c2 = st.columns(2)

                    with c1:
                        st.metric(
                            "💰 ESTIMATED HOUSE PRICE",
                            f"₹ {prediction:,.2f} Lakhs"
                        )

                    with c2:
                        st.metric(
                            "📐 PROPERTY AREA",
                            f"{area:,.0f} SqFt"
                        )

                    st.info(
                        "This estimated value is generated using "
                        "your trained Machine Learning model."
                    )

                else:
                    st.warning("Invalid negative price returned by model.")

            except Exception as e:
                st.error(f"Prediction Error: {e}")


# ABOUT MODEL
elif page == "📊 About Model":

    st.markdown("## 👑 About Royal AI Model")

    st.write(
        "Royal Estate uses Machine Learning regression "
        "to estimate property prices based on seven input features."
    )

    st.markdown("---")

    c1, c2, c3 = st.columns(3)

    c1.metric("Input Features", "07")
    c2.metric("Algorithm", "Regression")
    c3.metric("Output", "Price in Lakhs")

    st.markdown("## 📚 Model Features")

    features = pd.DataFrame({
        "Feature": [
            "Area_SqFt",
            "Bedrooms",
            "Bathrooms",
            "Location_Code",
            "Age_Years",
            "Distance_to_City_Km",
            "Area_Code"
        ],
        "Description": [
            "Property area in square feet",
            "Number of bedrooms",
            "Number of bathrooms",
            "Location identification code",
            "Age of the property",
            "Distance from city",
            "Area identification code"
        ]
    })

    st.dataframe(
        features,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("## 🎯 Prediction Target")

    st.success("Price_Lakhs – Estimated House Price")

    st.markdown("---")

    st.markdown(
        "<h4 style='text-align:center;color:#D4AF37;'>"
        "👑 ROYAL ESTATE | PREMIUM AI EXPERIENCE"
        "</h4>",
        unsafe_allow_html=True
    )

    st.caption(
        "Developed using Python | Pandas | Scikit-learn | Streamlit"
    )
