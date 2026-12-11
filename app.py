
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Gold Vision | AI Prediction",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).parent

DATA_PATH = BASE_DIR / "Gold_Price_Prediction_Dataset.csv"

MODEL_PATH = BASE_DIR / "gold_price_6feature_model.pkl"


# ==========================================
# SELECT ONLY 6 FEATURES
# ==========================================

FEATURES = [
    "USD_INR",
    "International_Gold_USD_per_oz",
    "Silver_INR_per_kg",
    "Crude_Oil_USD_per_barrel",
    "Gold24_INR_per_gram",
    "Gold24_7_Day_Moving_Average"
]

TARGET = "Next_Day_Gold24_INR_per_gram"


# ==========================================
# ROYAL BLUE AND GOLD DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg,
        #020817, #071B3D, #020817);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #06152F;
    border-right: 4px solid #D4AF37;
}

.main-title {
    text-align: center;
    color: #FFD700;
    font-size: 45px;
    font-weight: 900;
    letter-spacing: 5px;
    text-shadow: 0 0 15px rgba(255,215,0,0.4);
}

.subtitle {
    text-align: center;
    color: #E5C76B;
    letter-spacing: 4px;
    font-size: 13px;
    margin-bottom: 30px;
}

.gold-card {
    background: linear-gradient(135deg,
        #102C57, #06142E);
    border: 4px solid #D4AF37;
    border-radius: 18px;
    padding: 30px;
    text-align: center;
    box-shadow: 0 0 20px rgba(212,175,55,0.2);
}

.gold-price {
    color: #FFD700;
    font-size: 45px;
    font-weight: 900;
}

.gold-label {
    color: #E5C76B;
    font-size: 14px;
    letter-spacing: 3px;
}

div[data-testid="stForm"] {
    background: #091C3B;
    border: 3px solid #D4AF37;
    border-radius: 18px;
    padding: 25px;
}

div[data-baseweb="input"] input {
    background: #102B50;
    color: #FFD700;
    border: 2px solid #B8860B;
    border-radius: 8px;
}

div[data-testid="stNumberInput"] button {
    background: #102B50;
    color: #FFD700;
    border: 1px solid #D4AF37;
}

.stButton > button,
.stDownloadButton > button,
div[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(90deg,
        #B8860B, #FFD700);
    color: #06142F !important;
    border: 2px solid #FFF0A0;
    border-radius: 10px;
    font-weight: 900;
    min-height: 48px;
    width: 100%;
}

.stButton > button:hover,
.stDownloadButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    background: #FFF0A0;
    color: #06142F !important;
    box-shadow: 0 0 15px #D4AF37;
}

div[data-testid="stMetric"] {
    background: #102B50;
    border: 2px solid #D4AF37;
    border-radius: 12px;
    padding: 15px;
}

div[data-testid="stMetricValue"] {
    color: #FFD700;
}

h1, h2, h3 {
    color: #FFD700 !important;
}

hr {
    border-color: #D4AF37;
    border-width: 2px;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# TRAIN MODEL USING ONLY 6 FEATURES
# ==========================================

@st.cache_resource
def train_model():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Gold_Price_Prediction_Dataset.csv not found!"
        )

    df = pd.read_csv(DATA_PATH)

    required = ["Date"] + FEATURES + [TARGET]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing dataset columns: {missing}"
        )

    df["Date"] = pd.to_datetime(
        df["Date"], errors="coerce"
    )

    df = df.replace(
        [np.inf, -np.inf], np.nan
    )

    df = df.dropna(subset=required)

    df = df.sort_values("Date").reset_index(drop=True)

    X = df[FEATURES]
    y = df[TARGET]

    if len(df) < 20:
        raise ValueError("Not enough training records.")

    # Chronological 80:20 split

    split = int(len(df) * 0.80)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    # Regression pipeline

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("regressor", LinearRegression())
    ])

    # Train and evaluate

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(
        y_test, predictions
    )

    # Retrain final model using all available data

    model.fit(X, y)

    # Save trained six-feature model

    joblib.dump({
        "model": model,
        "features": FEATURES,
        "model_name": "Linear Regression"
    }, MODEL_PATH)

    # Latest observed market values for form defaults

    defaults = X.iloc[-1].to_dict()

    return model, defaults, mae, rmse, r2, len(df)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

try:

    model, defaults, mae, rmse, r2, total_rows = train_model()

except Exception as e:

    st.error(f"Model Error: {e}")
    st.stop()


# ==========================================
# HEADER
# ==========================================

st.markdown("""
<div class="main-title">
    💎 GOLD VISION 💎
</div>

<div class="subtitle">
    ROYAL BLUE & GOLD PRICE PREDICTION
</div>
""", unsafe_allow_html=True)

st.markdown("---")


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.markdown("## 💎 GOLD VISION")

    st.success("MODEL ACTIVE")

    st.markdown("---")

    st.markdown("### MODEL DETAILS")

    st.write("Algorithm: Linear Regression")

    st.write("Type: Regression")

    st.write("Input Features: 6")

    st.write("Training Records:", total_rows)

    st.markdown("---")

    st.markdown("### MODEL PERFORMANCE")

    st.write(f"MAE: ₹ {mae:,.2f}")

    st.write(f"RMSE: ₹ {rmse:,.2f}")

    st.write(f"R2 Score: {r2:.4f}")

    st.markdown("---")

    st.caption("POWERED BY MACHINE LEARNING")


# ==========================================
# SIX INPUT FIELDS
# ==========================================

st.markdown("## 📊 MARKET INDICATORS")

st.caption(
    "Enter six market indicators to predict "
    "the next day's 24K gold price."
)

with st.form("gold_prediction_form"):

    st.markdown("### ✦ ENTER MARKET DATA ✦")

    # FIRST ROW - THREE INPUTS

    row1 = st.columns(3)

    with row1[0]:

        usd = st.number_input(
            "USD / INR",
            min_value=0.01,
            value=float(defaults["USD_INR"]),
            step=0.1
        )

    with row1[1]:

        international_gold = st.number_input(
            "International Gold (USD/oz)",
            min_value=0.01,
            value=float(defaults["International_Gold_USD_per_oz"]),
            step=1.0
        )

    with row1[2]:

        silver = st.number_input(
            "Silver (INR/kg)",
            min_value=0.01,
            value=float(defaults["Silver_INR_per_kg"]),
            step=100.0
        )

    # SECOND ROW - THREE INPUTS

    row2 = st.columns(3)

    with row2[0]:

        crude = st.number_input(
            "Crude Oil (USD/barrel)",
            min_value=0.01,
            value=float(defaults["Crude_Oil_USD_per_barrel"]),
            step=1.0
        )

    with row2[1]:

        gold24 = st.number_input(
            "Current 24K Gold (INR/g)",
            min_value=0.01,
            value=float(defaults["Gold24_INR_per_gram"]),
            step=10.0
        )

    with row2[2]:

        moving_average = st.number_input(
            "24K 7-Day Average",
            min_value=0.01,
            value=float(defaults["Gold24_7_Day_Moving_Average"]),
            step=10.0
        )

    st.markdown("---")

    submit = st.form_submit_button(
        "✦ PREDICT GOLD PRICE ✦",
        use_container_width=True
    )


# ==========================================
# PREDICTION RESULT
# ==========================================

if submit:

    try:

        input_data = pd.DataFrame([{
            "USD_INR": usd,
            "International_Gold_USD_per_oz": international_gold,
            "Silver_INR_per_kg": silver,
            "Crude_Oil_USD_per_barrel": crude,
            "Gold24_INR_per_gram": gold24,
            "Gold24_7_Day_Moving_Average": moving_average
        }], columns=FEATURES)

        prediction = float(
            model.predict(input_data)[0]
        )

        if not np.isfinite(prediction) or prediction <= 0:

            st.error(
                "Invalid prediction. Please check market values."
            )

            st.stop()

        difference = prediction - gold24

        percentage = (
            difference / gold24
        ) * 100

        st.markdown("---")

        # ONLY ONE PREDICTION RESULT CARD

        st.markdown("## 🏆 PREDICTION RESULT")

        st.markdown(f"""
        <div class="gold-card">

            <div class="gold-label">
                PREDICTED NEXT DAY 24K GOLD PRICE
            </div>

            <div class="gold-price">
                ₹ {prediction:,.2f}
            </div>

            <p style="color:#E5C76B;">
                INDIAN RUPEES PER GRAM
            </p>

        </div>
        """, unsafe_allow_html=True)

        st.markdown(" ")

        # SIMPLE PRICE DIFFERENCE

        st.metric(
            "Difference from Current 24K Price",
            f"₹ {difference:,.2f}",
            delta=f"{percentage:.2f}%"
        )

        # ==================================
        # SIMPLE PREDICTION REPORT
        # NO TABLE / NO EXTRA COLUMNS
        # ==================================

        st.markdown("---")

        st.markdown("## 📋 PREDICTION REPORT")

        st.markdown(f"""
        <div class="gold-card">

            <p class="gold-label">CURRENT 24K GOLD PRICE</p>
            <h2>₹ {gold24:,.2f}</h2>

            <hr>

            <p class="gold-label">PREDICTED 24K GOLD PRICE</p>
            <div class="gold-price">
                ₹ {prediction:,.2f}
            </div>

            <hr>

            <p class="gold-label">PRICE DIFFERENCE</p>
            <h2>₹ {difference:,.2f}</h2>

        </div>
        """, unsafe_allow_html=True)

        # DOWNLOAD SIMPLE REPORT

        report = f"""
GOLD VISION - PREDICTION REPORT

Model: Linear Regression
Input Features: 6

Current 24K Gold Price: INR {gold24:.2f}
Predicted Next Day Gold Price: INR {prediction:.2f}

Price Difference: INR {difference:.2f}
Percentage Difference: {percentage:.2f}%

This is a machine learning estimate,
not a guaranteed future market price.
"""

        st.download_button(
            "⬇ DOWNLOAD REPORT",
            data=report,
            file_name="Gold_Vision_Report.txt",
            mime="text/plain",
            use_container_width=True
        )

        st.info(
            "Prediction is an estimate based on historical "
            "dataset patterns. It is not a live market quote."
        )

    except Exception as e:

        st.error(f"Prediction Error: {e}")


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown("""
<div style="
    text-align:center;
    background:#06152F;
    border:3px solid #D4AF37;
    border-radius:15px;
    padding:20px;
">

    <h2 style="color:#FFD700;">
        💎 GOLD VISION 💎
    </h2>

    <p style="color:#D4AF37; letter-spacing:3px;">
        POWERED BY MACHINE LEARNING
    </p>

    <p style="color:white;">
        ROYAL BLUE & GOLD EDITION
    </p>

</div>
""", unsafe_allow_html=True)
