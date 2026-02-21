import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(page_title="Tourism Prediction", layout="wide")

st.title("🇱🇰 Sri Lanka Tourism Prediction Dashboard")

# -------------------------------
# LOAD MODEL
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("tourism_model.pkl")

model = load_model()

# -------------------------------
# LOAD DATA (for graphs)
# -------------------------------
df = pd.read_csv("tourism_monthly_final.csv")
df = df.fillna(0)

# -------------------------------
# SIDEBAR INPUTS
# -------------------------------
st.sidebar.header("📥 Input Parameters")

month = st.sidebar.slider("Month", 1, 12)
lag1 = st.sidebar.number_input("Previous Month Arrivals", value=100000)
lag12 = st.sidebar.number_input("Last Year Same Month", value=100000)
covid = st.sidebar.selectbox("Pandamic Impact", [0, 1])

prediction_type = st.sidebar.selectbox(
    "Prediction Type",
    ["Monthly", "Quarterly", "Yearly"]
)

# -------------------------------
# PREDICTION LOGIC
# -------------------------------
def predict_values():
    results = []
    current_lag1 = lag1

    if prediction_type == "Monthly":
        months = [month]
    elif prediction_type == "Quarterly":
        months = [(month + i - 1) % 12 + 1 for i in range(3)]
    else:
        months = list(range(1, 13))

    for m in months:
        input_data = pd.DataFrame(
            [[m, current_lag1, lag12, covid]],
            columns=["Month_Num", "Lag_1", "Lag_12", "Pandamic"]
        )

        pred = model.predict(input_data)[0]
        results.append(pred)
        current_lag1 = pred

    return months, results

# -------------------------------
# MAIN DISPLAY
# -------------------------------
col1, col2 = st.columns(2)

with col1:
    st.subheader("📊 Prediction")

    if st.button("Predict"):
        months, results = predict_values()
        total = sum(results)

        if prediction_type == "Monthly":
            st.success(f"Predicted Arrivals: {int(results[0]):,}")
        else:
            st.success(f"Total {prediction_type} Arrivals: {int(total):,}")

# -------------------------------
# GRAPH VISUALIZATION
# -------------------------------
# with col2:
#     st.subheader("📈 Trend Visualization")

#     if st.button("Show Trend Graph"):
#         months, results = predict_values()

#         plt.figure()
#         plt.plot(months, results)
#         plt.xlabel("Month")
#         plt.ylabel("Arrivals")
#         plt.title("Predicted Trend")

#         st.pyplot(plt)

# -------------------------------
# SHAP EXPLAINABILITY
# -------------------------------
st.subheader("🔍 Model Explainability (SHAP)")

try:
    input_data = pd.DataFrame(
        [[month, lag1, lag12, covid]],
        columns=["Month_Num", "Lag_1", "Lag_12", "Pandamic"]
    )

    explainer = shap.Explainer(model)
    shap_values = explainer(input_data)

    st.write("Feature Impact on Prediction:")

    fig, ax = plt.subplots()
    shap.plots.waterfall(shap_values[0], show=False)
    st.pyplot(fig)

except:
    st.warning("SHAP visualization not available")

# -------------------------------
# DATA VIEW
# -------------------------------
st.subheader("📂 Dataset Preview using for train the model")
st.dataframe(df.tail(169))

# -------------------------------
# ABOUT SECTION
# -------------------------------
st.markdown("---")
st.subheader("ℹ️ About This Project")

st.write("""
- Model: XGBoost Regressor  
- Features:
  - Month (seasonality)
  - Lag_1 (previous month)
  - Lag_12 (previous year)
  - Pandamic indicator  

This system predicts tourism demand and provides explainable insights using SHAP.
""")