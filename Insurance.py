import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# ============================
# Load dataset
# ============================
@st.cache_data
def load_data():
    df = pd.read_csv("data/medical_insurance.csv")
    return df

# ============================
# Train & Save RandomForest
# ============================
@st.cache_resource
def train_model(df):
    # Feature engineering
    df["bmi_over_30"] = (df["bmi"] > 30).astype(int)

    categorical_cols = df.select_dtypes(include=["object"]).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    X = df.drop("charges", axis=1)
    y = df["charges"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/best_rf_model.pkl")

    return model, rmse, r2

# ============================
# App Layout
# ============================
st.set_page_config(page_title="Insurance Cost Prediction", layout="wide")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["🏠 Home", "📊 EDA", "🔮 Prediction"])

df = load_data()
model, rmse, r2 = train_model(df)

# ============================
# 🏠 HOME PAGE
# ============================
if page == "🏠 Home":
    st.title("💡 Medical Insurance Cost Prediction")
    st.write("""
    Welcome to the **Medical Insurance Cost Prediction App** 🎉  

    This app helps you to:  
    - Explore the **dataset visually** with interactive charts 📊  
    - Predict **insurance charges** based on user inputs 🔮  

    Navigate using the sidebar on the left. ⬅️
    """)
    st.image("https://cdn-icons-png.flaticon.com/512/2966/2966327.png", width=150)

# ============================
# 📊 EDA Page
# ============================
if page == "📊 EDA":
    st.title("📊 Exploratory Data Analysis")

    st.write("### Dataset Preview")
    st.dataframe(df.head())

    st.write("### Summary Statistics")
    st.write(df.describe())

    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.write("### Distribution of Charges")
    fig, ax = plt.subplots()
    sns.histplot(df["charges"], bins=30, kde=True, ax=ax)
    st.pyplot(fig)

    st.write("### Charges by Smoker")
    fig, ax = plt.subplots()
    sns.boxplot(x="smoker", y="charges", data=df, ax=ax)
    st.pyplot(fig)

    st.success(f"✅ Random Forest Model Performance: RMSE = {rmse:.2f}, R² = {r2:.2f}")

# ============================
# 🔮 Prediction Page
# ============================
elif page == "🔮 Prediction":
    st.title("🔮 Predict Insurance Charges")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            age = st.slider("Age", 18, 100, 30)
            sex = st.selectbox("Sex", ["male", "female"])
            bmi = st.number_input("BMI", 10.0, 50.0, 25.0)

        with col2:
            children = st.number_input("Children", 0, 5, 0)
            smoker = st.selectbox("Smoker", ["yes", "no"])
            region = st.selectbox("Region", ["southeast", "southwest", "northeast", "northwest"])

        submit = st.form_submit_button("Predict")

    if submit:
        input_data = pd.DataFrame([{
            "age": age,
            "sex": sex,
            "bmi": bmi,
            "children": children,
            "smoker": smoker,
            "region": region
        }])

        # Add feature engineering
        input_data["bmi_over_30"] = (input_data["bmi"] > 30).astype(int)

        # Encode categorical variables same as training
        input_data = pd.get_dummies(input_data, drop_first=True)

        # Align with model training features
        train_df = pd.get_dummies(df.drop("charges", axis=1).assign(bmi_over_30=(df["bmi"] > 30).astype(int)), drop_first=True)
        input_data = input_data.reindex(columns=train_df.columns, fill_value=0)

        prediction = model.predict(input_data)[0]
        st.success(f"💰 Estimated Insurance Cost: **${prediction:,.2f}**")

