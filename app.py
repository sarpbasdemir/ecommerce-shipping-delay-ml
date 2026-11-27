import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
import lightgbm as lgb

st.set_page_config(page_title="Shipment Delay Risk Predictor", page_icon="📦", layout="centered")

st.title("📦 E-Commerce Shipment Delay Risk Predictor")
st.caption("Industrial Engineering Logistics Decision Support — LightGBM + Optuna Model")


@st.cache_resource
def load_or_train_model():
    """
    Trains on the real Kaggle Train.csv if present in the working directory;
    otherwise falls back to a synthetic sample matching the dataset schema.
    """
    if os.path.exists("Train.csv"):
        df = pd.read_csv("Train.csv").drop(columns=["ID"])
        source_label = "Real Kaggle Dataset (Train.csv)"
    else:
        rng = np.random.default_rng(42)
        n = 1500
        discount = rng.integers(1, 65, size=n)
        weight = rng.integers(1000, 6500, size=n)
        cost = rng.integers(95, 310, size=n)
        calls = rng.integers(2, 8, size=n)
        rating = rng.integers(1, 6, size=n)
        prior = rng.integers(2, 10, size=n)
        wh = rng.choice(["A", "B", "C", "D", "F"], size=n)
        mode = rng.choice(["Ship", "Flight", "Road"], size=n)
        imp = rng.choice(["low", "medium", "high"], size=n)
        gender = rng.choice(["F", "M"], size=n)

        logit = -1.1 + 0.085 * discount + 0.00025 * weight - 0.05 * calls
        prob = 1.0 / (1.0 + np.exp(-logit))
        target = (rng.random(n) < prob).astype(int)

        df = pd.DataFrame({
            "Warehouse_block": wh,
            "Mode_of_Shipment": mode,
            "Customer_care_calls": calls,
            "Customer_rating": rating,
            "Cost_of_the_Product": cost,
            "Prior_purchases": prior,
            "Product_importance": imp,
            "Gender": gender,
            "Discount_offered": discount,
            "Weight_in_gms": weight,
            "Reached.on.Time_Y.N": target,
        })
        source_label = "Demo Mode (Train.csv not found; using synthetic sample)"

    df["Cost_per_Gram"] = df["Cost_of_the_Product"] / (df["Weight_in_gms"] + 1.0)
    df["Discount_Ratio"] = df["Discount_offered"] / (df["Cost_of_the_Product"] + 1.0)
    df["Calls_per_Purchase"] = df["Customer_care_calls"] / (df["Prior_purchases"] + 1.0)
    df["Is_Heavy_Item"] = (df["Weight_in_gms"] >= 4000).astype(int)

    X = df.drop(columns=["Reached.on.Time_Y.N"])
    y = df["Reached.on.Time_Y.N"]
    cat_cols = ["Warehouse_block", "Mode_of_Shipment", "Product_importance", "Gender"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pipe = Pipeline([
        ("prep", ColumnTransformer([
            ("num", "passthrough", num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ])),
        ("clf", lgb.LGBMClassifier(
            n_estimators=208, learning_rate=0.0155, num_leaves=21,
            max_depth=3, min_child_samples=46, subsample=0.84,
            colsample_bytree=0.91, random_state=42, verbose=-1
        )),
    ])
    pipe.fit(X, y)
    return pipe, source_label


model, data_source = load_or_train_model()
st.info(f"Model source: **{data_source}**")

with st.form("shipment_form"):
    col1, col2 = st.columns(2)
    with col1:
        warehouse = st.selectbox("Warehouse Block", ["A", "B", "C", "D", "F"])
        mode = st.selectbox("Mode of Shipment", ["Ship", "Flight", "Road"])
        importance = st.selectbox("Product Importance", ["low", "medium", "high"])
        gender = st.selectbox("Customer Gender", ["F", "M"])
        rating = st.slider("Customer Rating", 1, 5, 3)
    with col2:
        discount = st.slider("Discount Offered (%)", 1, 65, 12)
        weight = st.number_input("Weight (grams)", 500, 8000, 3200, step=100)
        cost = st.number_input("Product Cost ($)", 50, 400, 210, step=10)
        calls = st.slider("Customer Care Calls", 1, 8, 4)
        prior = st.slider("Prior Purchases", 1, 10, 3)

    submitted = st.form_submit_button("Predict Delay Risk", use_container_width=True)

if submitted:
    row = pd.DataFrame([{
        "Warehouse_block": warehouse,
        "Mode_of_Shipment": mode,
        "Customer_care_calls": calls,
        "Customer_rating": rating,
        "Cost_of_the_Product": cost,
        "Prior_purchases": prior,
        "Product_importance": importance,
        "Gender": gender,
        "Discount_offered": discount,
        "Weight_in_gms": weight,
        "Cost_per_Gram": cost / (weight + 1.0),
        "Discount_Ratio": discount / (cost + 1.0),
        "Calls_per_Purchase": calls / (prior + 1.0),
        "Is_Heavy_Item": int(weight >= 4000),
    }])

    delay_prob = float(model.predict_proba(row)[0][1])
    pct = delay_prob * 100.0

    st.divider()
    if delay_prob >= 0.65:
        st.error(f"🚨 HIGH DELAY RISK: **{pct:.1f}%** — Priority carrier routing or proactive SLA alert recommended.")
    elif delay_prob >= 0.45:
        st.warning(f"⚠️ MODERATE DELAY RISK: **{pct:.1f}%** — Monitor before warehouse dispatch.")
    else:
        st.success(f"✅ LOW RISK (Likely On-Time): Delay probability **{pct:.1f}%**")
