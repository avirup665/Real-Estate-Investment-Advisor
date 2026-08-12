from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CLASSIFIER_PATH, METADATA_PATH, MODEL_FEATURES, RAW_DATA_PATH, REGRESSOR_PATH
from src.feature_engineering import add_targets, build_single_property

st.set_page_config(
    page_title="Real Estate Investment Advisor",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.7rem; padding-bottom: 2rem; max-width: 1280px;}
      div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.22); padding: 14px; border-radius: 10px;}
      .small-note {font-size: .88rem; opacity: .78;}
      .result-card {border:1px solid rgba(128,128,128,.22); border-radius:12px; padding:18px; margin-top:8px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            "Full dataset not found. Add data/raw/india_housing_prices.csv before running the app."
        )
    raw = pd.read_csv(RAW_DATA_PATH)
    return add_targets(raw)


@st.cache_resource(show_spinner=False)
def load_models():
    if not CLASSIFIER_PATH.exists() or not REGRESSOR_PATH.exists():
        return None, None
    return joblib.load(CLASSIFIER_PATH), joblib.load(REGRESSOR_PATH)


@st.cache_data(show_spinner=False)
def load_metadata() -> dict:
    if not METADATA_PATH.exists():
        return {}
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def money_lakh(value: float) -> str:
    return f"₹{value:,.2f} L"


def page_overview(df: pd.DataFrame):
    st.title("Real Estate Investment Advisor")
    st.caption("Property profitability classification and five-year value forecasting")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Properties", f"{len(df):,}")
    c2.metric("States", f"{df['State'].nunique():,}")
    c3.metric("Cities", f"{df['City'].nunique():,}")
    c4.metric("Median Price", money_lakh(df["Price_in_Lakhs"].median()))

    left, right = st.columns(2)
    with left:
        city = (
            df.groupby("City", as_index=False)["Price_in_Lakhs"]
            .median()
            .sort_values("Price_in_Lakhs", ascending=False)
            .head(12)
        )
        fig = px.bar(city, x="City", y="Price_in_Lakhs", title="Median Property Price by City")
        fig.update_layout(yaxis_title="Price (Lakhs)", xaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)
    with right:
        ptype = df["Property_Type"].value_counts().reset_index()
        ptype.columns = ["Property Type", "Count"]
        fig = px.pie(ptype, names="Property Type", values="Count", hole=0.45, title="Property Type Mix")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Project scope")
    st.write(
        "This application combines two machine-learning tasks: classifying whether a property is a good investment and estimating its value after five years. "
        "The supplied dataset does not contain observed future prices or investment labels, so both targets are created using documented, reproducible proxy rules for this capstone."
    )
    anomaly_pct = 100 * df["Floor_Data_Anomaly"].mean()
    st.info(
        f"Data-quality note: {anomaly_pct:.1f}% of records have Floor_No greater than Total_Floors. "
        "Those fields are kept for audit purposes but excluded from the model feature set."
    )


def page_market_analysis(df: pd.DataFrame):
    st.title("Market Analysis")
    tab1, tab2, tab3 = st.tabs(["Price & Size", "Location", "Investment Factors"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(df, x="Price_in_Lakhs", nbins=50, title="Property Price Distribution")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            fig = px.histogram(df, x="Size_in_SqFt", nbins=50, title="Property Size Distribution")
            st.plotly_chart(fig, use_container_width=True)
        fig = px.scatter(
            df.sample(min(7000, len(df)), random_state=42),
            x="Size_in_SqFt",
            y="Price_in_Lakhs",
            color="Property_Type",
            opacity=0.5,
            title="Size vs Price",
        )
        st.plotly_chart(fig, use_container_width=True)
        fig = px.box(df, x="Property_Type", y="Price_per_SqFt_Rupees", title="Price per Sq Ft by Property Type")
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        state = df.groupby("State", as_index=False)["Price_per_SqFt_Rupees"].mean().sort_values("Price_per_SqFt_Rupees", ascending=False)
        fig = px.bar(state, x="State", y="Price_per_SqFt_Rupees", title="Average Price per Sq Ft by State")
        st.plotly_chart(fig, use_container_width=True)

        city = df.groupby("City", as_index=False)["Price_in_Lakhs"].mean().sort_values("Price_in_Lakhs", ascending=False).head(20)
        fig = px.bar(city, x="City", y="Price_in_Lakhs", title="Average Property Price — Top 20 Cities")
        st.plotly_chart(fig, use_container_width=True)

        top_localities = df.groupby("Locality")["Price_in_Lakhs"].median().nlargest(5).index
        local = df[df["Locality"].isin(top_localities)].groupby("Locality", as_index=False)["Price_in_Lakhs"].median()
        fig = px.bar(local, x="Locality", y="Price_in_Lakhs", title="Top 5 Localities by Median Property Price")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            parking = df.groupby("Parking_Space", as_index=False)["Price_in_Lakhs"].median()
            st.plotly_chart(px.bar(parking, x="Parking_Space", y="Price_in_Lakhs", title="Parking vs Median Price"), use_container_width=True)
        with c2:
            transport = df.groupby("Public_Transport_Accessibility", as_index=False).agg(
                Median_PPSF=("Price_per_SqFt_Rupees", "median"), Good_Investment_Rate=("Good_Investment", "mean")
            )
            transport["Good_Investment_Rate"] *= 100
            st.plotly_chart(px.bar(transport, x="Public_Transport_Accessibility", y="Good_Investment_Rate", title="Transport Accessibility vs Good Investment Rate"), use_container_width=True)

        amenity = df.groupby("Amenity_Count", as_index=False)["Price_per_SqFt_Rupees"].median()
        st.plotly_chart(px.line(amenity, x="Amenity_Count", y="Price_per_SqFt_Rupees", markers=True, title="Amenities vs Median Price per Sq Ft"), use_container_width=True)

        numeric = ["BHK", "Size_in_SqFt", "Price_in_Lakhs", "Price_per_SqFt_Rupees", "Age_of_Property", "Nearby_Schools", "Nearby_Hospitals", "Amenity_Count", "Transport_Score", "Good_Investment"]
        corr = df[numeric].corr(numeric_only=True).round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto", title="Numeric Feature Correlation"), use_container_width=True)


def _select_property_inputs(df: pd.DataFrame) -> dict:
    c1, c2, c3 = st.columns(3)
    with c1:
        state = st.selectbox("State", sorted(df["State"].unique()))
        city_options = sorted(df.loc[df["State"] == state, "City"].unique())
        city = st.selectbox("City", city_options)
        locality_options = sorted(df.loc[df["City"] == city, "Locality"].unique())
        locality = st.selectbox("Locality", locality_options)
        property_type = st.selectbox("Property type", sorted(df["Property_Type"].unique()))
        bhk = st.selectbox("BHK", sorted(df["BHK"].unique()))
    with c2:
        size = st.number_input("Size (sq ft)", min_value=200, max_value=15000, value=1500, step=50)
        price = st.number_input("Current price (lakhs)", min_value=5.0, max_value=5000.0, value=100.0, step=5.0)
        furnished = st.selectbox("Furnished status", sorted(df["Furnished_Status"].unique()))
        age = st.number_input("Age of property", min_value=0, max_value=100, value=10, step=1)
        schools = st.number_input("Nearby schools", min_value=0, max_value=20, value=3, step=1)
        hospitals = st.number_input("Nearby hospitals", min_value=0, max_value=20, value=2, step=1)
    with c3:
        transport = st.selectbox("Public transport accessibility", ["Low", "Medium", "High"], index=1)
        parking = st.selectbox("Parking space", ["Yes", "No"])
        security = st.selectbox("Security", ["Yes", "No"])
        amenities = st.multiselect("Amenities", ["Gym", "Pool", "Garden", "Clubhouse", "Playground"], default=["Gym", "Garden", "Clubhouse"])
        facing = st.selectbox("Facing", sorted(df["Facing"].unique()))
        owner_type = st.selectbox("Owner type", sorted(df["Owner_Type"].unique()))
        availability = st.selectbox("Availability", sorted(df["Availability_Status"].unique()))

    year_built = max(1900, 2025 - int(age))
    return {
        "ID": 0,
        "State": state,
        "City": city,
        "Locality": locality,
        "Property_Type": property_type,
        "BHK": int(bhk),
        "Size_in_SqFt": int(size),
        "Price_in_Lakhs": float(price),
        "Price_per_SqFt": 0.0,
        "Year_Built": year_built,
        "Furnished_Status": furnished,
        "Floor_No": 1,
        "Total_Floors": 1,
        "Age_of_Property": int(age),
        "Nearby_Schools": int(schools),
        "Nearby_Hospitals": int(hospitals),
        "Public_Transport_Accessibility": transport,
        "Parking_Space": parking,
        "Security": security,
        "Amenities": ", ".join(amenities) if amenities else "None",
        "Facing": facing,
        "Owner_Type": owner_type,
        "Availability_Status": availability,
    }


def page_investment_advisor(df: pd.DataFrame, classifier, regressor):
    st.title("Investment Advisor")
    st.write("Enter a property's details to estimate investment quality and five-year value.")
    if classifier is None or regressor is None:
        st.error("Model files are missing. Run `python scripts/train_models.py` first.")
        return

    with st.form("investment_form"):
        raw = _select_property_inputs(df)
        submitted = st.form_submit_button("Analyze Property", use_container_width=True)

    if submitted:
        engineered = build_single_property(raw)
        X = engineered[MODEL_FEATURES]
        prediction = int(classifier.predict(X)[0])
        confidence = float(classifier.predict_proba(X)[0, 1]) if hasattr(classifier, "predict_proba") else np.nan
        future_price = max(float(regressor.predict(X)[0]), 0.0)
        current_price = raw["Price_in_Lakhs"]
        profit = future_price - current_price
        roi = (profit / current_price * 100) if current_price else 0.0

        st.subheader("Prediction")
        if prediction == 1:
            st.success("Good Investment")
        else:
            st.warning("Needs Further Review")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model Confidence", f"{confidence * 100:.1f}%" if np.isfinite(confidence) else "N/A")
        c2.metric("Current Price", money_lakh(current_price))
        c3.metric("Estimated Price in 5 Years", money_lakh(future_price))
        c4.metric("Estimated ROI", f"{roi:.1f}%")

        st.caption(
            "The five-year forecast is a model estimate trained on a proxy target created from the supplied dataset. "
            "It should be used as a project demonstration, not as financial advice."
        )


def page_property_explorer(df: pd.DataFrame):
    st.title("Property Explorer")
    c1, c2, c3, c4 = st.columns(4)
    states = c1.multiselect("State", sorted(df["State"].unique()))
    types = c2.multiselect("Property type", sorted(df["Property_Type"].unique()))
    bhks = c3.multiselect("BHK", sorted(df["BHK"].unique()))
    price_range = c4.slider("Price range (lakhs)", float(df["Price_in_Lakhs"].min()), float(df["Price_in_Lakhs"].max()), (float(df["Price_in_Lakhs"].quantile(.05)), float(df["Price_in_Lakhs"].quantile(.95))))

    view = df.copy()
    if states:
        view = view[view["State"].isin(states)]
    if types:
        view = view[view["Property_Type"].isin(types)]
    if bhks:
        view = view[view["BHK"].isin(bhks)]
    view = view[view["Price_in_Lakhs"].between(*price_range)]

    st.write(f"{len(view):,} matching properties")
    cols = ["ID", "State", "City", "Locality", "Property_Type", "BHK", "Size_in_SqFt", "Price_in_Lakhs", "Parking_Space", "Availability_Status", "Good_Investment", "Future_Price_5Y"]
    st.dataframe(view[cols].head(500), use_container_width=True, hide_index=True)


def page_model_performance(metadata: dict):
    st.title("Model Performance")
    if not metadata:
        st.error("Model metadata is missing. Train the models before opening this page.")
        return

    st.caption(f"Model selection rows: {metadata.get('selection_rows', metadata.get('training_rows', 0)):,} · Final refit rows: {metadata.get('final_refit_rows', metadata.get('training_rows', 0)):,}")
    cls = metadata["classification"]
    reg = metadata["regression"]

    st.subheader("Classification")
    st.write(f"Best model: **{cls['best_model']}**")
    m = cls["metrics"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.3f}")
    c2.metric("Precision", f"{m['precision']:.3f}")
    c3.metric("Recall", f"{m['recall']:.3f}")
    c4.metric("F1 Score", f"{m['f1']:.3f}")
    cls_df = pd.DataFrame(cls["comparison"])
    st.dataframe(cls_df, use_container_width=True, hide_index=True)

    cls_eval = cls.get("evaluation", {})
    ec1, ec2 = st.columns(2)
    with ec1:
        cm = cls_eval.get("confusion_matrix")
        if cm:
            cm_df = pd.DataFrame(cm, index=["Actual 0", "Actual 1"], columns=["Predicted 0", "Predicted 1"])
            st.plotly_chart(px.imshow(cm_df, text_auto=True, title="Confusion Matrix"), use_container_width=True)
    with ec2:
        roc = cls_eval.get("roc", {})
        if roc.get("fpr"):
            roc_df = pd.DataFrame({"False Positive Rate": roc["fpr"], "True Positive Rate": roc["tpr"]})
            fig = px.line(roc_df, x="False Positive Rate", y="True Positive Rate", title="ROC Curve")
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)

    st.subheader("Regression")
    st.write(f"Best model: **{reg['best_model']}**")
    m = reg["metrics"]
    c1, c2, c3 = st.columns(3)
    c1.metric("MAE", f"{m['mae']:.3f}")
    c2.metric("RMSE", f"{m['rmse']:.3f}")
    c3.metric("R²", f"{m['r2']:.3f}")
    reg_df = pd.DataFrame(reg["comparison"])
    st.dataframe(reg_df, use_container_width=True, hide_index=True)

    reg_eval = reg.get("evaluation", {})
    if reg_eval.get("actual"):
        eval_df = pd.DataFrame(reg_eval)
        er1, er2 = st.columns(2)
        with er1:
            fig = px.scatter(eval_df, x="actual", y="predicted", title="Actual vs Predicted")
            lo = min(eval_df["actual"].min(), eval_df["predicted"].min())
            hi = max(eval_df["actual"].max(), eval_df["predicted"].max())
            fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)
        with er2:
            st.plotly_chart(px.histogram(eval_df, x="residual", nbins=35, title="Residual Distribution"), use_container_width=True)

    fi = cls.get("feature_importance", [])
    if fi:
        fi_df = pd.DataFrame(fi).sort_values("importance")
        st.plotly_chart(px.bar(fi_df, x="importance", y="feature", orientation="h", title="Top Classification Features"), use_container_width=True)


def page_methodology():
    st.title("Methodology")
    st.markdown(
        """
### Workflow
1. Validate the supplied housing dataset and remove exact duplicates.
2. Engineer price-per-square-foot, amenity, parking, security and transport features.
3. Create the two project targets using documented proxy rules because the supplied CSV contains neither target.
4. Compare at least five classification and regression algorithms using an 80/20 train-test split.
5. Track experiments with MLflow and save the best preprocessing + model pipelines.
6. Load the saved pipelines in Streamlit for consistent inference.

### Important project limitation
`Good_Investment` and `Future_Price_5Y` are **derived targets**, not observed historical outcomes. The project demonstrates the full machine-learning workflow, but the forecasts should not be interpreted as financial advice.
        """
    )


def main():
    df = load_data()
    classifier, regressor = load_models()
    metadata = load_metadata()

    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Overview", "Market Analysis", "Investment Advisor", "Property Explorer", "Model Performance", "Methodology"],
        label_visibility="collapsed",
    )
    st.sidebar.markdown("---")
    st.sidebar.caption("Data Science Capstone Project")

    if page == "Overview":
        page_overview(df)
    elif page == "Market Analysis":
        page_market_analysis(df)
    elif page == "Investment Advisor":
        page_investment_advisor(df, classifier, regressor)
    elif page == "Property Explorer":
        page_property_explorer(df)
    elif page == "Model Performance":
        page_model_performance(metadata)
    else:
        page_methodology()


if __name__ == "__main__":
    main()
