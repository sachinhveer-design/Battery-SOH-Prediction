import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from tensorflow.keras.models import load_model

# -----------------------------
# Page setup and dark styling
# -----------------------------
st.set_page_config(
    page_title="Battery IQ | SOH Predictor",
    page_icon="🔋",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: #0b1120; color: #e5e7eb; }
[data-testid="stSidebar"] { background: #111c30; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
h1, h2, h3 { color: #f8fafc; }
[data-testid="stMetric"] {
    background: #142238; border: 1px solid #263b57;
    padding: 15px; border-radius: 12px;
}
div[data-testid="stMetricValue"] { color: #38bdf8; }
.stButton > button, .stDownloadButton > button {
    border-radius: 9px; border: 1px solid #2563eb;
}
.small-muted { color: #94a3b8; font-size: 0.88rem; }
</style>
""", unsafe_allow_html=True)

BASE = Path(__file__).parent
FEATURES = ["Cycle", "ICA_Mean", "ICA_Area", "ICA_Std"]

@st.cache_data
def load_data():
    df = pd.read_csv(BASE / "battery_features.csv")
    df["Battery"] = df["Battery"].astype(str)
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=FEATURES + ["SOH"])
    return df.sort_values(["Battery", "Cycle"]).reset_index(drop=True)

@st.cache_data
def load_metrics():
    return pd.read_csv(BASE / "model_metrics.csv")

@st.cache_resource
def load_assets():
    rf = joblib.load(BASE / "random_forest.pkl")
    svr = joblib.load(BASE / "svr.pkl")
    scaler = joblib.load(BASE / "lstm_scaler.pkl")
    lstm = load_model(BASE / "lstm.keras", compile=False)
    with open(BASE / "config.json", "r") as f:
        config = json.load(f)
    return rf, svr, lstm, scaler, config

try:
    data = load_data()
    metrics_df = load_metrics()
    rf_model, svr_model, lstm_model, lstm_scaler, config = load_assets()
except Exception as exc:
    st.error("The app could not load its project files.")
    st.exception(exc)
    st.stop()

sequence_length = int(config.get("sequence_length", 10))
battery_names = sorted(data["Battery"].unique().tolist())

# Predictions are generated from the saved final models.
@st.cache_data
def build_predictions(df):
    output = []
    for battery, group in df.groupby("Battery", sort=True):
        group = group.sort_values("Cycle").copy()
        x = group[FEATURES].astype(float)
        group["RF_Predicted"] = rf_model.predict(x)
        group["SVR_Predicted"] = svr_model.predict(x)

        x_scaled = lstm_scaler.transform(x)
        lstm_values = [np.nan] * len(group)
        if len(group) >= sequence_length:
            sequences = np.array([
                x_scaled[i-sequence_length+1:i+1]
                for i in range(sequence_length-1, len(group))
            ])
            preds = lstm_model.predict(sequences, verbose=0).reshape(-1)
            lstm_values[sequence_length-1:] = preds

        group["LSTM_Predicted"] = lstm_values
        output.append(group)
    return pd.concat(output, ignore_index=True)

predictions = build_predictions(data)

# -----------------------------
# Header
# -----------------------------
st.markdown("""
<div style="display:flex; align-items:center; gap:14px;">
  <div style="font-size:42px;">🔋</div>
  <div>
    <div style="font-size:30px; font-weight:800; color:#f8fafc;">BATTERY IQ</div>
    <div style="color:#94a3b8; letter-spacing:2px; font-size:12px;">
      LITHIUM-ION STATE-OF-HEALTH ANALYTICS
    </div>
  </div>
</div>
""", unsafe_allow_html=True)
st.caption("NASA battery ageing dataset • Machine Learning & Deep Learning")

# -----------------------------
# Sidebar controls
# -----------------------------
st.sidebar.title("⚙️ Controls")
selected_battery = st.sidebar.selectbox("Select battery", battery_names)
model_choice = st.sidebar.selectbox(
    "Prediction model",
    ["Random Forest", "SVR", "LSTM"],
)
model_column = {
    "Random Forest": "RF_Predicted",
    "SVR": "SVR_Predicted",
    "LSTM": "LSTM_Predicted",
}[model_choice]

battery_df = predictions[predictions["Battery"] == selected_battery].copy()
battery_df = battery_df.sort_values("Cycle").reset_index(drop=True)
valid_model_rows = battery_df.dropna(subset=[model_column])

# -----------------------------
# Summary cards
# -----------------------------
latest = battery_df.iloc[-1]
latest_prediction = (
    valid_model_rows.iloc[-1][model_column]
    if not valid_model_rows.empty else np.nan
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Battery ID", selected_battery)
c2.metric("Cycles available", f"{len(battery_df)}")
c3.metric("Latest actual SOH", f"{latest['SOH']:.2f}%")
c4.metric(
    f"Latest {model_choice} estimate",
    "Not available" if pd.isna(latest_prediction) else f"{latest_prediction:.2f}%",
)

st.divider()

# -----------------------------
# SOH trend and model prediction
# -----------------------------
left, right = st.columns([1.5, 1])

with left:
    st.subheader("📉 SOH degradation and prediction")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=battery_df["Cycle"], y=battery_df["SOH"],
        mode="lines+markers", name="Actual SOH",
        line=dict(color="#e2e8f0", width=2),
        marker=dict(size=4),
    ))
    fig.add_trace(go.Scatter(
        x=battery_df["Cycle"], y=battery_df[model_column],
        mode="lines", name=f"{model_choice} prediction",
        line=dict(color="#38bdf8", width=2, dash="dash"),
        connectgaps=False,
    ))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30", height=420,
        xaxis_title="Discharge cycle", yaxis_title="SOH (%)",
        legend=dict(orientation="h", y=1.12),
        margin=dict(l=10, r=10, t=35, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("🎯 Cycle-level prediction")
    cycle_values = battery_df["Cycle"].astype(int).tolist()
    selected_cycle = st.selectbox(
        "Choose a cycle",
        cycle_values,
        index=len(cycle_values)-1,
    )
    row = battery_df[battery_df["Cycle"] == selected_cycle].iloc[0]
    prediction_value = row[model_column]

    st.markdown('<div style="background:#142238;border:1px solid #263b57;'
                'border-radius:14px;padding:22px;">', unsafe_allow_html=True)
    st.caption(f"{selected_battery} • CYCLE {selected_cycle}")
    if pd.isna(prediction_value):
        st.warning(
            f"LSTM needs {sequence_length} consecutive cycles. "
            "A prediction is not available for this early cycle."
        )
    else:
        st.markdown(
            f'<div style="font-size:38px;font-weight:800;color:#38bdf8;">'
            f'{prediction_value:.2f}%</div>',
            unsafe_allow_html=True,
        )
        st.write(f"Actual SOH: **{row['SOH']:.2f}%**")
        st.write(f"Absolute difference: **{abs(row['SOH'] - prediction_value):.2f} percentage points**")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("**ICA input features**")
    st.dataframe(
        pd.DataFrame({
            "Feature": ["Cycle", "ICA Mean", "ICA Area", "ICA Std"],
            "Value": [
                row["Cycle"], row["ICA_Mean"],
                row["ICA_Area"], row["ICA_Std"]
            ],
        }),
        hide_index=True,
        use_container_width=True,
    )

st.divider()

# -----------------------------
# ICA feature analysis
# -----------------------------
st.subheader("🧪 ICA feature analysis")
ica_col1, ica_col2 = st.columns(2)

with ica_col1:
    fig_ica = px.line(
        battery_df, x="Cycle", y="ICA_Mean",
        title="ICA Mean across cycles",
        markers=True,
    )
    fig_ica.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30", height=330,
    )
    st.plotly_chart(fig_ica, use_container_width=True)

with ica_col2:
    fig_area = px.line(
        battery_df, x="Cycle", y="ICA_Area",
        title="ICA Area across cycles",
        markers=True,
    )
    fig_area.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30", height=330,
    )
    st.plotly_chart(fig_area, use_container_width=True)

# -----------------------------
# Model comparison
# -----------------------------
st.divider()
st.subheader("🏁 Model validation performance")
st.caption(
    "These are the previously recorded validation metrics from your project, "
    "not scores calculated on the final all-data deployment models."
)

metric_display = metrics_df.copy()
metric_display.columns = [str(c) for c in metric_display.columns]
st.dataframe(
    metric_display.style.format({
        "MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}"
    }),
    hide_index=True,
    use_container_width=True,
)

m1, m2 = st.columns(2)
with m1:
    fig_mae = px.bar(
        metrics_df, x="Model", y="MAE",
        title="MAE comparison (lower is better)",
        text_auto=".3f",
    )
    fig_mae.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30",
    )
    st.plotly_chart(fig_mae, use_container_width=True)

with m2:
    fig_r2 = px.bar(
        metrics_df, x="Model", y="R2",
        title="R² comparison (higher is better)",
        text_auto=".3f",
    )
    fig_r2.update_layout(
        template="plotly_dark", paper_bgcolor="#0b1120",
        plot_bgcolor="#111c30",
    )
    st.plotly_chart(fig_r2, use_container_width=True)

# -----------------------------
# Data table and download
# -----------------------------
st.divider()
st.subheader("📋 Battery measurements and predictions")
display_cols = [
    "Battery", "Cycle", "Capacity", "SOH",
    "ICA_Mean", "ICA_Area", "ICA_Std",
    "RF_Predicted", "SVR_Predicted", "LSTM_Predicted",
]
st.dataframe(
    battery_df[display_cols].round(4),
    use_container_width=True,
    hide_index=True,
)

st.download_button(
    "⬇️ Download selected battery results (CSV)",
    data=battery_df[display_cols].to_csv(index=False).encode("utf-8"),
    file_name=f"{selected_battery}_SOH_predictions.csv",
    mime="text/csv",
)

st.markdown("""
<div style="text-align:center; color:#64748b; padding:25px 0 5px 0;">
  MLDL Course Project • NASA Lithium-Ion Battery Dataset • SOH Prediction
</div>
""", unsafe_allow_html=True)
st.markdown("""
<style>
[data-testid="stHeader"] {
    display: none;
}

[data-testid="stToolbar"] {
    display: none;
}

[data-testid="stDecoration"] {
    display: none;
}
</style>
""", unsafe_allow_html=True)
