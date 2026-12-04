from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.config import DATA_PATH, RESULTS_DIR, MODEL_FILES, SCALER_PATH
from src.preprocessing import load_and_clean_data
from src.forecasting import forecast_next_hours

st.set_page_config(
    page_title="Energy Forecasting AI",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Energy Consumption Forecasting")
st.caption("Hourly electricity demand forecasting using Sequential Deep Learning")

try:
    df = load_and_clean_data()
except Exception as exc:
    st.error(f"Cannot load dataset: {exc}")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Total records", f"{len(df):,}")
col2.metric("Average demand", f"{df['AEP_MW'].mean():,.0f} MW")
col3.metric("Latest demand", f"{df['AEP_MW'].iloc[-1]:,.0f} MW")

st.subheader("Historical Energy Consumption")
days = st.slider("Display recent history (days)", min_value=7, max_value=90, value=30)
recent = df.tail(days * 24)
fig = go.Figure()
fig.add_trace(go.Scatter(
    x=recent.index, y=recent["AEP_MW"],
    mode="lines", name="Actual consumption"
))
fig.update_layout(
    xaxis_title="Datetime", yaxis_title="Energy demand (MW)",
    template="plotly_white", height=400
)
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("AI Forecasting")
left, right = st.columns([1, 2])
with left:
    model_name = st.selectbox("Select Deep Learning model", ["LSTM", "GRU", "RNN"])
    horizon = st.slider("Forecast horizon (hours)", 1, 24, 6)
    run_forecast = st.button("Run Forecast", type="primary", use_container_width=True)

with right:
    st.info(
        "The model uses the previous 24 hourly observations to predict the next hour. "
        "For multi-hour forecasts, predictions are fed back recursively."
    )

if run_forecast:
    if not MODEL_FILES[model_name].exists() or not SCALER_PATH.exists():
        st.warning("Models have not been trained. Close this page and run `python run.py`.")
    else:
        with st.spinner("Generating forecast..."):
            forecast_df = forecast_next_hours(model_name, horizon)
        st.success(f"{model_name} forecast completed.")
        st.dataframe(forecast_df, use_container_width=True)
        forecast_fig = go.Figure()
        history_plot = df.tail(48)
        forecast_fig.add_trace(go.Scatter(
            x=history_plot.index, y=history_plot["AEP_MW"],
            mode="lines", name="Historical"
        ))
        forecast_fig.add_trace(go.Scatter(
            x=forecast_df["Datetime"], y=forecast_df["Predicted_MW"],
            mode="lines+markers", name="Forecast"
        ))
        forecast_fig.update_layout(
            xaxis_title="Datetime", yaxis_title="Energy demand (MW)",
            template="plotly_white", height=400
        )
        st.plotly_chart(forecast_fig, use_container_width=True)
        st.download_button(
            "Download forecast CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8-sig"),
            file_name="energy_forecast.csv",
            mime="text/csv"
        )

st.divider()
st.subheader("Model Evaluation")
metrics_path = RESULTS_DIR / "evaluation.csv"
if metrics_path.exists():
    metrics = pd.read_csv(metrics_path).sort_values("RMSE")
    st.caption("Test-set metrics. Lower MAE, MSE and RMSE indicate better performance.")
    st.dataframe(metrics.round(3), use_container_width=True)
    metric_fig = go.Figure()
    metric_fig.add_trace(go.Bar(x=metrics["Model"], y=metrics["RMSE"], name="RMSE"))
    metric_fig.update_layout(
        title="RMSE comparison on test set",
        xaxis_title="Model", yaxis_title="RMSE (MW)",
        template="plotly_white", height=350
    )
    st.plotly_chart(metric_fig, use_container_width=True)
else:
    st.warning("Evaluation results are not available yet. Run `python run.py` to train models.")

st.caption("Academic project demonstration. Forecasts are estimates, not operational grid-control advice.")
