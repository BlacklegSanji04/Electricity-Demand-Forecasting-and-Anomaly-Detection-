"""Vadodara electricity demand dashboard.

Run from the app folder:   streamlit run app.py
Needs the files created by phase9_prepare_dashboard_data.py in ./artifacts
"""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from dashboard_utils import build_climatology, forecast_next, holiday_dates_from

ART = Path(__file__).parent / "artifacts"

st.set_page_config(page_title="Vadodara Demand Forecast", layout="wide")


# ---------------------------------------------------------------- loading
@st.cache_data
def load_data():
    data = pd.read_csv(ART / "dashboard_data.csv", index_col="timestamp", parse_dates=True)
    events = pd.read_csv(ART / "anomaly_events.csv", parse_dates=["start", "end"])
    meta = json.loads((ART / "meta.json").read_text())
    return data, events, meta


@st.cache_resource
def load_model():
    return joblib.load(ART / "final_model.joblib"), joblib.load(ART / "feature_list.joblib")


if not (ART / "dashboard_data.csv").exists():
    st.error("Dashboard files not found. Run phase9_prepare_dashboard_data.py first.")
    st.stop()

data, events, meta = load_data()
model, features = load_model()
last_ts = data.index.max()


def line_chart(ax, frame, show_forecast=True, show_anoms=True):
    """Shared plotting helper: actual, forecast and flagged hours."""
    ax.plot(frame.index, frame["actual"], color="steelblue", linewidth=1.4, label="Actual")
    if show_forecast and frame["forecast"].notna().any():
        ax.plot(frame.index, frame["forecast"], color="darkorange", linewidth=1.1,
                linestyle="--", label="Forecast")
    if show_anoms:
        pts = frame[frame["flag_point"] == 1]
        drf = frame[frame["flag_drift"] == 1]
        if len(pts):
            ax.scatter(pts.index, pts["actual"], color="red", s=30, zorder=3,
                       label="Point anomaly")
        if len(drf):
            ax.scatter(drf.index, drf["actual"], color="purple", s=8, zorder=2,
                       alpha=0.6, label="Drift alert")
    ax.set_ylabel("Demand (MW)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")


# ---------------------------------------------------------------- header
st.title("Vadodara Electricity Demand Dashboard")
st.caption("Demand forecasting and anomaly detection. "
           "Demand data is SYNTHETIC (built for learning), not real utility data.")

recent = data.loc[last_ts - pd.Timedelta(days=7): last_ts]
recent_events = events[events["end"] >= last_ts - pd.Timedelta(days=90)]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Data up to", f"{last_ts:%d %b %Y %H:%M}")
k2.metric("Peak demand, last 7 days", f"{recent['actual'].max():.0f} MW",
          help=f"at {recent['actual'].idxmax():%d %b, %H:%M}")
k3.metric("Average demand, last 7 days", f"{recent['actual'].mean():.0f} MW")
k4.metric("Backtest error (MAPE)", f"{meta['backtest_mape_pct']:.1f} %",
          help="Average percentage error of honest day-ahead forecasts on past data")

tab_hist, tab_fc, tab_anom, tab_about = st.tabs(
    ["Demand history", "Forecast", "Anomalies", "About"])


# ---------------------------------------------------------------- history
with tab_hist:
    st.subheader("Historical demand")
    c1, c2, c3, c4 = st.columns(4)
    start_d = c1.date_input("From", value=(last_ts - pd.Timedelta(days=14)).date(),
                            min_value=data.index.min().date(), max_value=last_ts.date(),
                            key="h_from")
    end_d = c2.date_input("To", value=last_ts.date(),
                          min_value=data.index.min().date(), max_value=last_ts.date(),
                          key="h_to")
    show_fc = c3.checkbox("Show forecast", value=True, key="h_fc")
    show_an = c4.checkbox("Highlight anomalies", value=True, key="h_an")

    if start_d > end_d:
        st.error("'From' date must be before 'To' date.")
    else:
        view = data.loc[pd.Timestamp(start_d): pd.Timestamp(end_d) + pd.Timedelta(hours=23)]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        line_chart(ax, view, show_fc, show_an)
        ax.set_title(f"Hourly demand, {start_d:%d %b %Y} to {end_d:%d %b %Y}")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        s1, s2, s3 = st.columns(3)
        s1.metric("Peak in range", f"{view['actual'].max():.0f} MW")
        s2.metric("Lowest in range", f"{view['actual'].min():.0f} MW")
        s3.metric("Flagged hours in range", int(view["flag_point"].sum() + view["flag_drift"].sum()))

        daily = view["actual"].resample("D").mean()
        if len(daily) > 1:
            st.caption("Daily average demand (MW)")
            st.line_chart(daily)


# ---------------------------------------------------------------- forecast
with tab_fc:
    st.subheader("A. Backtest: how good was the forecast on a past day?")
    st.caption("These forecasts were made by a model that had only seen EARLIER data, "
               "so they show honest accuracy.")
    bt = data.dropna(subset=["forecast"])
    day = st.date_input("Day to review", value=bt.index.max().date(),
                        min_value=bt.index.min().date(), max_value=bt.index.max().date(),
                        key="bt_day")
    day_df = bt.loc[pd.Timestamp(day): pd.Timestamp(day) + pd.Timedelta(hours=23)]

    if len(day_df) == 0:
        st.warning("No forecast available for that day.")
    else:
        err = (day_df["actual"] - day_df["forecast"]).abs()
        m1, m2, m3 = st.columns(3)
        m1.metric("MAE that day", f"{err.mean():.1f} MW")
        m2.metric("MAPE that day", f"{(err / day_df['actual']).mean() * 100:.1f} %")
        m3.metric("Largest miss", f"{err.max():.0f} MW", help=f"at {err.idxmax():%H:%M}")
        fig, ax = plt.subplots(figsize=(12, 4))
        line_chart(ax, day_df)
        ax.set_title(f"Actual vs forecast on {day:%A, %d %b %Y}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        if (day_df["flag_point"] == 1).any():
            st.warning("Some hours on this day were flagged as anomalies, "
                       "which explains a large miss.")

    st.divider()
    st.subheader("B. Forecast the hours after the last data point")
    st.caption("No real weather forecast is available, so the app uses the average weather "
               "for each month and hour. Use the slider to test a hotter or cooler scenario.")

    f1, f2 = st.columns(2)
    horizon = f1.radio("Forecast horizon (hours)", [24, 48], index=0, horizontal=True,
                       key="f_hours")
    temp_shift = f2.slider("Temperature adjustment (°C)", min_value=-5.0, max_value=8.0,
                           value=0.0, step=0.5, key="f_temp")

    hist_demand = data["actual"]
    clim = build_climatology(data)
    hol = holiday_dates_from(data)
    fc = forecast_next(model, features, hist_demand, clim, hol,
                       hours=int(horizon), temp_shift=float(temp_shift))

    p1, p2, p3 = st.columns(3)
    p1.metric("Forecast peak", f"{fc['forecast_mw'].max():.0f} MW",
              help=f"expected at {fc['forecast_mw'].idxmax():%d %b, %H:%M}")
    p2.metric("Forecast average", f"{fc['forecast_mw'].mean():.0f} MW")
    p3.metric("Forecast minimum", f"{fc['forecast_mw'].min():.0f} MW")

    context = data.loc[last_ts - pd.Timedelta(hours=71): last_ts, "actual"]
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(context.index, context, color="steelblue", linewidth=1.4, label="Actual (last 3 days)")
    ax.plot(fc.index, fc["forecast_mw"], color="darkorange", linewidth=1.8, label="Forecast")
    if fc["recursive"].any():
        rec = fc[fc["recursive"]]
        ax.axvspan(rec.index.min(), rec.index.max(), color="gray", alpha=0.15,
                   label="Less reliable (uses earlier forecasts)")
    ax.set_ylabel("Demand (MW)")
    ax.set_title(f"Next {int(horizon)} hours (temperature adjustment: {temp_shift:+.1f} °C)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Show forecast table"):
        table = fc.rename(columns={"forecast_mw": "Forecast (MW)",
                                   "temperature_c": "Assumed temperature (°C)",
                                   "recursive": "Uses earlier forecasts"}).round(1)
        st.dataframe(table)
    st.download_button("Download forecast as CSV", fc.round(2).to_csv().encode("utf-8"),
                       file_name="demand_forecast.csv", mime="text/csv")


# ---------------------------------------------------------------- anomalies
with tab_anom:
    st.subheader("Detected anomalies")
    st.caption(f"Point anomaly = demand more than {meta['point_threshold_mw']:.0f} MW away from "
               f"the forecast. Drift alert = the {meta['drift_window_hours']}-hour average error "
               f"stays high for days.")

    a1, a2 = st.columns(2)
    kinds = a1.multiselect("Type", ["point", "drift"], default=["point", "drift"], key="a_kind")
    min_dev = a2.slider("Minimum deviation (MW)", 0, 500, 0, key="a_dev")

    ev = events[events["kind"].isin(kinds) & (events["max_dev_mw"] >= min_dev)]
    ev = ev.sort_values("start", ascending=False).reset_index(drop=True)

    e1, e2, e3 = st.columns(3)
    e1.metric("Events shown", len(ev))
    e2.metric("Below forecast (drops)", int((ev["direction"] == "below forecast").sum()))
    e3.metric("Above forecast (spikes)", int((ev["direction"] == "above forecast").sum()))
    st.dataframe(ev)

    if len(ev) > 0:
        labels = [f"{r.start:%d %b %Y %H:%M} | {r.kind} | {r.flagged_hours} h | "
                  f"{r.direction} (max {r.max_dev_mw:.0f} MW)" for r in ev.itertuples()]
        choice = st.selectbox("Inspect an event", labels, index=0, key="a_pick")
        sel = ev.iloc[labels.index(choice)]
        pad = pd.Timedelta(days=3 if sel["kind"] == "drift" else 2)
        win = data.loc[sel["start"] - pad: sel["end"] + pad]
        fig, ax = plt.subplots(figsize=(12, 4.5))
        line_chart(ax, win)
        ax.axvspan(sel["start"], sel["end"], color="gold", alpha=0.3, label="Event")
        ax.legend(loc="upper left")
        ax.set_title(f"{sel['kind'].title()} event starting {sel['start']:%d %b %Y %H:%M}")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("No events match the filters.")


# ---------------------------------------------------------------- about
with tab_about:
    st.subheader("How this works")
    st.markdown(f"""
**Forecasting.** A gradient boosting model predicts hourly demand one day ahead from the
hour, weekday, month, holidays, temperature and demand from 24 h, 48 h and 168 h earlier.
It beats a simple 'same hour yesterday / last week' baseline (about 6% error) by a clear margin.

**Backtest accuracy:** MAE {meta['backtest_mae_mw']:.1f} MW, MAPE {meta['backtest_mape_pct']:.1f} %
(forecasts made only from earlier data).

**Anomaly detection.** Forecast minus actual is the *residual*. Hours where it is unusually
large are flagged as point anomalies. A slow, sustained shift in the average residual is
flagged as drift.

**Limitations**
- Demand data is synthetic, so real-world accuracy will differ.
- Future weather is an average for that month and hour, not a real forecast.
- Hours 25-48 of a forecast reuse earlier forecasts and are less reliable.
- Movable holidays and festivals must be added to the calendar each year.
- The model should be retrained regularly as demand grows.
""")
