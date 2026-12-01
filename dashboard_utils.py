"""Helper functions for the Vadodara demand dashboard.

Kept separate from app.py so they can be tested without Streamlit.
They rebuild, for a FUTURE hour, exactly the same features that were used in
Phase 5, using only information that would be known at forecast time.
"""
import numpy as np
import pandas as pd

COOLING_THRESHOLD = 27          # same value as in Phase 5

# Fixed-date national holidays for 2026. Movable festivals (Holi, Diwali,
# Eid, Navratri ...) must be added from an official calendar each year.
UPCOMING_HOLIDAYS = ['2026-01-14', '2026-01-26', '2026-08-15', '2026-10-02']


def build_climatology(hist):
    """Average weather for each (month, hour). Used as a stand-in for a real
    weather forecast, which this project does not have."""
    clim = hist.groupby([hist.index.month, hist.index.hour])[
        ['temperature_c', 'humidity_pct', 'rainfall_mm']].mean()
    clim.index.names = ['month', 'hour']
    return clim


def holiday_dates_from(hist, extra=UPCOMING_HOLIDAYS):
    """All known holiday dates: those in the data plus upcoming fixed ones."""
    known = pd.DatetimeIndex(hist.index[hist['is_holiday'] == 1].normalize().unique())
    upcoming = pd.DatetimeIndex(pd.to_datetime(extra))
    return known.union(upcoming).sort_values()


def days_to_holiday(ts, holiday_dates, cap=7):
    date = ts.normalize()
    pos = holiday_dates.searchsorted(date)
    if pos >= len(holiday_dates):
        return cap
    return int(min((holiday_dates[pos] - date).days, cap))


def make_feature_row(ts, demand, weather, holiday_dates, features, is_navratri=0):
    """Build one row of model features for timestamp ts.

    demand : hourly Series (actual, plus forecasts for hours already predicted)
             that must contain every hour up to ts - 1 hour
    weather: dict with temperature_c, humidity_pct, rainfall_mm
    """
    h = pd.Timedelta(hours=1)
    hour, dow, month = ts.hour, ts.dayofweek, ts.month
    temp = weather['temperature_c']
    is_hol = int(ts.normalize() in holiday_dates)
    dth = days_to_holiday(ts, holiday_dates)

    row = {
        'hour_sin': np.sin(2 * np.pi * hour / 24),
        'hour_cos': np.cos(2 * np.pi * hour / 24),
        'month_sin': np.sin(2 * np.pi * month / 12),
        'month_cos': np.cos(2 * np.pi * month / 12),
        'dow_sin': np.sin(2 * np.pi * dow / 7),
        'dow_cos': np.cos(2 * np.pi * dow / 7),
        'hour': hour, 'dayofweek': dow, 'month': month,
        'is_weekend': int(dow >= 5),
        'is_holiday': is_hol,
        'days_to_holiday': dth,
        'is_holiday_eve': int(dth == 1),
        'is_navratri': int(is_navratri),
        'temperature_c': temp,
        'humidity_pct': weather['humidity_pct'],
        'rainfall_mm': weather['rainfall_mm'],
        'cooling_deg': max(temp - COOLING_THRESHOLD, 0.0),
        # demand history, always at least 24 hours old (no leakage)
        'lag_24': demand.loc[ts - 24 * h],
        'lag_48': demand.loc[ts - 48 * h],
        'lag_168': demand.loc[ts - 168 * h],
        'roll_mean_24': demand.loc[ts - 47 * h: ts - 24 * h].mean(),
        'roll_std_168': demand.loc[ts - 191 * h: ts - 24 * h].std(),
    }
    return pd.DataFrame([row])[features]


def forecast_next(model, features, hist_demand, climatology, holiday_dates,
                  hours=24, temp_shift=0.0):
    """Forecast the `hours` hours after the last timestamp in hist_demand.

    Hours 1-24 use only real history. Beyond 24 hours the lag features need
    demand that has not happened yet, so earlier FORECASTS are fed back in
    (recursive forecasting). Errors can accumulate, so treat hours 25-48
    as less reliable.
    """
    demand = hist_demand.copy()
    start = demand.index[-1] + pd.Timedelta(hours=1)
    out = []
    for i in range(hours):
        ts = start + pd.Timedelta(hours=i)
        w = climatology.loc[(ts.month, ts.hour)]
        weather = {
            'temperature_c': float(w['temperature_c']) + temp_shift,
            'humidity_pct': float(w['humidity_pct']),
            'rainfall_mm': float(w['rainfall_mm']),
        }
        row = make_feature_row(ts, demand, weather, holiday_dates, features)
        pred = float(model.predict(row)[0])
        demand.loc[ts] = pred                      # feed the forecast back in
        out.append({'timestamp': ts, 'forecast_mw': pred,
                    'temperature_c': weather['temperature_c'],
                    'recursive': i >= 24})
    return pd.DataFrame(out).set_index('timestamp')
