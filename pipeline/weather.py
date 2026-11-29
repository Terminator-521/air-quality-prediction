"""Daily weather per city from Open-Meteo (free, no key): ERA5 archive for history, forecast API for the days ahead.

Weather matters because wind, rain and temperature explain a large share of day-to-day pollution swings.
We ask for hourly values and aggregate to local-day values ourselves:
  temp (C, mean) · rh (%, mean) · wind (km/h, mean) · wind_max (km/h, max hourly) · rain (mm, sum)
"""
import os
import urllib.parse
from typing import Iterable, Optional

import pandas as pd

from .openmeteo import OpenMeteoError, _get_json

ARCHIVE_URL = os.environ.get("OPENMETEO_ARCHIVE_URL", "https://archive-api.open-meteo.com/v1/archive")
FORECAST_URL = os.environ.get("OPENMETEO_FORECAST_URL", "https://api.open-meteo.com/v1/forecast")
HOURLY = {"temp": "temperature_2m", "rh": "relative_humidity_2m", "wind": "wind_speed_10m", "rain": "precipitation"}
WX = ["temp", "rh", "wind", "wind_max", "rain"]
MIN_HOURS = 20


def fetch_hourly(cities: Iterable, *, url: str, start: Optional[str] = None, end: Optional[str] = None,
                 past_days: Optional[int] = None, forecast_days: Optional[int] = None) -> pd.DataFrame:
    cities = list(cities)
    params = {
        "latitude": ",".join(f"{c.lat:.4f}" for c in cities),
        "longitude": ",".join(f"{c.lon:.4f}" for c in cities),
        "hourly": ",".join(HOURLY.values()),
        "timezone": "Asia/Kolkata",
    }
    if start and end:
        params["start_date"], params["end_date"] = start, end
    else:
        params["past_days"], params["forecast_days"] = past_days or 3, forecast_days or 8
    payload = _get_json(f"{url}?{urllib.parse.urlencode(params)}")
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(cities):
        raise OpenMeteoError(f"expected {len(cities)} locations, got {len(items)}")
    frames = []
    for city, item in zip(cities, items):
        h = item.get("hourly")
        if not h or "time" not in h:
            raise OpenMeteoError(f"no hourly weather for {city.name}: {str(item)[:200]}")
        df = pd.DataFrame({"time": pd.to_datetime(h["time"])})
        for key, om in HOURLY.items():
            df[key] = pd.to_numeric(pd.Series(h.get(om), dtype="float64"), errors="coerce")
        df.insert(0, "city", city.name)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def to_daily(hourly: pd.DataFrame) -> pd.DataFrame:
    out = []
    for city, g in hourly.groupby("city"):
        g = g.drop_duplicates("time", keep="last").set_index("time").sort_index()
        d = pd.DataFrame({
            "temp": g["temp"].resample("D").mean(),
            "rh": g["rh"].resample("D").mean(),
            "wind": g["wind"].resample("D").mean(),
            "wind_max": g["wind"].resample("D").max(),
            "rain": g["rain"].resample("D").sum(min_count=1),
        })
        d = d[g["temp"].resample("D").count() >= MIN_HOURS]
        d.insert(0, "city", city)
        out.append(d.rename_axis("date").reset_index())
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["city", "date", *WX])
