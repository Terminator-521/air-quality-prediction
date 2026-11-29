"""Write the static JSON the website reads (public/data/cities.json and public/data/history/<slug>.json).

    python -m pipeline.export

History per city is one compact daily AQI array from the first available date. Official history
(CPCB/Kaggle) is preferred; Open-Meteo-derived days fill in after it ends. `om_from` marks where that starts.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from . import common as C
from . import scorecard
from .cities import CITIES
from .weather import WX


def yearly_trend(df):
    """Yearly mean AQI per city, raw and with the weather effect removed.

    A small model learns AQI from weather + day of year; the part of a year's average it explains is
    subtracted, so the adjusted line shows what changed beyond wind, rain and temperature luck."""
    out = {"note": "Weather data not stored yet; run the backfill to enable the weather-adjusted trend.", "cities": {}}
    if not C.WEATHER_CSV.exists():
        return out
    w = pd.read_csv(C.WEATHER_CSV, parse_dates=["date"])
    h = df[df["src"] == "hist"][["city", "date", "aqi"]].merge(w, on=["city", "date"])
    h["doy"] = h["date"].dt.dayofyear
    h["year"] = h["date"].dt.year
    feats = WX + ["doy"]
    for city, g in h.groupby("city"):
        g = g.dropna(subset=feats + ["aqi"])
        if len(g) < 700 or g["year"].nunique() < 3:
            continue
        m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, max_leaf_nodes=12, min_samples_leaf=30, random_state=0)
        # fit on odd/even folds so a year's own days don't explain themselves
        pred = np.zeros(len(g))
        fold = (g["date"].dt.dayofyear // 7 % 4).to_numpy()
        for k in range(4):
            tr, te = fold != k, fold == k
            m.fit(g.loc[tr, feats], g.loc[tr, "aqi"])
            pred[te] = m.predict(g.loc[te, feats])
        g = g.assign(pred=pred)
        yr = g.groupby("year").agg(raw=("aqi", "mean"), p=("pred", "mean"), n=("aqi", "size"))
        yr = yr[yr["n"] >= 200]
        if len(yr) < 3:
            continue
        adj = yr["raw"] - (yr["p"] - g["pred"].mean())
        out["cities"][city] = {"years": [int(y) for y in yr.index], "raw": [round(float(v), 1) for v in yr["raw"]], "adjusted": [round(float(v), 1) for v in adj]}
    if out["cities"]:
        out["note"] = "Adjusted = yearly mean AQI with the effect of weather (wind, rain, temperature, humidity) removed."
    return out


def main() -> None:
    C.ensure_dirs()
    df = pd.read_csv(C.DATASET_CSV, parse_dates=["date"])
    info = []
    for c in CITIES:
        g = df[df["city"] == c.name]
        if g.empty:
            continue
        hist = g[g["src"] == "hist"].set_index("date")
        om = g[g["src"] == "om"].set_index("date")
        merged = hist[["aqi", "dominant"]].copy()
        om_from = None
        if len(om):
            extra = om.loc[~om.index.isin(merged.index), ["aqi", "dominant"]]
            if len(hist):
                extra = extra[extra.index > hist.index.max()]
            if len(extra):
                om_from = str(extra.index.min().date())
            merged = pd.concat([merged, extra]).sort_index()
        idx = pd.date_range(merged.index.min(), merged.index.max(), freq="D")
        merged = merged.reindex(idx)
        aqi = [None if pd.isna(v) else int(v) for v in merged["aqi"]]
        # dominant pollutant as a short code per day ("" when unknown) to keep the file small
        dom = ["" if not isinstance(v, str) else v for v in merged["dominant"]]
        payload = {"city": c.name, "start": str(idx[0].date()), "aqi": aqi, "dominant": dom, "om_from": om_from}
        (C.PUBLIC_DATA / "history" / f"{c.slug}.json").write_text(json.dumps(payload, separators=(",", ":")))
        info.append({"name": c.name, "slug": c.slug, "state": c.state, "lat": c.lat, "lon": c.lon,
                     "history_start": payload["start"], "history_end": str(idx[-1].date())})
    (C.PUBLIC_DATA / "cities.json").write_text(json.dumps(info, separators=(",", ":")))
    (C.PUBLIC_DATA / "trend.json").write_text(json.dumps(yearly_trend(df), separators=(",", ":")))
    scorecard.main()
    print(f"exported {len(info)} cities")


if __name__ == "__main__":
    main()
