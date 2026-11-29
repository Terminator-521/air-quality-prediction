"""Score logged forecasts against what actually happened.  python -m pipeline.scorecard

The forecast log (data/live/forecast_log.csv) gets new rows every time the models run. Once the target day has
passed and an actual value exists, the forecast is compared with it:
  series "om"  -> against the AQI computed from Open-Meteo pollutants (arrives automatically)
  series "cal" -> against official CPCB AQI (only scored when official data for that day exists)
Writes public/data/scorecard.json: totals by days ahead, and the most recent scored forecasts per city.
"""
import json

import numpy as np
import pandas as pd

from . import common as C
from . import naqi


def main() -> None:
    C.ensure_dirs()
    out = {"scored": 0, "pending": 0, "by_horizon": [], "recent": {}, "note": "No forecasts have been scored yet."}
    if C.FORECAST_LOG.exists() and C.DATASET_CSV.exists():
        log = pd.read_csv(C.FORECAST_LOG, parse_dates=["issued", "as_of", "target"])
        ds = pd.read_csv(C.DATASET_CSV, parse_dates=["date"], usecols=["city", "date", "src", "aqi"])
        actual = {"om": ds[ds["src"] == "om"], "cal": ds[ds["src"] == "hist"]}
        parts = []
        for series, a in actual.items():
            part = log[log["series"] == series].merge(a[["city", "date", "aqi"]].rename(columns={"date": "target", "aqi": "actual"}), on=["city", "target"], how="left")
            parts.append(part)
        allr = pd.concat(parts, ignore_index=True) if parts else log.assign(actual=np.nan)
        done = allr.dropna(subset=["actual"]).copy()
        out["pending"] = int(allr["actual"].isna().sum())
        out["scored"] = int(len(done))
        if len(done):
            done["err"] = done["pred"] - done["actual"]
            done["hit"] = (done["actual"] >= done["lo"]) & (done["actual"] <= done["hi"])
            done["band_ok"] = naqi.band_index(done["pred"]) == naqi.band_index(done["actual"])
            for h, g in done.groupby("h"):
                sev = g[g["actual"] > 300]
                out["by_horizon"].append({"horizon": int(h), "n": int(len(g)), "mae": round(float(g["err"].abs().mean()), 1),
                                          "band_accuracy": round(float(g["band_ok"].mean()), 3), "coverage": round(float(g["hit"].mean()), 3),
                                          "severe_days": int(len(sev)), "severe_caught": int((sev["pred"] > 300).sum())})
            out["first_issued"], out["last_target"] = str(done["issued"].min().date()), str(done["target"].max().date())
            out["note"] = "Forecasts compared with the AQI that was later recorded (Open-Meteo-derived for series om)."
            for city, g in done.sort_values("target").groupby("city"):
                out["recent"][city] = [{"target": str(r.target.date()), "h": int(r.h), "pred": int(r.pred), "actual": int(r.actual), "series": r.series}
                                       for r in g.tail(14).itertuples()]
    (C.PUBLIC_DATA / "scorecard.json").write_text(json.dumps(out, separators=(",", ":")))
    print(f"scored {out['scored']} forecasts, {out['pending']} waiting for their day")


if __name__ == "__main__":
    main()
