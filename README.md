# Hawa – India air quality: live data, 7-day forecast, website

Static website (HTML/CSS/JS, no build step) + a Python pipeline that collects live data, trains models and writes the JSON the site reads.

```
public/            the website (deploy this folder)      pipeline/   ingest · weather · build_dataset · train · scorecard · export
  data/*.json      forecasts, metrics, city history      data/raw/   CPCB csv (gz) + Kaggle 5-city csv
data/live/         hourly.csv + daily.csv (auto-stored)  .github/    scheduled jobs
```

## Data
| Source | Used for |
|---|---|
| CPCB daily AQI, 291 areas, Apr 2022 – Apr 2025 | training + history |
| Kaggle 5-city AQI, 2018–2024 | extends Delhi, Mumbai, Bengaluru, Hyderabad, Chennai back to 2018 (CPCB wins on overlap) |
| Open-Meteo Air Quality API (live, free, no key) | real pollutant concentrations; stored automatically; also queried from the browser for "live now" |

The Kaggle pollutant columns are ignored: every value is a fixed multiple of AQI (PM2.5 = 0.55×AQI on all rows).
AQI from Open-Meteo pollutants is computed with the CPCB NAQI breakpoints (`pipeline/naqi.py`, mirrored in `public/js/naqi.js`).

## Run locally
```bash
pip install -r requirements.txt
python -m pipeline.ingest backfill --start 2022-08-01   # once; needs internet access to open-meteo.com
python -m pipeline.ingest live                          # repeat any time
python -m pipeline.build_dataset && python -m pipeline.train && python -m pipeline.export
python -m http.server 3000 --directory public           # open http://localhost:3000
python -m pytest tests -q                               # RUN_E2E=1 adds the slow end-to-end test
```

## Deploy (Vercel) with automatic data storage
1. Push this folder to a GitHub repo.
2. vercel.com → Add New → Project → import the repo. Framework: Other. Output directory is read from `vercel.json` (`public`). No build command.
3. GitHub → Actions → **collect-live-data** → Run workflow with `backfill_from = 2022-08-01` (one time). Then run **retrain-and-publish** once.
4. From then on: readings are saved every 3 h to `data/live/` and models retrain nightly; each commit redeploys the site.
   If Vercel does not redeploy on bot commits, create a Deploy Hook in Vercel and save it as the repo secret `VERCEL_DEPLOY_HOOK`.

Netlify / Cloudflare Pages / GitHub Pages also work: publish the `public` folder.

## Model
Per-horizon (1–7 days) HistGradientBoosting models. Inputs: lags and rolling means, season and a crop-burning flag (15 Oct–30 Nov), **weather on the target day** (wind, rain, temperature, humidity from Open-Meteo), and **the recent AQI of the three nearest tracked cities**. 10th/90th-percentile models give the likely range; severe days (AQI > 300) get double training weight; a classifier predicts tomorrow's main pollutant; pollutant models train once enough Open-Meteo history is stored.

**Calibration.** The CPCB file ends in April 2025, so recent forecasts would otherwise start from old data. A second model learns the mapping from the Open-Meteo (CAMS) AQI to the official CPCB AQI over the months where both exist, and also reads the CAMS forecast for the target day. Forecasts for current days are therefore on the CPCB scale (`series: "calibrated"` in `forecast.json`).

**Evidence on the site.** `metrics.json` holds held-out-90-day error against "same as today" and a 7-day mean, severe-day catch rate (AQI > 200 and > 300), winter vs other months, and an ablation (with vs without weather, with vs without neighbours). Each published forecast is appended to `data/live/forecast_log.csv`; `python -m pipeline.scorecard` (run by `export`) compares them with what was later recorded and writes `scorecard.json` (the "Track record" card). `trend.json` is the yearly mean AQI with the weather effect removed. The forecast cards also show "why this forecast" (what-if attribution per input group) and a crop-burning signal (PM2.5 relative to CO).

Weather features and the calibration model only help after the first backfill has stored weather and Open-Meteo history (the workflow does this when you give `backfill_from`). Until then the pipeline falls back to the earlier behaviour. Fire counts (NASA FIRMS) are not used yet.
