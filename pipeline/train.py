"""Train the forecasting models and write public/data/forecast.json + metrics.json.

    python -m pipeline.train

Models (scikit-learn HistGradientBoosting, one per forecast horizon, "direct" multi-step):
  * AQI model, 1..7 days: mean + 10th/90th percentile models (the percentiles give the likely range).
    Inputs: lags and rolling means, season and crop-burning flag, weather at the target date (wind, rain,
    temperature, humidity), and the recent AQI of the 3 nearest tracked cities.
  * Calibration model: learns to turn the Open-Meteo (CAMS) estimate into the official CPCB scale, using the
    months where both exist, and reads the CAMS forecast for the target date. This is what keeps forecasts
    anchored to ground-station AQI after the CPCB file ends.
  * Dominant-pollutant classifier (next day) and pollutant-concentration models (once Open-Meteo history exists).
Evaluation is a strict time split with the last 90 days held out. Severe days get extra training weight.
Every published forecast is appended to data/live/forecast_log.csv so it can be scored later (pipeline.scorecard).
"""
import json
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from . import common as C
from . import naqi
from .cities import CITIES
from .weather import WX

HORIZONS = list(range(1, 8))
CAL_HORIZONS = list(range(0, 8))
CT_MAX = 5  # the CAMS forecast reaches about 5 days ahead
LAGS = (0, 1, 2, 3, 4, 5, 6, 13, 20)
HOLDOUT_DAYS = 90
MODEL_VERSION = "hgb-direct-v2"
DOM_KEYS = ["pm2_5", "pm10", "o3", "co", "no2", "so2"]  # class order for the classifier
MIN_POLLUTANT_ROWS = 3000
MIN_CAL_ROWS = 3000
WINTER = (11, 12, 1, 2)
SKIP = {"city", "src", "origin", "last_obs", "dom_y1"}


# ---------------------------------------------------------------- inputs
def neighbor_map(k=3):
    out = {}
    for c in CITIES:
        d = sorted((np.hypot((o.lat - c.lat) * 111, (o.lon - c.lon) * 111 * np.cos(np.radians(c.lat))), o.name) for o in CITIES if o.name != c.name)
        out[c.name] = [n for _, n in d[:k]]
    return out


def load_weather():
    if not C.WEATHER_CSV.exists():
        return {}
    w = pd.read_csv(C.WEATHER_CSV, parse_dates=["date"])
    return {c: g.drop_duplicates("date", keep="last").set_index("date").sort_index()[WX] for c, g in w.groupby("city")}


def load_cams_fc():
    if not C.CAMS_FC_CSV.exists():
        return {}
    d = pd.read_csv(C.CAMS_FC_CSV, parse_dates=["date"])
    return {c: g.set_index("date")["aqi"] for c, g in d.groupby("city")}


# ---------------------------------------------------------------- features
def make_frame(df, col, horizons, *, target_col=None, aux=(), wx=None, nbrs=None, wide=None, ct_max=0, ct_future=None):
    """One row per (city, series, origin day) with lag features and y{h} targets.

    Weather features: w0_* (origin day), w3_* (last 3 days), wt{h}_* (weather on the target day, i.e. the forecast).
    Neighbour features: nbr_lag0 / nbr_m3 from the nearest tracked cities.
    ct{h}: the Open-Meteo CAMS value for the target day (calibration model only).
    """
    target_col = target_col or col
    hmax = max(horizons)
    parts = []
    for (city, src), g in df.groupby(["city", "src"]):
        g = g.set_index("date").sort_index()
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
        n = len(idx)
        g = g.reindex(idx)
        s = g[col].astype(float)
        if s.notna().sum() < 40:
            continue
        t = g[target_col].astype(float)
        ext = pd.date_range(idx[0], idx[-1] + pd.Timedelta(days=hmax), freq="D")
        nan = np.full(n, np.nan)
        f = {}
        for L in LAGS:
            f[f"lag{L}"] = s.shift(L).to_numpy()
        for w in (3, 7, 14, 30):
            f[f"m{w}"] = s.rolling(w, min_periods=max(2, w // 2)).mean().to_numpy()
        f["sd7"] = s.rolling(7, min_periods=4).std().to_numpy()
        f["d1"] = (s - s.shift(1)).to_numpy()
        for a in aux:
            for L in (0, 1, 2):
                f[f"{a}_lag{L}"] = g[a].astype(float).shift(L).to_numpy()
        doy = idx.dayofyear.to_numpy()
        f["sin"], f["cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        f["month"] = idx.month.to_numpy()
        f["stubble"] = (((idx.month == 10) & (idx.day >= 15)) | (idx.month == 11)).astype(int)
        f["residue"] = np.isin(idx.month, [4, 5]).astype(int)
        f["src_om"] = int(src == "om")
        f["base"] = pd.Series(f["m3"]).fillna(pd.Series(f["lag0"])).to_numpy()

        # weather (origin, trailing 3 days, and on each target day)
        for v in WX:
            f[f"w0_{v}"] = nan
            for h in horizons:
                f[f"wt{h}_{v}"] = nan
        f["w3_rain"], f["w3_wind"] = nan, nan
        if wx and city in wx:
            wf = wx[city].reindex(ext)
            for v in WX:
                f[f"w0_{v}"] = wf[v].iloc[:n].to_numpy()
                for h in horizons:
                    f[f"wt{h}_{v}"] = wf[v].shift(-h).iloc[:n].to_numpy()
            f["w3_rain"] = wf["rain"].rolling(3, min_periods=2).sum().iloc[:n].to_numpy()
            f["w3_wind"] = wf["wind"].rolling(3, min_periods=2).mean().iloc[:n].to_numpy()

        # nearest tracked cities
        f["nbr_lag0"], f["nbr_m3"] = nan, nan
        if nbrs and wide is not None and src in wide and city in nbrs:
            w = wide[src]
            cols = [c for c in nbrs[city] if c in w.columns]
            if cols:
                m = w[cols].reindex(idx).mean(axis=1)
                f["nbr_lag0"] = m.to_numpy()
                f["nbr_m3"] = m.rolling(3, min_periods=2).mean().to_numpy()

        if ct_max:
            se = s.reindex(ext)
            fut = ct_future.get(city) if ct_future else None
            if fut is not None:
                se = se.fillna(fut.reindex(ext))
            for h in horizons:
                if h <= ct_max:
                    f[f"ct{h}"] = se.shift(-h).iloc[:n].to_numpy()

        for h in horizons:
            f[f"y{h}"] = t.shift(-h).to_numpy()
        if "domcode" in g.columns:
            f["dom_y1"] = g["domcode"].astype(float).shift(-1).to_numpy()
        F = pd.DataFrame(f)
        F["city"], F["src"], F["origin"], F["last_obs"] = city, src, idx, s.index[s.notna()].max()
        parts.append(F)
    return pd.concat(parts, ignore_index=True)


def add_city_level(F, cutoff):
    train = F[F["origin"] < cutoff]
    means = train.groupby("city")["lag0"].mean()
    glob = float(train["lag0"].mean())
    F["cmean"] = F["city"].map(means).fillna(glob)


def feature_cols(F):
    return [c for c in F.columns if c not in SKIP and not c.startswith(("y", "wt", "ct"))]


def design(F, h, feats, drop=()):
    X = F[feats].copy()
    for v in WX:
        c = f"wt{h}_{v}"
        X[f"wt_{v}"] = F[c] if c in F else np.nan
    if f"ct{h}" in F:
        X["ct"] = F[f"ct{h}"]
    if drop:
        X = X[[c for c in X.columns if not c.startswith(tuple(drop))]]
    return X


# ---------------------------------------------------------------- models
class Reg(HistGradientBoostingRegressor):
    """HistGradientBoosting that ignores columns with fewer than two distinct values (some sklearn builds crash on them)."""

    def fit(self, X, y, sample_weight=None):
        self.keep_ = [c for c in X.columns if X[c].nunique(dropna=True) >= 2]
        return super().fit(X[self.keep_], y, sample_weight=sample_weight)

    def predict(self, X):
        return super().predict(X[self.keep_])


class Clf(HistGradientBoostingClassifier):
    def fit(self, X, y, sample_weight=None):
        self.keep_ = [c for c in X.columns if X[c].nunique(dropna=True) >= 2]
        return super().fit(X[self.keep_], y, sample_weight=sample_weight)

    def predict(self, X):
        return super().predict(X[self.keep_])

    def predict_proba(self, X):
        return super().predict_proba(X[self.keep_])


def reg(loss="squared_error", q=None, iters=200):
    kw = dict(max_iter=iters, learning_rate=0.08, max_leaf_nodes=24, min_samples_leaf=60, l2_regularization=1.0, random_state=0)
    if loss == "quantile":
        return Reg(loss="quantile", quantile=q, **kw)
    return Reg(**kw)


def fit_horizons(F_train, feats, horizons, with_band, tail=True):
    models = {}
    for h in horizons:
        d = F_train[F_train[f"y{h}"].notna() & F_train["base"].notna()]
        X, y = design(d, h, feats), d[f"y{h}"] - d["base"]
        w = np.where(d[f"y{h}"] > 300, 2.0, 1.0) if tail else None  # severe days count double
        m = {"mean": reg().fit(X, y, sample_weight=w)}
        if with_band:
            m["lo"] = reg("quantile", 0.1, 120).fit(X, y, sample_weight=w)
            m["hi"] = reg("quantile", 0.9, 120).fit(X, y, sample_weight=w)
        models[h] = m
    return models


def predict(models, h, rows, feats, hi_clip=500.0):
    m, X, base = models[h], design(rows, h, feats), rows["base"].to_numpy()
    mean = np.clip(base + m["mean"].predict(X), 0.0, hi_clip)
    if "lo" in m:
        a, b = base + m["lo"].predict(X), base + m["hi"].predict(X)
        return mean, np.clip(np.minimum.reduce([a, b, mean]), 0.0, hi_clip), np.clip(np.maximum.reduce([a, b, mean]), 0.0, hi_clip)
    return mean, None, None


def score(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = p - y
    ss = np.sum((y - y.mean()) ** 2)
    return {"mae": round(float(np.abs(err).mean()), 2), "rmse": round(float(np.sqrt((err**2).mean())), 2),
            "r2": round(float(1 - np.sum(err**2) / ss), 3) if ss > 0 else None}


def evaluate(F, feats, models, cutoff, horizons):
    test = F[F["origin"] >= cutoff]
    rows = []
    for h in horizons:
        d = test[test[f"y{h}"].notna() & test["base"].notna()]
        if len(d) < 50:
            continue
        mean, lo, hi = predict(models, h, d, feats)
        y = d[f"y{h}"].to_numpy()
        pers = d["lag0"].fillna(d["base"]).to_numpy()
        s = score(y, mean)
        s.update(horizon=h, n=int(len(d)), baseline_persistence_mae=score(y, pers)["mae"],
                 baseline_mean7_mae=score(y, d["m7"].fillna(d["base"]))["mae"])
        if f"ct{h}" in d and d[f"ct{h}"].notna().mean() > 0.5:
            s["baseline_raw_cams_mae"] = score(y, d[f"ct{h}"].fillna(d["lag0"]))["mae"]
        s["skill_vs_persistence"] = round(1 - s["mae"] / s["baseline_persistence_mae"], 3)
        s["band_accuracy"] = round(float((naqi.band_index(mean) == naqi.band_index(y)).mean()), 3)
        s["interval_coverage_80"] = round(float(((y >= lo) & (y <= hi)).mean()), 3)
        ev = {}
        for T in (200, 300):
            yp = y > T
            res = {}
            for tag, pp in (("", mean > T), ("_persistence", pers > T)):
                hits, miss, fa = int((yp & pp).sum()), int((yp & ~pp).sum()), int((~yp & pp).sum())
                res["pod" + tag] = round(hits / (hits + miss), 3) if hits + miss else None
                res["csi" + tag] = round(hits / (hits + miss + fa), 3) if hits + miss + fa else None
                if not tag:
                    res["false_alarm_ratio"] = round(fa / (hits + fa), 3) if hits + fa else None
            res["events"] = int(yp.sum())
            ev[str(T)] = res
        s["events"] = ev
        month = (d["origin"] + pd.Timedelta(days=h)).dt.month.to_numpy()
        win = np.isin(month, WINTER)
        s["seasons"] = {name: {"n": int(m.sum()), "mae": round(float(np.abs(mean[m] - y[m]).mean()), 2),
                               "coverage_80": round(float(((y[m] >= lo[m]) & (y[m] <= hi[m])).mean()), 3)}
                        for name, m in (("winter", win), ("other", ~win)) if m.sum() >= 30}
        rows.append(s)
    return rows


def ablation(F, feats, train, models, cutoff):
    """Did weather / neighbouring cities actually help? Compare with models trained without them."""
    out = {}
    test = F[F["origin"] >= cutoff]
    variants = []
    if F["w0_temp"].notna().any():
        variants.append(("without_weather", ("wt_", "w0_", "w3_"), test["w0_temp"].notna()))
    if F["nbr_lag0"].notna().any():
        variants.append(("without_neighbors", ("nbr_",), test["nbr_lag0"].notna()))
    for h in (1, 3, 7):
        for name, drop, mask in variants:
            d = test[mask & test[f"y{h}"].notna() & test["base"].notna()]
            tr = train[train[f"y{h}"].notna() & train["base"].notna()]
            if len(d) < 100 or len(tr) < 1000:
                continue
            y = d[f"y{h}"].to_numpy()
            full = np.clip(d["base"] + models[h]["mean"].predict(design(d, h, feats)), 0, 500)
            m = reg().fit(design(tr, h, feats, drop), tr[f"y{h}"] - tr["base"], sample_weight=np.where(tr[f"y{h}"] > 300, 2.0, 1.0))
            alt = np.clip(d["base"] + m.predict(design(d, h, feats, drop)), 0, 500)
            out.setdefault(name, []).append({"horizon": h, "n": int(len(d)), "mae_with": score(y, full)["mae"], "mae_without": score(y, alt)["mae"]})
    return out


# ---------------------------------------------------------------- explanations
def group_of(c):
    if c == "ct":
        return "Open-Meteo model forecast"
    if c.startswith("nbr_"):
        return "Nearby cities"
    if "wind" in c:
        return "Wind"
    if "rain" in c:
        return "Rain"
    if c.endswith(("temp", "rh")):
        return "Temperature and humidity"
    if c in ("sin", "cos", "month", "stubble", "residue"):
        return "Season and crop-burning period"
    if c.startswith(("lag", "m3", "m7", "m14", "m30", "sd7", "d1", "domcode", "aqi_lag", "cmean")):
        return "Recent air quality"
    return None


def explain(models, h, row, feats, med):
    """What-if attribution: how many AQI points does each input group add or remove versus a typical day?"""
    X = design(row, h, feats)
    base = models[h]["mean"].predict(X)[0]
    groups = {}
    for c in X.columns:
        g = group_of(c)
        if g:
            groups.setdefault(g, []).append(c)
    out = []
    for g, cols in groups.items():
        X2 = X.copy()
        for c in cols:
            X2[c] = med.get(c, np.nan)
        out.append((g, float(base - models[h]["mean"].predict(X2)[0])))
    out.sort(key=lambda x: -abs(x[1]))
    return [{"label": g, "effect": round(e, 1)} for g, e in out[:5] if abs(e) >= 0.5]


def days_from(models, feats, row, horizons, as_of):
    out = []
    for h in horizons:
        mean, lo, hi = predict(models, h, row, feats)
        out.append({"date": str((as_of + pd.Timedelta(days=h)).date()), "h": h, "aqi": int(round(mean[0])),
                    "lo": int(round(lo[0])), "hi": int(round(hi[0])), "band": naqi.band(mean[0])})
    return out


# ---------------------------------------------------------------- pipeline
def main() -> None:
    t0 = time.time()
    C.ensure_dirs()
    df = pd.read_csv(C.DATASET_CSV, parse_dates=["date"])
    df["domcode"] = df["dominant"].map({k: i for i, k in enumerate(DOM_KEYS)})
    today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
    max_date = df["date"].max()
    cutoff = max_date - pd.Timedelta(days=HOLDOUT_DAYS)
    wx, nb, cams_fc = load_weather(), neighbor_map(), load_cams_fc()
    wide = {s: df[df["src"] == s].pivot_table(index="date", columns="city", values="aqi") for s in ("hist", "om") if (df["src"] == s).any()}
    print(f"rows={len(df)} series={df.groupby(['city', 'src']).ngroups} data through {max_date.date()}; holdout from {cutoff.date()}; weather for {len(wx)} cities")

    # ---- main AQI model
    F = make_frame(df, "aqi", HORIZONS, aux=("domcode",), wx=wx, nbrs=nb, wide=wide)
    add_city_level(F, cutoff)
    feats = feature_cols(F)
    train = F.copy()
    for h in HORIZONS:  # a training target must lie before the cutoff
        train.loc[train["origin"] + pd.Timedelta(days=h) >= cutoff, f"y{h}"] = np.nan
    train = train[train["origin"] < cutoff]
    print(f"AQI frame {F.shape}, evaluating...")
    eval_models = fit_horizons(train, feats, HORIZONS, with_band=True)
    aqi_metrics = evaluate(F, feats, eval_models, cutoff, HORIZONS)
    for r in aqi_metrics:
        print(f"  h{r['horizon']}: MAE {r['mae']} vs persistence {r['baseline_persistence_mae']} skill {r['skill_vs_persistence']} cov80 {r['interval_coverage_80']}")
    abl = ablation(F, feats, train, eval_models, cutoff)
    print("  ablation:", abl)

    # ---- dominant pollutant (next day)
    dom_train = train[train["dom_y1"].notna()]
    dom_test = F[(F["origin"] >= cutoff) & F["dom_y1"].notna()]
    dom_metrics = None
    clf = Clf(max_iter=150, learning_rate=0.08, max_leaf_nodes=24, min_samples_leaf=60, random_state=0)
    if len(dom_train) > 500:
        clf.fit(design(dom_train, 1, feats), dom_train["dom_y1"].astype(int))
        if len(dom_test) > 50:
            pred = clf.predict(design(dom_test, 1, feats))
            yt = dom_test["dom_y1"].astype(int).to_numpy()
            persist = dom_test["domcode_lag0"].fillna(-1).astype(int).to_numpy()
            dom_metrics = {"accuracy": round(float((pred == yt).mean()), 3), "baseline_same_as_today": round(float((persist == yt).mean()), 3), "n": int(len(yt))}
            print("  dominant pollutant:", dom_metrics)

    # ---- calibration: Open-Meteo (CAMS) estimate -> official CPCB scale
    omd, hid = df[df["src"] == "om"], df[df["src"] == "hist"]
    Fc, cal_final, cal_metrics, feats_c, med_c = None, None, None, None, None
    if len(omd):
        cal = omd[["city", "date", "aqi"]].rename(columns={"aqi": "cams"}).merge(hid[["city", "date", "aqi"]], on=["city", "date"], how="left")
        cal["src"] = "cal"
        wide_c = {"cal": cal.pivot_table(index="date", columns="city", values="cams")}
        Fc = make_frame(cal, "cams", CAL_HORIZONS, target_col="aqi", wx=wx, nbrs=nb, wide=wide_c, ct_max=CT_MAX, ct_future=cams_fc)
        overlap = int(Fc["y1"].notna().sum()) if len(Fc) else 0
        print(f"calibration frame rows with official target: {overlap}")
        if overlap >= MIN_CAL_ROWS:
            cut_c = Fc.loc[Fc["y1"].notna(), "origin"].max() - pd.Timedelta(days=HOLDOUT_DAYS)
            add_city_level(Fc, cut_c)
            feats_c = feature_cols(Fc)
            tc = Fc.copy()
            for h in CAL_HORIZONS:
                tc.loc[tc["origin"] + pd.Timedelta(days=h) >= cut_c, f"y{h}"] = np.nan
            tc = tc[tc["origin"] < cut_c]
            cal_eval = fit_horizons(tc, feats_c, CAL_HORIZONS, with_band=True)
            cal_metrics = evaluate(Fc, feats_c, cal_eval, cut_c, CAL_HORIZONS)
            for r in cal_metrics:
                print(f"  cal h{r['horizon']}: MAE {r['mae']} vs raw CAMS {r.get('baseline_raw_cams_mae')}")

    # ---- pollutant concentrations (only from real Open-Meteo history)
    poll_metrics, poll_frames = {}, {}
    if len(omd) and omd["pm2_5"].notna().sum() >= MIN_POLLUTANT_ROWS:
        for p in C.POLLUTANTS:
            Fp = make_frame(omd, p, HORIZONS, aux=("aqi",), wx=wx)
            add_city_level(Fp, cutoff)
            fp = feature_cols(Fp)
            tp = Fp.copy()
            for h in HORIZONS:
                tp.loc[tp["origin"] + pd.Timedelta(days=h) >= cutoff, f"y{h}"] = np.nan
            tp = tp[tp["origin"] < cutoff]
            if len(tp) < 1000:
                continue
            models = fit_horizons(tp, fp, [1, 3, 5, 7], with_band=False, tail=False)
            test = Fp[Fp["origin"] >= cutoff]
            rows = []
            for h in (1, 3, 5, 7):
                d = test[test[f"y{h}"].notna() & test["base"].notna()]
                if len(d) < 50:
                    continue
                mean, _, _ = predict(models, h, d, fp, hi_clip=1e6)
                s = score(d[f"y{h}"], mean)
                s.update(horizon=h, n=int(len(d)), baseline_persistence_mae=score(d[f"y{h}"], d["lag0"].fillna(d["base"]))["mae"])
                rows.append(s)
            poll_metrics[p] = rows
            poll_frames[p] = (Fp, fp)
            print(f"  pollutant {p}: {rows[:1]}")
    else:
        print("  pollutant models skipped: not enough stored Open-Meteo history yet")

    # ---- final fit on everything we have, then forecast
    print("refitting on all data...")
    final = fit_horizons(F[F["base"].notna()], feats, HORIZONS, with_band=True)
    dom_all = F[F["dom_y1"].notna()]
    if len(dom_all) > 500:
        clf.fit(design(dom_all, 1, feats), dom_all["dom_y1"].astype(int))
    med = design(F[F["y1"].notna()], 1, feats).median()
    if Fc is not None and feats_c:
        cal_final = fit_horizons(Fc[Fc["base"].notna()], feats_c, CAL_HORIZONS, with_band=True)
        med_c = design(Fc[Fc["y1"].notna()], 1, feats_c).median()
    poll_final = {p: (fit_horizons(Fp[Fp["base"].notna()], fp, HORIZONS, with_band=False, tail=False), Fp, fp) for p, (Fp, fp) in poll_frames.items()}

    last = F.sort_values("origin").groupby(["city", "src"]).tail(1)
    last_c = Fc.sort_values("origin").groupby("city").tail(1) if Fc is not None and len(Fc) else None
    forecast, log_rows = {}, []
    for c in CITIES:
        cand = last[(last["city"] == c.name) & last["lag0"].notna()]
        if cand.empty:
            continue
        om_row, hi_row = cand[cand["src"] == "om"], cand[cand["src"] == "hist"]
        n_om = int(((omd["city"] == c.name)).sum()) if len(omd) else 0
        om_fresh = bool(len(om_row)) and n_om >= 30 and (today - pd.Timestamp(om_row["origin"].iloc[0])).days <= 3
        cal_row = last_c[last_c["city"] == c.name] if (cal_final and last_c is not None) else None
        use_cal = bool(om_fresh and cal_row is not None and len(cal_row) and cal_row["base"].notna().all())
        use_om = (not use_cal) and bool(len(om_row)) and n_om >= 30 and (not len(hi_row) or om_row["origin"].iloc[0] >= hi_row["origin"].iloc[0])
        main_row = om_row if (use_cal or use_om) else (hi_row if len(hi_row) else cand.iloc[[0]])
        issued = str(today.date())

        if use_cal:
            row = cal_row.iloc[[0]]
            as_of = pd.Timestamp(row["origin"].iloc[0])
            cur_mean, _, _ = predict(cal_final, 0, row, feats_c)
            cams_now = float(df[(df["city"] == c.name) & (df["src"] == "om") & (df["date"] == as_of)]["aqi"].iloc[0])
            days = days_from(cal_final, feats_c, row, HORIZONS, as_of)
            cur_aqi, series, drivers = int(round(cur_mean[0])), "calibrated", explain(cal_final, 1, row, feats_c, med_c)
            dom_src = df[(df["city"] == c.name) & (df["src"] == "om") & (df["date"] == as_of)]
        else:
            row = main_row.iloc[[0]]
            as_of = pd.Timestamp(row["origin"].iloc[0])
            days = days_from(final, feats, row, HORIZONS, as_of)
            dom_src = df[(df["city"] == c.name) & (df["src"] == main_row["src"].iloc[0]) & (df["date"] == as_of)]
            cur_aqi, series, drivers = int(dom_src["aqi"].iloc[0]), ("open-meteo" if main_row["src"].iloc[0] == "om" else "cpcb-history"), explain(final, 1, row, feats, med)
            cams_now = None
        dom = dom_src["dominant"].iloc[0] if len(dom_src) and isinstance(dom_src["dominant"].iloc[0], str) else None
        entry = {"as_of": str(as_of.date()), "stale_days": int((today - as_of).days), "series": series,
                 "current": {"aqi": cur_aqi, "band": naqi.band(cur_aqi), "dominant": dom}, "forecast": days, "drivers": drivers}
        if cams_now is not None:
            entry["current"]["cams_raw"] = int(cams_now)
        if len(dom_all) > 500:
            proba = clf.predict_proba(design(main_row.iloc[[0]], 1, feats))[0]
            entry["next_dominant"] = {DOM_KEYS[int(k)]: round(float(v), 3) for k, v in zip(clf.classes_, proba) if v >= 0.01}
        if main_row["src"].iloc[0] == "om" and poll_final:
            pols = {}
            for p, (models, Fp, fp) in poll_final.items():
                r = Fp[(Fp["city"] == c.name) & (Fp["origin"] == main_row["origin"].iloc[0])]
                if r.empty or r["base"].isna().any():
                    continue
                pols[p] = [round(float(predict(models, h, r, fp, hi_clip=1e6)[0][0]), 2) for h in HORIZONS]
            if pols:
                entry["pollutants"] = pols
        # burning signal: PM2.5 relative to CO, which rises when biomass is burning
        g = omd[(omd["city"] == c.name) & (omd["co"] > 0.05) & omd["pm2_5"].notna()].sort_values("date") if len(omd) else omd
        if len(g) >= 60:
            ratio = g["pm2_5"] / g["co"]
            idx_ = float(ratio.tail(7).mean() / ratio.tail(365).median())
            entry["burning"] = {"index": round(idx_, 2), "elevated": bool(idx_ >= 1.3)}
        forecast[c.name] = entry

        # forecast log: what we published, plus the Open-Meteo-scale shadow forecast that can be scored automatically
        if series != "cpcb-history":
            for d in days:
                log_rows.append({"issued": issued, "city": c.name, "series": "cal" if use_cal else "om", "as_of": entry["as_of"], "h": d["h"], "target": d["date"], "pred": d["aqi"], "lo": d["lo"], "hi": d["hi"]})
        if use_cal:
            shadow = days_from(final, feats, om_row.iloc[[0]], HORIZONS, pd.Timestamp(om_row["origin"].iloc[0]))
            for d in shadow:
                log_rows.append({"issued": issued, "city": c.name, "series": "om", "as_of": entry["as_of"], "h": d["h"], "target": d["date"], "pred": d["aqi"], "lo": d["lo"], "hi": d["hi"]})

    if log_rows:
        new = pd.DataFrame(log_rows)
        if C.FORECAST_LOG.exists():
            new = pd.concat([pd.read_csv(C.FORECAST_LOG), new], ignore_index=True)
        new.drop_duplicates(["issued", "city", "series", "h"], keep="last").to_csv(C.FORECAST_LOG, index=False)

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (C.PUBLIC_DATA / "forecast.json").write_text(json.dumps({"generated_at": now, "model": MODEL_VERSION, "horizons": HORIZONS, "cities": forecast}, separators=(",", ":")))

    counts = df.groupby("src").agg(rows=("aqi", "size"), cities=("city", "nunique"), start=("date", "min"), end=("date", "max")).reset_index()
    metrics = {
        "generated_at": now, "model": MODEL_VERSION,
        "holdout": {"start": str(cutoff.date()), "end": str(max_date.date()), "days": HOLDOUT_DAYS},
        "aqi": aqi_metrics, "calibration": cal_metrics, "ablation": abl,
        "dominant_pollutant": dom_metrics, "pollutants": poll_metrics,
        "inputs": {"weather_cities": len(wx), "neighbors_per_city": 3, "calibrated_forecast": bool(cal_final)},
        "data": [{"src": r.src, "rows": int(r.rows), "cities": int(r.cities), "start": str(r.start.date()), "end": str(r.end.date())} for r in counts.itertuples()],
        "training_rows_aqi": int(len(train)), "features": feats,
    }
    (C.PUBLIC_DATA / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"done in {time.time() - t0:.0f}s; {len(forecast)} city forecasts")


if __name__ == "__main__":
    main()
