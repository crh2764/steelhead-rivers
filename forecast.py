#!/usr/bin/env python3
"""Rain-to-flow forecasts for the steelhead page.

For each river: pull USGS daily flow and Open-Meteo basin rain/temperature history,
learn how flow responds to rain, then run today's weather-ensemble rain forecast
through that model. Output: forecast.json (median, 10th/90th percentile, chance fishable).

    pip install pandas numpy scikit-learn requests
    python forecast.py            # all rivers
    python forecast.py queets     # one river
"""
import json, sys, datetime as dt
import numpy as np, pandas as pd, requests
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit

HORIZON, YEARS, TZ = 10, 15, "America/Los_Angeles"
# lat/lon are rough basin centers: move them (or add several points and average) to match your reach.
RIVERS = {
 "queets":      dict(gauge="12040500", lat=47.65, lon=-123.75, good=(3100, 8150)),
 "quinault":    dict(gauge="12039500", lat=47.55, lon=-123.65, good=(1800, 5000)),
 "bogachiel":   dict(gauge="12043000", lat=47.90, lon=-124.20, good=(1200, 3800)),
 "elochoman":   dict(gauge="14247500", lat=46.28, lon=-123.40, good=(250, 900)),
 "grande_ronde":dict(gauge="13333000", lat=45.35, lon=-118.00, good=(900, 2800)),
 "methow":      dict(gauge="12449950", lat=48.55, lon=-120.40, good=(450, 1500)),
 "naselle":     dict(gauge="12010000", lat=46.35, lon=-123.75, good=(200, 800)),
 "skagit":      dict(gauge="12200500", lat=48.55, lon=-121.50, good=(5500, 14000)),
}

def get(url, **params):
    r = requests.get(url, params=params, timeout=60); r.raise_for_status(); return r.json()

def usgs_daily(gauge, start, end):
    j = get("https://waterservices.usgs.gov/nwis/dv/", format="json", sites=gauge,
            parameterCd="00060", statCd="00003", startDT=start, endDT=end)
    v = j["value"]["timeSeries"][0]["values"][0]["value"]
    s = pd.Series({pd.Timestamp(x["dateTime"][:10]): float(x["value"]) for x in v})
    return s[s > 0].asfreq("D").interpolate(limit=3)

def check_gauge(name, gauge, q, today):
    """Cross-check the daily record against USGS's own instantaneous feed.
    Raises if the data can't be trusted; returns (gauge info, latest reading, warnings)."""
    warn, good = [], q.dropna()
    if good.empty: raise RuntimeError("USGS returned no flow data")
    age = (today - good.index[-1].date()).days
    if age > 7: raise RuntimeError(f"USGS daily data is {age} days old")
    if age > 3: warn.append(f"daily data is {age} days old")
    if len(good) < 5 * 365: warn.append("less than 5 years of history")
    if q.iloc[-365:].isna().mean() > .1: warn.append("more than 10% of the last year is missing")
    j = get("https://waterservices.usgs.gov/nwis/iv/", format="json", sites=gauge, parameterCd="00060", period="P3D")
    ts = j["value"]["timeSeries"]
    if not ts: return dict(id=gauge, name="unknown"), None, warn + ["no live readings from USGS"]
    site = ts[0]["sourceInfo"]["siteName"]
    rows = [(v["dateTime"], float(v["value"])) for v in ts[0]["values"][0]["value"]
            if v["value"] not in ("", None) and float(v["value"]) > 0]
    if not rows: return dict(id=gauge, name=site.title()), None, warn + ["no live readings from USGS"]
    latest = dict(time=rows[-1][0], cfs=round(rows[-1][1]))
    hours = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(rows[-1][0])).total_seconds() / 3600
    if hours > 6: warn.append(f"latest reading is {hours:.0f} hours old")
    if rows[-1][1] > 1.5 * good.max(): warn.append("latest reading is above anything in the history")
    day = [v for t, v in rows if t[:10] == good.index[-1].strftime("%Y-%m-%d")]
    if len(day) >= 80 and abs(np.mean(day) / good.iloc[-1] - 1) > .15:
        warn.append("daily value and live readings disagree by more than 15%")
    print(f"{name}: USGS site '{site}', latest {latest['cfs']} cfs at {latest['time'][:16]}" + (f"  WARN: {warn}" if warn else ""))
    return dict(id=gauge, name=site.title()), latest, warn

def weather_history(lat, lon, start, end):
    d = "precipitation_sum,temperature_2m_mean"
    a = get("https://archive-api.open-meteo.com/v1/archive", latitude=lat, longitude=lon,
            start_date=start, end_date=end, daily=d, timezone=TZ)["daily"]
    r = get("https://api.open-meteo.com/v1/forecast", latitude=lat, longitude=lon,
            past_days=10, forecast_days=1, daily=d, timezone=TZ)["daily"]
    f = lambda x: pd.DataFrame({"p": x["precipitation_sum"], "t": x["temperature_2m_mean"]},
                               index=pd.to_datetime(x["time"]))
    df = pd.concat([f(a), f(r)]); return df[~df.index.duplicated(keep="last")].interpolate(limit=3)

def weather_ensemble(lat, lon):
    """Daily rain/temperature for every ensemble member (GFS + ECMWF)."""
    j = get("https://ensemble-api.open-meteo.com/v1/ensemble", latitude=lat, longitude=lon,
            hourly="precipitation,temperature_2m", models="gfs025,ecmwf_ifs025",
            forecast_days=HORIZON + 2, timezone=TZ)["hourly"]
    h = pd.DataFrame(j).set_index(pd.to_datetime(j["time"])).drop(columns="time")
    P = h[[c for c in h if c.startswith("precipitation")]].resample("D").sum(min_count=18)
    T = h[[c for c in h if c.startswith("temperature_2m")]].resample("D").mean()
    return P, T

def features(lq, p, t, Sp, St):
    """lq,p,t: today's log-flow / rain / temp series. Sp,St: future rain/temp, shape (n, h)."""
    X = pd.DataFrame({"lq": lq, "dq1": lq.diff(1), "dq3": lq.diff(3), "p0": p, "p3": p.rolling(3).sum(),
                      "p14": p.rolling(14).sum(), "t3": t.rolling(3).mean(),
                      "s": np.sin(2*np.pi*lq.index.dayofyear/365.25), "c": np.cos(2*np.pi*lq.index.dayofyear/365.25)})
    return np.column_stack([X.values, Sp.sum(1), Sp.max(1), Sp[:, -2:].sum(1), St.mean(1)])

def fit_horizon(df, h):
    lq, p, t = np.log(df.q), df.p, df.t
    Sp = np.column_stack([p.shift(-k) for k in range(1, h+1)])
    St = np.column_stack([t.shift(-k) for k in range(1, h+1)])
    X, y = features(lq, p, t, Sp, St), lq.shift(-h).values
    ok = ~(np.isnan(X).any(1) | np.isnan(y)); X, y = X[ok], y[ok]
    mk = lambda: HistGradientBoostingRegressor(max_iter=250, learning_rate=.05, max_depth=4, random_state=0)
    resid, skill = [], []
    for tr, te in TimeSeriesSplit(5).split(X):          # out-of-sample errors set the forecast spread
        e = y[te] - mk().fit(X[tr], y[tr]).predict(X[te]); resid.append(e)
        skill.append((np.abs(e).mean(), np.abs(y[te] - X[te, 0]).mean()))   # model vs "flow stays the same"
    return mk().fit(X, y), np.concatenate(resid), np.mean(skill, axis=0)

def run(name, cfg, today):
    start = (today - dt.timedelta(days=365*YEARS)).isoformat(); end = (today - dt.timedelta(days=1)).isoformat()
    q = usgs_daily(cfg["gauge"], start, end)
    gauge, latest, warn = check_gauge(name, cfg["gauge"], q, today)
    w = weather_history(cfg["lat"], cfg["lon"], start, end)
    df = pd.concat([q.rename("q"), w], axis=1).dropna(subset=["q"]).ffill(limit=3).dropna()
    last = df.index[-1]
    P, T = weather_ensemble(cfg["lat"], cfg["lon"])
    P, T = P[P.index > last].iloc[:HORIZON], T[T.index > last].iloc[:HORIZON]
    base = df.iloc[-30:]
    lq, rng, out, rows = np.log(base.q), np.random.default_rng(0), [], []
    for h in range(1, len(P) + 1):
        model, resid, (mae, mae0) = fit_horizon(df, h)
        Sp, St = P.values[:h].T, T.values[:h].T
        x = features(lq, base.p, base.t, np.zeros((len(base), h)), np.zeros((len(base), h)))[-1]
        Xm = np.column_stack([np.tile(x[:9], (Sp.shape[0], 1)), Sp.sum(1), Sp.max(1), Sp[:, -2:].sum(1), St.mean(1)])
        s = np.exp((model.predict(Xm)[:, None] + rng.choice(resid, (Xm.shape[0], 25))).ravel())
        lo, hi = cfg["good"]
        rows.append(dict(date=str(P.index[h-1].date()), median=round(float(np.median(s))),
                         p10=round(float(np.percentile(s, 10))), p90=round(float(np.percentile(s, 90))),
                         sigma=round(float((np.log(np.percentile(s, 90)) - np.log(np.percentile(s, 10))) / 2.563), 3),
                         p_good=round(float(((s >= lo) & (s <= hi)).mean()), 2)))
        out.append((h, mae, mae0))
    print(f"{name}: backtest error in log-flow, model vs 'no change': " +
          ", ".join(f"day{h} {m:.2f} vs {m0:.2f}" for h, m, m0 in out if h in (1, 3, 5, 7)))
    return dict(gauge=gauge, latest=latest, checks=dict(ok=not warn, warnings=warn),
                measured=[dict(date=str(d.date()), cfs=round(v)) for d, v in df.q.iloc[-7:].items()], forecast=rows)

if __name__ == "__main__":
    pick = sys.argv[1:] or list(RIVERS); today = dt.date.today(); res, errs = {}, {}
    for n in pick:
        try: res[n] = run(n, RIVERS[n], today)
        except Exception as e: errs[n] = str(e); print(f"{n}: FAILED ({e})")
    json.dump(dict(updated=dt.datetime.now().isoformat(timespec="minutes"), rivers=res, errors=errs),
              open("forecast.json", "w"), indent=1)
    print("wrote forecast.json")
    sys.exit(1 if errs else 0)   # a red run makes GitHub email you
