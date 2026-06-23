import json
import urllib.parse

import pandas as pd
import requests


def bls_series(series_ids, start_year=2025, end_year=2026):
    url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"
    payload = {
        "seriesid": series_ids,
        "startyear": str(start_year),
        "endyear": str(end_year),
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fred_csv(series_id):
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?" + urllib.parse.urlencode({"id": series_id})
    df = pd.read_csv(url)
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = df.dropna()
    return df.tail(15)


def yoy_from_monthly_index(df, series_id):
    current = df.iloc[-1]
    current_date = current["observation_date"]
    value = current[series_id]
    prior_date = (pd.Timestamp(current_date) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    prior = df[df["observation_date"] == prior_date]
    if prior.empty:
        return current_date, value, None
    return current_date, value, (value / prior.iloc[0][series_id] - 1) * 100


def main():
    bls = bls_series(["CUUR0000SA0", "CUUR0000SA0L1E", "CES0000000001", "LNS14000000"])
    out = {"bls_status": bls.get("status"), "bls_series": {}}
    for s in bls.get("Results", {}).get("series", []):
        sid = s["seriesID"]
        data = [x for x in s["data"] if x.get("period", "").startswith("M")]
        out["bls_series"][sid] = data[:3]
    for sid in ["PCEPI", "PCEPILFE"]:
        df = fred_csv(sid)
        date, val, yoy = yoy_from_monthly_index(df, sid)
        out[sid] = {"latest_date": date, "latest_value": float(val), "yoy_pct": None if yoy is None else round(float(yoy), 3)}
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
