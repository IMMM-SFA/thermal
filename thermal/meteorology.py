from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
import requests
import torch

from thermal.thermodynamics import EdingerSurfaceHeatExchange

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HOURLY_VARS = (
    "temperature_2m",
    "relative_humidity_2m",
    "shortwave_radiation",
    "wind_speed_10m",
    "dew_point_2m",
)


def _cache_key(lat: float, lon: float, start_date: str, end_date: str, freq: str) -> str:
    raw = f"{lat:.4f}_{lon:.4f}_{start_date}_{end_date}_{freq}_v1"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
    return f"era5_{freq}_{lat:.2f}_{lon:.2f}_{start_date}_{end_date}_{digest}.csv"


def _add_edinger_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    surf = EdingerSurfaceHeatExchange.compute(
        air_temp_c=torch.tensor(out["AirTemp_C"].to_numpy(dtype=np.float32)),
        rh_pct=torch.tensor(out["RH_pct"].to_numpy(dtype=np.float32)),
        wind_speed_ms=torch.tensor(out["Wind_ms"].to_numpy(dtype=np.float32)),
        shortwave_wm2=torch.tensor(out["Shortwave_Wm2"].to_numpy(dtype=np.float32)),
    )
    out["WetBulb_C"] = surf.wet_bulb_c.numpy()
    out["DewPoint_Calc_C"] = surf.dew_point_c.numpy()
    out["K_s_W_m2_K"] = surf.exchange_coeff_w_m2_k.numpy()
    out["T_eq_C"] = surf.equilibrium_temp_c.numpy()
    return out


def fetch_era5_meteorology(
    lat: float,
    lon: float,
    start_date: str,
    end_date: str,
    freq: str = "1h",
    cache_dir: str = "artifacts/met_cache",
    use_cache: bool = True,
    timeout: int = 60,
    max_retries: int = 3,
) -> pd.DataFrame:
    """
    Fetch historical hourly ERA5 reanalysis meteorology from Open-Meteo Archive API
    and compute Edinger surface heat exchange parameters (WetBulb_C, K_s, T_eq_C).

    Parameters
    ----------
    lat, lon:
        Coordinates in WGS84 degrees.
    start_date, end_date:
        Inclusive ISO dates ('YYYY-MM-DD').
    freq:
        '1h' (native hourly) or '1D' (daily aggregated from hourly physics).
    """
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / _cache_key(lat, lon, start_date, end_date, freq)

    if use_cache and cache_path.exists():
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        return df

    # Fetch in <= 2-year chunks to avoid timeouts on long spans
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    frames: List[pd.DataFrame] = []
    cur = start_ts
    while cur <= end_ts:
        chunk_end = min(cur + pd.DateOffset(years=2) - pd.Timedelta(days=1), end_ts)
        params = {
            "latitude": round(float(lat), 4),
            "longitude": round(float(lon), 4),
            "start_date": cur.strftime("%Y-%m-%d"),
            "end_date": chunk_end.strftime("%Y-%m-%d"),
            "hourly": ",".join(HOURLY_VARS),
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        resp = None
        last_exc: Optional[Exception] = None
        for attempt in range(max_retries):
            try:
                resp = requests.get(OPEN_METEO_ARCHIVE_URL, params=params, timeout=timeout)
                resp.raise_for_status()
                break
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < max_retries:
                    import time

                    time.sleep(2.0 * (attempt + 1))
        if resp is None:
            raise RuntimeError(f"Open-Meteo fetch failed after {max_retries} attempts: {last_exc}") from last_exc
        payload = resp.json()
        hourly = payload.get("hourly")
        if not hourly or "time" not in hourly:
            raise ValueError(f"Open-Meteo returned empty hourly payload for {cur}..{chunk_end}")

        part = pd.DataFrame(
            {
                "AirTemp_C": hourly["temperature_2m"],
                "RH_pct": hourly["relative_humidity_2m"],
                "Shortwave_Wm2": hourly["shortwave_radiation"],
                "Wind_ms": hourly["wind_speed_10m"],
                "DewPoint_C": hourly["dew_point_2m"],
            },
            index=pd.to_datetime(hourly["time"], utc=False),
        )
        frames.append(part)
        cur = chunk_end + pd.Timedelta(days=1)

    df = pd.concat(frames, axis=0)
    df = df[~df.index.duplicated(keep="first")].sort_index()
    df = df.interpolate(method="time", limit=6).bfill().ffill()
    df = _add_edinger_columns(df)

    if freq.lower() in ("1d", "d", "daily"):
        df = df.resample("1D").mean()
        # Recompute Edinger nonlinear terms on daily mean forcing as well
        df = _add_edinger_columns(df)
    elif freq.lower() not in ("1h", "h", "hourly"):
        df = df.resample(freq).mean()
        df = _add_edinger_columns(df)

    if use_cache:
        df.to_csv(cache_path)
    return df


def extract_overpass_meteorology_features(
    met_hourly_df: pd.DataFrame,
    timestamps: Sequence[pd.Timestamp],
) -> pd.DataFrame:
    """
    Build physics-rich forcing vectors for irregular satellite overpass timestamps,
    combining instantaneous overpass meteorology with rolling 24h, 72h, and 168h
    thermal-inertia averages of air temperature, wet-bulb, equilibrium temp,
    surface exchange coefficient, solar radiation, and wind speed.
    """
    df = met_hourly_df.copy()
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df = df.sort_index()

    roll_24 = df[["AirTemp_C", "WetBulb_C", "T_eq_C", "K_s_W_m2_K", "Shortwave_Wm2", "Wind_ms"]].rolling(
        24, min_periods=1
    ).mean()
    roll_72 = df[["AirTemp_C", "WetBulb_C", "T_eq_C", "K_s_W_m2_K", "Shortwave_Wm2"]].rolling(
        72, min_periods=1
    ).mean()
    roll_168 = df[["AirTemp_C", "T_eq_C"]].rolling(168, min_periods=1).mean()

    rows: List[Dict[str, float]] = []
    idx = df.index
    for ts in timestamps:
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("UTC").tz_localize(None)
        pos = int(np.clip(idx.searchsorted(t), 0, len(idx) - 1))
        inst = df.iloc[pos]
        r24 = roll_24.iloc[pos]
        r72 = roll_72.iloc[pos]
        r168 = roll_168.iloc[pos]
        doy = float(t.dayofyear)
        angle = 2.0 * np.pi * doy / 365.25
        rows.append(
            {
                "AirTemp_inst_C": float(inst["AirTemp_C"]),
                "WetBulb_inst_C": float(inst["WetBulb_C"]),
                "T_eq_inst_C": float(inst["T_eq_C"]),
                "K_s_inst": float(inst["K_s_W_m2_K"]),
                "Shortwave_inst_Wm2": float(inst["Shortwave_Wm2"]),
                "Wind_inst_ms": float(inst["Wind_ms"]),
                "AirTemp_24h_C": float(r24["AirTemp_C"]),
                "WetBulb_24h_C": float(r24["WetBulb_C"]),
                "T_eq_24h_C": float(r24["T_eq_C"]),
                "K_s_24h": float(r24["K_s_W_m2_K"]),
                "Shortwave_24h_Wm2": float(r24["Shortwave_Wm2"]),
                "Wind_24h_ms": float(r24["Wind_ms"]),
                "AirTemp_72h_C": float(r72["AirTemp_C"]),
                "WetBulb_72h_C": float(r72["WetBulb_C"]),
                "T_eq_72h_C": float(r72["T_eq_C"]),
                "K_s_72h": float(r72["K_s_W_m2_K"]),
                "Shortwave_72h_Wm2": float(r72["Shortwave_Wm2"]),
                "AirTemp_168h_C": float(r168["AirTemp_C"]),
                "T_eq_168h_C": float(r168["T_eq_C"]),
                "doy_sin": float(np.sin(angle)),
                "doy_cos": float(np.cos(angle)),
            }
        )
    return pd.DataFrame(rows, index=pd.DatetimeIndex([pd.Timestamp(t).tz_localize(None) if pd.Timestamp(t).tzinfo is None else pd.Timestamp(t).tz_convert("UTC").tz_localize(None) for t in timestamps]))
