from __future__ import annotations

import dataretrieval.nwis as nwis
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from thermal.river_data import deduplicate_usgs_columns
from thermal.thermodynamics import EdingerSurfaceHeatExchange


def fetch_river_data(site_id: str, start_date: str, end_date: str, include_air_temp: bool = True) -> pd.DataFrame:
    """
    Fetches instantaneous Discharge and Water Temperature data from USGS NWIS.
    Deduplicates multi-sensor temperature columns and removes USGS sentinel missing values.
    """
    print(f"Fetching data for USGS Site {site_id}...")

    param_codes = ["00060", "00010"]
    if include_air_temp:
        param_codes.append("00020")

    df = nwis.get_record(
        sites=site_id,
        service="iv",
        start=start_date,
        end=end_date,
        parameterCd=param_codes,
    )
    if df.empty:
        raise ValueError(f"USGS returned no records for site {site_id} in {start_date}..{end_date}.")

    df_clean = deduplicate_usgs_columns(df)
    if "Discharge_cfs" not in df_clean.columns or "Temp_C" not in df_clean.columns:
        raise ValueError(
            f"Requested parameters (00060, 00010) not found for station {site_id} ({list(df_clean.columns)})."
        )

    df_clean = df_clean.dropna(subset=["Discharge_cfs", "Temp_C"])
    if getattr(df_clean.index, "tz", None) is not None:
        df_clean.index = df_clean.index.tz_convert("UTC").tz_localize(None)
    return df_clean


def estimate_wet_bulb_stull(temp_c, rh_pct):
    """Stull (2011) wet-bulb approximation delegated to thermal.thermodynamics."""
    res = EdingerSurfaceHeatExchange.wet_bulb_stull_c(
        np.asarray(temp_c, dtype=np.float32),
        np.asarray(rh_pct, dtype=np.float32),
    ).numpy()
    return float(res) if np.ndim(temp_c) == 0 and np.ndim(rh_pct) == 0 else res


def plot_hydro_thermal_correlation(df: pd.DataFrame, site_id: str):
    """Plots Discharge and Temperature on dual axes to visualize interaction."""
    fig, ax1 = plt.subplots(figsize=(12, 6))

    color_flow = "tab:blue"
    color_temp = "tab:red"

    ax1.set_xlabel("Date")
    ax1.set_ylabel("Discharge (cfs)", color=color_flow, fontweight="bold")
    ax1.plot(df.index, df["Discharge_cfs"], color=color_flow, alpha=0.6, label="Discharge")
    ax1.tick_params(axis="y", labelcolor=color_flow)
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Water Temperature (°C)", color=color_temp, fontweight="bold")
    ax2.plot(df.index, df["Temp_C"], color=color_temp, linewidth=1.5, label="Temperature")
    ax2.tick_params(axis="y", labelcolor=color_temp)

    plt.title(f"Energy-Water Nexus Data: USGS Site {site_id}\n(Flow vs. Temperature)", fontsize=14)

    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    SITE_ID = "01463500"
    START = "2023-10-01"
    END = "2023-11-01"

    data = fetch_river_data(SITE_ID, START, END)
    print(f"Successfully retrieved {len(data)} data points.")
    print(data.head())
    plot_hydro_thermal_correlation(data, SITE_ID)
