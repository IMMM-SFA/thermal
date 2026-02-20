import dataretrieval.nwis as nwis
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

def fetch_river_data(site_id, start_date, end_date, include_air_temp=True):
    """
    Fetches Discharge and Temperature data from USGS NWIS.
    
    Parameters:
    - site_id (str): USGS Station ID
    - start_date (str): 'YYYY-MM-DD'
    - end_date (str): 'YYYY-MM-DD'
    
    Returns:
    - df (pd.DataFrame): Combined and cleaned dataframe
    """
    print(f"Fetching data for USGS Site {site_id}...")

    # USGS Parameter Codes:
    # '00060': Discharge, cubic feet per second (cfs)
    # '00010': Water temperature, degrees Celsius
    # '00020': Air temperature, degrees Celsius (if available)
    param_codes = ['00060', '00010']
    if include_air_temp:
        param_codes.append('00020')
    
    # Fetch instantaneous values (iv)
    df = nwis.get_record(sites=site_id, service='iv', 
                         start=start_date, end=end_date, 
                         parameterCd=param_codes)

    # The returned dataframe has multi-index columns or specific codes.
    # We rename them for clarity based on standard USGS returns.
    # Note: Column names usually end in '00060' or '00010'
    
    rename_map = {}
    for col in df.columns:
        if '00060' in col and 'cd' not in col: # Discharge value
            rename_map[col] = 'Discharge_cfs'
        elif '00010' in col and 'cd' not in col: # Temp value
            rename_map[col] = 'Temp_C'
        elif '00020' in col and 'cd' not in col: # Air temp value
            rename_map[col] = 'AirTemp_C'
    
    df = df.rename(columns=rename_map)
    
    # Filter to just the columns we need
    cols = [c for c in ['Discharge_cfs', 'Temp_C', 'AirTemp_C'] if c in df.columns]
    if 'Discharge_cfs' in cols and 'Temp_C' in cols:
        df_clean = df[cols].dropna()
    else:
        raise ValueError("Requested parameters not found for this station/date range.")

    # Convert index to timezone-naive for easier plotting/ML processing
    df_clean.index = df_clean.index.tz_localize(None)
    
    return df_clean


def estimate_wet_bulb_stull(temp_c, rh_pct):
    """
    Stull (2011) wet-bulb approximation.
    temp_c: air temperature (degC)
    rh_pct: relative humidity in percent [0, 100]
    """
    rh = np.clip(rh_pct, 1.0, 100.0)
    t = np.asarray(temp_c, dtype=float)
    return (
        t * np.arctan(0.151977 * np.sqrt(rh + 8.313659))
        + np.arctan(t + rh)
        - np.arctan(rh - 1.676331)
        + 0.00391838 * (rh ** 1.5) * np.arctan(0.023101 * rh)
        - 4.686035
    )

def plot_hydro_thermal_correlation(df, site_id):
    """
    Plots Discharge and Temperature on dual axes to visualize interaction.
    """
    fig, ax1 = plt.subplots(figsize=(12, 6))

    color_flow = 'tab:blue'
    color_temp = 'tab:red'

    # Plot Discharge (Flow)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Discharge (cfs)', color=color_flow, fontweight='bold')
    ax1.plot(df.index, df['Discharge_cfs'], color=color_flow, alpha=0.6, label='Discharge')
    ax1.tick_params(axis='y', labelcolor=color_flow)
    ax1.grid(True, alpha=0.3)

    # Create a second y-axis for Temperature
    ax2 = ax1.twinx()  
    ax2.set_ylabel('Water Temperature (°C)', color=color_temp, fontweight='bold')
    ax2.plot(df.index, df['Temp_C'], color=color_temp, linewidth=1.5, label='Temperature')
    ax2.tick_params(axis='y', labelcolor=color_temp)

    # Title and formatting
    plt.title(f"Energy-Water Nexus Data: USGS Site {site_id}\n(Flow vs. Temperature)", fontsize=14)
    
    # Improve date formatting on x-axis
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    plt.show()

# ==========================================
# Main Execution
# ==========================================
if __name__ == "__main__":
    # Target: Delaware River at Trenton, NJ
    # A major compliance point for downstream power plants
    SITE_ID = '01463500' 
    
    # Fetch a 1-month window (Winter transition shows interesting dynamics)
    START = '2023-10-01'
    END = '2023-11-01'
    
    try:
        data = fetch_river_data(SITE_ID, START, END)
        
        print(f"Successfully retrieved {len(data)} data points.")
        print(data.head())
        
        plot_hydro_thermal_correlation(data, SITE_ID)
        
    except Exception as e:
        print(f"Error: {e}")
