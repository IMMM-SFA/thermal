"""thermal: Physics-informed cross-scale neural operators for cooling-pond and river thermal dynamics."""

from thermal.eia_data import (
    ILLINOIS_PLANT_EIA_MAP,
    US_NUCLEAR_POND_PLANT_MAP,
    PlantCoolingMetadata,
    fetch_nrc_daily_reactor_status,
    fetch_pudl_eia_tables,
    get_plant_cooling_metadata,
    load_conus_cooling_pond_catalog,
    load_illinois_nuclear_operational_monthly,
    match_plant_ops_to_overpass_timestamps,
)
from thermal.cems import (
    archive_conus_epacems_hourly,
    build_cems_unit_pond_table,
    compute_causal_cems_overpass_features,
    match_cems_to_conus_overpasses,
)
from thermal.conus_fleet import (
    archive_conus_era5,
    archive_conus_landsat_and_match,
    archive_eia_and_nrc,
    cluster_pond_complexes,
    discover_conus_pond_geometries,
    solve_first_law_pond_equilibrium_general,
    write_provenance_and_dictionary,
)
from thermal.conus_figures_ops import generate_all_conus_figures
from thermal.conus_observational import run_all_observational
from thermal.conus_operators import run_all_operators, run_exp_g_ecostress_diurnal_fusion
from thermal.ecostress import archive_conus_ecostress_and_match
from thermal.operators_2d import (
    FNO2dSurrogate,
    GeoThermalOperator,
    SpectralDeepONet2d,
    ThermalPondBlock,
    ThermalPondOperator,
    UNet2dSurrogate,
    load_pretrained_thermal_pond_operator,
)
from thermal.pond_physics import CoolingPondSimulator2D, PondConfig2D
from thermal.river_data import ILLINOIS_RIVER_SITES, build_illinois_cascade_dataset
from thermal.river_graph import RiverThermalGNO
from thermal.river_models import (
    AnalyticalRiverPhysics,
    CausalFNO1d,
    CausalGRURiverNet,
    DifferentiableRiverODE,
)
from thermal.satellite_thermal import (
    ILLINOIS_COOLING_LAKES,
    MPCConfig,
    SatelliteThermalDataset,
    SatelliteThermalSequenceDataset,
    WeatherForcedSatelliteDataset,
)
from thermal.thermodynamics import (
    EdingerSurfaceHeatExchange,
    PowerPlantThermodynamics,
    RankineCondenserModel,
)

__all__ = [
    "EdingerSurfaceHeatExchange",
    "PowerPlantThermodynamics",
    "RankineCondenserModel",
    "CoolingPondSimulator2D",
    "PondConfig2D",
    "FNO2dSurrogate",
    "ThermalPondBlock",
    "ThermalPondOperator",
    "GeoThermalOperator",
    "load_pretrained_thermal_pond_operator",
    "SpectralDeepONet2d",
    "UNet2dSurrogate",
    "ILLINOIS_COOLING_LAKES",
    "MPCConfig",
    "SatelliteThermalDataset",
    "SatelliteThermalSequenceDataset",
    "WeatherForcedSatelliteDataset",
    "ILLINOIS_RIVER_SITES",
    "build_illinois_cascade_dataset",
    "AnalyticalRiverPhysics",
    "CausalFNO1d",
    "CausalGRURiverNet",
    "DifferentiableRiverODE",
    "RiverThermalGNO",
    "ILLINOIS_PLANT_EIA_MAP",
    "PlantCoolingMetadata",
    "fetch_pudl_eia_tables",
    "fetch_nrc_daily_reactor_status",
    "load_conus_cooling_pond_catalog",
    "get_plant_cooling_metadata",
    "load_illinois_nuclear_operational_monthly",
    "match_plant_ops_to_overpass_timestamps",
]
