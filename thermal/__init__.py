"""thermal: Physics-informed cross-scale neural operators for cooling-pond and river thermal dynamics."""

from thermal.eia_data import (
    ILLINOIS_PLANT_EIA_MAP,
    PlantCoolingMetadata,
    fetch_nrc_daily_reactor_status,
    fetch_pudl_eia_tables,
    get_plant_cooling_metadata,
    load_conus_cooling_pond_catalog,
    load_illinois_nuclear_operational_monthly,
    match_plant_ops_to_overpass_timestamps,
)
from thermal.operators_2d import (
    FNO2dSurrogate,
    GeoThermalOperator,
    SpectralDeepONet2d,
    UNet2dSurrogate,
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
    "GeoThermalOperator",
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
