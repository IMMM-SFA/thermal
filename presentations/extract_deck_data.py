"""Export the verified datasets the deck figures are drawn from (run in the `thermal` env).

Writes small CSV/JSON files to presentations/data/ so the plotting script
(presentations/make_deck_figures.py, run in an env with contextily/geopandas)
never needs torch or the thermal package.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from thermal.eia_data import load_conus_cooling_pond_catalog, load_illinois_nuclear_operational_monthly
from thermal.experiments import _set_seed
from thermal.river_models import evaluate_1d_metrics
from thermal.river_data import ILLINOIS_RIVER_SITES, build_illinois_cascade_dataset, chronological_split_with_gap
from thermal.river_graph import RiverThermalGNO, prepare_graph_tensors
from thermal.satellite_thermal import ILLINOIS_COOLING_LAKES, MPCConfig
from thermal.thermodynamics import RankineCondenserModel

OUT = Path("presentations/data")
OUT.mkdir(parents=True, exist_ok=True)


def export_sites() -> None:
    lakes = {}
    for name, s in ILLINOIS_COOLING_LAKES.items():
        cfg = MPCConfig(lat=s.lat, lon=s.lon, start_date="2018-01-01", end_date="2025-12-31", patch_size=64)
        lakes[name] = {
            "lat": s.lat, "lon": s.lon, "rated_mw": s.rated_mw, "epsg": cfg.resolved_epsg(),
            "patch_size": 64, "resolution_m": 30, "cache_hash": cfg.config_hash(),
        }
    gauges = {
        name: {"site_id": s.site_id, "lat": s.lat, "lon": s.lon, "river_km": s.river_km_from_confluence}
        for name, s in ILLINOIS_RIVER_SITES.items()
    }
    (OUT / "sites.json").write_text(json.dumps({"lakes": lakes, "gauges": gauges}, indent=2))
    print("sites.json")


def export_eia() -> None:
    load_conus_cooling_pond_catalog().to_csv(OUT / "conus_cooling_ponds.csv", index=False)
    ops = load_illinois_nuclear_operational_monthly("2018-01-01", "2025-12-31")
    ops.to_csv(OUT / "il_nuclear_ops_monthly.csv", index=False)

    # Same parameters as Experiment 4A (thermal/experiments.py)
    thermo = RankineCondenserModel(
        design_temp=15.0, base_efficiency=0.33, condenser_temp_rise_c=10.0, terminal_temp_diff_c=3.0,
        backpressure_linear_coeff=0.018, backpressure_quad_coeff=0.005, trip_temp=40.0,
    )
    tg = torch.linspace(0.0, 34.0, 137)
    p = thermo.condenser_pressure_inhg(tg)
    pd.DataFrame({
        "intake_c": tg.numpy(), "pressure_inhg": p.numpy(),
        "penalty_pct": thermo.pressure_penalty_percent(p).numpy(),
    }).to_csv(OUT / "rankine_curve.csv", index=False)
    print("EIA/NRC exports")


def export_gno() -> None:
    """Re-run Experiment 3B's GNO protocol exactly (seed, split, epochs, best-val) and save the holdout series."""
    df_dv, _ = build_illinois_cascade_dataset(
        start_date="2021-10-01", end_date="2025-04-01", service="dv", include_downstream_cascade=True,
        include_meteorology=True, max_interp_gap=4, min_column_coverage=0.65,
    )
    sp = chronological_split_with_gap(len(df_dv), train_frac=0.65, val_frac=0.10, gap=7)
    g_tr, g_va, g_te = (prepare_graph_tensors(df_dv.iloc[s]) for s in (sp.train, sp.val, sp.test))

    def run(g, model):
        return model(g["t_kankakee"], g["q_kankakee_m3s"], g["t_desplaines"], g["q_desplaines_m3s"],
                     g["q_marseilles_m3s"], g["t_eq"], g["k_s"], g["doy_sin"], g["doy_cos"], dt_hours=24.0)

    def loss_fn(out, g, skip):
        return (F.mse_loss(out["DesPlaines_Channahon_Temp_C"][skip:], g["target_channahon"][skip:])
                + F.mse_loss(out["Seneca_Temp_C"][skip:], g["target_seneca"][skip:])
                + F.mse_loss(out["StarvedRock_Temp_C"][skip:], g["target_starved"][skip:]))

    _set_seed(42)
    gno = RiverThermalGNO(hidden_dim=24)
    opt = torch.optim.AdamW(gno.parameters(), lr=8e-3, weight_decay=2e-4)
    best, best_state = float("inf"), None
    for ep in range(140):
        gno.train()
        opt.zero_grad()
        loss = loss_fn(run(g_tr, gno), g_tr, 5)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gno.parameters(), 1.5)
        opt.step()
        if (ep + 1) % 10 == 0:
            gno.eval()
            with torch.no_grad():
                vl = float(loss_fn(run(g_va, gno), g_va, 3).item())
            if vl < best:
                best, best_state = vl, {k: v.detach().clone() for k, v in gno.state_dict().items()}
    gno.load_state_dict(best_state)
    gno.eval()
    with torch.no_grad():
        out = run(g_te, gno)

    test_df = df_dv.iloc[sp.test]
    pd.DataFrame({
        "date": test_df.index,
        "upstream_mix_c": test_df["Confluence_Mix_Temp_C"].to_numpy(),
        "obs_channahon_c": g_te["target_channahon"].numpy(),
        "pred_channahon_c": out["DesPlaines_Channahon_Temp_C"].numpy(),
        "obs_seneca_c": g_te["target_seneca"].numpy(),
        "pred_seneca_c": out["Seneca_Temp_C"].numpy(),
        "obs_starved_rock_c": g_te["target_starved"].numpy(),
        "pred_starved_rock_c": out["StarvedRock_Temp_C"].numpy(),
    }).to_csv(OUT / "gno_holdout_timeseries.csv", index=False)
    metrics = {
        "channahon": evaluate_1d_metrics(out["DesPlaines_Channahon_Temp_C"], g_te["target_channahon"]),
        "seneca": evaluate_1d_metrics(out["Seneca_Temp_C"], g_te["target_seneca"]),
        "starved_rock": evaluate_1d_metrics(out["StarvedRock_Temp_C"], g_te["target_starved"]),
    }
    (OUT / "gno_holdout_metrics.json").write_text(json.dumps(metrics, indent=2))
    print("GNO rerun metrics:", {k: round(v["rmse_c"], 3) for k, v in metrics.items()})


if __name__ == "__main__":
    export_sites()
    export_eia()
    export_gno()
