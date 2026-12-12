from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from thermal.river_models import CFS_TO_M3_S, evaluate_1d_metrics
from thermal.thermodynamics import (
    CP_WATER_J_KG_K,
    RHO_WATER_KG_M3,
    EdingerSurfaceHeatExchange,
    RankineCondenserModel,
)


@dataclass(frozen=True)
class RiverEdgeSpec:
    src: str
    dst: str
    length_km: float
    q_ref_m3s: float
    plant_name: Optional[str] = None
    plant_rated_mw: float = 0.0
    plant_design_temp_c: float = 20.0
    plant_base_eff: float = 0.34


def build_upper_illinois_graph() -> Tuple[nx.DiGraph, List[RiverEdgeSpec]]:
    """
    Construct the real Upper Illinois River directed thermal network:
      1. DesPlaines (05537980) --[20 km]--> DesPlaines_Channahon (05539670)
      2. Confluence(Kankakee 05527500 + DesPlaines_Channahon) --[31 km, Dresden 1845 MWe]--> Seneca (05543010)
      3. Seneca --[32 km, LaSalle 2320 MWe blowdown]--> StarvedRock (05553700)
    """
    edges = [
        RiverEdgeSpec(
            src="DesPlaines",
            dst="DesPlaines_Channahon",
            length_km=20.0,
            q_ref_m3s=120.0,
            plant_name="Joliet_Urban_Thermal",
            plant_rated_mw=600.0,
            plant_design_temp_c=20.0,
            plant_base_eff=0.38,
        ),
        RiverEdgeSpec(
            src="Confluence",
            dst="Seneca",
            length_km=31.0,
            q_ref_m3s=260.0,
            plant_name="Dresden_Nuclear",
            plant_rated_mw=1845.0,
            plant_design_temp_c=20.0,
            plant_base_eff=0.33,
        ),
        RiverEdgeSpec(
            src="Seneca",
            dst="StarvedRock",
            length_km=32.0,
            q_ref_m3s=280.0,
            plant_name="LaSalle_Nuclear_Blowdown",
            plant_rated_mw=2320.0,
            plant_design_temp_c=20.0,
            plant_base_eff=0.34,
        ),
    ]
    g = nx.DiGraph()
    for e in edges:
        g.add_edge(e.src, e.dst, spec=e)
    return g, edges


class SharedEdgeThermalOperator(nn.Module):
    """
    Reach-length-parameterized Physics-Informed Graph Message Passing Operator.

    A SINGLE shared operator handles reaches of arbitrary length L_km, discharge Q,
    meteorology (T_eq, K_s), and coupled power-plant waste heat Q_reject_mwth:
      - Advective transport time scales explicitly with L_km / v(Q)
      - Surface cooling scales with Edinger K_s / (rho * cp * h(Q))
      - Plant heat injection couples Rankine condenser rejected heat * river discharge fraction
      - A bounded edge-attribute-conditioned neural message captures unresolved reach physics
        (impoundments/locks, lateral inflows, shading, groundwater exchange)
    """

    def __init__(self, hidden_dim: int = 32, max_edge_res_c_per_h: float = 0.5):
        super().__init__()
        self.max_edge_res_c_per_h = float(max_edge_res_c_per_h)
        # Global physical scaling parameters shared across ALL reaches in the river network!
        self.log_vel_km_per_h = nn.Parameter(torch.tensor(math.log(2.2)))
        self.raw_vel_exp = nn.Parameter(torch.tensor(0.35))
        self.log_depth_m = nn.Parameter(torch.tensor(math.log(3.0)))
        self.raw_depth_exp = nn.Parameter(torch.tensor(0.30))
        self.teq_offset = nn.Parameter(torch.tensor(0.0))

        # Edge-conditioned residual message network
        # Inputs: [(T - T_up)/5, (T - T_eq)/10, log(L_km/30), log(Q/250), (K_s-25)/15,
        #          q_plant_dt/5, doy_sin, doy_cos]
        self.msg_net = nn.Sequential(
            nn.Linear(8, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.msg_net[-1].weight)
        nn.init.zeros_(self.msg_net[-1].bias)

    def propagate_reach(
        self,
        t_upstream: torch.Tensor,
        q_m3s: torch.Tensor,
        t_eq: torch.Tensor,
        k_s: torch.Tensor,
        doy_sin: torch.Tensor,
        doy_cos: torch.Tensor,
        length_km: float,
        q_ref_m3s: float,
        q_plant_river_mwth: torch.Tensor,
        dt_hours: float = 24.0,
        t_init: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Propagate upstream temperature time series `(T,)` downstream across a reach of
        length `length_km` using continuous-time exponential integration.
        """
        T_len = t_upstream.shape[0]
        q_ratio = (q_m3s / float(q_ref_m3s)).clamp(min=0.05, max=20.0)
        vel_km_h = (F.softplus(self.log_vel_km_per_h) + 0.3) * torch.pow(
            q_ratio, torch.sigmoid(self.raw_vel_exp)
        )
        tau_h = (float(length_km) / vel_km_h).clamp(min=1.0, max=168.0)

        depth_m = (F.softplus(self.log_depth_m) + 0.5) * torch.pow(
            q_ratio, 0.5 * torch.sigmoid(self.raw_depth_exp)
        )
        k_cool_h = (k_s * 3600.0) / (RHO_WATER_KG_M3 * CP_WATER_J_KG_K * depth_m)
        k_adv_h = 1.0 / tau_h

        # Physical temperature increment from plant thermal discharge into the river
        q_w = q_plant_river_mwth * 1.0e6
        dt_plant = (q_w / (RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_m3s.clamp_min(10.0))).clamp(0.0, 12.0)

        total_rate = k_adv_h + k_cool_h
        t_inf = (k_adv_h * (t_upstream + dt_plant) + k_cool_h * (t_eq + self.teq_offset)) / total_rate

        n_sub = max(1, int(math.ceil(float(dt_hours) / 4.0)))
        h_sub = float(dt_hours) / n_sub
        dec = torch.exp(-total_rate * h_sub)
        phi1 = (1.0 - dec) / total_rate.clamp_min(1e-6)

        log_l = torch.full_like(t_upstream, math.log(max(length_km, 1.0) / 30.0))
        log_q = torch.log((q_m3s / 250.0).clamp(min=0.05, max=20.0))

        state = t_init.clone() if t_init is not None else t_inf[0].clone()
        out = []
        for i in range(T_len):
            for _ in range(n_sub):
                feat = torch.stack(
                    [
                        (state - t_upstream[i]) / 5.0,
                        (state - t_eq[i]) / 10.0,
                        log_l[i],
                        log_q[i],
                        (k_s[i] - 25.0) / 15.0,
                        dt_plant[i] / 5.0,
                        doy_sin[i],
                        doy_cos[i],
                    ],
                    dim=-1,
                )
                res_rate = self.max_edge_res_c_per_h * torch.tanh(self.msg_net(feat).squeeze(-1))
                state = t_inf[i] + (state - t_inf[i]) * dec[i] + phi1[i] * res_rate
            out.append(state)
        return torch.stack(out, dim=0)


class RiverThermalGNO(nn.Module):
    """
    Physics-Informed River-Network Graph Neural Operator (GNO) prototype for the
    Upper Illinois River cascade:
      Kankakee + DesPlaines -> Channahon -> [Dresden Plant] -> Seneca -> [LaSalle Blowdown] -> StarvedRock

    Demonstrates the full compositional roadmap:
      - Upstream predicted state becomes the downstream boundary condition
      - Power-plant nodes execute differentiable Rankine condenser thermodynamics
        (intake temp -> backpressure -> efficiency -> rejected waste heat -> downstream plume)
      - Shared reach-length-parameterized edge operator transfers cleanly across reaches
    """

    def __init__(self, hidden_dim: int = 32):
        super().__init__()
        self.graph, self.edges = build_upper_illinois_graph()
        self.edge_op = SharedEdgeThermalOperator(hidden_dim=hidden_dim)

        # Differentiable Rankine models for each coupled plant/thermal node
        self.plant_models: Dict[str, RankineCondenserModel] = {
            e.dst: RankineCondenserModel(
                design_temp=e.plant_design_temp_c,
                base_efficiency=e.plant_base_eff,
                trip_temp=40.0,
            )
            for e in self.edges
            if e.plant_rated_mw > 0
        }
        # Learnable river-discharge fraction per plant (e.g., closed cooling pond releases
        # a fraction of total waste heat as river blowdown/helper-cycle discharge;
        # once-through releases ~1.0). Initialized cleanly via sigmoid.
        self.plant_river_frac_logits = nn.ParameterDict(
            {
                "DesPlaines_Channahon": nn.Parameter(torch.tensor(0.0)),  # ~50% of 600 MW urban/industrial
                "Seneca": nn.Parameter(torch.tensor(-0.4)),               # ~40% of Dresden helper-cycle waste heat
                "StarvedRock": nn.Parameter(torch.tensor(-2.2)),          # ~10% LaSalle cooling lake blowdown
            }
        )

    def plant_river_fractions(self) -> Dict[str, float]:
        return {k: float(torch.sigmoid(v).item()) for k, v in self.plant_river_frac_logits.items()}

    def forward(
        self,
        t_kankakee: torch.Tensor,
        q_kankakee_m3s: torch.Tensor,
        t_desplaines: torch.Tensor,
        q_desplaines_m3s: torch.Tensor,
        q_marseilles_m3s: torch.Tensor,
        t_eq: torch.Tensor,
        k_s: torch.Tensor,
        doy_sin: torch.Tensor,
        doy_cos: torch.Tensor,
        dt_hours: float = 24.0,
        fixed_thermal_input: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Execute topological upstream-to-downstream physics-informed message passing
        across the entire 3-reach Upper Illinois River graph.
        """
        # 1. Reach 1: Des Plaines Joliet -> Channahon (20 km)
        e1 = self.edges[0]
        disp1 = self.plant_models[e1.dst].dispatch_and_heat_rejection(
            t_desplaines, target_mw=e1.plant_rated_mw, fixed_thermal_input=fixed_thermal_input
        )
        q_riv_1 = disp1["rejected_heat_mwth"] * torch.sigmoid(self.plant_river_frac_logits[e1.dst])
        t_channahon = self.edge_op.propagate_reach(
            t_upstream=t_desplaines,
            q_m3s=q_desplaines_m3s,
            t_eq=t_eq,
            k_s=k_s,
            doy_sin=doy_sin,
            doy_cos=doy_cos,
            length_km=e1.length_km,
            q_ref_m3s=e1.q_ref_m3s,
            q_plant_river_mwth=q_riv_1,
            dt_hours=dt_hours,
        )

        # 2. Exact Mass-Weighted Confluence Mixing (Kankakee + predicted Channahon!)
        q_conf = (q_kankakee_m3s + q_desplaines_m3s).clamp_min(10.0)
        t_confluence = (q_kankakee_m3s * t_kankakee + q_desplaines_m3s * t_channahon) / q_conf

        # 3. Plant Node: Dresden Nuclear Station (coupled Rankine thermodynamics) -> Reach 2 (31 km) -> Seneca
        e2 = self.edges[1]
        dresden_disp = self.plant_models[e2.dst].dispatch_and_heat_rejection(
            t_confluence, target_mw=e2.plant_rated_mw, fixed_thermal_input=fixed_thermal_input
        )
        q_riv_2 = dresden_disp["rejected_heat_mwth"] * torch.sigmoid(self.plant_river_frac_logits[e2.dst])
        t_seneca = self.edge_op.propagate_reach(
            t_upstream=t_confluence,
            q_m3s=q_marseilles_m3s,
            t_eq=t_eq,
            k_s=k_s,
            doy_sin=doy_sin,
            doy_cos=doy_cos,
            length_km=e2.length_km,
            q_ref_m3s=e2.q_ref_m3s,
            q_plant_river_mwth=q_riv_2,
            dt_hours=dt_hours,
        )

        # 4. Reach 3: Seneca (predicted!) -> LaSalle Blowdown -> Starved Rock (32 km)
        e3 = self.edges[2]
        lasalle_disp = self.plant_models[e3.dst].dispatch_and_heat_rejection(
            t_seneca, target_mw=e3.plant_rated_mw, fixed_thermal_input=fixed_thermal_input
        )
        q_riv_3 = lasalle_disp["rejected_heat_mwth"] * torch.sigmoid(self.plant_river_frac_logits[e3.dst])
        t_starved = self.edge_op.propagate_reach(
            t_upstream=t_seneca,
            q_m3s=q_marseilles_m3s,
            t_eq=t_eq,
            k_s=k_s,
            doy_sin=doy_sin,
            doy_cos=doy_cos,
            length_km=e3.length_km,
            q_ref_m3s=e3.q_ref_m3s,
            q_plant_river_mwth=q_riv_3,
            dt_hours=dt_hours,
        )

        return {
            "DesPlaines_Channahon_Temp_C": t_channahon,
            "Confluence_Temp_C": t_confluence,
            "Seneca_Temp_C": t_seneca,
            "StarvedRock_Temp_C": t_starved,
            "dresden_pressure_inhg": dresden_disp["condenser_pressure_inhg"],
            "dresden_efficiency": dresden_disp["efficiency"],
            "dresden_derate_mw": dresden_disp["derate_mw"],
            "dresden_penalty_pct": dresden_disp["output_penalty_pct"],
            "dresden_rejected_mwth": dresden_disp["rejected_heat_mwth"],
            "lasalle_efficiency": lasalle_disp["efficiency"],
            "lasalle_derate_mw": lasalle_disp["derate_mw"],
        }


def prepare_graph_tensors(df: pd.DataFrame) -> Dict[str, torch.Tensor]:
    """Build boundary, meteorology, and multi-node target tensors for RiverThermalGNO."""
    doy = df.index.dayofyear.to_numpy(dtype=np.float32)
    angle = 2.0 * np.pi * doy / 365.25
    return {
        "t_kankakee": torch.tensor(df["Kankakee_Temp_C"].to_numpy(dtype=np.float32)),
        "q_kankakee_m3s": torch.tensor(
            np.clip(df["Kankakee_Discharge_cfs"].to_numpy(dtype=np.float32), 1.0, None) * CFS_TO_M3_S
        ),
        "t_desplaines": torch.tensor(df["DesPlaines_Temp_C"].to_numpy(dtype=np.float32)),
        "q_desplaines_m3s": torch.tensor(
            np.clip(df["DesPlaines_Discharge_cfs"].to_numpy(dtype=np.float32), 1.0, None) * CFS_TO_M3_S
        ),
        "q_marseilles_m3s": torch.tensor(
            np.clip(df["Marseilles_Discharge_cfs"].to_numpy(dtype=np.float32), 10.0, None) * CFS_TO_M3_S
        ),
        "t_eq": torch.tensor(df["T_eq_C"].to_numpy(dtype=np.float32)),
        "k_s": torch.tensor(df["K_s_W_m2_K"].to_numpy(dtype=np.float32)),
        "air_temp_c": torch.tensor(df["AirTemp_C"].to_numpy(dtype=np.float32)),
        "rh_pct": torch.tensor(df["RH_pct"].to_numpy(dtype=np.float32)),
        "wind_ms": torch.tensor(df["Wind_ms"].to_numpy(dtype=np.float32)),
        "sw_wm2": torch.tensor(df["Shortwave_Wm2"].to_numpy(dtype=np.float32)),
        "doy_sin": torch.tensor(np.sin(angle).astype(np.float32)),
        "doy_cos": torch.tensor(np.cos(angle).astype(np.float32)),
        "target_channahon": torch.tensor(df["DesPlaines_Channahon_Temp_C"].to_numpy(dtype=np.float32)),
        "target_seneca": torch.tensor(df["Seneca_Temp_C"].to_numpy(dtype=np.float32)),
        "target_starved": torch.tensor(df["StarvedRock_Temp_C"].to_numpy(dtype=np.float32)),
    }


@torch.no_grad()
def run_heatwave_cascade_scenarios(
    model: RiverThermalGNO,
    graph_tensors: Dict[str, torch.Tensor],
    dt_hours: float = 24.0,
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate coupled river-network thermal response and power-plant efficiency /
    derating under counterfactual warming + drought scenarios.
    """
    model.eval()
    scenarios = [
        ("baseline_observed", 0.0, 1.00),
        ("moderate_heatwave_+2C_-20pctQ", 2.0, 0.80),
        ("severe_heatwave_+4C_-40pctQ", 4.0, 0.60),
        ("extreme_compound_+6C_-50pctQ", 6.0, 0.50),
    ]
    results: Dict[str, Dict[str, float]] = {}
    for name, delta_air_c, flow_mult in scenarios:
        air_s = graph_tensors["air_temp_c"] + delta_air_c
        surf = EdingerSurfaceHeatExchange.compute(
            air_temp_c=air_s,
            rh_pct=graph_tensors["rh_pct"],
            wind_speed_ms=graph_tensors["wind_ms"],
            shortwave_wm2=graph_tensors["sw_wm2"],
        )
        # Upstream tributaries warm ~0.75 * delta_air_c (standard stream thermal sensitivity)
        t_k_s = graph_tensors["t_kankakee"] + 0.75 * delta_air_c
        t_d_s = graph_tensors["t_desplaines"] + 0.75 * delta_air_c

        out = model(
            t_kankakee=t_k_s,
            q_kankakee_m3s=graph_tensors["q_kankakee_m3s"] * flow_mult,
            t_desplaines=t_d_s,
            q_desplaines_m3s=graph_tensors["q_desplaines_m3s"] * flow_mult,
            q_marseilles_m3s=graph_tensors["q_marseilles_m3s"] * flow_mult,
            t_eq=surf.equilibrium_temp_c,
            k_s=surf.exchange_coeff_w_m2_k,
            doy_sin=graph_tensors["doy_sin"],
            doy_cos=graph_tensors["doy_cos"],
            dt_hours=dt_hours,
        )
        sen = out["Seneca_Temp_C"]
        stv = out["StarvedRock_Temp_C"]
        results[name] = {
            "seneca_max_c": float(sen.max().item()),
            "seneca_p95_c": float(torch.quantile(sen, 0.95).item()),
            "starved_rock_max_c": float(stv.max().item()),
            "seneca_days_over_32c": float((sen >= 32.0).sum().item()),
            "seneca_days_over_35c": float((sen >= 35.0).sum().item()),
            "dresden_peak_pressure_inhg": float(out["dresden_pressure_inhg"].max().item()),
            "dresden_peak_penalty_pct": float(out["dresden_penalty_pct"].max().item()),
            "dresden_peak_derate_mw": float(out["dresden_derate_mw"].max().item()),
            "dresden_mean_summer_derate_mw": float(
                out["dresden_derate_mw"][sen >= 20.0].mean().item()
                if (sen >= 20.0).any()
                else 0.0
            ),
        }
    return results
