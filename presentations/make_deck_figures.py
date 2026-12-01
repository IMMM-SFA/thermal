"""Draw the deck's maps and story figures from presentations/data (run in an env with contextily + geopandas).

Inputs come from presentations/extract_deck_data.py (thermal env), the cached Landsat
patches in artifacts/satellite_cache_v2/, and artifacts/benchmarks/. Basemap tiles are
fetched live by contextily (Esri World Shaded Relief, Esri World Imagery).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import contextily as cx
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "presentations" / "data"
FIG = ROOT / "presentations" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Validated categorical order (dataviz validate_palette.js: all six checks pass, light mode)
BLUE, CORAL, PURPLE, GREEN = "#1C82B0", "#E25D3C", "#8A63C2", "#4E9A5F"
INK, INK2, MUTED, GRID = "#1F2328", "#4A4F57", "#8C9096", "#E6E7E9"
DPI = 220

_FONT_DIR = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts")
for _f in ("Calibri.ttf", "Calibrib.ttf", "Calibrii.ttf"):
    if (_FONT_DIR / _f).exists():
        fm.fontManager.addfont(str(_FONT_DIR / _f))
plt.rcParams.update({
    "font.family": ["Calibri", "DejaVu Sans"],
    "font.size": 13,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "axes.edgecolor": "#B8BBBF",
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
    "axes.grid": False,
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
SITES = json.loads((DATA / "sites.json").read_text())
HALO = [pe.withStroke(linewidth=3.2, foreground="white")]


def _clean_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def _xy(lon, lat):
    return TO_3857.transform(lon, lat)


TO_4326 = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)


def _scalebar(ax, km, label=None, fx=0.04, fy=0.05):
    """Draw a true-length scale bar at an axes-fraction anchor (Web Mercator stretches by 1/cos(lat))."""
    (xa, xb), (ya, yb) = ax.get_xlim(), ax.get_ylim()
    x0, y0 = xa + fx * (xb - xa), ya + fy * (yb - ya)
    lat0 = TO_4326.transform(x0, y0)[1]
    length = km * 1000.0 / np.cos(np.radians(lat0))
    ax.plot([x0, x0 + length], [y0, y0], color=INK, lw=3, solid_capstyle="butt", zorder=8)
    ax.text(x0 + length / 2, y0 + length * 0.06, label or f"{km:g} km", ha="center", va="bottom",
            fontsize=11, color=INK, path_effects=HALO, zorder=8)


# ---------------------------------------------------------------------------
# Map 1: the Upper Illinois River test bed
# ---------------------------------------------------------------------------
def map_illinois_system():
    g = SITES["gauges"]
    lakes = SITES["lakes"]
    conus = pd.read_csv(DATA / "conus_cooling_ponds.csv")
    eia_xy = {
        "Braidwood": conus.loc[conus.plant_name_eia.str.startswith("Braidwood"), ["longitude", "latitude"]].values,
        "LaSalle": conus.loc[conus.plant_name_eia.str.startswith("LaSalle"), ["longitude", "latitude"]].values,
    }

    lon_min, lon_max, lat_min, lat_max = -89.08, -87.98, 41.13, 41.60
    fig, ax = plt.subplots(figsize=(8.6, 4.75))
    x0, y0 = _xy(lon_min, lat_min)
    x1, y1 = _xy(lon_max, lat_max)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    cx.add_basemap(ax, source=cx.providers.Esri.WorldShadedRelief, zoom=11, attribution=False)

    # Temperature gauges used by the models (Marseilles = flow only; Henry lies off-map, unused by the GNO)
    gauge_labels = {
        "DesPlaines": ("Des Plaines\n@ Joliet", (8, 6), "left"),
        "DesPlaines_Channahon": ("Channahon", (9, 2), "left"),
        "Kankakee": ("Kankakee R.", (8, -4), "left"),
        "Seneca": ("Seneca", (0, -12), "center"),
        "Marseilles": ("Marseilles\n(flow only)", (0, -12), "center"),
        "StarvedRock": ("Starved Rock", (0, 11), "center"),
    }
    for key, (label, off, ha) in gauge_labels.items():
        x, y = _xy(g[key]["lon"], g[key]["lat"])
        flow_only = key == "Marseilles"
        ax.scatter(x, y, marker="^", s=120, color="white" if flow_only else BLUE, edgecolor=BLUE,
                   linewidth=1.8, zorder=6)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", ha=ha,
                    va="bottom" if off[1] > 0 else "top", fontsize=11, color=INK, path_effects=HALO, zorder=7)

    # Nuclear stations (EIA-860 plant coordinates where present; Dresden from the lake registry)
    plants = {
        "Dresden": ((lakes["Dresden"]["lon"], lakes["Dresden"]["lat"]), "Dresden · 1,845 MWe\nriver + cooling lake", (-12, 10), "right"),
        "Braidwood": (tuple(eia_xy["Braidwood"][0]), "Braidwood · 2,330 MWe\nclosed cooling lake", (10, -6), "left"),
        "LaSalle": (tuple(eia_xy["LaSalle"][0]), "LaSalle · 2,238 MWe\nclosed cooling lake", (10, -6), "left"),
    }
    for name, ((lon, lat), label, off, ha) in plants.items():
        x, y = _xy(lon, lat)
        ax.scatter(x, y, s=210, color=CORAL, edgecolor="white", linewidth=2, zorder=6)
        ax.annotate(label, (x, y), xytext=off, textcoords="offset points", ha=ha,
                    va="bottom" if off[1] > 0 else "top", fontsize=11, color=INK, fontweight="bold",
                    path_effects=HALO, zorder=7)

    # Reach labels along the main stem
    reaches = [
        ((-88.05, 41.47), "Reach 1 · 20 km"),
        ((-88.57, 41.445), "Reach 2 · 31 km"),
        ((-88.85, 41.41), "Reach 3 · 32 km"),
    ]
    for (lon, lat), txt in reaches:
        x, y = _xy(lon, lat)
        ax.text(x, y, txt, fontsize=11, color=BLUE, fontweight="bold", ha="center", va="center",
                path_effects=HALO, zorder=7)
    xa, ya = _xy(-88.98, 41.43)
    xb, yb = _xy(-89.06, 41.43)
    ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2), zorder=7)
    ax.text((xa + xb) / 2, ya + 1200, "river flow", ha="center", fontsize=10.5, color=INK2, path_effects=HALO)

    _scalebar(ax, 10, fx=0.80, fy=0.05)
    handles = [
        Line2D([], [], marker="o", ls="", ms=11, color=CORAL, mec="white", label="Nuclear station"),
        Line2D([], [], marker="^", ls="", ms=10, color=BLUE, label="USGS temperature gauge"),
        Line2D([], [], marker="^", ls="", ms=10, mfc="white", mec=BLUE, mew=1.6, label="USGS flow-only gauge"),
    ]
    leg = ax.legend(handles=handles, loc="upper left", fontsize=11, frameon=True, framealpha=0.92,
                    facecolor="white", edgecolor="none", borderpad=0.6)
    leg.set_zorder(9)
    ax.text(0.995, 0.005, "Basemap: Esri World Shaded Relief", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color=MUTED)
    ax.set_axis_off()
    fig.savefig(FIG / "map_illinois_system.png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("map_illinois_system.png")


# ---------------------------------------------------------------------------
# Map 2: Landsat water temperature over satellite imagery (Braidwood, summer vs winter)
# ---------------------------------------------------------------------------
def _landsat_patch(lake, date):
    meta = SITES["lakes"][lake]
    path = next(Path(ROOT / "artifacts/satellite_cache_v2").glob(f"*_{date.replace('-', '')}_02_T1_{meta['cache_hash']}_v2.npz"))
    d = np.load(path)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{meta['epsg']}", always_xy=True)
    utm_to_merc = Transformer.from_crs(f"EPSG:{meta['epsg']}", "EPSG:3857", always_xy=True)
    cx_utm, cy_utm = to_utm.transform(meta["lon"], meta["lat"])
    n, res = meta["patch_size"], meta["resolution_m"]
    edges = (np.arange(n + 1) - n / 2) * res
    ex, ey = np.meshgrid(cx_utm + edges, cy_utm - edges)  # row 0 is north
    mx, my = utm_to_merc.transform(ex, ey)
    temp = np.where(d["water_mask"] & d["clear_mask"], d["temp_c"], np.nan)
    return mx, my, temp


def map_braidwood_landsat():
    scenes = [("2020-07-05", "5 July 2020 · summer"), ("2019-02-09", "9 Feb 2019 · winter")]
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.4))
    for ax, (date, label) in zip(axes, scenes):
        mx, my, temp = _landsat_patch("Braidwood", date)
        ax.set_xlim(mx.min() - 900.0, mx.max() + 900.0)
        ax.set_ylim(my.min() - 250.0, my.max() + 250.0)
        cx.add_basemap(ax, source=cx.providers.Esri.WorldImagery, zoom=14, attribution=False)
        vmin, vmax = np.nanpercentile(temp, [2, 98])
        mesh = ax.pcolormesh(mx, my, temp, cmap="YlOrRd", vmin=vmin, vmax=vmax, shading="flat", alpha=0.95, zorder=3)
        ax.plot([mx[0, 0], mx[0, -1], mx[-1, -1], mx[-1, 0], mx[0, 0]],
                [my[0, 0], my[0, -1], my[-1, -1], my[-1, 0], my[0, 0]], color="white", lw=1.2, ls="--", zorder=4)
        ax.set_title(f"{label}   ·   lake median {np.nanmedian(temp):.1f} °C", fontsize=13.5, color=INK, loc="left")
        cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("Water surface temperature (°C)", fontsize=11.5, color=INK2)
        cb.outline.set_visible(False)
        ax.set_axis_off()
    _scalebar(axes[0], 0.5, "500 m", fx=0.04, fy=0.04)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(FIG / "map_braidwood_landsat.png", dpi=DPI, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print("map_braidwood_landsat.png")


def hero_braidwood():
    """Cover image: the summer plume at Braidwood over satellite imagery."""
    mx, my, temp = _landsat_patch("Braidwood", "2020-07-05")
    fig, ax = plt.subplots(figsize=(6.6, 5.0))
    cxm, cym = mx.mean(), my.mean()
    half_w, half_h = 2300.0, 2300.0 * 5.0 / 6.6
    ax.set_xlim(cxm - half_w, cxm + half_w)
    ax.set_ylim(cym - half_h, cym + half_h)
    cx.add_basemap(ax, source=cx.providers.Esri.WorldImagery, zoom=14, attribution=False)
    vmin, vmax = np.nanpercentile(temp, [2, 98])
    mesh = ax.pcolormesh(mx, my, temp, cmap="YlOrRd", vmin=vmin, vmax=vmax, shading="flat", alpha=0.95, zorder=3)
    cax = ax.inset_axes([0.05, 0.07, 0.36, 0.035])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors="white", labelsize=10.5)
    cax.set_title("Lake surface °C · Landsat · 5 Jul 2020", fontsize=10.5, color="white", loc="left", pad=4)
    ax.text(0.98, 0.02, "Braidwood cooling lake, Illinois · imagery Esri, Maxar", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=9, color="white", alpha=0.9)
    ax.set_axis_off()
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(FIG / "hero_braidwood.png", dpi=DPI)
    plt.close(fig)
    print("hero_braidwood.png")


# ---------------------------------------------------------------------------
# Map 3: the national cooling-pond fleet (EIA-860)
# ---------------------------------------------------------------------------
def map_conus_fleet():
    c = pd.read_csv(DATA / "conus_cooling_ponds.csv")
    c = c[c.longitude.between(-126, -66) & c.latitude.between(24, 50)]
    fig, ax = plt.subplots(figsize=(8.4, 4.9))
    x0, y0 = _xy(-125.5, 23.8)
    x1, y1 = _xy(-66.0, 49.8)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    cx.add_basemap(ax, source=cx.providers.Esri.WorldShadedRelief, zoom=5, attribution=False)

    def size(mw):
        return np.clip(np.nan_to_num(mw, nan=200.0) / 9.0, 18, 420)

    for ct, color, label in (("RC", BLUE, "Recirculating cooling pond"), ("OC", PURPLE, "Once-through, with pond")):
        s = c[c.cooling_type_1 == ct]
        x, y = _xy(s.longitude.values, s.latitude.values)
        ax.scatter(x, y, s=size(s.plant_summer_capacity_mw.values), color=color, alpha=0.78,
                   edgecolor="white", linewidth=0.8, zorder=5, label=f"{label} (n={len(s)})")

    # Ring the Illinois study region
    xi, yi = _xy(-88.45, 41.0)
    ax.scatter(xi, yi, s=2600, facecolor="none", edgecolor=CORAL, linewidth=2.4, zorder=6)
    ax.annotate("Illinois study plants", (xi, yi), xytext=(24, 52), textcoords="offset points", fontsize=12,
                fontweight="bold", color=CORAL, path_effects=HALO,
                arrowprops=dict(arrowstyle="-", color=CORAL, lw=1.6, shrinkA=2, shrinkB=26), zorder=7)

    leg1 = ax.legend(loc="lower left", fontsize=11, frameon=True, framealpha=0.92, facecolor="white",
                     edgecolor="none", markerscale=0.6, title="EIA-860 active plants", title_fontsize=11)
    ax.add_artist(leg1)
    size_handles = [plt.scatter([], [], s=size(mw), color=MUTED, alpha=0.6, edgecolor="white") for mw in (500, 1500, 3000)]
    ax.legend(size_handles, ["500 MW", "1,500 MW", "3,000 MW"], loc="lower right", fontsize=10.5, frameon=True,
              framealpha=0.92, facecolor="white", edgecolor="none", title="Summer capacity", title_fontsize=10.5,
              labelspacing=1.2, borderpad=0.9)
    ax.text(0.995, 0.995, "Basemap: Esri World Shaded Relief", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED)
    ax.set_axis_off()
    fig.savefig(FIG / "map_conus_fleet.png", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("map_conus_fleet.png")


# ---------------------------------------------------------------------------
# Real plant output vs. the first-principles condenser model (EIA-923 + NRC)
# ---------------------------------------------------------------------------
def rankine_real_vs_model():
    ops = pd.read_csv(DATA / "il_nuclear_ops_monthly.csv")
    curve = pd.read_csv(DATA / "rankine_curve.csv")
    fig, ax = plt.subplots(figsize=(7.0, 3.95))
    specs = [("Braidwood", BLUE, "o"), ("LaSalle", PURPLE, "s"), ("Dresden", GREEN, "^"), ("Clinton", MUTED, "D")]
    for name, color, marker in specs:
        sub = ops[(ops.lake_name == name) & (ops.nrc_power_pct >= 98.0)].dropna(subset=["eia_intake_avg_c", "mw_normalized_100pct"])
        cold = sub.loc[sub.eia_intake_avg_c <= 14.0, "mw_normalized_100pct"].median()
        loss = 100.0 * (cold - sub.mw_normalized_100pct) / cold
        r = np.corrcoef(sub.eia_intake_avg_c, sub.mw_normalized_100pct)[0, 1]
        summer = loss[sub.eia_intake_avg_c >= 25.0].mean()
        print(f"  {name}: n={len(sub)} r={r:.3f} summer loss={summer:.2f}%")
        label = f"{name} ({len(sub)} mo.)" + (" · helper tower" if name == "Clinton" else "")
        ax.scatter(sub.eia_intake_avg_c, loss, s=34 if name != "Clinton" else 26, marker=marker,
                   color=color, alpha=0.8 if name != "Clinton" else 0.55, edgecolor="white", linewidth=0.6,
                   label=label, zorder=3)
    ax.plot(curve.intake_c, curve.penalty_pct, color=CORAL, lw=3, zorder=4, label="Condenser model")
    ax.axvspan(25, 34, color=CORAL, alpha=0.07, zorder=1)
    ax.text(29.5, -0.75, "summer months", ha="center", fontsize=11.5, color=CORAL)
    ax.axhline(0, color="#B8BBBF", lw=0.9, zorder=2)
    ax.set_xlim(0, 34)
    ax.set_ylim(-1.2, 6.2)
    ax.set_xlabel("Cooling-water intake temperature, monthly mean (°C)")
    ax.set_ylabel("Output lost vs. cold months (%)")
    _clean_axes(ax)
    ax.legend(loc="upper left", fontsize=10.5, ncol=2, columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(FIG / "rankine_real_vs_model.png", dpi=DPI)
    plt.close(fig)
    print("rankine_real_vs_model.png")


# ---------------------------------------------------------------------------
# Why unforced satellite forecasting fails: pond memory vs. Landsat revisit
# ---------------------------------------------------------------------------
def pond_memory_vs_revisit():
    t = np.linspace(0, 20, 400)
    lo, hi = np.exp(-t / 4.0), np.exp(-t / 6.0)
    fig, ax = plt.subplots(figsize=(6.9, 4.05))
    ax.fill_between(t, 100 * lo, 100 * hi, color=CORAL, alpha=0.22, lw=0)
    ax.plot(t, 100 * np.exp(-t / 5.0), color=CORAL, lw=2.6)
    ax.annotate("share of today's\ntemperature anomaly\nthe lake still remembers\n(shaded: τ = 4–6 days)", xy=(3.2, 100 * np.exp(-3.2 / 5.0)),
                xytext=(9.4, 66), fontsize=12, color=CORAL, va="center",
                arrowprops=dict(arrowstyle="-", color=CORAL, lw=1.3))
    for day, lab in ((8, "next possible\nLandsat pass"), (16, "same satellite\nreturns")):
        ax.axvline(day, color=BLUE, lw=2, ls="--")
        ax.text(day + 0.25, 97, lab, color=BLUE, fontsize=11.5, va="top")
        ax.text(day + 0.25, 100 * np.exp(-day / 5.0) + 6, f"{100*np.exp(-day/4):.0f}–{100*np.exp(-day/6):.0f}% left",
                fontsize=12, color=INK, fontweight="bold")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 102)
    ax.set_xticks([0, 4, 8, 12, 16, 20])
    ax.set_xlabel("Days after a satellite image")
    ax.set_ylabel("Memory of initial state (%)")
    _clean_axes(ax)
    fig.tight_layout()
    fig.savefig(FIG / "pond_memory_vs_revisit.png", dpi=DPI)
    plt.close(fig)
    print("pond_memory_vs_revisit.png")


# ---------------------------------------------------------------------------
# River network model on the held-out 2024-25 period (rerun of Exp 3B protocol)
# ---------------------------------------------------------------------------
def gno_seneca_holdout():
    ts = pd.read_csv(DATA / "gno_holdout_timeseries.csv", parse_dates=["date"])
    met = json.loads((DATA / "gno_holdout_metrics.json").read_text())
    rmse_mix = float(np.sqrt(np.mean((ts.upstream_mix_c - ts.obs_seneca_c) ** 2)))
    print(f"  upstream-mix (no plant) RMSE at Seneca: {rmse_mix:.2f} C")
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 3.95), sharex=True)
    rows = [
        (axes[0], "obs_seneca_c", "pred_seneca_c", f"Seneca · below Dresden · error {met['seneca']['rmse_c']:.2f} °C", True),
        (axes[1], "obs_starved_rock_c", "pred_starved_rock_c",
         f"Starved Rock · 83 km downstream, below LaSalle · error {met['starved_rock']['rmse_c']:.2f} °C", False),
    ]
    for ax, obs, pred, title, show_mix in rows:
        if show_mix:
            ax.plot(ts.date, ts.upstream_mix_c, color=MUTED, lw=1.4, ls=":", label=f"Upstream only, no plant heat ({rmse_mix:.2f} °C)")
        ax.plot(ts.date, ts[obs], color=INK, lw=2.0, label="Measured (USGS)")
        ax.plot(ts.date, ts[pred], color=CORAL, lw=2.0, ls="--", label="River-network model")
        ax.set_title(title, loc="left", fontsize=12.5, color=INK)
        ax.set_ylabel("°C")
        ax.set_ylim(-2, 33)
        _clean_axes(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 0]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center", ncol=3, fontsize=10.5,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.8, columnspacing=1.2)
    axes[1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.93))
    fig.savefig(FIG / "gno_holdout.png", dpi=DPI)
    plt.close(fig)
    print("gno_holdout.png")


# ---------------------------------------------------------------------------
# The two governing equations, typeset
# ---------------------------------------------------------------------------
def equations():
    eqs = {
        "eq_pond_energy.png": (
            r"$\rho\, c_p\, h\;\dfrac{dT}{dt} \;=\; -\,K_s\,(T - T_e) \;+\; \dfrac{Q_{\mathrm{reject}}}{A}$",
            r"$\tau \;=\; \dfrac{\rho\, c_p\, h}{K_s}\;\approx\;4\!-\!6\ \mathrm{days}$",
        ),
        "eq_rankine.png": (
            r"$P_{\mathrm{cond}} \;=\; e_s\!\left(T_{\mathrm{in}} + \Delta T_{\mathrm{cond}} + \mathrm{TTD}\right)$",
            r"$\mathrm{loss} \;=\; c_1\,\Delta P + c_2\,\Delta P^{2},\quad \Delta P = \max(P_{\mathrm{cond}} - P_{\mathrm{design}},\,0)$",
        ),
    }
    plt.rcParams["mathtext.fontset"] = "cm"
    for fname, (line1, line2) in eqs.items():
        fig = plt.figure(figsize=(5.8, 1.55))
        fig.text(0.5, 0.70, line1, ha="center", va="center", fontsize=21, color=INK)
        fig.text(0.5, 0.20, line2, ha="center", va="center", fontsize=15.5, color=INK2)
        fig.savefig(FIG / fname, dpi=DPI, transparent=False)
        plt.close(fig)
        print(fname)
    plt.rcParams["mathtext.fontset"] = "dejavusans"


# ---------------------------------------------------------------------------
# Exp 1 example pond: truth vs FNO2d vs GeoThermalOperator (exact benchmark models, held-out pond)
# ---------------------------------------------------------------------------
def exp1_pond_example():
    d = np.load(DATA / "exp1_example_pond.npz")
    w64, w8 = d["water_64"] > 0.5, d["water_8"] > 0.5
    panels = [
        (np.where(w64, d["truth_64"], np.nan), w64, "Physics solver (truth)", "45 m grid"),
        (np.where(w64, d["FNO2d_Repaired_64"], np.nan), w64, "FNO2d", "45 m grid"),
        (np.where(w64, d["GeoThermalOp_MultiRes_PINO_64"], np.nan), w64, "GeoThermalOperator", "45 m grid"),
        (np.where(w8, d["GeoThermalOp_MultiRes_PINO_8"], np.nan), w8, "GeoThermalOperator", "360 m grid, never trained on"),
    ]
    vmin, vmax = np.nanpercentile(panels[0][0], [1, 99])
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.0))
    for i, (ax, (arr, wm, title, sub)) in enumerate(zip(axes.flat, panels)):
        ax.imshow(np.where(wm, np.nan, 1.0), cmap="Greys", vmin=0, vmax=4, interpolation="nearest")
        im = ax.imshow(arr, cmap="YlOrRd", vmin=vmin, vmax=vmax, interpolation="nearest")
        ax.set_title(title, fontsize=13, color=CORAL if "Geo" in title else INK, fontweight="bold", pad=16)
        ax.text(0.5, 1.015, sub, transform=ax.transAxes, ha="center", va="bottom", fontsize=11, color=INK2)
        ax.set_axis_off()
        if i == 0:
            for key, lab in (("outfall_64", "hot outfall"), ("intake_64", "intake")):
                yy, xx = np.nonzero(d[key] > 0.5)
                if len(xx):
                    ax.scatter(xx.mean(), yy.mean(), s=46, facecolor="white", edgecolor=INK, linewidth=1.2, zorder=5)
                    ax.annotate(lab, (xx.mean(), yy.mean()), xytext=(xx.mean(), 59.5), ha="center", va="center",
                                fontsize=10.5, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=1, shrinkB=4))
    cax = fig.add_axes([0.89, 0.2, 0.022, 0.6])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("Water temperature (°C)", fontsize=11.5, color=INK2)
    cb.outline.set_visible(False)
    fig.text(0.44, 0.01, "Grey = land and dikes · one held-out simulated pond", ha="center", fontsize=10, color=MUTED)
    fig.subplots_adjust(left=0.01, right=0.86, top=0.9, bottom=0.05, wspace=0.05, hspace=0.28)
    fig.savefig(FIG / "exp1_pond_example.png", dpi=DPI)
    plt.close(fig)
    print("exp1_pond_example.png")


FIGURES = {
    "map_illinois_system": map_illinois_system,
    "map_braidwood_landsat": map_braidwood_landsat,
    "map_conus_fleet": map_conus_fleet,
    "hero_braidwood": hero_braidwood,
    "rankine_real_vs_model": rankine_real_vs_model,
    "pond_memory_vs_revisit": pond_memory_vs_revisit,
    "gno_seneca_holdout": gno_seneca_holdout,
    "equations": equations,
    "exp1_pond_example": exp1_pond_example,
}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
