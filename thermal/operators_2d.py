from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from thermal.thermodynamics import CP_WATER_J_KG_K, RHO_WATER_KG_M3, RankineCondenserModel


def make_coord_grid(batch_size: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized (x, y) coordinate channels in [-1, 1] of shape (B, 2, H, W)."""
    yy = torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype)
    xx = torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype)
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    grid = torch.stack([gx, gy], dim=0).unsqueeze(0).expand(batch_size, -1, -1, -1)
    return grid


class SpectralConv2dAdaptive(nn.Module):
    """
    Resolution-invariant 2D spectral convolution with safe adaptive mode clamping
    (never crashes on coarse grids like 16x16 or 8x8) and optional non-periodic
    domain padding to prevent wrap-around Gibbs artifacts on pond shorelines.
    """

    def __init__(self, in_channels: int, out_channels: int, modes1: int = 12, modes2: int = 12):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels) ** 0.5
        self.weights1 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat) * 0.25
        )
        self.weights2 = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat) * 0.25
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, _, H, W = x.shape
        x_ft = torch.fft.rfft2(x, norm="ortho")
        out_ft = torch.zeros(
            B, self.out_channels, H, W // 2 + 1, dtype=torch.cfloat, device=x.device
        )
        m1 = min(self.modes1, H // 2)
        m2 = min(self.modes2, W // 2 + 1)
        if m1 > 0 and m2 > 0:
            out_ft[:, :, :m1, :m2] = torch.einsum(
                "bixy,ioxy->boxy", x_ft[:, :, :m1, :m2], self.weights1[:, :, :m1, :m2]
            )
            out_ft[:, :, -m1:, :m2] = torch.einsum(
                "bixy,ioxy->boxy", x_ft[:, :, -m1:, :m2], self.weights2[:, :, :m1, :m2]
            )
        return torch.fft.irfft2(out_ft, s=(H, W), norm="ortho")


class FactorizedSpectralConv2d(nn.Module):
    """
    Factorized 2D Spectral Convolution (F-FNO style): applies independent 1D FFTs
    along X and Y axes. Uses O(M * C^2) parameters instead of O(M^2 * C^2),
    dramatically reducing overfitting on scarce satellite scenes while preserving
    global transport and exact zero-shot resolution invariance.
    """

    def __init__(self, channels: int, modes: int = 12):
        super().__init__()
        self.channels = channels
        self.modes = modes
        scale = 1.0 / channels
        self.weights_x = nn.Parameter(
            scale * torch.randn(channels, channels, modes, dtype=torch.cfloat) * 0.25
        )
        self.weights_y = nn.Parameter(
            scale * torch.randn(channels, channels, modes, dtype=torch.cfloat) * 0.25
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # 1D spectral conv along W (X axis)
        x_ft_w = torch.fft.rfft(x, dim=-1, norm="ortho")
        mw = min(self.modes, W // 2 + 1)
        out_w = torch.zeros_like(x_ft_w)
        if mw > 0:
            out_w[:, :, :, :mw] = torch.einsum(
                "bihw,iow->bohw", x_ft_w[:, :, :, :mw], self.weights_x[:, :, :mw]
            )
        res_w = torch.fft.irfft(out_w, n=W, dim=-1, norm="ortho")

        # 1D spectral conv along H (Y axis)
        x_ft_h = torch.fft.rfft(x, dim=-2, norm="ortho")
        mh = min(self.modes, H // 2 + 1)
        out_h = torch.zeros_like(x_ft_h)
        if mh > 0:
            out_h[:, :, :mh, :] = torch.einsum(
                "bihw,ioh->bohw", x_ft_h[:, :, :mh, :], self.weights_y[:, :, :mh]
            )
        res_h = torch.fft.irfft(out_h, n=H, dim=-2, norm="ortho")

        return 0.5 * (res_w + res_h)


class FiLM2d(nn.Module):
    """Feature-wise Linear Modulation conditioning 2D feature maps on forcing scalars."""

    def __init__(self, forcing_dim: int, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(forcing_dim, channels),
            nn.GELU(),
            nn.Linear(channels, 2 * channels),
        )
        # Initialize near identity (gamma ~ 0 -> 1 + gamma = 1, beta ~ 0)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor, forcing: torch.Tensor) -> torch.Tensor:
        gb = self.net(forcing).unsqueeze(-1).unsqueeze(-1)
        gamma, beta = gb.chunk(2, dim=1)
        return x * (1.0 + 0.5 * torch.tanh(gamma)) + beta


class FNO2dSurrogate(nn.Module):
    """
    Repaired 2D Fourier Neural Operator baseline:
      - appends normalized (x, y) coordinates and broadcast forcing channels,
      - uses non-periodic domain padding,
      - uses adaptive mode clamping so coarse inference (32, 16, 8) works seamlessly,
      - predicts residual relative to an optional physical anchor field.
    """

    def __init__(
        self,
        in_channels: int,
        forcing_dim: int = 0,
        modes: int = 12,
        width: int = 32,
        n_layers: int = 3,
        domain_pad_frac: float = 0.125,
    ):
        super().__init__()
        self.forcing_dim = forcing_dim
        self.domain_pad_frac = domain_pad_frac
        total_in = in_channels + forcing_dim + 2
        self.lift = nn.Conv2d(total_in, width, kernel_size=1)
        self.spec_layers = nn.ModuleList(
            [SpectralConv2dAdaptive(width, width, modes, modes) for _ in range(n_layers)]
        )
        self.pw_layers = nn.ModuleList([nn.Conv2d(width, width, kernel_size=1) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.GroupNorm(4, width) for _ in range(n_layers)])
        self.proj = nn.Sequential(
            nn.Conv2d(width, width * 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width * 2, 1, kernel_size=1),
        )

    def forward(
        self,
        spatial: torch.Tensor,
        forcing: Optional[torch.Tensor] = None,
        anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, _, H, W = spatial.shape
        coords = make_coord_grid(B, H, W, spatial.device, spatial.dtype)
        parts = [spatial, coords]
        if self.forcing_dim > 0 and forcing is not None:
            f_map = forcing.unsqueeze(-1).unsqueeze(-1).expand(B, self.forcing_dim, H, W)
            parts.append(f_map)
        x = self.lift(torch.cat(parts, dim=1))

        pad = max(1, int(round(min(H, W) * self.domain_pad_frac)))
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        for spec, pw, norm in zip(self.spec_layers, self.pw_layers, self.norms):
            x = x + F.gelu(norm(spec(x) + pw(x)))
        x = x[:, :, pad:-pad, pad:-pad]

        delta = self.proj(x)
        return (anchor + delta) if anchor is not None else delta


class ThermalPondBlock(nn.Module):
    """
    Hybrid resolution-invariant block combining:
      1. Factorized spectral convolution (long-range plume transport across grids)
      2. Water-mask-gated local residual conv (sharp baffle dikes, shorelines, outfalls)
      3. FiLM forcing modulation (meteorology & condenser heat-load control)
    """

    def __init__(self, channels: int, forcing_dim: int, modes: int = 12):
        super().__init__()
        self.spec = FactorizedSpectralConv2d(channels, modes=modes)
        self.local_dw = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.local_pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.skip_pw = nn.Conv2d(channels, channels, kernel_size=1)
        self.norm = nn.GroupNorm(4, channels)
        self.film = FiLM2d(forcing_dim, channels) if forcing_dim > 0 else None
        self.gate_alpha = nn.Parameter(torch.tensor(0.5))

    def forward(
        self,
        x: torch.Tensor,
        water_mask: torch.Tensor,
        forcing: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Global spectral transport (padded to avoid wrap-around)
        H, W = x.shape[-2], x.shape[-1]
        pad = max(1, min(H, W) // 8)
        x_pad = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        h_spec = self.spec(x_pad)[:, :, pad:-pad, pad:-pad]

        # Mask-gated local boundary refinement (prevents land leakage across dikes)
        w_gate = water_mask.to(x.dtype)
        h_loc = self.local_pw(F.gelu(self.local_dw(x * w_gate))) * w_gate

        mix = torch.sigmoid(self.gate_alpha)
        h = self.norm(mix * h_spec + (1.0 - mix) * h_loc + self.skip_pw(x))
        if self.film is not None and forcing is not None:
            h = self.film(h, forcing)
        return x + F.gelu(h)


class ThermalPondOperator(nn.Module):
    """
    Primary 2D cooling-pond architecture: Physics-Informed Geometry-Aware Multi-Scale
    Factorized Spectral Neural Operator (formerly `GeoThermalOperator`).

    Explicitly tailored for cooling ponds with irregular shorelines, baffle dikes,
    meteorological/diurnal forcing, and fine-to-coarse MOSART-WM transfer:
      - Factorized spectral transport + mask-gated local dike/shoreline branch
      - FiLM conditioning on physical forcing scalars
      - Anchor-residual output (centered on T_eq or PDE physics prior for OOD stability)
    """

    def __init__(
        self,
        in_channels: int,
        forcing_dim: int = 5,
        modes: int = 12,
        width: int = 32,
        n_layers: int = 4,
    ):
        super().__init__()
        self.forcing_dim = forcing_dim
        self.lift = nn.Conv2d(in_channels + 2, width, kernel_size=1)
        self.blocks = nn.ModuleList(
            [ThermalPondBlock(width, forcing_dim=forcing_dim, modes=modes) for _ in range(n_layers)]
        )
        self.head = nn.Sequential(
            nn.Conv2d(width, width, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(width, 1, kernel_size=1),
        )

    def forward(
        self,
        spatial: torch.Tensor,
        forcing: Optional[torch.Tensor] = None,
        anchor: Optional[torch.Tensor] = None,
        water_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, _, H, W = spatial.shape
        w_mask = water_mask if water_mask is not None else spatial[:, 0:1]
        coords = make_coord_grid(B, H, W, spatial.device, spatial.dtype)
        x = self.lift(torch.cat([spatial, coords], dim=1))
        for blk in self.blocks:
            x = blk(x, w_mask, forcing)
        delta = self.head(x)
        return (anchor + delta) if anchor is not None else delta


# Backward-compatible aliases for downstream callers (e.g., mosartwmpy export scripts)
GeoThermalBlock = ThermalPondBlock
GeoThermalOperator = ThermalPondOperator


def load_pretrained_thermal_pond_operator(
    variant: str = "diurnal_v2",
    map_location: str = "cpu",
) -> Tuple[ThermalPondOperator, Dict[str, object]]:
    """
    Load a packaged pretrained CONUS `ThermalPondOperator` checkpoint from `thermal/checkpoints/`.

    Args:
        variant:
          - `"diurnal_v2"` (7-ch, 40-dim diurnal Landsat+ECOSTRESS, 28,064 params; monthly EIA fossil)
          - `"zeroshot_diurnal_v2"` (4-ch static geometry for unseen ponds, 28,004 params; monthly EIA fossil)
          - `"diurnal_v2_cems"` (7-ch, 40-dim diurnal Landsat+ECOSTRESS + EPA CAMD hourly CEMS `hybrid_tau`, 28,064 params; drop-in `mosartwmpy`-compatible)
          - `"zeroshot_diurnal_v2_cems"` (4-ch static geometry + EPA CAMD hourly CEMS `hybrid_tau`, 28,004 params)
        map_location: PyTorch device mapping for `torch.load`.

    Returns:
        `(model, metadata_dict)` with `model.eval()` ready for inference and normalization stats
        (`forcing_mean`, `forcing_std`, `forcing_names`, `config`, etc.) in `metadata_dict`.
    """
    from pathlib import Path

    ckpt_map = {
        "diurnal_v2": "thermal_pond_conus_diurnal_v2.pt",
        "zeroshot_diurnal_v2": "thermal_pond_conus_zeroshot_diurnal_v2.pt",
        "diurnal_v2_cems": "thermal_pond_conus_diurnal_v2_cems.pt",
        "zeroshot_diurnal_v2_cems": "thermal_pond_conus_zeroshot_diurnal_v2_cems.pt",
    }
    if variant not in ckpt_map:
        raise ValueError(f"Unknown checkpoint variant {variant!r}; expected one of {sorted(ckpt_map)}")
    ckpt_path = Path(__file__).resolve().parent / "checkpoints" / ckpt_map[variant]
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model = ThermalPondOperator(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta["checkpoint_path"] = str(ckpt_path)
    return model, meta


class UNet2dSurrogate(nn.Module):
    """
    Pure spatial FiLM-conditioned U-Net baseline (no spectral layers).
    Supports down to 8x8 inputs cleanly to test whether pure CNNs beat or lose
    to neural operators on zero-shot cross-resolution transfer.
    """

    def __init__(self, in_channels: int, forcing_dim: int = 5, base_ch: int = 24):
        super().__init__()
        self.forcing_dim = forcing_dim
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels + 2, base_ch, 3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, base_ch, 3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(base_ch, base_ch * 2, 3, padding=1),
            nn.GroupNorm(4, base_ch * 2),
            nn.GELU(),
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.GroupNorm(4, base_ch * 2),
            nn.GELU(),
        )
        self.bot = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch * 2, 3, padding=1),
            nn.GroupNorm(4, base_ch * 2),
            nn.GELU(),
        )
        self.film_bot = FiLM2d(forcing_dim, base_ch * 2) if forcing_dim > 0 else None
        self.dec2 = nn.Sequential(
            nn.Conv2d(base_ch * 4, base_ch, 3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(base_ch * 2, base_ch, 3, padding=1),
            nn.GroupNorm(4, base_ch),
            nn.GELU(),
            nn.Conv2d(base_ch, 1, 1),
        )

    def forward(
        self,
        spatial: torch.Tensor,
        forcing: Optional[torch.Tensor] = None,
        anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, _, H, W = spatial.shape
        coords = make_coord_grid(B, H, W, spatial.device, spatial.dtype)
        e1 = self.enc1(torch.cat([spatial, coords], dim=1))
        e2 = self.enc2(F.avg_pool2d(e1, kernel_size=2, stride=2))
        b = self.bot(F.avg_pool2d(e2, kernel_size=2, stride=2))
        if self.film_bot is not None and forcing is not None:
            b = self.film_bot(b, forcing)
        u2 = F.interpolate(b, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, e2], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        delta = self.dec1(torch.cat([u1, e1], dim=1))
        return (anchor + delta) if anchor is not None else delta


class SpectralDeepONet2d(nn.Module):
    """
    Mesh-free Coordinate-Queried Operator (DeepONet):
      - Branch network compresses global water-masked spatial & forcing statistics into latent `b` (B, P)
      - Trunk MLP maps local point features + continuous coordinates `(x, y)` to basis `t(x, y)` (B, P, H, W)
      - Prediction = anchor(x, y) + sum_p b_p * t_p(x, y) / sqrt(P)
    Truly resolution-free: can evaluate on arbitrary grids or individual point queries!
    """

    def __init__(self, in_channels: int, forcing_dim: int = 5, basis_dim: int = 48):
        super().__init__()
        self.basis_dim = basis_dim
        self.forcing_dim = forcing_dim
        # Branch summarizes global spatial statistics (mean + std + max over water) + forcing
        branch_in = in_channels * 3 + forcing_dim
        self.branch = nn.Sequential(
            nn.Linear(branch_in, 96),
            nn.GELU(),
            nn.Linear(96, 96),
            nn.GELU(),
            nn.Linear(96, basis_dim),
        )
        # Trunk operates purely point-wise (1x1 convs -> exact mesh independence!)
        trunk_in = in_channels + 2
        self.trunk = nn.Sequential(
            nn.Conv2d(trunk_in, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, 64, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(64, basis_dim, kernel_size=1),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        spatial: torch.Tensor,
        forcing: Optional[torch.Tensor] = None,
        anchor: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, C, H, W = spatial.shape
        w = (spatial[:, 0:1] > 0.5).to(spatial.dtype)
        w_sum = w.sum(dim=(-2, -1)).clamp_min(1.0)
        mean_feat = (spatial * w).sum(dim=(-2, -1)) / w_sum
        var_feat = (((spatial - mean_feat.unsqueeze(-1).unsqueeze(-1)) ** 2) * w).sum(dim=(-2, -1)) / w_sum
        std_feat = torch.sqrt(var_feat.clamp_min(1e-6))
        max_feat = (spatial * w + (1.0 - w) * (-1e4)).amax(dim=(-2, -1))
        max_feat = torch.where(max_feat < -1e3, mean_feat, max_feat)

        b_in = [mean_feat, std_feat, max_feat]
        if self.forcing_dim > 0 and forcing is not None:
            b_in.append(forcing)
        b_lat = self.branch(torch.cat(b_in, dim=1))  # (B, P)

        coords = make_coord_grid(B, H, W, spatial.device, spatial.dtype)
        t_basis = self.trunk(torch.cat([spatial, coords], dim=1))  # (B, P, H, W)
        delta = (
            torch.einsum("bp,bphw->bhw", b_lat, t_basis).unsqueeze(1) / (self.basis_dim**0.5)
            + self.bias
        )
        return (anchor + delta) if anchor is not None else delta


def masked_water_mse(pred: torch.Tensor, target: torch.Tensor, water_mask: torch.Tensor) -> torch.Tensor:
    w = (water_mask > 0.5).to(pred.dtype)
    diff2 = ((pred - target) ** 2) * w
    return diff2.sum() / w.sum().clamp_min(1.0)


def masked_water_huber(pred: torch.Tensor, target: torch.Tensor, water_mask: torch.Tensor, delta: float = 1.5) -> torch.Tensor:
    w = (water_mask > 0.5).to(pred.dtype)
    err = F.huber_loss(pred, target, reduction="none", delta=delta) * w
    return err.sum() / w.sum().clamp_min(1.0)


def pde_steady_residual_loss(
    pred_temp: torch.Tensor,
    water_mask: torch.Tensor,
    outfall_mask: torch.Tensor,
    vx: torch.Tensor,
    vy: torch.Tensor,
    t_eq: torch.Tensor,
    k_s: torch.Tensor,
    depth: torch.Tensor,
    diffusivity: torch.Tensor,
    dx_m: float = 45.0,
) -> torch.Tensor:
    """
    Physics-Informed (PINO) steady-state advection-diffusion-cooling residual loss
    evaluated strictly on interior water pixels outside the outfall source:
        R = u * dT/dx + v * dT/dy - D * Lap(T) + lambda * (T - T_eq)
    Scaled into temperature-equivalent units (R / max(lambda, 1e-5)) so gradients
    are well-conditioned alongside supervised temperature MSE.
    """
    T = pred_temp.squeeze(1)  # (B, H, W)
    w = (water_mask.squeeze(1) > 0.5).to(T.dtype)
    out_m = (outfall_mask.squeeze(1) > 0.5).to(T.dtype)
    B = T.shape[0]

    w_pad = F.pad(w, (1, 1, 1, 1), mode="constant", value=0.0)
    m_l = w_pad[:, 1:-1, 0:-2]
    m_r = w_pad[:, 1:-1, 2:]
    m_u = w_pad[:, 0:-2, 1:-1]
    m_d = w_pad[:, 2:, 1:-1]
    # Interior water cells (surrounded by water and outside discharge canal)
    interior = w * m_l * m_r * m_u * m_d * (1.0 - out_m)

    T_pad = F.pad(T, (1, 1, 1, 1), mode="replicate")
    T_l = T_pad[:, 1:-1, 0:-2]
    T_r = T_pad[:, 1:-1, 2:]
    T_u = T_pad[:, 0:-2, 1:-1]
    T_d = T_pad[:, 2:, 1:-1]

    dT_dx = (T_r - T_l) / (2.0 * dx_m)
    dT_dy = (T_d - T_u) / (2.0 * dx_m)
    lap = (T_r + T_l + T_d + T_u - 4.0 * T) / (dx_m**2)

    lam = (k_s / (RHO_WATER_KG_M3 * CP_WATER_J_KG_K * depth.clamp_min(0.5))).view(B, 1, 1)
    diff = diffusivity.view(B, 1, 1)
    teq = t_eq.view(B, 1, 1)

    res = vx * dT_dx + vy * dT_dy - diff * lap + lam * (T - teq)
    # Normalize by characteristic advection/cooling timescale so residual is ~O(degC)
    char_rate = (vx.abs().mean(dim=(-2, -1), keepdim=True) / dx_m + lam).clamp_min(1e-5)
    res_norm = (res / char_rate) * interior
    return (res_norm**2).sum() / interior.sum().clamp_min(1.0)


@torch.no_grad()
def evaluate_2d_plume_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    water_mask: torch.Tensor,
    intake_mask: Optional[torch.Tensor] = None,
    thermo: Optional[RankineCondenserModel] = None,
) -> Dict[str, float]:
    """
    Comprehensive physically meaningful evaluation strictly on WATER pixels:
      - water_rmse_c, water_mae_c
      - spatial_r2 (mean per-scene spatial plume correlation R^2)
      - intake_mae_c (error at plant intake — or 15th percentile cool-end water if no mask)
      - hotspot_mae_c (error at 95th percentile discharge plume)
      - efficiency_mae_pct_pts (propagated Rankine efficiency error in percentage points)
    """
    thermo_model = thermo or RankineCondenserModel(design_temp=20.0, base_efficiency=0.35)
    B = pred.shape[0]
    sq_errs = []
    abs_errs = []
    r2_list = []
    intake_errs = []
    hotspot_errs = []
    eff_errs = []

    for b in range(B):
        w = water_mask[b, 0] > 0.5
        if int(w.sum().item()) < 4:
            continue
        p = pred[b, 0][w]
        y = target[b, 0][w]
        diff = p - y
        sq_errs.append(float((diff**2).mean().item()))
        abs_errs.append(float(diff.abs().mean().item()))

        y_var = float(((y - y.mean()) ** 2).mean().item())
        if y_var > 1e-4:
            r2_list.append(1.0 - float((diff**2).mean().item()) / y_var)

        if intake_mask is not None and int((intake_mask[b, 0] > 0.5).sum().item()) > 0:
            im = (intake_mask[b, 0] > 0.5) & w
            t_in_p = pred[b, 0][im].mean() if im.any() else torch.quantile(p, 0.15)
            t_in_y = target[b, 0][im].mean() if im.any() else torch.quantile(y, 0.15)
        else:
            t_in_p = torch.quantile(p, 0.15)
            t_in_y = torch.quantile(y, 0.15)

        intake_errs.append(float((t_in_p - t_in_y).abs().item()))
        hotspot_errs.append(float((torch.quantile(p, 0.95) - torch.quantile(y, 0.95)).abs().item()))

        eta_p = thermo_model.get_efficiency(t_in_p)
        eta_y = thermo_model.get_efficiency(t_in_y)
        eff_errs.append(float((eta_p - eta_y).abs().item()) * 100.0)

    return {
        "water_rmse_c": float(torch.tensor(sq_errs).mean().sqrt().item()) if sq_errs else float("nan"),
        "water_mae_c": float(torch.tensor(abs_errs).mean().item()) if abs_errs else float("nan"),
        "spatial_r2": float(torch.tensor(r2_list).mean().item()) if r2_list else float("nan"),
        "intake_mae_c": float(torch.tensor(intake_errs).mean().item()) if intake_errs else float("nan"),
        "hotspot_mae_c": float(torch.tensor(hotspot_errs).mean().item()) if hotspot_errs else float("nan"),
        "efficiency_mae_pct_pts": float(torch.tensor(eff_errs).mean().item()) if eff_errs else float("nan"),
    }
