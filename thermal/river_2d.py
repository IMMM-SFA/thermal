from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from thermal.operators_2d import SpectralConv2dAdaptive
from thermal.satellite_thermal import (
    ILLINOIS_COOLING_LAKES,
    MPCConfig,
    SatelliteThermalDataset,
    SatelliteThermalSequenceDataset,
    time_block_split_indices,
)
from thermal.thermodynamics import PowerPlantThermodynamics


# ==========================================
# 1. Stable 2D River Physics Engine (Repaired)
# ==========================================
class RiverPhysics2D:
    """
    CFL- and diffusion-stability-guaranteed 2D advection-diffusion-cooling solver
    for a river reach with parabolic (Poiseuille) streamwise flow and lateral
    mixing, zero-flux banks (Y), inflow/outflow X boundaries, and Newton/Edinger
    surface heat loss.
    """

    def __init__(
        self,
        nx: int = 64,
        ny: int = 64,
        dt: float = 0.01,
        dx: Optional[float] = None,
        dy: Optional[float] = None,
        nu: float = 0.005,
        cooling_rate: float = 0.25,
        ambient_temp: float = 0.0,
    ):
        self.nx = nx
        self.ny = ny
        self.dt = float(dt)
        self.dx = float(dx) if dx is not None else 1.0 / nx
        self.dy = float(dy) if dy is not None else 1.0 / ny
        self.nu = float(nu)
        self.cooling_rate = float(cooling_rate)
        self.ambient_temp = float(ambient_temp)

        # Parabolic streamwise velocity profile (fast mid-channel, zero at banks)
        y = torch.linspace(-1.0, 1.0, ny)
        vx_1d = 1.0 * (1.0 - y**2)
        self.vx = vx_1d.view(1, ny, 1).expand(1, ny, nx).clone()
        self.vy = torch.zeros_like(self.vx)

    def step(
        self,
        u_curr: torch.Tensor,
        source_term: torch.Tensor,
        vx_override: Optional[torch.Tensor] = None,
        vy_override: Optional[torch.Tensor] = None,
        ambient_temp: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Advance 2D advection-diffusion-cooling PDE by `self.dt` using automatic
        CFL & diffusion sub-stepping so explicit updates never violate stability.
        """
        u = u_curr.clone().to(torch.float32)
        B = u.shape[0]
        vx = (vx_override if vx_override is not None else self.vx).expand(B, -1, -1).to(u.device)
        vy = (vy_override if vy_override is not None else self.vy).expand(B, -1, -1).to(u.device)
        src = source_term.to(u.device, dtype=u.dtype)
        t_amb = self.ambient_temp if ambient_temp is None else float(ambient_temp)

        # Enforce strict 2D explicit stability: rate * dt_sub <= 0.40
        u_max = float(vx.abs().max().item())
        v_max = float(vy.abs().max().item())
        max_rate = (
            u_max / self.dx
            + v_max / self.dy
            + 2.0 * self.nu * (1.0 / (self.dx**2) + 1.0 / (self.dy**2))
            + self.cooling_rate
        )
        dt_safe = 0.40 / max(max_rate, 1e-6)
        n_sub = max(1, int(np.ceil(self.dt / dt_safe)))
        dt_sub = self.dt / n_sub

        vx_pos = torch.clamp(vx, min=0.0)
        vx_neg = torch.clamp(vx, max=0.0)
        vy_pos = torch.clamp(vy, min=0.0)
        vy_neg = torch.clamp(vy, max=0.0)

        for _ in range(n_sub):
            # Zero-flux banks (Y) and zero-gradient outflow (X right); fixed ambient inflow (X left)
            u_pad = F.pad(u, (1, 1, 1, 1), mode="replicate")
            u_pad[:, :, 0] = t_amb

            u_c = u_pad[:, 1:-1, 1:-1]
            u_l = u_pad[:, 1:-1, 0:-2]
            u_r = u_pad[:, 1:-1, 2:]
            u_u = u_pad[:, 0:-2, 1:-1]
            u_d = u_pad[:, 2:, 1:-1]

            # Diffusion (Laplacian)
            lap = (u_r - 2.0 * u_c + u_l) / (self.dx**2) + (u_d - 2.0 * u_c + u_u) / (self.dy**2)

            # Proper directional upwind advection in both X and Y
            adv_x = vx_pos * (u_c - u_l) / self.dx + vx_neg * (u_r - u_c) / self.dx
            adv_y = vy_pos * (u_c - u_u) / self.dy + vy_neg * (u_d - u_c) / self.dy

            # Semi-implicit surface cooling for unconditional reaction stability
            u = (u_c + dt_sub * (-adv_x - adv_y + self.nu * lap + src + self.cooling_rate * t_amb)) / (
                1.0 + dt_sub * self.cooling_rate
            )

        return u

    def generate_data(self, samples: int = 100, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate genuinely diverse 2D thermal plume transition pairs (varying outfall
        location, discharge heat strength, flow speed, ambient background, and warmup time).
        """
        rng = np.random.default_rng(seed)
        inputs = []
        targets = []

        for _ in range(samples):
            t_amb = float(rng.uniform(0.0, 0.35))
            u = torch.full((1, self.ny, self.nx), t_amb, dtype=torch.float32)

            # Randomized bank/near-bank outfall position and thermal load
            source = torch.zeros_like(u)
            y0 = int(rng.integers(max(2, self.ny // 12), max(4, self.ny - self.ny // 4)))
            x0 = int(rng.integers(max(2, self.nx // 10), max(5, self.nx // 2)))
            rad = max(2, self.ny // 24)
            strength = float(rng.uniform(2.5, 8.0))
            source[:, y0 : min(self.ny - 2, y0 + 2 * rad), x0 : min(self.nx - 2, x0 + 2 * rad)] = strength

            flow_scale = float(rng.uniform(0.5, 1.5))
            vx_s = self.vx * flow_scale
            # Gentle secondary cross-stream swirl
            yy = torch.linspace(-1.0, 1.0, self.ny).view(1, self.ny, 1)
            xx = torch.linspace(0.0, 2.0 * np.pi, self.nx).view(1, 1, self.nx)
            vy_s = float(rng.uniform(-0.12, 0.12)) * (1.0 - yy**2) * torch.sin(xx)

            warmup_steps = int(rng.integers(15, 45))
            for _ in range(warmup_steps):
                u = self.step(u, source, vx_override=vx_s, vy_override=vy_s, ambient_temp=t_amb)

            u_in = u.clone()
            u_out = self.step(u, source, vx_override=vx_s, vy_override=vy_s, ambient_temp=t_amb)

            inp = torch.cat([u_in, source], dim=0)  # (2, ny, nx)
            inputs.append(inp)
            targets.append(u_out.squeeze(0))

        return torch.stack(inputs), torch.stack(targets)


# ==========================================
# 2. Repaired 2D FNO Model (Resolution-Safe)
# ==========================================
class SpectralConv2d(SpectralConv2dAdaptive):
    """Backward-compatible adaptive 2D spectral convolution (safe on coarse grids)."""

    pass


class FNO2d(nn.Module):
    def __init__(self, in_channels: int = 2, modes1: int = 12, modes2: int = 12, width: int = 32):
        super().__init__()
        self.fc0 = nn.Conv2d(in_channels, width, 1)

        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)

        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.w1 = nn.Conv2d(width, width, 1)

        self.fc1 = nn.Conv2d(width, 128, 1)
        self.fc2 = nn.Conv2d(128, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2], x.shape[-1]
        pad = max(1, min(H, W) // 8)
        x = F.gelu(self.fc0(x))
        x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
        x = F.gelu(self.conv0(x) + self.w0(x))
        x = F.gelu(self.conv1(x) + self.w1(x))
        x = x[:, :, pad:-pad, pad:-pad]
        x = F.gelu(self.fc1(x))
        return self.fc2(x)


# ==========================================
# 3. Execution & Visualization
# ==========================================
def run_training(
    nx: int = 64,
    ny: int = 64,
    samples: int = 60,
    epochs: int = 30,
    lr: float = 0.005,
    modes1: int = 12,
    modes2: int = 12,
    width: int = 32,
    seed: int = 42,
):
    """
    Run the repaired 2D training pipeline with diverse samples and a proper
    held-out test split (never evaluates on a copy of the training set).
    """
    torch.manual_seed(seed)
    river = RiverPhysics2D(nx=nx, ny=ny)
    all_x, all_y = river.generate_data(samples=samples, seed=seed)

    split = max(1, int(0.8 * samples))
    train_x, train_y = all_x[:split], all_y[:split]
    test_x, test_y = all_x[split:], all_y[split:]

    model = FNO2d(in_channels=2, modes1=modes1, modes2=modes2, width=width)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    print(f"Training 2D FNO on {len(train_x)} diverse samples (val={len(test_x)})...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(train_x)
        loss = loss_fn(out.squeeze(1), train_y)
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == epochs - 1:
            model.eval()
            with torch.no_grad():
                val_loss = loss_fn(model(test_x).squeeze(1), test_y).item()
            print(f"Epoch {epoch:02d}: Train MSE {loss.item():.5f} | Held-out Val MSE {val_loss:.5f}")

    model.eval()
    input_sample = test_x[-1:]
    ground_truth = test_y[-1]
    with torch.no_grad():
        prediction = model(input_sample).squeeze()

    return model, train_x, train_y, input_sample, ground_truth, prediction


def plot_results(input_sample, ground_truth, prediction, ny: int = 64):
    if torch.is_tensor(input_sample) and input_sample.numel() == 0:
        raise ValueError(f"input_sample is empty (shape: {input_sample.shape}). Cannot plot.")
    if torch.is_tensor(prediction) and prediction.numel() == 0:
        raise ValueError(f"prediction is empty (shape: {prediction.shape}). Cannot plot.")
    if torch.is_tensor(ground_truth) and ground_truth.numel() == 0:
        raise ValueError(f"ground_truth is empty (shape: {ground_truth.shape}). Cannot plot.")

    vmin = float(min(input_sample[0, 0].min(), ground_truth.min(), prediction.min()))
    vmax = float(max(input_sample[0, 0].max(), ground_truth.max(), prediction.max()))

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(input_sample[0, 0].cpu(), cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[0].set_title("Input: Current Temperature")

    axes[1].imshow(prediction.cpu(), cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[1].set_title("FNO Prediction (Next Step)")

    im2 = axes[2].imshow(ground_truth.cpu(), cmap="coolwarm", vmin=vmin, vmax=vmax)
    axes[2].set_title("Ground Truth (Physics)")

    for ax in axes:
        ax.set_xlabel("River Length (x)")
        ax.set_ylabel("River Width (y)")
        ax.axhline(0, color="black", linewidth=2)
        ax.axhline(ny - 1, color="black", linewidth=2)

    plt.colorbar(im2, ax=axes.ravel().tolist(), label="Temperature")
    plt.suptitle("2D Thermal Plume Modeling: FNO vs Physics (Held-Out Sample)")
    plt.show()


@dataclass
class RealTrainingConfig:
    batch_size: int = 4
    epochs: int = 20
    lr: float = 2e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    smoothness_lambda: float = 0.01
    early_stopping_patience: int = 6
    mixed_precision: bool = False
    checkpoint_path: str = "artifacts/checkpoints/fno2d_satellite_v2.pt"


def _smoothness_loss(field: torch.Tensor) -> torch.Tensor:
    dx = field[:, :, :, 1:] - field[:, :, :, :-1]
    dy = field[:, :, 1:, :] - field[:, :, :-1, :]
    return dx.abs().mean() + dy.abs().mean()


def train_fno2d_on_satellite_sequences(
    sequence_dataset: SatelliteThermalSequenceDataset,
    train_cfg: RealTrainingConfig,
    resume: bool = False,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """
    Repaired real-data 2D sequence training:
      - chronological train/val split (leak-safe),
      - train-only z-score normalization (prevents unscaled 12,000+ MSE divergence),
      - gradient clipping, early stopping, and safe checkpoint save/load.
    """
    if len(sequence_dataset) < 2:
        raise ValueError("Sequence dataset too small for train/val split.")

    device_obj = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_idx, val_idx = time_block_split_indices(len(sequence_dataset), train_frac=0.8)

    # Compute normalization statistics strictly on training samples
    tr_vals = torch.cat([sequence_dataset[int(i)][0].flatten() for i in train_idx])
    mean_c = float(tr_vals.mean().item())
    std_c = float(tr_vals.std().clamp_min(1.0).item())

    train_ds = Subset(sequence_dataset, train_idx.tolist())
    val_ds = Subset(sequence_dataset, val_idx.tolist())
    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    model = FNO2d(in_channels=1, modes1=10, modes2=10, width=24).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    history: Dict[str, list] = {"train_loss": [], "val_loss": []}

    ckpt_path = Path(train_cfg.checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device_obj, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        best_val = float(ckpt.get("best_val", best_val))
        best_epoch = int(ckpt.get("best_epoch", best_epoch))
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        history = ckpt.get("history", history)

    for epoch in range(start_epoch, train_cfg.epochs):
        model.train()
        tr_losses = []
        for xb, yb in train_loader:
            xb_n = (xb.to(device_obj) - mean_c) / std_c
            yb_n = (yb.to(device_obj) - mean_c) / std_c
            optimizer.zero_grad()
            # Residual prediction in normalized space: predict delta from current frame
            pred_n = xb_n + model(xb_n)
            loss = loss_fn(pred_n, yb_n) + train_cfg.smoothness_lambda * _smoothness_loss(pred_n)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            optimizer.step()
            tr_losses.append(float(loss.item()) * (std_c**2))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb_n = (xb.to(device_obj) - mean_c) / std_c
                pred_c = (xb_n + model(xb_n)) * std_c + mean_c
                val_losses.append(float(loss_fn(pred_c, yb.to(device_obj)).item()))

        train_loss = float(np.mean(tr_losses)) if tr_losses else float("inf")
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if np.isfinite(val_loss) and val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "best_val": best_val,
                    "best_epoch": best_epoch,
                    "history": history,
                    "mean_c": mean_c,
                    "std_c": std_c,
                },
                ckpt_path,
            )

        if best_epoch >= 0 and (epoch - best_epoch) >= train_cfg.early_stopping_patience:
            break

    if ckpt_path.exists():
        best_ckpt = torch.load(ckpt_path, map_location=device_obj, weights_only=False)
        model.load_state_dict(best_ckpt["model_state"])
        best_val = float(best_ckpt["best_val"])
        best_epoch = int(best_ckpt["best_epoch"])
        mean_c = float(best_ckpt.get("mean_c", mean_c))
        std_c = float(best_ckpt.get("std_c", std_c))

    return {
        "model": model,
        "history": history,
        "best_val": best_val,
        "best_epoch": best_epoch,
        "mean_c": mean_c,
        "std_c": std_c,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "checkpoint_path": str(ckpt_path),
    }


def compute_intake_metrics(
    temp_patch: torch.Tensor,
    hotspot_percentile: float = 95.0,
    intake_percentile: float = 15.0,
    water_mask: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute cooling-pond water temperature metrics strictly on WATER pixels
    when `water_mask` is provided (fixing land-averaging bias).
    """
    patch = temp_patch.squeeze()
    if water_mask is not None:
        w = water_mask.squeeze() > 0.5
        vals = patch[w] if w.any() else patch.flatten()
    else:
        vals = patch.flatten()

    mean_temp = vals.mean()
    intake_cool = torch.quantile(vals, intake_percentile / 100.0)
    hotspot = torch.quantile(vals, hotspot_percentile / 100.0)
    return {
        "intake_mean_c": mean_temp,
        "intake_cool_c": intake_cool,
        "intake_hotspot_c": hotspot,
    }


def run_coupled_thermo_rollout(
    model: FNO2d,
    sequence_dataset: SatelliteThermalSequenceDataset,
    target_mw: float = 1000.0,
    ambient_offset_c: float = 2.0,
    mean_c: Optional[float] = None,
    std_c: Optional[float] = None,
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    if len(sequence_dataset) == 0:
        raise ValueError("Sequence dataset has no samples.")

    device_obj = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    thermo = PowerPlantThermodynamics(design_temp=20.0, base_efficiency=0.35)
    model = model.to(device_obj)
    model.eval()

    pair = sequence_dataset.get_pair_with_masks(0)
    x0 = pair["x"].unsqueeze(0).to(device_obj)  # type: ignore[union-attr]
    w_mask = pair["water_mask"]  # type: ignore[assignment]

    with torch.no_grad():
        if mean_c is not None and std_c is not None:
            x0_n = (x0 - mean_c) / std_c
            pred = ((x0_n + model(x0_n)) * std_c + mean_c).squeeze(0).cpu()
        else:
            pred = model(x0).squeeze(0).cpu()

    metrics = compute_intake_metrics(pred, water_mask=w_mask)  # type: ignore[arg-type]
    intake = metrics["intake_cool_c"]
    ambient = intake + ambient_offset_c
    pond_next, eta, q_reject = thermo.coupled_pond_step(
        pond_temp_t=metrics["intake_mean_c"],
        target_mw=target_mw,
        ambient_air_temp_t=ambient,
        dt_hours=24.0,
    )
    pressure = thermo.condenser_pressure_inhg(intake)
    penalty = thermo.pressure_penalty_percent(pressure)
    return {
        "pred_patch_c": pred,
        "water_mask": w_mask,  # type: ignore[dict-item]
        "intake_mean_c": metrics["intake_mean_c"],
        "intake_cool_c": intake,
        "intake_hotspot_c": metrics["intake_hotspot_c"],
        "condenser_pressure_inhg": pressure,
        "efficiency": eta,
        "output_penalty_pct": penalty,
        "pond_temp_next_c": pond_next,
        "rejected_heat_mwth": q_reject,
    }


def run_real_data_training_pipeline(
    mpc_config: MPCConfig,
    train_cfg: Optional[RealTrainingConfig] = None,
) -> Dict[str, object]:
    cfg = train_cfg or RealTrainingConfig()
    base_ds = SatelliteThermalDataset(mpc_config, use_cache=True)
    seq_ds = SatelliteThermalSequenceDataset(base_ds, max_delta_days=16)
    train_out = train_fno2d_on_satellite_sequences(seq_ds, cfg, resume=False)
    thermo_out = run_coupled_thermo_rollout(
        train_out["model"],
        seq_ds,
        mean_c=train_out["mean_c"],
        std_c=train_out["std_c"],
    )
    return {
        "dataset_summary": base_ds.summary(),
        "sequence_pairs": len(seq_ds),
        "training": train_out,
        "thermo": thermo_out,
    }


def main():
    mode = os.environ.get("THERMAL_RIVER2D_MODE", "synthetic").strip().lower()
    no_plot = os.environ.get("THERMAL_NO_PLOT", "0").strip() == "1"
    if mode == "real":
        lake = ILLINOIS_COOLING_LAKES["Braidwood"]
        mpc_cfg = MPCConfig(
            lat=lake.lat,
            lon=lake.lon,
            start_date="2022-01-01",
            end_date="2024-12-31",
            patch_size=64,
            max_scenes=30,
        )
        out = run_real_data_training_pipeline(mpc_cfg, RealTrainingConfig(epochs=10, batch_size=4))
        print("Real-data pipeline complete.")
        print(f"Dataset summary: {out['dataset_summary']}")
        print(f"Sequence pairs: {out['sequence_pairs']}")
        print(f"Best validation MSE (degC^2): {out['training']['best_val']:.4f}")
    else:
        model, train_x, train_y, input_sample, ground_truth, prediction = run_training()
        mae = float((prediction - ground_truth).abs().mean().item())
        print(f"Held-out 2D MAE: {mae:.5f}")
        if not no_plot:
            print("\nVisualizing Results...")
            plot_results(input_sample, ground_truth, prediction)


if __name__ == "__main__":
    main()
