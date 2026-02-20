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

from thermal.pino import PowerPlantThermodynamics
from thermal.satellite_thermal import (
    MPCConfig,
    SatelliteThermalDataset,
    SatelliteThermalSequenceDataset,
    time_block_split_indices,
)

# ==========================================
# 1. 2D Physics Engine (Data Generation)
# ==========================================
class RiverPhysics2D:
    def __init__(self, nx=64, ny=64, dt=0.01, dx=1.0/64, dy=1.0/64, nu=0.01):
        self.nx = nx
        self.ny = ny
        self.dt = dt
        self.dx = dx
        self.dy = dy
        self.nu = nu
        
        # Create Velocity Field (Parabolic Flow / Poiseuille)
        # Fast in middle, slow at edges (y=0, y=ny)
        y = torch.linspace(-1, 1, ny)
        self.vx = 1.0 * (1 - y**2) # Max speed 1.0
        self.vx = self.vx.view(1, ny, 1).expand(1, ny, nx) # Broadcast to grid
        self.vy = torch.zeros_like(self.vx)

    def step(self, u_curr, source_term):
        """
        Solves 2D Advection-Diffusion Step.
        u_curr: (Batch, ny, nx)
        """
        u = u_curr.clone()
        batch_size = u.shape[0]
        
        # Expand velocity to batch size
        vx = self.vx.expand(batch_size, -1, -1).to(u.device)
        
        # Finite Difference Gradients (Periodic X, Zero-Flux Y for simplicity)
        # Note: Implementing full BCs in simple FD is verbose; 
        # using circular padding on X (river flow) and replication on Y (banks).
        
        u_pad = F.pad(u, (1, 1, 1, 1), mode='replicate')

        # Fix X-axis to be periodic (river flows endlessly)
        # Only write into the *interior* (unpadded) Y rows. The first/last Y rows
        # of u_pad are the replicated bank padding and should keep their values.
        u_pad[:, 1:-1, 0] = u[:, :, -1]
        u_pad[:, 1:-1, -1] = u[:, :, 0]
        
        # Center: u[y, x] is u_pad[y+1, x+1]
        u_center = u_pad[:, 1:-1, 1:-1]
        u_left   = u_pad[:, 1:-1, 0:-2]   # x-1
        u_right  = u_pad[:, 1:-1, 2:]     # x+1
        u_up     = u_pad[:, 0:-2, 1:-1]   # y-1
        u_down   = u_pad[:, 2:, 1:-1]     # y+1
        
        # Laplacian (Diffusion)
        d2u_dx2 = (u_right - 2*u_center + u_left) / (self.dx**2)
        d2u_dy2 = (u_down - 2*u_center + u_up) / (self.dy**2)
        
        # Advection (Upwind approx)
        du_dx = (u_center - u_left) / self.dx
        du_dy = (u_center - u_up) / self.dy # Simplified
        
        # Update
        # du/dt = -v.grad(u) + nu*Laplacian + Source
        change = - (vx * du_dx) + self.nu * (d2u_dx2 + d2u_dy2) + source_term
        return u + self.dt * change

    def generate_data(self, samples=100):
        print(f"Generating {samples} 2D simulation samples...")
        inputs = []
        targets = []
        
        for _ in range(samples):
            # Initial State: Cold River
            u = torch.zeros(1, self.ny, self.nx)
            
            # Source: A pipe on the bank (y near 0 or ny, x fixed)
            source = torch.zeros_like(u)
            # Plant discharge at y=10 (near bank), x=10
            source[:, 10:15, 10:15] = 5.0 
            
            # Let physics run for a bit to create a plume
            # We want the model to learn "Plume at t" -> "Plume at t+1"
            # So we warm up the simulation first
            for _ in range(30):
                u = self.step(u, source)
            
            # Now capture the training pair
            u_in = u.clone()
            u_out = self.step(u, source)
            
            # Input channels: [Temperature, Source_Map]
            inp = torch.cat([u_in, source], dim=0) # (2, ny, nx)
            
            inputs.append(inp)
            targets.append(u_out.squeeze(0))
            
        x = torch.stack(inputs)
        y = torch.stack(targets)
        return x, y

# ==========================================
# 2. 2D FNO Model
# ==========================================
class SpectralConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, modes1, modes2):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1 # Fourier modes for axis 1
        self.modes2 = modes2 # Fourier modes for axis 2

        self.scale = (1 / (in_channels * out_channels))
        # complex weights
        self.weights1 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))
        self.weights2 = nn.Parameter(self.scale * torch.rand(in_channels, out_channels, modes1, modes2, dtype=torch.cfloat))

    def complex_mul2d(self, input, weights):
        # (batch, in_channel, x, y), (in_channel, out_channel, x, y) -> (batch, out_channel, x, y)
        return torch.einsum("bixy,ioxy->boxy", input, weights)

    def forward(self, x):
        batchsize = x.shape[0]
        # Compute Fourier coeff
        x_ft = torch.fft.rfft2(x)

        # Multiply relevant modes
        out_ft = torch.zeros(batchsize, self.out_channels, x.size(-2), x.size(-1)//2 + 1, dtype=torch.cfloat, device=x.device)
        
        # Corner modes (low freq)
        out_ft[:, :, :self.modes1, :self.modes2] = \
            self.complex_mul2d(x_ft[:, :, :self.modes1, :self.modes2], self.weights1)
        out_ft[:, :, -self.modes1:, :self.modes2] = \
            self.complex_mul2d(x_ft[:, :, -self.modes1:, :self.modes2], self.weights2)

        # Return to physical space
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        return x

class FNO2d(nn.Module):
    def __init__(self, in_channels=2, modes1=12, modes2=12, width=32):
        super().__init__()
        self.fc0 = nn.Conv2d(in_channels, width, 1)

        self.conv0 = SpectralConv2d(width, width, modes1, modes2)
        self.w0 = nn.Conv2d(width, width, 1)

        self.conv1 = SpectralConv2d(width, width, modes1, modes2)
        self.w1 = nn.Conv2d(width, width, 1)

        self.fc1 = nn.Conv2d(width, 128, 1)
        self.fc2 = nn.Conv2d(128, 1, 1)

    def forward(self, x):
        x = self.fc0(x)
        x = F.gelu(x)

        x1 = self.conv0(x)
        x2 = self.w0(x)
        x = F.gelu(x1 + x2)

        x1 = self.conv1(x)
        x2 = self.w1(x)
        x = F.gelu(x1 + x2)

        x = self.fc1(x)
        x = F.gelu(x)
        x = self.fc2(x)
        return x

# ==========================================
# 3. Execution & Visualization
# ==========================================
def run_training(nx=64, ny=64, samples=50, epochs=20, lr=0.005, modes1=12, modes2=12, width=32):
    """
    Run the full training pipeline: data generation, model training, and prediction.
    
    Returns:
        model: Trained FNO2d model
        train_x: Training input data
        train_y: Training target data
        input_sample: Sample input for visualization
        ground_truth: Ground truth for visualization
        prediction: Model prediction for visualization
    """
    # A. Generate Data
    river = RiverPhysics2D(nx=nx, ny=ny)
    # Generate small dataset for demo speed
    train_x, train_y = river.generate_data(samples=samples)
    
    # B. Train Model
    model = FNO2d(modes1=modes1, modes2=modes2, width=width)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    
    print("Training 2D FNO...")
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(train_x)
        loss = loss_fn(out.squeeze(1), train_y)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0:
            print(f"Epoch {epoch}: Loss {loss.item():.5f}")

    # C. Prediction
    print("\nComputing prediction...")
    model.eval()
    
    # Take the last sample from training to visualize
    input_sample = train_x[-1:] # (1, 2, 64, 64) - last sample, keeping batch dimension
    ground_truth = train_y[-1]  # (64, 64) - last sample, squeezed
    
    with torch.no_grad():
        prediction = model(input_sample).squeeze() # (64, 64)

    return model, train_x, train_y, input_sample, ground_truth, prediction


def plot_results(input_sample, ground_truth, prediction, ny=64):
    """
    Plot the results: input state, FNO prediction, and ground truth.
    
    Args:
        input_sample: Input tensor of shape (1, 2, ny, nx)
        ground_truth: Ground truth tensor of shape (ny, nx)
        prediction: Prediction tensor of shape (ny, nx)
        ny: Number of y grid points (for drawing banks)
    """
    # Validate inputs
    if torch.is_tensor(input_sample) and input_sample.numel() == 0:
        raise ValueError(f"input_sample is empty (shape: {input_sample.shape}). Cannot plot.")
    if torch.is_tensor(prediction) and prediction.numel() == 0:
        raise ValueError(f"prediction is empty (shape: {prediction.shape}). Cannot plot.")
    if torch.is_tensor(ground_truth) and ground_truth.numel() == 0:
        raise ValueError(f"ground_truth is empty (shape: {ground_truth.shape}). Cannot plot.")
    
    # Helper function to safely get min/max from tensor (handles empty tensors)
    def safe_min_max(tensor):
        if not torch.is_tensor(tensor) or tensor.numel() == 0:
            return None, None
        return float(tensor.min().item()), float(tensor.max().item())

    # Plotting
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # 1. Input State (Current Temp)
    im0 = axes[0].imshow(input_sample[0,0,:,:], cmap='coolwarm', vmin=0, vmax=1)
    axes[0].set_title("Input: Current Temperature")
    
    # 2. FNO Prediction (Next Step)
    im1 = axes[1].imshow(prediction, cmap='coolwarm', vmin=0, vmax=1)
    axes[1].set_title("FNO Prediction (Next Step)")
    
    # 3. Ground Truth (Physics)
    im2 = axes[2].imshow(ground_truth, cmap='coolwarm', vmin=0, vmax=1)
    axes[2].set_title("Ground Truth (Physics)")
    
    # Add outlines for clarity
    for ax in axes:
        ax.set_xlabel("River Length (x)")
        ax.set_ylabel("River Width (y)")
        # Draw banks
        ax.axhline(0, color='black', linewidth=2)
        ax.axhline(ny - 1, color='black', linewidth=2)
    
    plt.colorbar(im2, ax=axes.ravel().tolist(), label="Temperature")
    plt.suptitle("2D Thermal Plume Modeling: FNO vs Physics")
    plt.show()


@dataclass
class RealTrainingConfig:
    batch_size: int = 2
    epochs: int = 12
    lr: float = 2e-3
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    smoothness_lambda: float = 0.02
    early_stopping_patience: int = 4
    mixed_precision: bool = False
    checkpoint_path: str = "artifacts/checkpoints/fno2d_satellite.pt"


def _smoothness_loss(field: torch.Tensor) -> torch.Tensor:
    dx = field[:, :, :, 1:] - field[:, :, :, :-1]
    dy = field[:, :, 1:, :] - field[:, :, :-1, :]
    return (dx.abs().mean() + dy.abs().mean())


def train_fno2d_on_satellite_sequences(
    sequence_dataset: SatelliteThermalSequenceDataset,
    train_cfg: RealTrainingConfig,
    resume: bool = True,
    device: Optional[str] = None,
) -> Dict[str, object]:
    """
    Crash-safe real-data training:
      - time-block split (leak-safe),
      - conservative default batch size,
      - gradient clipping,
      - early stopping,
      - checkpoint + resume support.
    """
    if len(sequence_dataset) < 2:
        raise ValueError("Sequence dataset too small for train/val split.")

    device_obj = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_idx, val_idx = time_block_split_indices(len(sequence_dataset), train_frac=0.8)
    train_ds = Subset(sequence_dataset, train_idx.tolist())
    val_ds = Subset(sequence_dataset, val_idx.tolist())

    train_loader = DataLoader(train_ds, batch_size=train_cfg.batch_size, shuffle=False)
    val_loader = DataLoader(val_ds, batch_size=train_cfg.batch_size, shuffle=False)

    model = FNO2d(in_channels=1, modes1=12, modes2=12, width=32).to(device_obj)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
    scaler = torch.amp.GradScaler(device_obj.type, enabled=(train_cfg.mixed_precision and device_obj.type == "cuda"))
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_epoch = -1
    history = {"train_loss": [], "val_loss": []}

    ckpt_path = Path(train_cfg.checkpoint_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    if resume and ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device_obj)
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
            xb = xb.to(device_obj)
            yb = yb.to(device_obj)
            optimizer.zero_grad()
            with torch.amp.autocast(device_type=device_obj.type, enabled=(train_cfg.mixed_precision and device_obj.type == "cuda")):
                pred = model(xb)
                loss_data = loss_fn(pred, yb)
                loss_smooth = _smoothness_loss(pred)
                loss = loss_data + train_cfg.smoothness_lambda * loss_smooth
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            tr_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device_obj)
                yb = yb.to(device_obj)
                pred = model(xb)
                val_losses.append(float(loss_fn(pred, yb).item()))

        train_loss = float(np.mean(tr_losses)) if tr_losses else float("inf")
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val:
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
                },
                ckpt_path,
            )

        if epoch - best_epoch >= train_cfg.early_stopping_patience:
            break

    best_ckpt = torch.load(ckpt_path, map_location=device_obj)
    model.load_state_dict(best_ckpt["model_state"])
    return {
        "model": model,
        "history": history,
        "best_val": best_ckpt["best_val"],
        "best_epoch": best_ckpt["best_epoch"],
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "checkpoint_path": str(ckpt_path),
    }


def compute_intake_metrics(temp_patch: torch.Tensor, hotspot_percentile: float = 95.0) -> Dict[str, torch.Tensor]:
    patch = temp_patch.squeeze()
    mean_temp = patch.mean()
    hotspot = torch.quantile(patch.flatten(), hotspot_percentile / 100.0)
    return {"intake_mean_c": mean_temp, "intake_hotspot_c": hotspot}


def run_coupled_thermo_rollout(
    model: FNO2d,
    sequence_dataset: SatelliteThermalSequenceDataset,
    target_mw: float = 1000.0,
    ambient_offset_c: float = 2.0,
    device: Optional[str] = None,
) -> Dict[str, torch.Tensor]:
    if len(sequence_dataset) == 0:
        raise ValueError("Sequence dataset has no samples.")

    device_obj = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    thermo = PowerPlantThermodynamics()
    model = model.to(device_obj)
    model.eval()

    x0, _ = sequence_dataset[0]
    x0 = x0.unsqueeze(0).to(device_obj)
    with torch.no_grad():
        pred = model(x0).squeeze(0).cpu()

    metrics = compute_intake_metrics(pred)
    intake = metrics["intake_mean_c"]
    ambient = intake + ambient_offset_c
    pond_next, eta, q_reject = thermo.coupled_pond_step(
        pond_temp_t=intake,
        target_mw=target_mw,
        ambient_air_temp_t=ambient,
        wet_bulb_temp_t=None,
    )
    pressure = thermo.condenser_pressure_inhg(intake)
    penalty = thermo.pressure_penalty_percent(pressure)
    return {
        "pred_patch_c": pred,
        "intake_mean_c": intake,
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
    seq_ds = SatelliteThermalSequenceDataset(base_ds, max_delta_days=14)
    train_out = train_fno2d_on_satellite_sequences(seq_ds, cfg, resume=True)
    thermo_out = run_coupled_thermo_rollout(train_out["model"], seq_ds)
    return {
        "dataset_summary": base_ds.summary(),
        "sequence_pairs": len(seq_ds),
        "training": train_out,
        "thermo": thermo_out,
    }


def main():
    mode = os.environ.get("THERMAL_RIVER2D_MODE", "synthetic").strip().lower()
    if mode == "real":
        mpc_cfg = MPCConfig(
            lat=41.3725,
            lon=-88.2750,
            start_date="2023-06-01",
            end_date="2023-09-30",
            max_scenes=30,
        )
        out = run_real_data_training_pipeline(mpc_cfg, RealTrainingConfig(epochs=4, batch_size=2))
        print("Real-data pipeline complete.")
        print(f"Dataset summary: {out['dataset_summary']}")
        print(f"Sequence pairs: {out['sequence_pairs']}")
        print(f"Best validation loss: {out['training']['best_val']:.6f}")
    else:
        model, train_x, train_y, input_sample, ground_truth, prediction = run_training()
        print("\nVisualizing Results...")
        plot_results(input_sample, ground_truth, prediction)


if __name__ == "__main__":
    main()

