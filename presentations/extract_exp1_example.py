"""Re-train FNO2d and GeoThermalOp_MultiRes_PINO with the exact Exp 1 protocol and save one test pond (thermal env)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from thermal.experiments import _coarsen_pond_batch, _set_seed
from thermal.operators_2d import FNO2dSurrogate, GeoThermalOperator, masked_water_mse, pde_steady_residual_loss
from thermal.pond_physics import generate_synthetic_cooling_pond_dataset

OUT = Path("presentations/data")
SEED, N, EPOCHS, BATCH = 42, 140, 65, 16

_set_seed(SEED)
ds = generate_synthetic_cooling_pond_dataset(n_samples=N, grid_size=64, dx_m=45.0, seed=SEED, warmup_hours=36.0, step_hours=6.0)
sp_raw, f_raw, target = ds["spatial_inputs"], ds["forcing_scalars"], ds["target_steady"]
water, outfall, intake = ds["water_mask"], ds["outfall_mask"], ds["intake_mask"]
n_tr, n_val = int(0.70 * N), int(0.15 * N)
tr, va, te = slice(0, n_tr), slice(n_tr, n_tr + n_val), slice(n_tr + n_val, N)
f_norm = (f_raw - f_raw[tr].mean(0, keepdim=True)) / f_raw[tr].std(0, keepdim=True).clamp_min(1e-4)


def prep(sp, fr):
    B, _, H, W = sp.shape
    return torch.cat([sp[:, 0:3], sp[:, 3:5] / 0.20], dim=1), fr[:, 0].view(B, 1, 1, 1).expand(B, 1, H, W)


def train(ctor, multires, pino):
    _set_seed(SEED)
    model = ctor()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    best, best_state = float("inf"), None
    for ep in range(EPOCHS):
        model.train()
        perm = torch.arange(0, n_tr)[torch.randperm(n_tr)]
        for s in range(0, n_tr, BATCH):
            bi = perm[s : s + BATCH]
            sp_b, tgt_b, w_b, out_b, in_b = sp_raw[bi], target[bi], water[bi], outfall[bi], intake[bi]
            x_in, anc = prep(sp_b, f_raw[bi])
            opt.zero_grad()
            pred = model(x_in, forcing=f_norm[bi], anchor=anc)
            loss = masked_water_mse(pred, tgt_b, w_b)
            if pino:
                in_m, out_m = (in_b > 0.5).float(), (out_b > 0.5).float()
                avg = lambda a, m: (a * m).sum(dim=(-2, -1)) / m.sum(dim=(-2, -1)).clamp_min(1.0)
                loss_aux = F.mse_loss(avg(pred, in_m), avg(tgt_b, in_m)) + 0.5 * F.mse_loss(avg(pred, out_m), avg(tgt_b, out_m))
                fr = f_raw[bi]
                loss_pde = pde_steady_residual_loss(
                    pred_temp=pred, water_mask=w_b, outfall_mask=out_b, vx=sp_b[:, 3], vy=sp_b[:, 4],
                    t_eq=fr[:, 0], k_s=fr[:, 1], depth=fr[:, 2], diffusivity=fr[:, 3], dx_m=45.0,
                )
                loss = loss + 0.35 * loss_aux + 0.03 * loss_pde
            if multires and ep % 2 == 0:
                c_res = 32 if ep % 4 == 0 else 16
                sp_c, tgt_c, w_c, _, _ = _coarsen_pond_batch(sp_b, tgt_b, w_b, out_b, in_b, c_res)
                x_c, anc_c = prep(sp_c, f_raw[bi])
                loss = loss + 0.5 * masked_water_mse(model(x_c, forcing=f_norm[bi], anchor=anc_c), tgt_c, w_c)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            x_v, anc_v = prep(sp_raw[va], f_raw[va])
            v = float(masked_water_mse(model(x_v, forcing=f_norm[va], anchor=anc_v), target[va], water[va]).item())
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model.eval()


models = {
    "FNO2d_Repaired": train(lambda: FNO2dSurrogate(in_channels=5, forcing_dim=5, modes=12, width=28, n_layers=3), False, False),
    "GeoThermalOp_MultiRes_PINO": train(lambda: GeoThermalOperator(in_channels=5, forcing_dim=5, modes=12, width=28, n_layers=4), True, True),
}

out, rmse = {}, {}
with torch.no_grad():
    for res in (64, 8):
        sp_c, tgt_c, w_c, _, _ = _coarsen_pond_batch(sp_raw[te], target[te], water[te], outfall[te], intake[te], res)
        x_c, anc_c = prep(sp_c, f_raw[te])
        out[f"truth_{res}"] = tgt_c[0, 0].numpy()
        out[f"water_{res}"] = w_c[0, 0].numpy()
        for name, m in models.items():
            pred = m(x_c, forcing=f_norm[te], anchor=anc_c)
            out[f"{name}_{res}"] = pred[0, 0].numpy()
            wm = w_c > 0.5
            rmse[f"{name}_{res}x{res}"] = float(torch.sqrt(((pred - tgt_c)[wm] ** 2).mean()))
    out["outfall_64"] = outfall[te][0, 0].numpy()
    out["intake_64"] = intake[te][0, 0].numpy()
np.savez(OUT / "exp1_example_pond.npz", **out)
(OUT / "exp1_example_rmse.json").write_text(json.dumps(rmse, indent=2))
print(rmse)
