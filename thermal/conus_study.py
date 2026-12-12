from __future__ import annotations

import argparse
from pathlib import Path

from thermal.conus_figures_ops import generate_all_conus_figures
from thermal.conus_observational import (
    DEFAULT_DATA_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RESULTS_PATH,
    merge_study_results,
    run_all_observational,
    run_exp_h_cems_observational,
)
from thermal.conus_operators import (
    run_all_operators,
    run_exp_g_ecostress_diurnal_fusion,
    run_exp_h_cems_operators,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CONUS cooling-pond thermal study analyses, 2D neural operator benchmarks, and figure generation."
    )
    parser.add_argument(
        "--stage",
        choices=["observational", "operators", "ecostress", "cems", "figures", "all"],
        default="all",
        help="Study stage to execute (default: all).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--epochs-d", type=int, default=28)
    parser.add_argument("--epochs-e", type=int, default=32)
    parser.add_argument("--cems-mode", type=str, default="hybrid_tau")
    parser.add_argument("--update-v2-checkpoints", action="store_true")
    args = parser.parse_args()

    if args.stage in ("observational", "all"):
        run_all_observational(data_dir=args.data_dir, raw_dir=args.raw_dir, out_path=args.results_path)
    if args.stage in ("operators", "all"):
        run_all_operators(
            data_dir=args.data_dir,
            raw_dir=args.raw_dir,
            out_path=args.results_path,
            epochs_d=args.epochs_d,
            epochs_e=args.epochs_e,
        )
    if args.stage == "ecostress":
        exp_g = run_exp_g_ecostress_diurnal_fusion(
            data_dir=args.data_dir,
            raw_dir=args.raw_dir,
            epochs=max(args.epochs_e, 36),
            epochs_cv=args.epochs_d,
        )
        merge_study_results({"exp_g_ecostress_diurnal_fusion": exp_g}, out_path=args.results_path)
    if args.stage == "cems":
        exp_h_obs = run_exp_h_cems_observational(data_dir=args.data_dir, raw_dir=args.raw_dir)
        best_mode = args.cems_mode
        if best_mode == "auto":
            best_mode = str(exp_h_obs["h3_first_law_monthly_vs_cems"]["best_cems_first_law_mode"])
        exp_h_ops = run_exp_h_cems_operators(
            data_dir=args.data_dir,
            raw_dir=args.raw_dir,
            cems_mode=best_mode,
            epochs=max(args.epochs_e, 36),
            epochs_cv=args.epochs_d,
            update_v2_checkpoints=bool(args.update_v2_checkpoints),
        )
        merge_study_results(
            {
                "exp_h_cems_observational": exp_h_obs,
                "exp_h_cems_operators": exp_h_ops,
            },
            out_path=args.results_path,
        )
    if args.stage in ("figures", "all"):
        paths = generate_all_conus_figures(
            data_dir=args.data_dir,
            results_path=args.results_path,
            fig_dir=args.fig_dir,
        )
        for p in paths:
            print(f"Generated: {p}")


if __name__ == "__main__":
    main()
