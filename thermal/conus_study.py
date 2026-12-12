from __future__ import annotations

import argparse
from pathlib import Path

from thermal.conus_figures_ops import generate_all_conus_figures
from thermal.conus_observational import (
    DEFAULT_DATA_DIR,
    DEFAULT_RAW_DIR,
    DEFAULT_RESULTS_PATH,
    run_all_observational,
)
from thermal.conus_operators import run_all_operators, run_exp_g_ecostress_diurnal_fusion


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run CONUS cooling-pond thermal study analyses, 2D neural operator benchmarks, and figure generation."
    )
    parser.add_argument(
        "--stage",
        choices=["observational", "operators", "ecostress", "figures", "all"],
        default="all",
        help="Study stage to execute (default: all).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--results-path", type=Path, default=DEFAULT_RESULTS_PATH)
    parser.add_argument("--fig-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--epochs-d", type=int, default=28)
    parser.add_argument("--epochs-e", type=int, default=32)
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
        from thermal.conus_observational import merge_study_results

        exp_g = run_exp_g_ecostress_diurnal_fusion(
            data_dir=args.data_dir,
            raw_dir=args.raw_dir,
            epochs=max(args.epochs_e, 36),
            epochs_cv=args.epochs_d,
        )
        merge_study_results({"exp_g_ecostress_diurnal_fusion": exp_g}, out_path=args.results_path)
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
