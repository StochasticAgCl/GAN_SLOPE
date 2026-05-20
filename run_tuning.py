import argparse
import os
import sys

from tuning import AE_EPOCHS, create_tuning_context, run_study
from data_workflow import DEFAULT_DETAILED_DATA_PATH, DEFAULT_SIMPLE_DATA_PATH


def running_as_script():
    """Return True when this file is being executed by Python as a script."""
    return os.path.basename(sys.argv[0]) == "run_tuning.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run GAN hyperparameter tuning.")
    parser.add_argument("--device", default="cuda", help="Execution device. Use 'cuda' for GPU runs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for the tuning workflow.")
    parser.add_argument("--detailed-data", default=DEFAULT_DETAILED_DATA_PATH, help="Path to the detailed amyloid PET CSV.")
    parser.add_argument("--simple-data", default=DEFAULT_SIMPLE_DATA_PATH, help="Path to the simple amyloid PET CSV.")
    parser.add_argument("--n-trials", type=int, default=600, help="Number of Optuna trials.")
    parser.add_argument("--ae-epochs", type=int, default=AE_EPOCHS, help="AE epochs for baseline and trial models.")
    parser.add_argument("--no-plots", action="store_true", help="Accepted for compatibility; tuning does not render plots.")
    parser.add_argument("--no-save-models", action="store_true", help="Disable generator/discriminator checkpoint writes.")
    parser.add_argument(
        "--output",
        default=None,
        help="JSON path for all Pareto-front best trials. Defaults to tuning_results/seed_<seed>_best_trials.json.",
    )
    parser.add_argument("--config-dir", default=None, help="Directory for selected seed config output. Defaults to configs/.")
    parser.add_argument(
        "--no-save-selected-config",
        action="store_true",
        help="Do not write the lowest-vio-ratio Pareto-front trial to configs/seed_<seed>.json.",
    )
    if argv is None:
        argv = sys.argv[1:] if running_as_script() else []
    args = parser.parse_args(argv)

    os.makedirs("img", exist_ok=True)
    os.makedirs("pseudotime_files", exist_ok=True)
    os.environ["AMY_DETAILED_DATA"] = args.detailed_data
    os.environ["AMY_SIMPLE_DATA"] = args.simple_data
    context = create_tuning_context(
        device=args.device,
        seed=args.seed,
        ae_epochs=args.ae_epochs,
        show_plots=False,
        save_models=not args.no_save_models,
    )
    return run_study(
        context,
        n_trials=args.n_trials,
        output_path=args.output,
        save_selected_config=not args.no_save_selected_config,
        config_dir=args.config_dir,
    )


if __name__ == "__main__":
    main()
