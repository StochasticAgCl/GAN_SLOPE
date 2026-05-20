import argparse
import os
import sys

from seed_experiment import SeedExperimentConfig, run_seed_experiments
from data_workflow import DEFAULT_DETAILED_DATA_PATH, DEFAULT_SIMPLE_DATA_PATH


def running_as_script():
    """Return True when this file is being executed by Python as a script."""
    return os.path.basename(sys.argv[0]) == "run_seed_experiments.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run repeated seed analysis.")
    parser.add_argument("--device", default="cuda", help="Execution device. Use 'cuda' for GPU runs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44], help="Seed codes to run.")
    parser.add_argument("--detailed-data", default=DEFAULT_DETAILED_DATA_PATH, help="Path to the detailed amyloid PET CSV.")
    parser.add_argument("--simple-data", default=DEFAULT_SIMPLE_DATA_PATH, help="Path to the simple amyloid PET CSV.")
    parser.add_argument("--ae-epochs", type=int, default=None, help="Override AE epochs for smoke tests.")
    parser.add_argument("--no-plots", action="store_true", help="Disable plotting for unattended runs.")
    parser.add_argument("--no-save-models", action="store_true", help="Disable generator/discriminator checkpoint writes.")
    args = parser.parse_args(sys.argv[1:] if argv is None and running_as_script() else (argv or []))

    os.makedirs("img", exist_ok=True)
    os.makedirs("pseudotime_files", exist_ok=True)
    os.environ["AMY_DETAILED_DATA"] = args.detailed_data
    os.environ["AMY_SIMPLE_DATA"] = args.simple_data

    config_kwargs = {
        "device": args.device,
        "show_plots": not args.no_plots,
        "save_models": not args.no_save_models,
    }
    if args.ae_epochs is not None:
        config_kwargs["ae_epochs"] = args.ae_epochs
    config = SeedExperimentConfig(**config_kwargs)
    return run_seed_experiments(seeds=tuple(args.seeds), config=config)


if __name__ == "__main__":
    main()
