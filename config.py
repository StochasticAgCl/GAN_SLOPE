import random
import json
import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ae_training import set_global_seed


@dataclass
class TrainConfig:
    seq_len: int = 68
    z_dim: int = 68
    g_hidden: int = 2048
    d_hidden: int = 512
    batch_size: int = 256
    g_lr: float = 2e-4
    d_lr: float = 2e-4
    betas: tuple = (0.5, 0.999)
    epochs: int = 10
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    nonneg: str = "sumfix"
    nonneg_correct: float = 2.4
    relu_restrict: float = 2.4
    temper: float = 0.5
    label_smoothing: float = 0.0
    d_updates_per_step: int = 1
    grad_clip: float | None = 5.0
    stop_d_after_epoch: int = None
    real_noise_sigma: float = 0.001
    temper_softmax: float = 1


AE_EPOCHS = 850
AE_DIMS = [68, 570, 23, 570, 68]
AE_ACTIVATION = nn.GELU
AE_LEARNING_RATE = 8.325158565947957e-06
AE_CRITERION = nn.SmoothL1Loss()
AE_OPTIMIZER = torch.optim.Adam
LAMBDA_RECONSTRUCTION = 0.42939811886786894
LAMBDA_TRIPLET = 0.6787122809724145
LAMBDA_DIRECTIONAL = 1
TRIPLET_LOSS_ENABLED = True

THRESHOLD = 4.651047954904967
CONFIG_RESOURCE_DIR = "configs"
GAN_HYPERPARAMETER_KEYS = (
    "g_lr",
    "d_lr",
    "g_hidden",
    "d_hidden",
    "epoch",
    "batch_size",
    "nonneg",
    "nonneg_correct",
    "relu_restrict",
    "label_smoothing",
)


def set_reproducible_seed(seed: int = 42) -> None:
    """Apply deterministic seed settings."""
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_global_seed(seed)


def seed_config_path(seed: int, config_dir=None) -> Path:
    """Return the project-relative config path for one seed."""
    base_dir = Path(config_dir or os.environ.get("GAN_SLOPE_CONFIG_DIR", CONFIG_RESOURCE_DIR))
    return base_dir / f"seed_{int(seed)}.json"


def load_seed_config(seed: int, config_dir=None) -> dict:
    """Load one seed config from the project config directory or package resources."""
    path = seed_config_path(seed, config_dir=config_dir)
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    elif config_dir is None and __package__:
        resource = resources.files(__package__).joinpath(CONFIG_RESOURCE_DIR, f"seed_{int(seed)}.json")
        data = json.loads(resource.read_text(encoding="utf-8"))
    else:
        raise FileNotFoundError(f"Seed config not found: {path}")
    return data


def load_seed_hyperparameters(seed: int, config_dir=None) -> dict:
    """Load the tuned GAN hyperparameters for one seed."""
    data = load_seed_config(seed, config_dir=config_dir)
    theta = dict(data.get("gan", data))
    missing = [key for key in GAN_HYPERPARAMETER_KEYS if key not in theta]
    if missing:
        raise KeyError(f"Seed {seed} config is missing GAN keys: {missing}")
    return {key: theta[key] for key in GAN_HYPERPARAMETER_KEYS}


def save_seed_config(seed: int, theta: dict, config_dir=None, objective_values=None, trial_number=None) -> Path:
    """Persist tuned GAN hyperparameters for a seed."""
    path = seed_config_path(seed, config_dir=config_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": int(seed),
        "threshold": THRESHOLD,
        "gan": {key: theta[key] for key in GAN_HYPERPARAMETER_KEYS},
    }
    if objective_values is not None:
        payload["objective_values"] = list(objective_values)
    if trial_number is not None:
        payload["trial_number"] = int(trial_number)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def build_gan_config(seed: int = 42, theta: dict | None = None, device=None, config_dir=None) -> TrainConfig:
    """Build the GAN config from a seed config or an explicit hyperparameter dict."""
    if isinstance(seed, dict) and theta is None:
        theta = seed
        seed = 42
    if theta is None:
        theta = load_seed_hyperparameters(seed, config_dir=config_dir)
    cfg = TrainConfig(
        seq_len=68,
        z_dim=68,
        epochs=theta["epoch"],
        label_smoothing=theta["label_smoothing"],
        g_lr=theta["g_lr"],
        d_lr=theta["d_lr"],
        g_hidden=theta["g_hidden"],
        d_hidden=theta["d_hidden"],
        batch_size=theta["batch_size"],
        nonneg=theta["nonneg"],
        nonneg_correct=theta["nonneg_correct"],
        relu_restrict=theta["relu_restrict"],
    )
    if device is not None:
        cfg.device = device
    return cfg
