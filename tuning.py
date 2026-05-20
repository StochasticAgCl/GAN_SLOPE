import random
from dataclasses import dataclass
import json
import os

import numpy as np
import optuna
import torch

from ae_training import AE, set_global_seed, train_AE_training_only
from config import (
    AE_ACTIVATION,
    AE_CRITERION,
    AE_DIMS,
    AE_EPOCHS,
    AE_LEARNING_RATE,
    AE_OPTIMIZER,
    LAMBDA_DIRECTIONAL,
    LAMBDA_RECONSTRUCTION,
    TrainConfig,
    save_seed_config,
)
from data_workflow import TuningPreparedData, prepare_tuning_data
from gan import generate_future, train_cgan
from plotting import plot_single_pseudotime, plot_violation_ratios
from pseudotime_spline import compute_spline_pseudotime
from violation_metrics import compute_violation_metrics


@dataclass
class BaseSlopeState:
    model_base: AE
    umap_model_base: object
    data_2d_umap_train_base: object
    train_encoded_data_base: np.ndarray
    lhistory_base: list


@dataclass
class TuningContext:
    data_bundle: TuningPreparedData
    base_state: BaseSlopeState
    device: str = "cuda"
    seed: int = 44
    ae_epochs: int = AE_EPOCHS
    show_plots: bool = False
    save_models: bool = True


def set_tuning_seed(seed=42):
    """Apply deterministic seed settings for tuning."""
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_global_seed(seed)


def build_trial_theta(trial):
    """Sample GAN hyperparameters from the Optuna search space."""
    return {
        "g_lr": trial.suggest_float("g_lr", 1e-5, 5e-4, log=True),
        "d_lr": trial.suggest_float("d_lr", 1e-5, 5e-4, log=True),
        "g_hidden": trial.suggest_int("g_hidden", 256, 2048, log=True),
        "d_hidden": trial.suggest_int("d_hidden", 256, 2048, log=True),
        "epoch": trial.suggest_int("epoch", 150, 400, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256, 512]),
        "nonneg": trial.suggest_categorical("nonneg", ["softmax"]),
        "nonneg_correct": trial.suggest_float("nonneg_correct", 0.5, 5.0),
        "relu_restrict": trial.suggest_float("relu_restrict", 0.5, 5.0),
        "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.2),
    }


def build_trial_config(theta, device=None):
    """Convert sampled Optuna parameters into a GAN training config."""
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


def export_best_trials(study, seed, output_path=None):
    """Write all Pareto-front best trials for manual selection."""
    output_path = output_path or os.path.join("tuning_results", f"seed_{int(seed)}_best_trials.json")
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    payload = {
        "seed": int(seed),
        "directions": [direction.name for direction in study.directions],
        "best_trials": [
            {
                "number": trial.number,
                "values": list(trial.values),
                "params": dict(trial.params),
            }
            for trial in study.best_trials
        ],
    }
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(f"Saved Pareto-front best trials: {output_path}")
    return output_path


def select_best_trial_by_vio_ratio(study):
    """Select the Pareto-front trial with the lowest violation-ratio objective."""
    if not study.best_trials:
        return None
    return min(study.best_trials, key=lambda trial: (trial.values[0], trial.values[1], trial.number))


def save_lowest_vio_ratio_config(study, seed, config_dir=None):
    """Save the Pareto-front trial with the lowest violation ratio to the seed config."""
    selected_trial = select_best_trial_by_vio_ratio(study)
    if selected_trial is None:
        return None
    path = save_seed_config(
        seed=seed,
        theta=selected_trial.params,
        config_dir=config_dir,
        objective_values=selected_trial.values,
        trial_number=selected_trial.number,
    )
    print(
        "Saved lowest-vio-ratio seed config: "
        f"{path} (trial={selected_trial.number}, vio_ratio={selected_trial.values[0]})"
    )
    return path


def train_base_slope_for_tuning(data_bundle, device="cuda", seed=42, ae_epochs=AE_EPOCHS):
    """Train the baseline SLOPE model before Optuna trials."""
    set_tuning_seed(seed)

    X_train_tensor = torch.tensor(data_bundle.data_fet_np, dtype=torch.float32, device=device)

    model_base = AE(dims=AE_DIMS, activation=AE_ACTIVATION).to(device)
    model_base, umap_model_base, data_2d_umap_train_base, train_encoded_data_base, lhistory_base = train_AE_training_only(
        model=model_base,
        X_train_tensor=X_train_tensor,
        train_data_identifiers=data_bundle.data_id,
        criterion=AE_CRITERION,
        optimizer_class=AE_OPTIMIZER,
        lr=AE_LEARNING_RATE,
        epochs=ae_epochs,
        lambda_reconstruction=LAMBDA_RECONSTRUCTION,
        lambda_directional=LAMBDA_DIRECTIONAL,
        directional_loss_enabled=True,
        return_losses=True,
    )

    return BaseSlopeState(
        model_base=model_base,
        umap_model_base=umap_model_base,
        data_2d_umap_train_base=data_2d_umap_train_base,
        train_encoded_data_base=train_encoded_data_base,
        lhistory_base=lhistory_base,
    )


def create_tuning_context(device="cuda", seed=42, ae_epochs=AE_EPOCHS, show_plots=False, save_models=True):
    """Prepare data and baseline SLOPE state for the tuning study."""
    data_bundle = prepare_tuning_data(random_state=seed)
    base_state = train_base_slope_for_tuning(
        data_bundle=data_bundle,
        device=device,
        seed=seed,
        ae_epochs=ae_epochs,
    )
    return TuningContext(
        data_bundle=data_bundle,
        base_state=base_state,
        device=device,
        seed=seed,
        ae_epochs=ae_epochs,
        show_plots=show_plots,
        save_models=save_models,
    )


def build_umap_frames(context, data_2d_umap_train_enhanced):
    """Build diagnosis-merged training UMAP frames used by the objective."""
    data = context.data_bundle.data
    base_state = context.base_state

    Umap_diag_data_enhanced = data_2d_umap_train_enhanced.merge(
        data[["RID", "PHC_Diagnosis", "PHC_Age_PET"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    Umap_diag_data_base = base_state.data_2d_umap_train_base.merge(
        data[["RID", "PHC_Diagnosis", "PHC_Age_PET"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    return Umap_diag_data_enhanced, Umap_diag_data_base


def evaluate_tuning_objective_outputs(
    context,
    data_2d_umap_train_enhanced,
):
    """Compute the pseudotime-derived tuning objective for one trial."""
    (
        Umap_diag_data_enhanced,
        Umap_diag_data_base,
    ) = build_umap_frames(context, data_2d_umap_train_enhanced)

    umap_enhanced_npy = Umap_diag_data_enhanced[["UMAP1", "UMAP2"]].to_numpy()
    ref_vec_enhanced = Umap_diag_data_enhanced[["PHC_Diagnosis"]].to_numpy().flatten()

    umap_base_npy = Umap_diag_data_base[["UMAP1", "UMAP2"]].to_numpy()
    ref_vec_base = Umap_diag_data_base[["PHC_Diagnosis"]].to_numpy().flatten()

    pseudotime_enhanced, tck_enhanced, _ = compute_spline_pseudotime(
        umap_enhanced_npy,
        ref_vector=ref_vec_enhanced,
        k=30,
        smooth=0.5,
        n_eval=2000,
    )
    pseudotime_base, tck_base, _ = compute_spline_pseudotime(
        umap_base_npy,
        ref_vector=ref_vec_base,
        k=30,
        smooth=0.5,
        n_eval=2000,
    )

    if context.show_plots:
        plot_single_pseudotime(
            umap_base_npy,
            pseudotime_base,
            tck_base,
            save_path=f"img/tuning_seed_{context.seed}_pseudotime_base.svg",
        )
        plot_single_pseudotime(
            umap_enhanced_npy,
            pseudotime_enhanced,
            tck_enhanced,
            save_path=f"img/tuning_seed_{context.seed}_pseudotime_enhanced.svg",
        )

    original_row = Umap_diag_data_base.shape[0]
    gan_slope_pseudo_train = Umap_diag_data_enhanced.iloc[:original_row].copy()
    gan_slope_pseudo_train["Pseudotime_Normalized"] = pseudotime_enhanced[:original_row]

    slope_pseudo_train = Umap_diag_data_base.copy()
    slope_pseudo_train["Pseudotime_Normalized"] = pseudotime_base

    data_objects = {
        "GAN_SLOPE_train": gan_slope_pseudo_train,
        "SLOPE_train": slope_pseudo_train,
    }

    thresholds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    results = compute_violation_metrics(data_objects, thresholds)
    vio_ratio_0 = results["GAN_SLOPE_train"]["vio_ratios"][0]

    if context.show_plots:
        plot_violation_ratios(thresholds, results, save_path=f"img/tuning_seed_{context.seed}_vio_ratios.svg")

    return vio_ratio_0


def objective(trial, context):
    """Evaluate one Optuna trial."""
    set_tuning_seed(context.seed)
    theta = build_trial_theta(trial)
    cfg = build_trial_config(theta, device=context.device)

    set_tuning_seed(context.seed)
    data_bundle = context.data_bundle
    G, D, d_loss, g_loss = train_cgan(cfg, data_bundle.data_fet_np, load=False)

    if context.save_models:
        torch.save(G.state_dict(), "generator.pth")
        torch.save(D.state_dict(), "discriminator.pth")

    fet_for_generat = torch.tensor(data_bundle.fet_for_generation, dtype=torch.float, device=cfg.device)
    future_fet_1 = generate_future(G, fet_for_generat, z_dim=cfg.z_dim)[0]
    future_fet_2 = generate_future(G, future_fet_1, z_dim=cfg.z_dim)[0]

    train_enhanced = np.vstack(
        [
            data_bundle.data_fet_np,
            future_fet_1.detach().cpu().numpy(),
            future_fet_2.detach().cpu().numpy(),
        ]
    )

    X_train_tensor = torch.tensor(train_enhanced, dtype=torch.float32, device=cfg.device)

    model_enhanced = AE(dims=AE_DIMS, activation=AE_ACTIVATION).to(cfg.device)
    model_enhanced, umap_model_enhanced, data_2d_umap_train_enhanced, train_encoded_data_enhanced, lhistory_enhanced = train_AE_training_only(
        model=model_enhanced,
        X_train_tensor=X_train_tensor,
        train_data_identifiers=data_bundle.enhanced_id,
        criterion=AE_CRITERION,
        optimizer_class=AE_OPTIMIZER,
        lr=AE_LEARNING_RATE,
        epochs=context.ae_epochs,
        lambda_reconstruction=LAMBDA_RECONSTRUCTION,
        lambda_directional=LAMBDA_DIRECTIONAL,
        directional_loss_enabled=True,
        return_losses=True,
    )

    vio_ratio_0 = evaluate_tuning_objective_outputs(
        context=context,
        data_2d_umap_train_enhanced=data_2d_umap_train_enhanced,
    )

    return vio_ratio_0, (g_loss + d_loss) / 2


def run_study(context, n_trials=600, output_path=None, save_selected_config=True, config_dir=None):
    """Run the multi-objective Optuna study."""
    sampler = optuna.samplers.TPESampler(seed=context.seed)
    study = optuna.create_study(directions=["minimize", "minimize"], sampler=sampler)
    study.optimize(lambda trial: objective(trial, context), n_trials=n_trials)

    for trial in study.best_trials:
        print(f"Trial ID: {trial.number}")
        print(f"Objective values: {trial.values}")
        print(f"Parameters: {trial.params}")

    export_best_trials(study, seed=context.seed, output_path=output_path)
    if save_selected_config:
        save_lowest_vio_ratio_config(study, seed=context.seed, config_dir=config_dir)

    return study
