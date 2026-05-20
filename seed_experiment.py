import os
import random
from dataclasses import dataclass, replace
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

import config as ref_config
from ae_training import AE, set_global_seed, test_AE, train_AE
from config import (
    AE_ACTIVATION,
    AE_CRITERION,
    AE_DIMS,
    AE_EPOCHS,
    AE_LEARNING_RATE,
    AE_OPTIMIZER,
    LAMBDA_DIRECTIONAL,
    LAMBDA_RECONSTRUCTION,
    THRESHOLD,
    TrainConfig,
)
from data_workflow import prepare_seed_experiment_data, select_pairs_from_filtered_visits
from gan import generate_future, train_cgan
from metrics import (
    compute_adjacent_delta_correlations,
    compute_adjacent_delta_cosine_similarity,
    rowwise_corr,
    rowwise_cosine,
    softmax_rows,
)
from plotting import (
    plot_box_scatter_kde,
    plot_generated_vs_real_separate,
    plot_single_pseudotime,
    plot_violation_ratios,
    plot_visit_distribution,
)
from pseudotime_spline import compute_spline_pseudotime
from run_pipeline import build_umap_diagnosis_frames
from violation_metrics import compute_violation_metrics


@dataclass
class SeedExperimentConfig:
    device: str = "cuda"
    ae_epochs: int = AE_EPOCHS
    show_plots: bool = True
    save_models: bool = True
    output_dir: str = "img"


def set_seed_experiment_seed(seed_code):
    """Apply deterministic seed settings for seed experiments."""
    torch.use_deterministic_algorithms(True)
    np.random.seed(seed_code)
    random.seed(seed_code)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    set_global_seed(seed_code)


def theta_for_seed(seed_code):
    """Return the tuned GAN hyperparameters for a supported seed."""
    if hasattr(ref_config, "load_seed_hyperparameters"):
        return ref_config.load_seed_hyperparameters(seed_code)
    config_path = Path(os.environ.get("GAN_SLOPE_CONFIG_DIR", "configs")) / f"seed_{int(seed_code)}.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))
    theta = dict(data.get("gan", data))
    required_keys = (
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
    missing = [key for key in required_keys if key not in theta]
    if missing:
        raise KeyError(f"Seed {seed_code} config is missing GAN keys: {missing}")
    return {key: theta[key] for key in required_keys}


def build_seed_config(seed_code, device=None):
    """Build the GAN training config for one seed."""
    theta = theta_for_seed(seed_code)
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


def train_base_slope_for_seed(bundle, config, seed_code):
    """Train the baseline SLOPE model for one seed."""
    set_seed_experiment_seed(seed_code)
    X_train_tensor = torch.tensor(bundle.data_fet_np, dtype=torch.float32, device=config.device)
    X_test_tensor = torch.tensor(bundle.test_fet_np, dtype=torch.float32, device=config.device)

    model_base = AE(dims=AE_DIMS, activation=AE_ACTIVATION).to(config.device)
    model_base, umap_model_base, data_2d_umap_train_base, train_encoded_data_base, lhistory_base = train_AE(
        model=model_base,
        X_train_tensor=X_train_tensor,
        X_test_tensor=X_test_tensor,
        train_data_identifiers=bundle.data_id,
        test_data_identifiers=bundle.test_id,
        criterion=AE_CRITERION,
        optimizer_class=AE_OPTIMIZER,
        lr=AE_LEARNING_RATE,
        epochs=config.ae_epochs,
        lambda_reconstruction=LAMBDA_RECONSTRUCTION,
        lambda_directional=LAMBDA_DIRECTIONAL,
        directional_loss_enabled=True,
        return_losses=True,
    )
    test_encodings_umap_base, encoded_test_base = test_AE(model_base, X_test_tensor, bundle.test_id, umap_model_base)
    return data_2d_umap_train_base, test_encodings_umap_base


def train_gan_and_enhanced_for_seed(bundle, config, seed_code):
    """Train the seed-specific GAN and enhanced SLOPE model."""
    set_seed_experiment_seed(seed_code)
    cfg = build_seed_config(seed_code, device=config.device)
    set_seed_experiment_seed(seed_code)
    G, D, d_loss, g_loss = train_cgan(cfg, bundle.data_fet_np, load=False)

    if config.save_models:
        torch.save(G.state_dict(), "generator.pth")
        torch.save(D.state_dict(), "discriminator.pth")

    fet_for_generat = torch.tensor(bundle.fet_for_generation, dtype=torch.float, device=cfg.device)
    future_fet_1 = generate_future(G, fet_for_generat)[0]
    future_fet_2 = generate_future(G, future_fet_1)[0]
    train_enhanced = np.vstack(
        [bundle.data_fet_np, future_fet_1.detach().cpu().numpy(), future_fet_2.detach().cpu().numpy()]
    )

    X_train_tensor = torch.tensor(train_enhanced, dtype=torch.float32, device=cfg.device)
    X_test_tensor = torch.tensor(bundle.test_fet_np, dtype=torch.float32, device=cfg.device)

    model_enhanced = AE(dims=AE_DIMS, activation=AE_ACTIVATION).to(cfg.device)
    model_enhanced, umap_model_enhanced, data_2d_umap_train_enhanced, train_encoded_data_enhanced, lhistory_enhanced = train_AE(
        model=model_enhanced,
        X_train_tensor=X_train_tensor,
        X_test_tensor=X_test_tensor,
        train_data_identifiers=bundle.enhanced_id,
        test_data_identifiers=bundle.test_id,
        criterion=AE_CRITERION,
        optimizer_class=AE_OPTIMIZER,
        lr=AE_LEARNING_RATE,
        epochs=config.ae_epochs,
        lambda_reconstruction=LAMBDA_RECONSTRUCTION,
        lambda_directional=LAMBDA_DIRECTIONAL,
        directional_loss_enabled=True,
        return_losses=True,
    )
    test_encodings_umap, encoded_test = test_AE(model_enhanced, X_test_tensor, bundle.test_id, umap_model_enhanced)
    return G, data_2d_umap_train_enhanced, test_encodings_umap, d_loss, g_loss


def compute_seed_pseudotime_results(
    bundle,
    data_2d_umap_train_base,
    test_encodings_umap_base,
    data_2d_umap_train_enhanced,
    test_encodings_umap,
    config,
):
    """Compute pseudotime outputs and violation metrics for one seed."""
    (
        Umap_diag_data_enhanced,
        Umap_diag_data_base,
        Umap_diag_data_enhanced_test,
        Umap_diag_data_base_test,
    ) = build_umap_diagnosis_frames(
        bundle,
        data_2d_umap_train_base,
        test_encodings_umap_base,
        data_2d_umap_train_enhanced,
        test_encodings_umap,
    )

    umap_enhanced_npy = Umap_diag_data_enhanced[["UMAP1", "UMAP2"]].to_numpy()
    umap_enhanced_test_npy = Umap_diag_data_enhanced_test[["UMAP1", "UMAP2"]].to_numpy()
    ref_vec_enhanced = Umap_diag_data_enhanced[["PHC_Diagnosis"]].to_numpy().flatten()

    umap_base_npy = Umap_diag_data_base[["UMAP1", "UMAP2"]].to_numpy()
    umap_base_test_npy = Umap_diag_data_base_test[["UMAP1", "UMAP2"]].to_numpy()
    ref_vec_base = Umap_diag_data_base[["PHC_Diagnosis"]].to_numpy().flatten()

    pseudotime_enhanced, tck_enhanced, filp_enhanced = compute_spline_pseudotime(
        umap_enhanced_npy,
        ref_vector=ref_vec_enhanced,
        k=30,
        smooth=0.5,
        n_eval=2000,
    )
    pseudotime_base, tck_base, flip_base = compute_spline_pseudotime(
        umap_base_npy,
        ref_vector=ref_vec_base,
        k=30,
        smooth=0.5,
        n_eval=2000,
    )

    if config.show_plots:
        plot_single_pseudotime(
            umap_base_npy,
            pseudotime_base,
            tck_base,
            save_path=f"{config.output_dir}/seed_pseudotime_base.svg",
        )
        plot_single_pseudotime(
            umap_enhanced_npy,
            pseudotime_enhanced,
            tck_enhanced,
            save_path=f"{config.output_dir}/seed_pseudotime_enhanced.svg",
        )

    test_pseudotime_enhanced, _, _ = compute_spline_pseudotime(
        umap_enhanced_test_npy,
        k=10,
        smooth=0.5,
        n_eval=2000,
        saved_tck=tck_enhanced,
    )
    if filp_enhanced:
        test_pseudotime_enhanced = 1 - test_pseudotime_enhanced

    test_pseudotime_base, _, _ = compute_spline_pseudotime(
        umap_base_test_npy,
        k=10,
        smooth=0.5,
        n_eval=2000,
        saved_tck=tck_base,
    )
    if flip_base:
        test_pseudotime_base = 1 - test_pseudotime_base

    original_row = Umap_diag_data_base.shape[0]
    gan_slope_pseudo_train = Umap_diag_data_enhanced.iloc[:original_row].copy()
    gan_slope_pseudo_train["Pseudotime_Normalized"] = pseudotime_enhanced[:original_row]
    gan_slope_pseudo_test = Umap_diag_data_enhanced_test.copy()
    gan_slope_pseudo_test["Pseudotime_Normalized"] = test_pseudotime_enhanced
    slope_pseudo_train = Umap_diag_data_base.copy()
    slope_pseudo_train["Pseudotime_Normalized"] = pseudotime_base
    slope_pseudo_test = Umap_diag_data_base_test.copy()
    slope_pseudo_test["Pseudotime_Normalized"] = test_pseudotime_base

    data_objects = {
        "GAN_SLOPE_train": gan_slope_pseudo_train,
        "GAN_SLOPE_test": gan_slope_pseudo_test,
        "SLOPE_train": slope_pseudo_train,
        "SLOPE_test": slope_pseudo_test,
    }
    thresholds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25]
    results = compute_violation_metrics(data_objects, thresholds)
    if config.show_plots:
        plot_violation_ratios(thresholds, results, save_path=f"{config.output_dir}/vio_ratios.svg")
    return results


def run_seed_experiment(seed_code, config=None):
    """Run one seed experiment and return violation results."""
    config = config or SeedExperimentConfig()
    os.makedirs(config.output_dir, exist_ok=True)
    os.makedirs("img", exist_ok=True)

    bundle = prepare_seed_experiment_data(seed_code=seed_code, threshold=THRESHOLD)
    if config.show_plots:
        plot_visit_distribution(bundle.data, save_path=f"{config.output_dir}/distribution.svg")

    data_2d_umap_train_base, test_encodings_umap_base = train_base_slope_for_seed(bundle, config, seed_code)
    G, data_2d_umap_train_enhanced, test_encodings_umap, d_loss, g_loss = train_gan_and_enhanced_for_seed(
        bundle,
        config,
        seed_code,
    )
    if config.show_plots:
        plot_generated_vs_real_separate(
            data_2d_umap_train_enhanced,
            bundle.data,
            save_path=f"{config.output_dir}/Gen_real_separate.svg",
        )

    results = compute_seed_pseudotime_results(
        bundle=bundle,
        data_2d_umap_train_base=data_2d_umap_train_base,
        test_encodings_umap_base=test_encodings_umap_base,
        data_2d_umap_train_enhanced=data_2d_umap_train_enhanced,
        test_encodings_umap=test_encodings_umap,
        config=config,
    )

    run_seed_generation_quality(bundle, G, seed_code, config)
    return results


def run_seed_generation_quality(bundle, G, seed_code, config):
    """Run generation-quality evaluation and optional plots."""
    selected_cols = ["RID", "PHC_Age_PET"] + [col for col in bundle.df.columns if col.startswith(("CTX_RH", "CTX_LH"))]
    df_cl = bundle.df.dropna(subset=["PHC_CENTILOIDS"]).copy()
    cl_stats = (
        df_cl.sort_values(["RID", "PHC_Age_PET"])
        .groupby("RID")
        .agg(
            n_visits=("PHC_CENTILOIDS", "size"),
            first_cl=("PHC_CENTILOIDS", "first"),
            last_cl=("PHC_CENTILOIDS", "last"),
        )
    )
    qualified_ids = cl_stats[
        (cl_stats["n_visits"] > 1)
        & (cl_stats["last_cl"] - cl_stats["first_cl"] >= 20)
        & (cl_stats["last_cl"] >= 10)
    ].index

    n_total = len(qualified_ids)
    n_in_df = qualified_ids.isin(bundle.test_data["RID"]).sum()
    ratio = n_in_df / n_total if n_total > 0 else 0
    print(f"Ratio in the testing set: {ratio:.4f} ({n_in_df}/{n_total})")

    train_metrics = evaluate_seed_split_generation_quality(
        G=G,
        split_name="train",
        split_data=bundle.train_data,
        selected_cols=selected_cols,
        qualified_ids=qualified_ids,
        ctx_cols=bundle.ctx_cols,
        threshold=THRESHOLD,
        seed_code=seed_code,
    )
    test_metrics = evaluate_seed_split_generation_quality(
        G=G,
        split_name="test",
        split_data=bundle.test_data,
        selected_cols=selected_cols,
        qualified_ids=qualified_ids,
        ctx_cols=bundle.ctx_cols,
        threshold=THRESHOLD,
        seed_code=seed_code,
    )

    corr_rand_train, corr_hat_train, corr_real_delta_train, cosine_rand_train, cosine_hat_train, cosine_real_delta_train = train_metrics
    corr_rand_test, corr_hat_test, corr_real_delta_test, cosine_rand_test, cosine_hat_test, cosine_real_delta_test = test_metrics

    if config.show_plots:
        labels = ["Random (Train)", "Random (Test)", "Generated (Train)", "Generated (Test)", "Real (Train)", "Real (Test)"]
        plot_box_scatter_kde(
            arrays=[corr_rand_train, corr_rand_test, corr_hat_train, corr_hat_test, corr_real_delta_train, corr_real_delta_test],
            x_titles=labels,
            img_title="Pearson Correlation of Different Samples",
            y_title="Pearson Correlation",
            save_path=f"{config.output_dir}/correlation.svg",
        )
        plot_box_scatter_kde(
            arrays=[cosine_rand_train, cosine_rand_test, cosine_hat_train, cosine_hat_test, cosine_real_delta_train, cosine_real_delta_test],
            x_titles=labels,
            img_title="Cosine Similarity of Different Samples",
            y_title="Cosine Similarity",
            save_path=f"{config.output_dir}/cosine.svg",
        )


def evaluate_seed_split_generation_quality(G, split_name, split_data, selected_cols, qualified_ids, ctx_cols, threshold, seed_code):
    """Evaluate generated deltas with the seed-specific RNG state."""
    df_q = split_data[split_data["RID"].isin(qualified_ids)].copy()
    df_q = df_q.sort_values(["RID", "PHC_Age_PET"])
    split_data_selected = split_data[selected_cols]
    df_for_corr = split_data_selected[split_data_selected["RID"].isin(qualified_ids)].copy()

    corr_real_delta = compute_adjacent_delta_correlations(df_for_corr)
    cosine_real_delta = compute_adjacent_delta_cosine_similarity(df_for_corr)
    X_first, X_last = select_pairs_from_filtered_visits(df_q, ctx_cols, threshold)

    set_seed_experiment_seed(seed_code)
    X_delta = X_last - X_first
    X_gen = generate_future(G, torch.tensor(X_first, dtype=torch.float))[0].cpu().numpy()
    X_delta_hat = X_gen - X_first

    sum_target = THRESHOLD
    n_samples, n_features = X_delta.shape
    rng = np.random.default_rng(seed_code)
    Z = rng.standard_normal(size=(n_samples, n_features))
    W = softmax_rows(Z)
    X_delta_rand = W * sum_target
    X_delta_average = np.full((n_samples, n_features), sum_target / n_features, dtype=float)

    from cleanfid.fid import fid_from_feats

    fid_model = fid_from_feats(X_last, X_delta_hat + X_first)
    fid_rand = fid_from_feats(X_last, X_delta_rand + X_first)
    fid_avg = fid_from_feats(X_last, X_delta_average + X_first)

    print("\n=== FID summary (merge step1+step2; lower is better) ===")
    print(f"{'model (future1+future2)':>28s} : {fid_model:.6f}")
    print(f"{'rand  (softmax baseline)':>28s} : {fid_rand:.6f}")
    print(f"{'avg   (uniform baseline)':>28s} : {fid_avg:.6f}")

    corr_rand = rowwise_corr(X_delta_rand, X_delta)
    corr_hat = rowwise_corr(X_delta_hat, X_delta)
    cosine_rand = rowwise_cosine(X_delta_rand, X_delta)
    cosine_hat = rowwise_cosine(X_delta_hat, X_delta)
    return corr_rand, corr_hat, corr_real_delta, cosine_rand, cosine_hat, cosine_real_delta


def plot_seed_summary(all_results, output_path="img/vio_ratios_3.svg"):
    """Plot the mean and min-max range across seed experiments."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    thresholds = np.array([0.0, 0.05, 0.1, 0.15, 0.2, 0.25])
    color_map = {
        "GAN_SLOPE_train": "#1f77b4",
        "GAN_SLOPE_test": "#2ca02c",
        "SLOPE_train": "#d62728",
        "SLOPE_test": "#ffbf00",
    }

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, base_color in color_map.items():
        seed_vals = []
        for seed in all_results:
            seed_vals.append(all_results[seed][name]["vio_ratios"])
        seed_vals = np.array(seed_vals)
        mean_vals = seed_vals.mean(axis=0)
        min_vals = seed_vals.min(axis=0)
        max_vals = seed_vals.max(axis=0)

        ax.fill_between(thresholds, min_vals, max_vals, color=base_color, alpha=0.18)
        ax.plot(
            thresholds,
            mean_vals,
            linestyle="--",
            marker="o",
            markersize=4,
            linewidth=1.2,
            color=base_color,
            label=name,
        )

    ax.set_xlabel("Tolerance threshold", fontsize=14)
    ax.set_ylabel("Violation ratio", fontsize=14)
    ax.tick_params(axis="x", labelsize=12)
    ax.tick_params(axis="y", labelsize=12)
    ax.legend(fontsize=13)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_seed_experiments(seeds=(42, 43, 44), config=None):
    """Run all requested seed experiments and produce the seed summary plot."""
    config = config or SeedExperimentConfig()
    per_seed_config = replace(config, show_plots=False)
    all_results = {}
    for seed in seeds:
        all_results[seed] = run_seed_experiment(seed, config=per_seed_config)
    if config.show_plots:
        plot_seed_summary(all_results)
    return all_results
