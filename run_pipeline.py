import argparse
import os
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import config as ref_config
from ae_training import AE, test_AE, train_AE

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
    set_reproducible_seed,
)
from data_workflow import (
    DEFAULT_DETAILED_DATA_PATH,
    DEFAULT_SIMPLE_DATA_PATH,
    build_feature_views,
    load_filtered_data,
    prepare_pipeline_data,
    select_pairs_from_filtered_visits,
    split_train_test,
)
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
    plot_trajectory_panel,
    plot_violation_ratios,
    plot_visit_distribution,
)
from pseudotime_spline import compute_spline_pseudotime
from violation_metrics import compute_violation_metrics


def running_as_script():
    """Return True when this file is being executed by Python as a script."""
    return os.path.basename(sys.argv[0]) == "run_pipeline.py"


def parse_pipeline_args(argv):
    """Parse command-line options for the pipeline entrypoint."""
    parser = argparse.ArgumentParser(description="Run the residual-GAN SLOPE analysis pipeline.")
    parser.add_argument("--seed", type=int, default=42, help="Seed used for data split, training, and GAN config.")
    parser.add_argument("--detailed-data", default=DEFAULT_DETAILED_DATA_PATH, help="Path to the detailed amyloid PET CSV.")
    parser.add_argument("--simple-data", default=DEFAULT_SIMPLE_DATA_PATH, help="Path to the simple amyloid PET CSV.")
    return parser.parse_args(argv)


def load_pipeline_seed_hyperparameters(seed):
    """Load GAN hyperparameters for one seed."""
    if hasattr(ref_config, "load_seed_hyperparameters"):
        return ref_config.load_seed_hyperparameters(seed)
    config_path = Path(os.environ.get("GAN_SLOPE_CONFIG_DIR", "configs")) / f"seed_{int(seed)}.json"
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
        raise KeyError(f"Seed {seed} config is missing GAN keys: {missing}")
    return {key: theta[key] for key in required_keys}


def build_pipeline_gan_config(seed=42, device=None):
    """Build the GAN training config from a seed JSON file."""
    theta = load_pipeline_seed_hyperparameters(seed)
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


def train_base_slope(bundle, seed=42):
    """Train the baseline SLOPE autoencoder on the CUDA device."""
    set_reproducible_seed(seed)
    X_train_tensor = torch.tensor(bundle.data_fet_np, dtype=torch.float32, device="cuda")
    X_test_tensor = torch.tensor(bundle.test_fet_np, dtype=torch.float32, device="cuda")

    model_base = AE(dims=AE_DIMS, activation=AE_ACTIVATION).to("cuda")
    model_base, umap_model_base, data_2d_umap_train_base, train_encoded_data_base, lhistory_base = train_AE(
        model=model_base,
        X_train_tensor=X_train_tensor,
        X_test_tensor=X_test_tensor,
        train_data_identifiers=bundle.data_id,
        test_data_identifiers=bundle.test_id,
        criterion=AE_CRITERION,
        optimizer_class=AE_OPTIMIZER,
        lr=AE_LEARNING_RATE,
        epochs=AE_EPOCHS,
        lambda_reconstruction=LAMBDA_RECONSTRUCTION,
        lambda_directional=LAMBDA_DIRECTIONAL,
        directional_loss_enabled=True,
        return_losses=True,
    )
    test_encodings_umap_base, encoded_test_base = test_AE(model_base, X_test_tensor, bundle.test_id, umap_model_base)
    return model_base, umap_model_base, data_2d_umap_train_base, train_encoded_data_base, lhistory_base, test_encodings_umap_base, encoded_test_base


def train_gan_and_enhanced_slope(bundle, seed=42):
    """Train the GAN, generate follow-ups, and train the enhanced SLOPE model."""
    set_reproducible_seed(seed)
    cfg = build_pipeline_gan_config(seed=seed)
    set_reproducible_seed(seed)

    G, D, d_loss, g_loss = train_cgan(cfg, bundle.data_fet_np, load=False)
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
        epochs=AE_EPOCHS,
        lambda_reconstruction=LAMBDA_RECONSTRUCTION,
        lambda_directional=LAMBDA_DIRECTIONAL,
        directional_loss_enabled=True,
        return_losses=True,
    )

    test_encodings_umap, encoded_test = test_AE(model_enhanced, X_test_tensor, bundle.test_id, umap_model_enhanced)
    return (
        cfg,
        G,
        D,
        d_loss,
        g_loss,
        train_enhanced,
        model_enhanced,
        umap_model_enhanced,
        data_2d_umap_train_enhanced,
        train_encoded_data_enhanced,
        lhistory_enhanced,
        test_encodings_umap,
        encoded_test,
    )


def build_umap_diagnosis_frames(bundle, data_2d_umap_train_base, test_encodings_umap_base, data_2d_umap_train_enhanced, test_encodings_umap):
    Umap_diag_data_enhanced = data_2d_umap_train_enhanced.merge(
        bundle.data[["RID", "PHC_Diagnosis", "PHC_Age_PET"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    Umap_diag_data_base = data_2d_umap_train_base.merge(
        bundle.data[["RID", "PHC_Diagnosis", "PHC_Age_PET"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    Umap_diag_data_enhanced_test = test_encodings_umap.merge(
        bundle.data[["RID", "PHC_Diagnosis", "PHC_Age_PET"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    Umap_diag_data_base_test = test_encodings_umap_base.merge(
        bundle.data[["RID", "PHC_Diagnosis", "PHC_Age_PET"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    return Umap_diag_data_enhanced, Umap_diag_data_base, Umap_diag_data_enhanced_test, Umap_diag_data_base_test


def run_pseudotime_and_plots(
    bundle,
    data_2d_umap_train_base,
    test_encodings_umap_base,
    data_2d_umap_train_enhanced,
    test_encodings_umap,
):
    """Run plotting and spline pseudotime analysis."""
    plot_generated_vs_real_separate(data_2d_umap_train_enhanced, bundle.data)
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

    plot_single_pseudotime(umap_base_npy, pseudotime_base, tck_base, save_path="img/pseudotime_base.svg")
    plot_single_pseudotime(umap_enhanced_npy, pseudotime_enhanced, tck_enhanced, save_path="img/pseudotime_enhanced.svg")
    plot_trajectory_panel(
        data_2d_umap_train_enhanced=data_2d_umap_train_enhanced,
        Umap_diag_data_enhanced_test=Umap_diag_data_enhanced_test,
        test_encodings_umap=test_encodings_umap,
        data=bundle.data,
        umap_enhanced_npy=umap_enhanced_npy,
        pseudotime_enhanced=pseudotime_enhanced,
        tck_enhanced=tck_enhanced,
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
    sum_vio_ratio = sum(results["GAN_SLOPE_test"]["vio_ratios"])
    plot_violation_ratios(thresholds, results, save_path="img/vio_ratios.svg")
    return sum_vio_ratio


def evaluate_split_generation_quality(G, split_name, split_data, selected_cols, qualified_ids, ctx_cols, threshold, seed=42):
    df_q = split_data[split_data["RID"].isin(qualified_ids)].copy()
    df_q = df_q.sort_values(["RID", "PHC_Age_PET"])
    split_data_selected = split_data[selected_cols]
    df_for_corr = split_data_selected[split_data_selected["RID"].isin(qualified_ids)].copy()

    corr_real_delta = compute_adjacent_delta_correlations(df_for_corr)
    cosine_real_delta = compute_adjacent_delta_cosine_similarity(df_for_corr)
    X_first, X_last = select_pairs_from_filtered_visits(df_q, ctx_cols, threshold)

    set_reproducible_seed(seed)
    X_delta = X_last - X_first
    X_gen = generate_future(G, torch.tensor(X_first, dtype=torch.float))[0].cpu().numpy()
    X_delta_hat = X_gen - X_first

    sum_target = THRESHOLD
    n_samples, n_features = X_delta.shape
    rng = np.random.default_rng(seed)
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


def run_generation_quality_evaluation(G, seed=42):
    """Run generation-quality evaluation and plotting."""
    data, data_simple = load_filtered_data()
    df = data.merge(
        data_simple[["RID", "PHC_Age_PET", "PHC_CENTILOIDS"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    selected_cols = ["RID", "PHC_Age_PET"] + [col for col in df.columns if col.startswith(("CTX_RH", "CTX_LH"))]
    df, train_data, test_data, single_ids = split_train_test(df)
    build_feature_views(train_data, test_data, single_ids)
    ctx_cols = df.columns[df.columns.str.startswith(("CTX_RH", "CTX_LH"))].tolist()

    df_cl = df.dropna(subset=["PHC_CENTILOIDS"]).copy()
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
    n_in_df = qualified_ids.isin(test_data["RID"]).sum()
    ratio = n_in_df / n_total if n_total > 0 else 0
    print(f"Ratio in the testing set: {ratio:.4f} ({n_in_df}/{n_total})")

    train_metrics = evaluate_split_generation_quality(
        G=G,
        split_name="train",
        split_data=train_data,
        selected_cols=selected_cols,
        qualified_ids=qualified_ids,
        ctx_cols=ctx_cols,
        threshold=THRESHOLD,
        seed=seed,
    )
    test_metrics = evaluate_split_generation_quality(
        G=G,
        split_name="test",
        split_data=test_data,
        selected_cols=selected_cols,
        qualified_ids=qualified_ids,
        ctx_cols=ctx_cols,
        threshold=THRESHOLD,
        seed=seed,
    )

    corr_rand_train, corr_hat_train, corr_real_delta_train, cosine_rand_train, cosine_hat_train, cosine_real_delta_train = train_metrics
    corr_rand_test, corr_hat_test, corr_real_delta_test, cosine_rand_test, cosine_hat_test, cosine_real_delta_test = test_metrics

    corr_arrays = [corr_rand_train, corr_rand_test, corr_hat_train, corr_hat_test, corr_real_delta_train, corr_real_delta_test]
    labels = ["Random (train)", "Random (test)", "Generated (train)", "Generated (test)", "Real (train)", "Real (test)"]
    plot_box_scatter_kde(
        arrays=corr_arrays,
        x_titles=labels,
        img_title="",
        y_title="Pearson correlation",
        save_path="img/correlation.svg",
    )

    cosine_arrays = [
        cosine_rand_train,
        cosine_rand_test,
        cosine_hat_train,
        cosine_hat_test,
        cosine_real_delta_train,
        cosine_real_delta_test,
    ]
    plot_box_scatter_kde(
        arrays=cosine_arrays,
        x_titles=labels,
        img_title="",
        y_title="Cosine similarity",
        save_path="img/cosine.svg",
    )


def main(seed=42, argv=None):
    if argv is None and isinstance(seed, (list, tuple)):
        argv = seed
        seed = 42
    if argv is None and running_as_script():
        argv = sys.argv[1:]
    if argv is not None:
        args = parse_pipeline_args(argv)
        seed = args.seed
        os.environ["AMY_DETAILED_DATA"] = args.detailed_data
        os.environ["AMY_SIMPLE_DATA"] = args.simple_data

    os.makedirs("img", exist_ok=True)
    os.makedirs("pseudotime_files", exist_ok=True)
    bundle = prepare_pipeline_data(THRESHOLD)
    plot_visit_distribution(bundle.data)

    _, _, data_2d_umap_train_base, _, _, test_encodings_umap_base, _ = train_base_slope(bundle, seed=seed)
    (
        cfg,
        G,
        D,
        d_loss,
        g_loss,
        train_enhanced,
        model_enhanced,
        umap_model_enhanced,
        data_2d_umap_train_enhanced,
        train_encoded_data_enhanced,
        lhistory_enhanced,
        test_encodings_umap,
        encoded_test,
    ) = train_gan_and_enhanced_slope(bundle, seed=seed)

    run_pseudotime_and_plots(
        bundle=bundle,
        data_2d_umap_train_base=data_2d_umap_train_base,
        test_encodings_umap_base=test_encodings_umap_base,
        data_2d_umap_train_enhanced=data_2d_umap_train_enhanced,
        test_encodings_umap=test_encodings_umap,
    )
    run_generation_quality_evaluation(G, seed=seed)


if __name__ == "__main__":
    main()
