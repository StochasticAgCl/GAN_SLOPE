import math
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.lines import Line2D
from scipy.interpolate import splev
from scipy.stats import gaussian_kde, rankdata


def ensure_parent_dir(path):
    """Create the parent directory for an output path when one is specified."""
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)


def plot_visit_distribution(data, save_path="img/distribution.svg"):
    ensure_parent_dir(save_path)
    record_counts = data.groupby("RID").size()
    distribution = record_counts.value_counts().sort_index()

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(distribution.index, distribution.values)
    ax.set_xlabel("Number of Visits per Subject", fontsize=12)
    ax.set_ylabel("Number of Subjects", fontsize=12)
    ax.set_title("Distribution of Record Counts", fontsize=13)
    ax.set_xticks(distribution.index)
    ax.tick_params(axis="x", labelsize=10)
    ax.tick_params(axis="y", labelsize=10)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_rank_match(X_hat, X_true, cols=4, point_size=10, save_path=None):
    N, D = X_hat.shape
    rows = math.ceil(N / cols)

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(N):
        ax = axes[i]
        a = X_hat[i]
        b = X_true[i]

        rank_a = rankdata(a, method="ordinal")
        rank_b = rankdata(b, method="ordinal")

        ax.scatter(rank_a, rank_b, s=point_size, alpha=0.7)
        ax.plot([1, D], [1, D], linestyle="--")
        ax.set_title(f"Sample {i}")
        ax.set_xlabel("Rank(X_delta_hat)")
        ax.set_ylabel("Rank(X_delta)")
        ax.set_xlim(1, D)
        ax.set_ylim(1, D)

    for j in range(N, len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    if save_path is not None:
        ensure_parent_dir(save_path)
        fig.savefig(save_path)
    plt.close(fig)


def plot_box_scatter_kde(
    arrays,
    x_titles,
    img_title,
    y_title,
    save_path,
    colors=None,
    figsize=(7, 5),
    showfliers=False,
    scatter_jitter=0.04,
    scatter_size=18,
    scatter_alpha=0.45,
    box_alpha=0.5,
    kde_width=0.25,
    kde_min_n=5,
    dpi=300,
    facecolor="white",
    transparent=False,
    seed=0,
):
    """Plot boxplots, jittered points, and symmetric KDE outlines."""
    if len(arrays) == 0:
        raise ValueError("arrays cannot be empty.")
    if len(arrays) != len(x_titles):
        raise ValueError(f"arrays length ({len(arrays)}) must equal x_titles length ({len(x_titles)}).")

    if colors is not None and len(colors) != len(arrays):
        raise ValueError(f"colors length ({len(colors)}) must equal arrays length ({len(arrays)}).")

    data = []
    finite_data = []
    nan_counts = []
    for a in arrays:
        a = np.asarray(a).ravel()
        n_nan = np.sum(~np.isfinite(a))
        nan_counts.append(int(n_nan))
        data.append(a)
        finite_data.append(a[np.isfinite(a)])

    print("NaN/Inf counts per array:", nan_counts)

    if colors is None:
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(len(arrays))]

    out_dir = os.path.dirname(save_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(figsize=figsize)

    bp = ax.boxplot(
        finite_data,
        patch_artist=True,
        widths=0.5,
        showfliers=showfliers,
        medianprops=dict(linewidth=2),
        boxprops=dict(linewidth=1.5),
        whiskerprops=dict(linewidth=1.5),
        capprops=dict(linewidth=1.5),
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(box_alpha)

    for i, y in enumerate(finite_data, start=1):
        if len(y) == 0:
            continue
        x = rng.normal(i, scatter_jitter, size=len(y))
        ax.scatter(x, y, s=scatter_size, alpha=scatter_alpha, color=colors[i - 1], zorder=3)

    for i, y in enumerate(finite_data, start=1):
        if len(y) < kde_min_n:
            continue

        kde = gaussian_kde(y)
        y_grid = np.linspace(y.min(), y.max(), 200)
        density = kde(y_grid)

        if density.max() > 0:
            density = density / density.max() * kde_width

        ax.plot(i + density, y_grid, color=colors[i - 1], linewidth=2, alpha=0.9)
        ax.plot(i - density, y_grid, color=colors[i - 1], linewidth=2, alpha=0.9)

    ax.set_xticks(range(1, len(x_titles) + 1))
    ax.set_xticklabels(x_titles, fontsize=11, rotation=30, ha="right")
    ax.set_ylabel(y_title, fontsize=13)
    ax.tick_params(axis="y", labelsize=11)
    ax.set_title(img_title, fontsize=14)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(save_path, bbox_inches="tight", dpi=dpi, facecolor=facecolor, transparent=transparent)
    plt.close(fig)


def plot_generated_vs_real_separate(data_2d_umap_train_enhanced, data, save_path="img/Gen_real_separate.svg"):
    ensure_parent_dir(save_path)
    df = data_2d_umap_train_enhanced.copy()
    merged = df.merge(data[["RID", "PHC_Diagnosis", "PHC_Age_PET", "real"]], on=["RID", "PHC_Age_PET"], how="left")

    mask_real1 = merged["real"].eq(1)
    m1 = merged[mask_real1].copy()
    m0 = merged[~mask_real1].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)

    axes[0].scatter(m0["UMAP1"], m0["UMAP2"], s=8, alpha=0.8, c="lightgray", edgecolors="none")
    axes[0].set_title("Generated Samples")
    axes[0].set_xlabel("UMAP1", fontsize=12)
    axes[0].set_ylabel("UMAP2", fontsize=12)

    m1 = m1[m1["PHC_Diagnosis"].isin([1, 2, 3])]
    set1_colors = plt.get_cmap("Set1").colors[:3]
    cmap = ListedColormap(set1_colors)
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)

    axes[1].scatter(
        m1["UMAP1"],
        m1["UMAP2"],
        c=m1["PHC_Diagnosis"].astype(int),
        cmap=cmap,
        norm=norm,
        s=8,
        alpha=0.8,
        edgecolors="none",
    )
    axes[1].set_title("Real samples by PHC Diagnosis")
    axes[1].set_xlabel("UMAP1", fontsize=12)

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label="Normal", markerfacecolor=set1_colors[0], markersize=6),
        Line2D([0], [0], marker="o", color="w", label="MCI", markerfacecolor=set1_colors[1], markersize=6),
        Line2D([0], [0], marker="o", color="w", label="AD", markerfacecolor=set1_colors[2], markersize=6),
    ]

    axes[1].legend(handles=legend_elements, title="PHC Diagnosis", loc="best", frameon=True)

    for ax in axes:
        ax.set_box_aspect(1)

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_single_pseudotime(umap_npy, pseudotime, tck, save_path):
    ensure_parent_dir(save_path)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.set_title("Spline-based Pseudotime")
    scatter = ax.scatter(umap_npy[:, 0], umap_npy[:, 1], c=pseudotime, cmap="Blues", vmin=0, vmax=1, alpha=0.6)
    u_curve = np.linspace(0, 1, 1000)
    x_curve, y_curve = splev(u_curve, tck)
    ax.plot(x_curve, y_curve, color="red", linewidth=2, label="Fitted Spline")
    fig.colorbar(scatter, ax=ax, label="Pseudotime")
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_trajectory_panel(
    data_2d_umap_train_enhanced,
    Umap_diag_data_enhanced_test,
    test_encodings_umap,
    data,
    umap_enhanced_npy,
    pseudotime_enhanced,
    tck_enhanced,
    save_path="img/trajectory_vis_1.svg",
):
    ensure_parent_dir(save_path)
    TITLE_FS = 14
    LABEL_FS = 13
    TICK_FS = 12
    LEGEND_FS = 11
    LEGEND_TITLE_FS = 11

    def style_axes(ax, title):
        ax.set_title(title, fontsize=TITLE_FS)
        ax.set_xlabel("UMAP1", fontsize=LABEL_FS)
        ax.set_ylabel("UMAP2", fontsize=LABEL_FS)
        ax.tick_params(labelsize=TICK_FS)

    fig, axs = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

    ax = axs[0, 0]
    style_axes(ax, "Continuous staging score")
    scatter = ax.scatter(
        umap_enhanced_npy[:, 0],
        umap_enhanced_npy[:, 1],
        c=pseudotime_enhanced,
        cmap="Blues",
        vmin=0,
        vmax=1,
        alpha=0.6,
        edgecolors="none",
    )
    u_curve = np.linspace(0, 1, 1000)
    x_curve, y_curve = splev(u_curve, tck_enhanced)
    ax.plot(x_curve, y_curve, color="red", linewidth=2, label="Fitted Spline")
    cb = fig.colorbar(scatter, ax=ax)
    cb.set_label("Staging score", fontsize=LABEL_FS)
    cb.ax.tick_params(labelsize=TICK_FS)
    ax.legend(frameon=True, fontsize=LEGEND_FS)

    ax = axs[0, 1]
    df = data_2d_umap_train_enhanced.copy()
    merged = df.merge(data[["RID", "PHC_Age_PET", "real"]], on=["RID", "PHC_Age_PET"], how="left")
    color_real = "#1F78B4"
    color_gen = "#FF7F00"
    alpha_val = 0.45
    mask_real = merged["real"].eq(1)
    mask_gen = merged["real"].isna()
    ax.scatter(
        merged.loc[mask_real, "UMAP1"],
        merged.loc[mask_real, "UMAP2"],
        c=color_real,
        s=8,
        alpha=alpha_val,
        edgecolors="none",
        zorder=1,
    )
    ax.scatter(
        merged.loc[mask_gen, "UMAP1"],
        merged.loc[mask_gen, "UMAP2"],
        c=color_gen,
        s=8,
        alpha=alpha_val,
        edgecolors="none",
        zorder=3,
    )
    legend_elements = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Generated",
            markerfacecolor=color_gen,
            markeredgecolor="none",
            markersize=6,
            alpha=0.8,
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            color="w",
            label="Real",
            markerfacecolor=color_real,
            markeredgecolor="none",
            markersize=6,
            alpha=0.8,
        ),
    ]
    ax.legend(handles=legend_elements, loc="best", frameon=True, fontsize=LEGEND_FS, title_fontsize=LEGEND_TITLE_FS)
    style_axes(ax, "Real and generated samples (training)")

    ax = axs[1, 0]
    df_test = Umap_diag_data_enhanced_test.copy()
    df_test = df_test.dropna(subset=["UMAP1", "UMAP2", "PHC_Diagnosis"]).copy()
    diag = df_test["PHC_Diagnosis"].astype(int).to_numpy()
    valid_mask = np.isin(diag, [1, 2, 3])
    df_plot = df_test.loc[valid_mask].copy()
    diag_plot = df_plot["PHC_Diagnosis"].astype(int).to_numpy()
    set1_colors = plt.get_cmap("Set1").colors[:3]
    cmap = ListedColormap(list(set1_colors))
    norm = BoundaryNorm([0.5, 1.5, 2.5, 3.5], cmap.N)
    ax.scatter(
        df_plot["UMAP1"].to_numpy(),
        df_plot["UMAP2"].to_numpy(),
        c=diag_plot,
        cmap=cmap,
        norm=norm,
        s=8,
        alpha=0.9,
        edgecolors="none",
        zorder=2,
    )
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", label="CN", markerfacecolor=set1_colors[0], markersize=6),
        Line2D([0], [0], marker="o", color="w", label="MCI", markerfacecolor=set1_colors[1], markersize=6),
        Line2D([0], [0], marker="o", color="w", label="AD", markerfacecolor=set1_colors[2], markersize=6),
    ]
    ax.legend(handles=legend_elements, loc="best", frameon=True, fontsize=LEGEND_FS, title_fontsize=LEGEND_TITLE_FS)
    style_axes(ax, "Samples in testing set")

    ax = axs[1, 1]
    df = data_2d_umap_train_enhanced.copy()
    cols_to_merge = ["RID", "PHC_Age_PET", "real", "PHC_Diagnosis"]
    merged = df.merge(data[cols_to_merge], on=["RID", "PHC_Age_PET"], how="left")
    merged_plot = merged.dropna(subset=["UMAP1", "UMAP2", "PHC_Age_PET"]).copy()
    ax.scatter(
        merged_plot["UMAP1"].to_numpy(),
        merged_plot["UMAP2"].to_numpy(),
        c="lightgray",
        s=8,
        alpha=0.35,
        edgecolors="none",
        zorder=1,
    )

    rids_gen = np.array([5241, 6328], dtype=int)
    available_gen = np.intersect1d(rids_gen, merged_plot["RID"].dropna().astype(int).unique())
    if len(available_gen) == 0:
        raise ValueError("RID 5241 and 6328 were not found in merged_plot.")

    gen_palette = ["#1F78B4", "#33A02C", "#6A3D9A", "#A6CEE3"]
    gen_colors = [gen_palette[i % len(gen_palette)] for i in range(len(available_gen))]
    handles = []
    labels = []
    arrowprops_gen = dict(arrowstyle="->", lw=2.6, alpha=0.95, linestyle="--")

    for i, rid in enumerate(available_gen):
        color = gen_colors[i]
        sub = merged_plot[merged_plot["RID"].astype(int) == int(rid)].copy()
        sub = sub.sort_values("PHC_Age_PET")
        xs = sub["UMAP1"].to_numpy()
        ys = sub["UMAP2"].to_numpy()
        if len(xs) < 2:
            continue
        sc = ax.scatter(xs, ys, s=60, facecolors="white", edgecolors=[color], linewidths=2.2, zorder=4)
        for j in range(len(xs) - 1):
            ax.annotate("", xy=(xs[j + 1], ys[j + 1]), xytext=(xs[j], ys[j]), arrowprops={**arrowprops_gen, "color": color}, zorder=5)
        handles.append(sc)
        labels.append(f"Subject {len(labels)+1} (augmented)")

    test_df = test_encodings_umap.copy()
    test_merged = test_df.merge(data[cols_to_merge], on=["RID", "PHC_Age_PET"], how="left")
    test_merged_plot = test_merged.dropna(subset=["UMAP1", "UMAP2", "PHC_Age_PET"]).copy()
    rid_list = np.array([106, 4272], dtype=int)
    available_real = np.intersect1d(rid_list, test_merged_plot["RID"].dropna().astype(int).unique())
    if len(available_real) == 0:
        raise ValueError("The requested real trajectory RIDs were not found in test_merged_plot.")

    real_palette = ["#E31A1C", "#FF7F00", "#FB9A99", "#FDBF6F", "#B15928"]
    real_colors = [real_palette[i % len(real_palette)] for i in range(len(available_real))]
    arrowprops_real = dict(arrowstyle="->", lw=2.8, alpha=0.95)

    for i, rid in enumerate(available_real):
        color = real_colors[i]
        sub = test_merged_plot[test_merged_plot["RID"].astype(int) == int(rid)].copy()
        sub = sub.sort_values("PHC_Age_PET")
        xs = sub["UMAP1"].to_numpy()
        ys = sub["UMAP2"].to_numpy()
        if len(xs) < 2:
            continue
        sc = ax.scatter(xs, ys, s=60, facecolors="white", edgecolors=[color], linewidths=2.6, zorder=6)
        for j in range(len(xs) - 1):
            ax.annotate("", xy=(xs[j + 1], ys[j + 1]), xytext=(xs[j], ys[j]), arrowprops={**arrowprops_real, "color": color}, zorder=7)
        handles.append(sc)
        labels.append(f"Subject {len(labels)+1} (real)")

    ax.legend(handles, labels, loc="best", frameon=True, fontsize=LEGEND_FS, title_fontsize=LEGEND_TITLE_FS)
    style_axes(ax, "Real and generated longitudinal follow-up visits ")
    fig.savefig(save_path)
    plt.close(fig)


def plot_violation_ratios(thresholds, results, save_path="img/vio_ratios.svg"):
    ensure_parent_dir(save_path)
    fig, ax = plt.subplots()
    for key, vals in results.items():
        ax.plot(thresholds, vals["vio_ratios"], marker="o", label=key)

    ax.set_xlabel("vio_threshold")
    ax.set_ylabel("vio_ratios")
    ax.set_title("vio_ratios for all datasets")
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)
