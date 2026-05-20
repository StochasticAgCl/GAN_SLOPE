from dataclasses import dataclass
import os

import numpy as np
import pandas as pd


DEFAULT_DETAILED_DATA_PATH = "data/ADSP_PHC_PET_Amyloid_Detailed_22Aug2025.csv"
DEFAULT_SIMPLE_DATA_PATH = "data/ADSP_PHC_PET_Amyloid_Simple_22Aug2025.csv"


def get_data_paths():
    """Return the detailed and simple amyloid data paths for the current run."""
    detailed_path = os.environ.get("AMY_DETAILED_DATA", DEFAULT_DETAILED_DATA_PATH)
    simple_path = os.environ.get("AMY_SIMPLE_DATA", DEFAULT_SIMPLE_DATA_PATH)
    return detailed_path, simple_path


@dataclass
class PreparedData:
    data: pd.DataFrame
    data_simple: pd.DataFrame
    df: pd.DataFrame
    train_data: pd.DataFrame
    test_data: pd.DataFrame
    train_fet: pd.DataFrame
    test_fet: pd.DataFrame
    train_id: pd.DataFrame
    test_id: pd.DataFrame
    data_id: pd.DataFrame
    data_fet_np: np.ndarray
    test_fet_np: np.ndarray
    single_ids: pd.Index
    single_id: pd.DataFrame
    single_id_step_1: pd.DataFrame
    single_id_step_2: pd.DataFrame
    enhanced_id: pd.DataFrame
    fet_for_generation: np.ndarray
    ctx_cols: list
    X_first: np.ndarray
    X_last: np.ndarray


@dataclass
class TuningPreparedData:
    data: pd.DataFrame
    data_simple: pd.DataFrame
    df: pd.DataFrame
    train_data: pd.DataFrame
    train_fet: pd.DataFrame
    train_id: pd.DataFrame
    data_id: pd.DataFrame
    data_fet_np: np.ndarray
    single_ids: pd.Index
    single_id: pd.DataFrame
    single_id_step_1: pd.DataFrame
    single_id_step_2: pd.DataFrame
    enhanced_id: pd.DataFrame
    fet_for_generation: np.ndarray


def load_filtered_data():
    """Load and filter the amyloid PET data."""
    detailed_path, simple_path = get_data_paths()
    data = pd.read_csv(detailed_path)
    data = data[(data["PHC_Race"] == 5) & (data["PHC_Ethnicity"] == 2) & (data["PHC_TRACER"] == "FBP")]
    data["real"] = 1
    data_simple = pd.read_csv(simple_path)

    data_fet = data.loc[:, data.columns.str.startswith(("CTX_RH", "CTX_LH"))]
    data_fet = data_fet.dropna()
    data = data.loc[data_fet.index]
    return data, data_simple


def split_train_test(df):
    """Split subjects with a fixed random state and a subject-level rule."""
    df = df.sort_values(["RID", "PHC_Age_PET"])
    visit_stats = df.groupby("RID").agg(n=("PHC_Age_PET", "size"))
    multi_ids = visit_stats.index[visit_stats["n"] > 1]
    single_ids = visit_stats.index[visit_stats["n"] == 1]
    test_ids = visit_stats.loc[multi_ids].sample(frac=0.5, random_state=42).index
    test_data = df[df["RID"].isin(test_ids)]
    train_data = df[~df["RID"].isin(test_ids)]
    return df, train_data, test_data, single_ids


def split_train_test_with_seed(df, random_state):
    """Split subjects with a caller-provided seed and a subject-level rule."""
    df = df.sort_values(["RID", "PHC_Age_PET"])
    visit_stats = df.groupby("RID").agg(n=("PHC_Age_PET", "size"))
    multi_ids = visit_stats.index[visit_stats["n"] > 1]
    single_ids = visit_stats.index[visit_stats["n"] == 1]
    test_ids = visit_stats.loc[multi_ids].sample(frac=0.5, random_state=random_state).index
    test_data = df[df["RID"].isin(test_ids)]
    train_data = df[~df["RID"].isin(test_ids)]
    return df, train_data, test_data, single_ids


def build_feature_views(train_data, test_data, single_ids):
    """Create feature matrices and generated-visit identifiers."""
    train_fet = train_data.loc[:, train_data.columns.str.startswith(("CTX_RH", "CTX_LH"))]
    train_id = train_data.loc[train_fet.index][["RID", "PHC_Age_PET"]]
    test_fet = test_data.loc[:, test_data.columns.str.startswith(("CTX_RH", "CTX_LH"))]
    test_id = test_data.loc[test_fet.index][["RID", "PHC_Age_PET"]]

    data_id = train_id.reset_index(drop=True)
    test_id = test_id.reset_index(drop=True)
    data_fet_np = np.array(train_fet)
    test_fet_np = np.array(test_fet)

    single_row = train_id.index.get_indexer(train_id.index[train_id["RID"].isin(single_ids)])
    fet_for_generation = data_fet_np[single_row]
    single_id = train_id[train_id["RID"].isin(single_ids)]
    single_id_step_1 = single_id.copy()
    single_id_step_1["PHC_Age_PET"] += 1
    single_id_step_2 = single_id_step_1.copy()
    single_id_step_2["PHC_Age_PET"] += 1

    enhanced_id = pd.concat([train_id, single_id_step_1, single_id_step_2], ignore_index=True)
    return (
        train_fet,
        test_fet,
        train_id,
        test_id,
        data_id,
        data_fet_np,
        test_fet_np,
        single_id,
        single_id_step_1,
        single_id_step_2,
        enhanced_id,
        fet_for_generation,
    )


def build_tuning_feature_views(train_data, single_ids):
    """Create tuning feature matrices and generated-visit identifiers."""
    train_fet = train_data.loc[:, train_data.columns.str.startswith(("CTX_RH", "CTX_LH"))]
    train_id = train_data.loc[train_fet.index][["RID", "PHC_Age_PET"]]

    data_id = train_id.reset_index(drop=True)
    data_fet_np = np.array(train_fet)

    single_row = train_id.index.get_indexer(train_id.index[train_id["RID"].isin(single_ids)])
    fet_for_generation = data_fet_np[single_row]
    single_id = train_id[train_id["RID"].isin(single_ids)]
    single_id_step_1 = single_id.copy()
    single_id_step_1["PHC_Age_PET"] += 1
    single_id_step_2 = single_id_step_1.copy()
    single_id_step_2["PHC_Age_PET"] += 1

    enhanced_id = pd.concat([train_id, single_id_step_1, single_id_step_2], ignore_index=True)
    return (
        train_fet,
        train_id,
        data_id,
        data_fet_np,
        single_id,
        single_id_step_1,
        single_id_step_2,
        enhanced_id,
        fet_for_generation,
    )


def split_tuning_training_data(df, random_state):
    """Return tuning training rows using the subject-level split rule."""
    df = df.sort_values(["RID", "PHC_Age_PET"])
    visit_stats = df.groupby("RID").agg(n=("PHC_Age_PET", "size"))
    multi_ids = visit_stats.index[visit_stats["n"] > 1]
    single_ids = visit_stats.index[visit_stats["n"] == 1]
    heldout_ids = visit_stats.loc[multi_ids].sample(frac=0.5, random_state=random_state).index
    train_data = df[~df["RID"].isin(heldout_ids)]
    return df, train_data, single_ids


def select_pairs_from_filtered_visits(df_q, ctx_cols, threshold):
    """Select first and matched follow-up visits from an already filtered dataframe."""
    df_q = df_q.sort_values(["RID", "PHC_Age_PET"])

    df_first = df_q.groupby("RID", as_index=False).first()
    df_first = df_first[["RID", "PHC_Age_PET"] + ctx_cols].copy()
    df_first = df_first.rename(columns={"PHC_Age_PET": "first_age"})
    df_first = df_first.rename(columns={c: f"{c}__first" for c in ctx_cols})

    df_m = df_q.merge(df_first, on="RID", how="left")
    follow_mat = df_m[ctx_cols].to_numpy()
    first_mat = df_m[[f"{c}__first" for c in ctx_cols]].to_numpy()
    df_m["delta_sum"] = (follow_mat - first_mat).sum(axis=1)

    df_follow = df_m[df_m["PHC_Age_PET"] > df_m["first_age"]].copy()
    df_follow["delta_dist"] = (df_follow["delta_sum"] - threshold).abs()

    df_last_new = (
        df_follow.sort_values(["RID", "delta_dist", "PHC_Age_PET"], ascending=[True, True, False])
        .groupby("RID", as_index=False)
        .first()
    )

    df_first_out = df_q.sort_values(["RID", "PHC_Age_PET"]).groupby("RID", as_index=False).first()
    df_first_out = df_first_out[df_first_out["RID"].isin(df_last_new["RID"])].copy()
    df_first_out = df_first_out.set_index("RID").loc[df_last_new["RID"]].reset_index()

    X_first = df_first_out[ctx_cols].to_numpy()
    X_last = df_last_new[ctx_cols].to_numpy()
    return X_first, X_last


def select_generation_reference_pairs(df, ctx_cols, threshold, min_centiloid_delta, min_last_centiloid):
    """Select qualified subjects, then choose first and matched follow-up visits."""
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
        & (cl_stats["last_cl"] - cl_stats["first_cl"] >= min_centiloid_delta)
        & (cl_stats["last_cl"] >= min_last_centiloid)
    ].index

    df_q = df[df["RID"].isin(qualified_ids)].copy()
    X_first, X_last = select_pairs_from_filtered_visits(df_q, ctx_cols, threshold)
    return qualified_ids, X_first, X_last


def prepare_pipeline_data(threshold):
    """Build the shared data objects used by training and plotting."""
    data, data_simple = load_filtered_data()
    df = data.merge(
        data_simple[["RID", "PHC_Age_PET", "PHC_CENTILOIDS"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    df, train_data, test_data, single_ids = split_train_test(df)
    (
        train_fet,
        test_fet,
        train_id,
        test_id,
        data_id,
        data_fet_np,
        test_fet_np,
        single_id,
        single_id_step_1,
        single_id_step_2,
        enhanced_id,
        fet_for_generation,
    ) = build_feature_views(train_data, test_data, single_ids)

    ctx_cols = df.columns[df.columns.str.startswith(("CTX_RH", "CTX_LH"))].tolist()
    _, X_first, X_last = select_generation_reference_pairs(
        df=df,
        ctx_cols=ctx_cols,
        threshold=threshold,
        min_centiloid_delta=30,
        min_last_centiloid=0,
    )

    return PreparedData(
        data=data,
        data_simple=data_simple,
        df=df,
        train_data=train_data,
        test_data=test_data,
        train_fet=train_fet,
        test_fet=test_fet,
        train_id=train_id,
        test_id=test_id,
        data_id=data_id,
        data_fet_np=data_fet_np,
        test_fet_np=test_fet_np,
        single_ids=single_ids,
        single_id=single_id,
        single_id_step_1=single_id_step_1,
        single_id_step_2=single_id_step_2,
        enhanced_id=enhanced_id,
        fet_for_generation=fet_for_generation,
        ctx_cols=ctx_cols,
        X_first=X_first,
        X_last=X_last,
    )


def prepare_seed_experiment_data(seed_code, threshold):
    """Build data objects for one seed experiment."""
    data, data_simple = load_filtered_data()
    df = data.merge(
        data_simple[["RID", "PHC_Age_PET", "PHC_CENTILOIDS"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    df, train_data, test_data, single_ids = split_train_test_with_seed(df, random_state=seed_code)
    (
        train_fet,
        test_fet,
        train_id,
        test_id,
        data_id,
        data_fet_np,
        test_fet_np,
        single_id,
        single_id_step_1,
        single_id_step_2,
        enhanced_id,
        fet_for_generation,
    ) = build_feature_views(train_data, test_data, single_ids)

    ctx_cols = df.columns[df.columns.str.startswith(("CTX_RH", "CTX_LH"))].tolist()
    _, X_first, X_last = select_generation_reference_pairs(
        df=df,
        ctx_cols=ctx_cols,
        threshold=threshold,
        min_centiloid_delta=30,
        min_last_centiloid=0,
    )

    return PreparedData(
        data=data,
        data_simple=data_simple,
        df=df,
        train_data=train_data,
        test_data=test_data,
        train_fet=train_fet,
        test_fet=test_fet,
        train_id=train_id,
        test_id=test_id,
        data_id=data_id,
        data_fet_np=data_fet_np,
        test_fet_np=test_fet_np,
        single_ids=single_ids,
        single_id=single_id,
        single_id_step_1=single_id_step_1,
        single_id_step_2=single_id_step_2,
        enhanced_id=enhanced_id,
        fet_for_generation=fet_for_generation,
        ctx_cols=ctx_cols,
        X_first=X_first,
        X_last=X_last,
    )


def prepare_tuning_data(random_state=42):
    """Build data objects used by the tuning workflow."""
    detailed_path, simple_path = get_data_paths()
    data = pd.read_csv(detailed_path)
    data = data[(data["PHC_Race"] == 5) & (data["PHC_Ethnicity"] == 2) & (data["PHC_TRACER"] == "FBP")]
    data_simple = pd.read_csv(simple_path)

    data_fet = data.loc[:, data.columns.str.startswith(("CTX_RH", "CTX_LH"))]
    data_fet = data_fet.dropna()
    data = data.loc[data_fet.index]

    df = data.merge(
        data_simple[["RID", "PHC_Age_PET", "PHC_CENTILOIDS"]],
        on=["RID", "PHC_Age_PET"],
        how="left",
    )
    df, train_data, single_ids = split_tuning_training_data(df, random_state=random_state)
    (
        train_fet,
        train_id,
        data_id,
        data_fet_np,
        single_id,
        single_id_step_1,
        single_id_step_2,
        enhanced_id,
        fet_for_generation,
    ) = build_tuning_feature_views(train_data, single_ids)

    return TuningPreparedData(
        data=data,
        data_simple=data_simple,
        df=df,
        train_data=train_data,
        train_fet=train_fet,
        train_id=train_id,
        data_id=data_id,
        data_fet_np=data_fet_np,
        single_ids=single_ids,
        single_id=single_id,
        single_id_step_1=single_id_step_1,
        single_id_step_2=single_id_step_2,
        enhanced_id=enhanced_id,
        fet_for_generation=fet_for_generation,
    )
