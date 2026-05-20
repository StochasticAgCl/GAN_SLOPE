import numpy as np
from scipy.stats import rankdata


def compute_adjacent_delta_correlations(
    df,
    id_col="RID",
    age_col="PHC_Age_PET",
    feature_prefixes=("CTX_RH", "CTX_LH"),
    min_records=3,
    drop_nan=False,
):
    feature_cols = [c for c in df.columns if c.startswith(feature_prefixes)]

    if len(feature_cols) == 0:
        raise ValueError("No feature columns found for the requested prefixes.")

    counts = df[id_col].value_counts()
    valid_ids = counts[counts >= min_records].index
    df_valid = df[df[id_col].isin(valid_ids)]

    corr_list = []

    for _, g in df_valid.groupby(id_col, sort=False):
        g = g.sort_values(age_col, kind="mergesort")
        X = g[feature_cols].to_numpy(dtype=float)
        D = np.diff(X, axis=0)

        for i in range(D.shape[0] - 1):
            a, b = D[i], D[i + 1]
            m = np.isfinite(a) & np.isfinite(b)
            a2, b2 = a[m], b[m]

            if a2.size < 2:
                corr = np.nan
            else:
                sa, sb = a2.std(ddof=1), b2.std(ddof=1)
                if sa == 0 or sb == 0:
                    corr = np.nan
                else:
                    corr = np.corrcoef(a2, b2)[0, 1]

            corr_list.append(corr)

    corr_arr = np.asarray(corr_list, dtype=float)

    if drop_nan:
        corr_arr = corr_arr[np.isfinite(corr_arr)]

    return corr_arr


def compute_adjacent_delta_cosine_similarity(
    df,
    id_col="RID",
    age_col="PHC_Age_PET",
    feature_prefixes=("CTX_RH", "CTX_LH"),
    min_records=3,
    drop_nan=False,
):
    feature_cols = [c for c in df.columns if c.startswith(feature_prefixes)]

    if len(feature_cols) == 0:
        raise ValueError("No feature columns found for the requested prefixes.")

    counts = df[id_col].value_counts()
    valid_ids = counts[counts >= min_records].index
    df_valid = df[df[id_col].isin(valid_ids)]

    sim_list = []

    for _, g in df_valid.groupby(id_col, sort=False):
        g = g.sort_values(age_col, kind="mergesort")
        X = g[feature_cols].to_numpy(dtype=float)
        D = np.diff(X, axis=0)

        for i in range(D.shape[0] - 1):
            a, b = D[i], D[i + 1]
            m = np.isfinite(a) & np.isfinite(b)
            a2, b2 = a[m], b[m]

            if a2.size < 2:
                sim = np.nan
            else:
                na = np.linalg.norm(a2)
                nb = np.linalg.norm(b2)

                if na == 0 or nb == 0:
                    sim = np.nan
                else:
                    sim = np.dot(a2, b2) / (na * nb)

            sim_list.append(sim)

    sim_arr = np.asarray(sim_list, dtype=float)

    if drop_nan:
        sim_arr = sim_arr[np.isfinite(sim_arr)]

    return sim_arr


def rowwise_corr(A, B, eps=1e-8):
    A = A - A.mean(axis=1, keepdims=True)
    B = B - B.mean(axis=1, keepdims=True)

    num = np.sum(A * B, axis=1)
    den = np.sqrt(np.sum(A**2, axis=1) * np.sum(B**2, axis=1)) + eps

    return num / den


def rowwise_spearman(A, B, eps=1e-8):
    A_rank = np.apply_along_axis(rankdata, 1, A)
    B_rank = np.apply_along_axis(rankdata, 1, B)

    A_rank = A_rank - A_rank.mean(axis=1, keepdims=True)
    B_rank = B_rank - B_rank.mean(axis=1, keepdims=True)

    num = np.sum(A_rank * B_rank, axis=1)
    den = np.sqrt(np.sum(A_rank**2, axis=1) * np.sum(B_rank**2, axis=1)) + eps

    return num / den


def rowwise_cosine(A, B, eps=1e-8):
    num = np.sum(A * B, axis=1)
    den = np.sqrt(np.sum(A**2, axis=1) * np.sum(B**2, axis=1)) + eps
    return num / den


def topn_jaccard(A, B, N):
    idx_A = np.argsort(A, axis=1)[:, -N:]
    idx_B = np.argsort(B, axis=1)[:, -N:]

    scores = []
    for i in range(A.shape[0]):
        setA = set(idx_A[i])
        setB = set(idx_B[i])
        scores.append(len(setA & setB) / len(setA | setB))
    return np.array(scores)


def top_set_with_ties_rowwise(X, N):
    sets = []
    for i in range(X.shape[0]):
        x = X[i]
        t = np.partition(x, -N)[-N]
        sets.append(set(np.flatnonzero(x >= t)))
    return sets


def rowwise_topN_jaccard(A, B, N):
    A_sets = top_set_with_ties_rowwise(A, N)
    B_sets = top_set_with_ties_rowwise(B, N)

    scores = np.zeros(A.shape[0])
    for i, (SA, SB) in enumerate(zip(A_sets, B_sets)):
        scores[i] = len(SA & SB) / len(SA | SB) if (SA or SB) else 1.0
    return scores


def softmax_rows(Z):
    Z = np.asarray(Z, dtype=float)
    Z = Z - Z.max(axis=1, keepdims=True)
    expZ = np.exp(Z)
    return expZ / expZ.sum(axis=1, keepdims=True)

