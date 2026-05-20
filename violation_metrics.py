import pandas as pd


def compute_violation_ratio_violation_gap(data, threshold=0.0):
    """Compute pseudotime violation ratio and average violation magnitude."""
    data = data.sort_values(by=["RID", "PHC_Age_PET"]).reset_index(drop=True)

    data["violation_flag"] = pd.NA
    data["violation_magnitude"] = pd.NA

    for rid in data["RID"].unique():
        group = data[data["RID"] == rid].copy()
        for i in range(1, len(group)):
            current_val = group.iloc[i]["Pseudotime_Normalized"]
            previous_val = group.iloc[i - 1]["Pseudotime_Normalized"]
            if current_val >= previous_val - threshold:
                data.loc[group.index[i], "violation_flag"] = 0
            else:
                violation_amount = abs(current_val - previous_val)
                data.loc[group.index[i], "violation_flag"] = 1
                data.loc[group.index[i], "violation_magnitude"] = violation_amount

    violation_count = data["violation_flag"].sum(skipna=True)
    total_comparisons = data["violation_flag"].count()
    violation_ratio = violation_count / total_comparisons if total_comparisons > 0 else 0
    violation_gap = data["violation_magnitude"].mean(skipna=True) if violation_count > 0 else 0

    return violation_ratio, violation_gap


def compute_violation_metrics(data_objects, thresholds):
    """Compute violation metrics for each pseudotime dataframe across thresholds."""
    results = {name: {"vio_ratios": [], "vio_gaps": []} for name in data_objects.keys()}

    for threshold in thresholds:
        for name, data in data_objects.items():
            vio_ratio, vio_gap = compute_violation_ratio_violation_gap(data, threshold)
            results[name]["vio_ratios"].append(vio_ratio)
            results[name]["vio_gaps"].append(vio_gap)

    return results

