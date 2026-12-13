from __future__ import annotations

import pandas as pd

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput

MRI_FEATURES = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]


def _pearson_with_mri(group: pd.DataFrame) -> dict[str, float]:
    correlations: dict[str, float] = {}
    for feature in MRI_FEATURES:
        subset = group[[feature, "MRI_Count"]].dropna()
        correlations[feature] = float(subset.corr(method="pearson").iloc[0, 1])
    return correlations


def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:
    frame = pd.read_csv(data.csv_path, sep="\t", na_values=["NA"])
    men = frame[frame["Gender"] == "Male"]
    women = frame[frame["Gender"] == "Female"]

    men_mri_correlation = _pearson_with_mri(men)
    women_mri_correlation = _pearson_with_mri(women)

    strongest_mri_feature = max(
        MRI_FEATURES,
        key=lambda feature: max(
            abs(men_mri_correlation[feature]),
            abs(women_mri_correlation[feature]),
        ),
    )

    return BrainCorrelationSummary(
        men_count=int(len(men)),
        women_count=int(len(women)),
        women_mri_correlation=women_mri_correlation,
        men_mri_correlation=men_mri_correlation,
        strongest_mri_feature=strongest_mri_feature,
    )
