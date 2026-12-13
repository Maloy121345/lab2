from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    frame = pd.read_csv(data.csv_path)

    missing_by_column = {column: int(count) for column, count in frame.isna().sum().items()}
    adults_over_30_count = int((frame["Age"] > 30).sum())

    mean_age_by_pclass = {
        int(pclass): float(age)
        for pclass, age in frame.groupby("Pclass")["Age"].mean().items()
    }
    survival_rate_by_pclass = {
        int(pclass): float(rate)
        for pclass, rate in frame.groupby("Pclass")["Survived"].mean().items()
    }
    highest_fares = [float(value) for value in frame["Fare"].nlargest(5).tolist()]

    return TitanicSummary(
        row_count=int(len(frame)),
        missing_by_column=missing_by_column,
        adults_over_30_count=adults_over_30_count,
        mean_age_by_pclass=mean_age_by_pclass,
        survival_rate_by_pclass=survival_rate_by_pclass,
        highest_fares=highest_fares,
    )
