from pathlib import Path

from correlation_tasks import analyze_brain_correlations
from grader_contracts.correlation_tasks import BrainDataInput
from grader_contracts.pandas_tasks import TitanicInput
from pandas_tasks import analyze_titanic

ROOT = Path(__file__).resolve().parent


def test_analyze_titanic() -> None:
    summary = analyze_titanic(TitanicInput(csv_path=str(ROOT / "titanic.csv")))
    assert summary.row_count == 891
    assert summary.missing_by_column["Age"] == 177
    assert summary.missing_by_column["Cabin"] == 687
    assert summary.adults_over_30_count == 305
    assert set(summary.mean_age_by_pclass) == {1, 2, 3}
    assert all(isinstance(key, int) for key in summary.mean_age_by_pclass)
    assert all(isinstance(key, int) for key in summary.survival_rate_by_pclass)
    assert len(summary.highest_fares) == 5
    assert summary.highest_fares == sorted(summary.highest_fares, reverse=True)
    assert summary.survival_rate_by_pclass[1] > summary.survival_rate_by_pclass[3]


def test_analyze_brain_correlations() -> None:
    summary = analyze_brain_correlations(BrainDataInput(csv_path=str(ROOT / "brainsize.txt")))
    assert summary.men_count == 20
    assert summary.women_count == 20
    assert set(summary.men_mri_correlation) == {"FSIQ", "VIQ", "PIQ", "Weight", "Height"}
    assert set(summary.women_mri_correlation) == {"FSIQ", "VIQ", "PIQ", "Weight", "Height"}
    assert summary.strongest_mri_feature == "PIQ"
    assert abs(summary.men_mri_correlation["PIQ"]) > abs(summary.men_mri_correlation["Weight"])


if __name__ == "__main__":
    test_analyze_titanic()
    test_analyze_brain_correlations()
    print("All tests passed")
