import numpy as np

from src.evaluate_tabular import (
    calibration_bins,
    duplicate_report,
    expected_calibration_error,
    threshold_table,
)
import pandas as pd


def test_ece_perfect_and_worst():
    y = np.array([0, 0, 1, 1])
    assert expected_calibration_error(y, np.array([0.0, 0.0, 1.0, 1.0])) == 0.0
    assert expected_calibration_error(y, np.array([1.0, 1.0, 0.0, 0.0])) == 1.0


def test_calibration_bins_counts():
    y = np.array([0, 1, 1])
    rows = calibration_bins(y, np.array([0.05, 0.95, 0.99]))
    assert sum(r["n"] for r in rows) == 3
    assert rows[-1]["observed_rate"] == 1.0


def test_threshold_table_sensitivity_specificity():
    y = np.array([0, 0, 1, 1])
    rows = threshold_table(y, np.array([0.1, 0.6, 0.4, 0.9]))
    at_half = next(r for r in rows if r["threshold"] == 0.5)
    assert at_half["sensitivity"] == 0.5
    assert at_half["specificity"] == 0.5


def test_duplicate_report():
    X = pd.DataFrame({"age": [40, 40, 50], "sex": ["F", "F", "M"]})
    # duplicate_report hashes the columns it is given via FEATURES subset in
    # production; here just check exact-duplicate counting path does not crash
    # on a small frame by monkeypatching FEATURES.
    import src.evaluate_tabular as ev

    original = ev.FEATURES
    ev.FEATURES = ["age", "sex"]
    try:
        report = duplicate_report(X, pd.Series([0, 0, 1]))
    finally:
        ev.FEATURES = original
    assert report["exact_duplicate_rows"] == 1
    assert report["identical_feature_groups_with_conflicting_labels"] == 0
