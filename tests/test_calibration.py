from scripts.calibration import expected_calibration_error


def test_ece_zero_for_perfect_calibration():
    probs = [0.0, 1.0]
    labels = [0, 1]
    assert expected_calibration_error(probs, labels, n_bins=10) == 0.0


def test_ece_nonzero_for_overconfident_predictions():
    probs = [0.95, 0.95]
    labels = [1, 0]
    assert expected_calibration_error(probs, labels, n_bins=10) == 0.45