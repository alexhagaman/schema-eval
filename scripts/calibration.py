from collections.abc import Sequence


def expected_calibration_error(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across uniform confidence bins."""
    if len(probs) != len(labels):
        raise ValueError("probs and labels must have equal length.")
    if not probs:
        return 0.0

    bin_totals = [0] * n_bins
    bin_prob_sums = [0.0] * n_bins
    bin_label_sums = [0.0] * n_bins

    for p, y in zip(probs, labels):
        clamped = min(max(p, 0.0), 1.0)
        idx = min(int(clamped * n_bins), n_bins - 1)
        bin_totals[idx] += 1
        bin_prob_sums[idx] += clamped
        bin_label_sums[idx] += float(y)

    n = len(probs)
    ece = 0.0
    for count, p_sum, y_sum in zip(bin_totals, bin_prob_sums, bin_label_sums):
        if count > 0:
            ece += (count / n) * abs((y_sum / count) - (p_sum / count))
    return round(ece, 6)