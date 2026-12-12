import math
import json
import argparse
from typing import Any
from pathlib import Path
from collections import Counter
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


def infer_schema(records: Sequence[dict[str, Any]]) -> dict[str, str]:
    """Infer dominant JSON field types from truth objects."""
    type_counts: dict[str, Counter[str]] = {}
    for row in records:
        truth = row.get("truth") or {}
        if not isinstance(truth, dict):
            continue
        for field, val in truth.items():
            if val is None:
                continue
            kind = "array" if isinstance(val, list) else type(val).__name__
            type_counts.setdefault(field, Counter())[kind] += 1

    return {field: counts.most_common(1)[0][0] for field, counts in type_counts.items()}


def evaluate_fields(
    records: Sequence[dict[str, Any]],
    schema: dict[str, str],
) -> dict[str, dict[str, float]]:
    """Compute per-field precision, recall, and F1 against an inferred or fixed schema."""
    counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in schema}
    for row in records:
        raw_pred = row.get("pred")
        raw_truth = row.get("truth")
        pred: dict[str, Any] = raw_pred if isinstance(raw_pred, dict) else {}
        truth: dict[str, Any] = raw_truth if isinstance(raw_truth, dict) else {}
        for f in schema:
            has_p = pred.get(f) not in (None, "")
            has_t = truth.get(f) not in (None, "")
            if has_p and has_t and pred.get(f) == truth.get(f):
                counts[f]["tp"] += 1
            else:
                if has_p:
                    counts[f]["fp"] += 1
                if has_t:
                    counts[f]["fn"] += 1

    out: dict[str, dict[str, float]] = {}
    for f, c in counts.items():
        p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f1 = (2 * p * r) / (p + r) if (p + r) else 0.0
        out[f] = {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4)}
    return out


def fit_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    t_min: float = 0.2,
    t_max: float = 5.0,
    steps: int = 49,
) -> tuple[float, list[float]]:
    """Find temperature T minimizing binary cross-entropy without SciPy."""
    if len(logits) != len(labels) or not logits:
        raise ValueError("logits and labels must be non-empty and equal length.")

    def sigmoid(z: float) -> float:
        return 1.0 / (1.0 + math.exp(-min(max(z, -40.0), 40.0)))

    best_t = 1.0
    best_nll = float("inf")
    for i in range(steps):
        t = t_min + (t_max - t_min) * (i / max(steps - 1, 1))
        nll = 0.0
        for z, y in zip(logits, labels):
            p = min(max(sigmoid(z / t), 1e-12), 1.0 - 1e-12)
            nll -= y * math.log(p) + (1 - y) * math.log(1.0 - p)
        if nll < best_nll:
            best_nll = nll
            best_t = t

    calibrated = [round(sigmoid(z / best_t), 6) for z in logits]
    return round(best_t, 4), calibrated


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate structured JSONL predictions and calibration."
    )
    parser.add_argument("input", type=Path, help="Input JSONL file")
    parser.add_argument("-o", "--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--bins", type=int, default=10, help="ECE bin count")
    args = parser.parse_args(argv)

    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    schema = infer_schema(records)
    fields = evaluate_fields(records, schema)
    probs = [float(r.get("prob", 0.5)) for r in records]
    labels = [int(r.get("label", 0)) for r in records]
    ece = expected_calibration_error(probs, labels, n_bins=args.bins)

    report = {"rows": len(records), "schema": schema, "fields": fields, "ece": ece}
    payload = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)


if __name__ == "__main__":
    main()
