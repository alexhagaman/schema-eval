from scripts.calibration import (
    evaluate_fields,
    expected_calibration_error,
    fit_temperature,
    infer_schema,
)


def test_ece_and_temperature_scaling():
    assert expected_calibration_error([0.0, 1.0], [0, 1]) == 0.0
    logits = [3.0, -3.0, 2.5, -2.5]
    labels = [1, 0, 0, 1]
    temp, cal_probs = fit_temperature(logits, labels)
    assert temp > 1.0
    assert len(cal_probs) == len(logits)


def test_infer_schema_and_evaluate_fields():
    records = [
        {"pred": {"name": "A", "tags": ["x"]}, "truth": {"name": "A", "tags": ["x"]}},
        {"pred": {"name": "B", "tags": []}, "truth": {"name": "B", "tags": ["y"]}},
    ]
    schema = infer_schema(records)
    assert schema == {"name": "str", "tags": "array"}
    scores = evaluate_fields(records, schema)
    assert scores["name"]["f1"] == 1.0
    assert scores["tags"]["f1"] == 0.5
