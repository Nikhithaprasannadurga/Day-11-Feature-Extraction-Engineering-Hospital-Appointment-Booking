import pytest
from main import create_synthetic_data, validate_data, engineer_features, evaluate_models

def test_engineered_features_are_created():
    data = engineer_features(create_synthetic_data(120, 11))
    expected = {"queue_per_doctor", "consultation_to_queue_ratio",
                "appointment_month", "appointment_weekday", "is_weekend",
                "booking_lead_category"}
    assert expected.issubset(data.columns)

def test_zero_doctors_rejected():
    data = create_synthetic_data(30)
    data.loc[0, "doctors_available"] = 0
    with pytest.raises(ValueError, match="doctors_available"):
        validate_data(data)

def test_invalid_date_rejected():
    data = create_synthetic_data(30)
    data.loc[0, "appointment_date"] = "not-a-date"
    with pytest.raises(ValueError, match="invalid or missing dates"):
        validate_data(data)

def test_model_metrics_are_finite():
    result = evaluate_models(create_synthetic_data(200, 8))
    assert -1 <= result["baseline_r2"] <= 1
    assert -1 <= result["engineered_r2"] <= 1
    assert result["baseline_mae"] >= 0
    assert result["engineered_mae"] >= 0

def test_empty_input_rejected():
    with pytest.raises(ValueError, match="empty"):
        validate_data(create_synthetic_data(10).iloc[0:0])
