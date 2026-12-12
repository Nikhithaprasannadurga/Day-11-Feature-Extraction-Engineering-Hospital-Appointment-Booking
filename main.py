from __future__ import annotations
import os, time
from pathlib import Path
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
OUTPUT_DIR = ROOT / os.getenv("OUTPUT_DIR", "outputs")
RANDOM_SEED = int(os.getenv("RANDOM_SEED", "42"))
SAMPLE_SIZE = int(os.getenv("SAMPLE_SIZE", "1000"))
TEST_SIZE = float(os.getenv("TEST_SIZE", "0.2"))

def validate_settings():
    if not 100 <= SAMPLE_SIZE <= 100000:
        raise ValueError("SAMPLE_SIZE must be between 100 and 100000.")
    if not 0.1 <= TEST_SIZE <= 0.4:
        raise ValueError("TEST_SIZE must be between 0.1 and 0.4.")
    if not OUTPUT_DIR.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("OUTPUT_DIR must stay inside the project folder.")

def create_synthetic_data(n: int, seed: int = 42) -> pd.DataFrame:
    """Create synthetic appointments; no real patient information is used."""
    if n < 10:
        raise ValueError("At least 10 records are required.")
    rng = np.random.default_rng(seed)
    departments = np.array(["Cardiology", "Orthopedics", "Dermatology", "Pediatrics"])
    department = rng.choice(departments, n)
    appointment_date = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    booked_days_ahead = rng.integers(0, 31, n)
    patients_in_queue = rng.integers(1, 16, n)
    doctors_available = rng.integers(1, 6, n)
    previous_visits = rng.integers(0, 21, n)
    consultation_minutes = np.clip(rng.normal(20, 7, n), 5, 55)
    # Target is generated from observable factors plus noise.
    department_effect = pd.Series(department).map({
        "Cardiology": 9, "Orthopedics": 6, "Dermatology": 2, "Pediatrics": 4
    }).to_numpy()
    weekday_effect = pd.Series(appointment_date).dt.day_of_week.to_numpy() * 1.2
    waiting_minutes = (
        5 + patients_in_queue * 2.4 / doctors_available
        + booked_days_ahead * 0.16 + consultation_minutes * 0.28
        + department_effect + weekday_effect
        + rng.normal(0, 2.8, n)
    )
    return pd.DataFrame({
        "appointment_date": appointment_date,
        "department": department,
        "booked_days_ahead": booked_days_ahead,
        "patients_in_queue": patients_in_queue,
        "doctors_available": doctors_available,
        "previous_visits": previous_visits,
        "consultation_minutes": np.round(consultation_minutes, 2),
        "waiting_minutes": np.round(np.maximum(waiting_minutes, 0), 2),
    })

def validate_data(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "appointment_date", "department", "booked_days_ahead",
        "patients_in_queue", "doctors_available", "previous_visits",
        "consultation_minutes", "waiting_minutes"
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if df.empty:
        raise ValueError("Input dataset is empty.")
    result = df.copy()
    result["appointment_date"] = pd.to_datetime(result["appointment_date"], errors="coerce")
    if result["appointment_date"].isna().any():
        raise ValueError("appointment_date contains invalid or missing dates.")
    numeric = ["booked_days_ahead", "patients_in_queue", "doctors_available",
               "previous_visits", "consultation_minutes", "waiting_minutes"]
    for col in numeric:
        result[col] = pd.to_numeric(result[col], errors="coerce")
        if result[col].isna().any() or not np.isfinite(result[col].to_numpy(dtype=float)).all():
            raise ValueError(f"{col} must contain finite numeric values.")
    if (result["patients_in_queue"] < 0).any() or (result["doctors_available"] <= 0).any():
        raise ValueError("Queue size must be non-negative and doctors_available must be positive.")
    if (result[["booked_days_ahead", "previous_visits", "consultation_minutes", "waiting_minutes"]] < 0).any().any():
        raise ValueError("Day counts and durations must be non-negative.")
    if result["department"].isna().any() or result["department"].astype(str).str.len().gt(60).any():
        raise ValueError("Department must be present and 60 characters or fewer.")
    return result

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create ratio, calendar and component features without using the target."""
    data = validate_data(df)
    data["queue_per_doctor"] = data["patients_in_queue"] / data["doctors_available"]
    data["consultation_to_queue_ratio"] = (
        data["consultation_minutes"] / (data["patients_in_queue"] + 1)
    )
    data["appointment_year"] = data["appointment_date"].dt.year
    data["appointment_month"] = data["appointment_date"].dt.month
    data["appointment_day"] = data["appointment_date"].dt.day
    data["appointment_weekday"] = data["appointment_date"].dt.day_of_week
    data["is_weekend"] = (data["appointment_weekday"] >= 5).astype(int)
    data["booking_lead_category"] = pd.cut(
        data["booked_days_ahead"], bins=[-1, 2, 7, 30, float("inf")],
        labels=["Last minute", "Short", "Planned", "Early"]
    ).astype(str)
    return data

def evaluate_models(df: pd.DataFrame) -> dict:
    data = engineer_features(df)
    target = "waiting_minutes"
    baseline_features = [
        "department", "booked_days_ahead", "patients_in_queue",
        "doctors_available", "previous_visits", "consultation_minutes"
    ]
    engineered_features = baseline_features + [
        "queue_per_doctor", "consultation_to_queue_ratio",
        "appointment_year", "appointment_month", "appointment_day",
        "appointment_weekday", "is_weekend", "booking_lead_category"
    ]
    train_idx, test_idx = train_test_split(
        np.arange(len(data)), test_size=TEST_SIZE, random_state=RANDOM_SEED
    )
    y_train, y_test = data.iloc[train_idx][target], data.iloc[test_idx][target]

    def fit_score(columns):
        numeric = [
            c for c in columns
            if pd.api.types.is_numeric_dtype(data[c])
            ]

        categorical = [
    c for c in columns
    if c not in numeric
]
        prep = ColumnTransformer([
            ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
            ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)
        ])
        model = Pipeline([("prep", prep), ("regressor", LinearRegression())])
        model.fit(data.iloc[train_idx][columns], y_train)
        predictions = model.predict(data.iloc[test_idx][columns])
        return float(r2_score(y_test, predictions)), float(mean_absolute_error(y_test, predictions))

    baseline_r2, baseline_mae = fit_score(baseline_features)
    engineered_r2, engineered_mae = fit_score(engineered_features)
    return {
        "records": len(data),
        "baseline_r2": baseline_r2,
        "engineered_r2": engineered_r2,
        "r2_change": engineered_r2 - baseline_r2,
        "baseline_mae": baseline_mae,
        "engineered_mae": engineered_mae,
        "feature_columns": engineered_features,
        "engineered_data": data,
    }

def main():
    started = time.perf_counter()
    validate_settings()
    raw = validate_data(create_synthetic_data(SAMPLE_SIZE, RANDOM_SEED))
    result = evaluate_models(raw)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result["engineered_data"].to_csv(OUTPUT_DIR / "engineered_appointments.csv", index=False)
    summary = [
        "DAY 11 - FEATURE EXTRACTION ENGINEERING",
        "Synthetic data only; no real patient information.",
        f"Records: {result['records']}",
        f"Baseline R-squared: {result['baseline_r2']:.4f}",
        f"Engineered R-squared: {result['engineered_r2']:.4f}",
        f"R-squared change: {result['r2_change']:+.4f}",
        f"Baseline MAE: {result['baseline_mae']:.3f} minutes",
        f"Engineered MAE: {result['engineered_mae']:.3f} minutes",
        "Engineered features: queue_per_doctor, consultation_to_queue_ratio, year, month, day, weekday, weekend flag, booking lead category.",
        f"Runtime: {time.perf_counter() - started:.3f} seconds",
        "Interpretation: R-squared is evaluated on a held-out test set. Feature engineering does not guarantee improvement; compare metrics rather than assuming a higher score."
    ]
    report = "\n".join(summary)
    (OUTPUT_DIR / "feature_engineering_report.txt").write_text(report, encoding="utf-8")
    print(report)
    print(f"\nFiles saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
