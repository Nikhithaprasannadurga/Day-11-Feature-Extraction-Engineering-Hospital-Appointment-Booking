# Day 11 – Hospital Appointment Booking: Feature Extraction Engineering

## Objective
Create useful helper variables from synthetic appointment records and compare a baseline regression model with a feature-engineered model using held-out R-squared and mean absolute error (MAE).

## Features
- Synthetic appointment dataset; no real patient data.
- Ratio features: queue per doctor and consultation duration per queued patient.
- Date components: year, month, day, weekday and weekend indicator.
- Booking lead-time category.
- Baseline vs engineered Linear Regression comparison.
- Train/test split to evaluate on unseen records.
- Input validation, configurable settings, error handling and runtime measurement.
- Automated edge-case tests and GitHub Actions CI on every push and pull request.

## Quick start – Windows CMD
```cmd
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
python main.py
```
After setup, the one-command execution is `python main.py`.

## Tests
```cmd
python -m pytest -q
```

## Outputs
- `outputs/engineered_appointments.csv`
- `outputs/feature_engineering_report.txt`

## Feature design notes
- `queue_per_doctor = patients_in_queue / doctors_available`: estimates queue load relative to available doctors.
- `consultation_to_queue_ratio = consultation_minutes / (patients_in_queue + 1)`: stable ratio that avoids division by zero.
- Calendar components capture potential weekday, month or weekend patterns.
- `booking_lead_category` groups lead time into interpretable bands.
- The target (`waiting_minutes`) is not used to construct predictor features, avoiding direct target leakage.

## Model evaluation
The same train/test split and Linear Regression algorithm are used for baseline and engineered feature sets. R-squared measures the proportion of target variance explained on the held-out test set; MAE measures average absolute prediction error in minutes. Feature engineering may improve, leave unchanged, or reduce R-squared. A single synthetic split is educational and is not proof of production performance.

## Security checklist
- No secrets, passwords or tokens are embedded in source code.
- `.env` is ignored by Git; `.env.example` contains non-secret defaults only.
- Validate required columns, date parsing, numeric values, finite values and positive doctor count.
- Limit sample size and test split through validated settings.
- Output path must remain within the project directory.
- No `eval`, `exec`, dynamic SQL or user-controlled shell commands.
- Apply least-privilege file permissions and never commit real patient data.

## Limitations
This is a learning exercise, not a live appointment system or clinical decision tool. The dataset is synthetic. For real deployment, perform privacy/security review, monitor data drift, validate assumptions and use a robust evaluation strategy such as cross-validation.
