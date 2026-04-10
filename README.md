# AF Prediction API

FastAPI backend serving 1-year and 5-year atrial fibrillation risk predictions
from a Random Survival Forest trained on MIMIC-IV.

## Setup

1. Copy your model artifacts into this folder:
   - `rsf_tier6_model.pkl`
   - `rsf_tier6_features.pkl`

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the server:
   ```bash
   uvicorn main:app --reload
   ```

4. Open the interactive docs: http://localhost:8000/docs

## Endpoints

| Method | Path       | Description                        |
|--------|------------|------------------------------------|
| GET    | /          | Status + feature list              |
| GET    | /health    | Health check                       |
| GET    | /features  | Required vs optional feature list  |
| POST   | /predict   | Submit patient data, get AF risk   |

## Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 65,
    "sex": 1,
    "bmi": 28.0,
    "hx_hypertension": 1,
    "p_wave_duration": 120.0,
    "pr_interval": 180.0,
    "ptfv1": -4000.0,
    "hr": 72.0
  }'
```

## Example response

```json
{
  "risk_1yr_pct": 3.2,
  "risk_5yr_pct": 14.7,
  "n_features_present": 8,
  "n_features_total": 23,
  "warning": null
}
```

## Notes

- All ECG fields are optional — the RSF handles missing values natively.
- Only `age` and `sex` are required.
- The model was trained without imputation, so NaNs are passed through directly.
- Do NOT add an imputer or scaler before calling the model.

## Deployment (Render / Railway)

- Set start command to: `uvicorn main:app --host 0.0.0.0 --port 8000`
- Make sure your `.pkl` files are included in the deployment (not gitignored)
- Minimum 1GB RAM recommended due to model size
