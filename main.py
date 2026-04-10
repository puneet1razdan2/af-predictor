"""
AF Prediction API — FastAPI backend
Loads RSF Tier 6 model and serves 1yr / 5yr AF risk predictions.

Usage (local):
    uvicorn main:app --reload
    Model artifacts are downloaded from Hugging Face on first startup
    and cached locally so subsequent restarts are fast.

Environment variables:
    HF_REPO  — Hugging Face repo id, e.g. "yourname/af-predictor"
               (set in Render dashboard → Environment)
    HF_TOKEN — Hugging Face read token (required if repo is private)
               (set in Render dashboard → Environment)
"""

import os
import numpy as np
import pandas as pd
import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional
from pathlib import Path
from huggingface_hub import hf_hub_download

# ── Config ─────────────────────────────────────────────────────────────────────
# Set HF_REPO in your Render environment variables.
# Example: "yourname/af-predictor"
HF_REPO  = os.environ.get("HF_REPO", "YOUR_HF_USERNAME/af-predictor")
HF_TOKEN = os.environ.get("HF_TOKEN", None)   # None = public repo

# ── Download / load model artifacts ───────────────────────────────────────────
# hf_hub_download caches files in ~/.cache/huggingface after the first pull,
# so Render restarts within the same instance won't re-download.

def load_artifacts():
    print(f"Fetching artifacts from Hugging Face: {HF_REPO}")
    try:
        model_path = hf_hub_download(
            repo_id  = HF_REPO,
            filename = "rsf_tier6_model.pkl",
            token    = HF_TOKEN,
        )
        features_path = hf_hub_download(
            repo_id  = HF_REPO,
            filename = "rsf_tier6_features.pkl",
            token    = HF_TOKEN,
        )
    except Exception as e:
        raise RuntimeError(
            f"Could not download model artifacts from Hugging Face.\n"
            f"Repo: {HF_REPO}\n"
            f"Error: {e}\n\n"
            "Check that HF_REPO and HF_TOKEN environment variables are set correctly,\n"
            "and that both pkl files exist in the repo."
        )

    print("Loading model into memory...")
    _model    = joblib.load(model_path)
    _features = joblib.load(features_path)
    print(f"✓ Model loaded  |  Features ({len(_features)}): {_features}")
    return _model, _features

model, features = load_artifacts()

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AF Risk Predictor",
    description="Predicts 1-year and 5-year incident atrial fibrillation risk "
                "using a Random Survival Forest trained on MIMIC-IV data.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten this in production to your frontend domain
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Input schema ───────────────────────────────────────────────────────────────
# All ECG fields are Optional — RSF handles NaN natively.
# Clinical fields (age, sex) are required; everything else is optional.

class PatientInput(BaseModel):
    # Demographics (required)
    age:  float = Field(..., ge=18, le=110, description="Age in years")
    sex:  int   = Field(..., ge=0,  le=1,   description="1=male, 0=female")

    # Clinical (optional)
    bmi:              Optional[float] = Field(None, ge=10, le=80)
    hx_heart_failure: Optional[int]   = Field(None, ge=0, le=1)
    hx_hypertension:  Optional[int]   = Field(None, ge=0, le=1)
    hx_diabetes:      Optional[int]   = Field(None, ge=0, le=1)
    hx_sleep_apnea:   Optional[int]   = Field(None, ge=0, le=1)
    hx_valvular_hd:   Optional[int]   = Field(None, ge=0, le=1)
    hx_copd:          Optional[int]   = Field(None, ge=0, le=1)
    hx_ckd:           Optional[int]   = Field(None, ge=0, le=1)
    hx_stroke_tia:    Optional[int]   = Field(None, ge=0, le=1)
    hx_smoking:       Optional[int]   = Field(None, ge=0, le=1)
    hx_cad_mi:        Optional[int]   = Field(None, ge=0, le=1)

    # ECG — P-wave features (optional)
    p_wave_duration:  Optional[float] = Field(None, description="ms")
    pr_interval:      Optional[float] = Field(None, description="ms")
    ptfv1:            Optional[float] = Field(None, description="mm·ms")
    p_wave_axis:      Optional[float] = Field(None, description="degrees")
    p_voltage_lead1:  Optional[float] = Field(None, description="mV")

    # ECG — General features (optional)
    hr:           Optional[float] = Field(None, description="bpm")
    qrs_duration: Optional[float] = Field(None, description="ms")
    qtc:          Optional[float] = Field(None, description="ms")
    qrs_axis:     Optional[float] = Field(None, description="degrees")
    t_axis:       Optional[float] = Field(None, description="degrees")

    class Config:
        json_schema_extra = {
            "example": {
                "age": 65,
                "sex": 1,
                "bmi": 28.0,
                "hx_hypertension": 1,
                "hx_diabetes": 0,
                "p_wave_duration": 120.0,
                "pr_interval": 180.0,
                "ptfv1": -4000.0,
                "hr": 72.0,
            }
        }

# ── Output schema ──────────────────────────────────────────────────────────────
class RiskOutput(BaseModel):
    risk_1yr_pct:      float = Field(..., description="1-year AF risk (%)")
    risk_5yr_pct:      float = Field(..., description="5-year AF risk (%)")
    n_features_present: int  = Field(..., description="Non-null features supplied")
    n_features_total:   int  = Field(..., description="Total features model expects")
    warning:           Optional[str] = None

# ── Helper ─────────────────────────────────────────────────────────────────────
def point_risk(fn, horizon_days: int) -> float:
    times, probs = fn.x, fn(fn.x)
    if horizon_days >= times[-1]:
        return float(1 - probs[-1])
    if horizon_days <= times[0]:
        return 0.0
    return float(1 - probs[np.searchsorted(times, horizon_days) - 1])

# ── Endpoints ──────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "status": "ok",
        "model": "RSF Tier 6 — Clinical + Full ECG",
        "features": features,
        "docs": "/docs",
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=RiskOutput)
def predict(patient: PatientInput):
    # Build a single-row DataFrame in the exact column order the model expects
    row_dict = {f: np.nan for f in features}
    for field, value in patient.model_dump().items():
        if field in row_dict and value is not None:
            row_dict[field] = value

    row = pd.DataFrame([row_dict])[features]

    n_present = int(row.notna().sum(axis=1).iloc[0])

    # Warn if very few features supplied (model still runs, just noting it)
    warning = None
    if n_present < 3:
        warning = (
            "Fewer than 3 features supplied. "
            "Prediction is based on very limited information."
        )

    try:
        surv_fns = model.predict_survival_function(row)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {e}")

    fn = surv_fns[0]
    r1 = round(point_risk(fn, 365)  * 100, 2)
    r5 = round(point_risk(fn, 1825) * 100, 2)

    return RiskOutput(
        risk_1yr_pct=r1,
        risk_5yr_pct=r5,
        n_features_present=n_present,
        n_features_total=len(features),
        warning=warning,
    )

@app.get("/features")
def list_features():
    """Returns the full feature list and which are required vs optional."""
    return {
        "required": ["age", "sex"],
        "optional": [f for f in features if f not in ("age", "sex")],
        "total": len(features),
    }
