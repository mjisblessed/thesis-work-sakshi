# OSCC image inference app

Streamlit starter app for authenticated image uploads and local inference.

## Current status

The parent project currently contains analysis data and scripts, but no serialized image model (`.joblib`, `.pkl`, `.pt`, `.keras`, `.onnx`, etc.) or image preprocessing code. The app therefore ships with a strict placeholder adapter: it will not make a clinical prediction until a real model is configured.

## Setup

```powershell
cd model_app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Add these values to `.env` (or Streamlit secrets in deployment):

```text
SUPABASE_URL=https://YOUR_PROJECT.supabase.co
SUPABASE_ANON_KEY=your-anon-key
MODEL_PATH=artifacts/model.joblib
MODEL_KIND=joblib
CLASS_LABELS=Non-Metastatic,Metastatic
```

The service-role key must never be placed in the app or committed. Create a Supabase Storage bucket named `patient-images` and a table named `predictions` using `supabase_schema.sql`.

## Model contract

Place the approved serialized model under `artifacts/` and set `MODEL_KIND` to `joblib`, `torch`, `keras`, or `onnx`. The adapter currently expects a model with `predict_proba` (or `predict` for binary output) that accepts a batch of RGB image arrays. Update `model_runtime.py` to match the original training preprocessing once that code/artifact is recovered.

This is a research prototype, not a diagnostic device. It should not be used for clinical decisions without validation, governance, and appropriate review.
