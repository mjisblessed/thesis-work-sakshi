# OSCC image inference app

Streamlit starter app for a single private login, image preview, and eventual local inference.

## Current status

The parent project currently contains analysis data and scripts, but no serialized image model (`.joblib`, `.pkl`, `.pt`, `.keras`, `.onnx`, etc.) or image preprocessing code. The app can authenticate and preview images now. It will not make a clinical prediction until the original model and preprocessing are recovered.

## Setup

```powershell
cd model_app
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
streamlit run app.py
```

Add these values to `.env` (or Streamlit secrets in deployment). Use the base project URL, without `/rest/v1/`:

```text
SUPABASE_URL=https://YOUR_PROJECT.supabase.co
SUPABASE_ANON_KEY=your-anon-key
APP_USERNAME=thesis
APP_PASSWORD=choose-a-private-password
MODEL_PATH=artifacts/model.joblib
MODEL_KIND=joblib
CLASS_LABELS=Non-Metastatic,Metastatic
```

The app uses one password from secrets. There is no account creation or email verification. The password must never be committed. Image saving to Supabase is deferred until the original model and a suitable per-user storage authorization flow are configured. In Supabase, create a **private** Storage bucket named `patient-images` for that later step.

## Deploy with GitHub and Streamlit Community Cloud

GitHub stores the app source; Streamlit Community Cloud runs the Python server. From [share.streamlit.io](https://share.streamlit.io), connect your GitHub account and choose `mjisblessed/thesis-work-sakshi`, branch `main`, and entrypoint `app.py`. In **Advanced settings → Secrets**, add:

```toml
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_ANON_KEY = "your-publishable-key"
IMAGE_BUCKET = "patient-images"
APP_USERNAME = "thesis"
APP_PASSWORD = "your-private-password"
```

Set `APP_PASSWORD` to the password you chose in the Streamlit Secrets editor. Do not paste `.env` into GitHub or upload patient data for the initial smoke test. The deployed app allows single-account sign-in and image preview; prediction and image storage remain unavailable until the model and authorization flow are integrated.

## Model contract

Place the approved serialized model under `artifacts/` and set `MODEL_KIND` to `joblib`, `torch`, `keras`, or `onnx`. The adapter currently expects a model with `predict_proba` (or `predict` for binary output) that accepts a batch of RGB image arrays. Update `model_runtime.py` to match the original training preprocessing once that code/artifact is recovered.

This is a research prototype, not a diagnostic device. It should not be used for clinical decisions without validation, governance, and appropriate review.
