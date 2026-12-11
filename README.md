# OSCC image inference app

Streamlit app for a single private login and CPU inference with the recovered ResNet18 v4 classifier.

## Current status

The recovered checkpoint is bundled at `artifacts/metastasis_classifier_v4.pth`. It comes from `kk-final-analysis/analysis_code/models_v4`, matches SHA-256 `093d3fc6df3bfeb862759e304a492b60ef731ad5376b9a05c7c69233fcb47730`, and is loaded with `weights_only=True` and strict architecture matching. No training or pretrained-weight download happens on startup.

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
V4_MODEL_PATH=artifacts/metastasis_classifier_v4.pth
```

The app uses one password from secrets. There is no account creation or email verification. The password must never be committed. Images are processed in memory; saving to Supabase remains deferred until a suitable storage authorization flow is configured.

## Deploy with GitHub and Streamlit Community Cloud

GitHub stores the app source; Streamlit Community Cloud runs the Python server. From [share.streamlit.io](https://share.streamlit.io), connect your GitHub account and choose `mjisblessed/thesis-work-sakshi`, branch `main`, and entrypoint `app.py`. In **Advanced settings → Secrets**, add:

```toml
SUPABASE_URL = "https://YOUR_PROJECT.supabase.co"
SUPABASE_ANON_KEY = "your-publishable-key"
IMAGE_BUCKET = "patient-images"
APP_USERNAME = "thesis"
APP_PASSWORD = "your-private-password"
```

Set `APP_PASSWORD` to the password you chose in the Streamlit Secrets editor. Do not paste `.env` into GitHub. Use Python 3.13 for consistency with local verification. The committed model file is required in deployment. Old `MODEL_PATH`, `MODEL_KIND`, and `CLASS_LABELS` settings are ignored by the v4 runtime; labels are fixed to the training order. CPU-only PyTorch wheels are pinned in requirements.

## Model contract

Architecture: torchvision ResNet18, Dropout(0.4), Linear(512, 2). Label 0 is Non-Metastatic; label 1 is Metastatic. Inputs are H&E microscopy tissue patches, not IHC images or patient photographs. The app cannot reliably detect an out-of-domain image.

Full-image preprocessing follows `pipeline_v4.py`: a 224px grid with 200px stride; grayscale tissue fraction >= 0.5 using values strictly between 30 and 220; standard deviation > 15; at most 12 patches. A local random seed of 42 makes selection repeatable per image (the original training script used a global seed across images). OpenCV JPEG encoding preserves the original patch creation step. RGB patches use ImageNet normalization. Existing 224px patch uploads are not recompressed.

Full-image results average patch softmax scores. This aggregation is newly introduced for the app and has not been independently validated. Scores are not calibrated patient-level disease probabilities. Historical patch tests are not clinical validation: the original script split patches rather than patients, so training/evaluation leakage is possible.

## Local verification

```powershell
python verify_v4.py "D:\Victus\sakshi-thesis-images\kk-final-analysis"
```

This read-only check loads the checkpoint, tests 20 saved patches per class and three original images per class, verifies pixel-level preprocessing parity with the isolated original extraction function, checks repeated results, and rejects blank/undersized inputs. It does not retrain, write images, or upload patient data. Results are printed without patient filenames.

Verified locally on 2026-12-11: 40/40 sampled historical patches matched folder labels (20 per class); 6/6 sampled full H&E images matched folder labels (3 per class). All six had exact pixel-level preprocessing parity, 12 accepted patches, and repeatable predictions. Blank and undersized images were rejected. These samples may have been used in training and are smoke tests, not held-out performance estimates. CPU-only Linux wheels for Python 3.13 were confirmed available.

The Streamlit AppTest integration check also passed: incorrect login rejection, successful login, an in-memory upload, actual v4 prediction/display, clearing results when the upload is removed, and sign-out. Run `python verify_app.py <local-H&E-patch.jpg>` from this directory to repeat it. No remote services are used by that test.

This is a research prototype, not a diagnostic device. It should not be used for clinical decisions without validation, governance, and appropriate review.
