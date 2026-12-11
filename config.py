import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    supabase_url: str = os.getenv("SUPABASE_URL", "").rstrip("/").removesuffix("/rest/v1")
    supabase_anon_key: str = os.getenv("SUPABASE_ANON_KEY", "")
    app_username: str = os.getenv("APP_USERNAME", "thesis")
    app_password: str = os.getenv("APP_PASSWORD", "")
    v4_model_path: str = os.getenv("V4_MODEL_PATH", "artifacts/metastasis_classifier_v4.pth")
    model_path: str = os.getenv("MODEL_PATH", "artifacts/model.joblib")
    model_kind: str = os.getenv("MODEL_KIND", "joblib")
    image_bucket: str = os.getenv("IMAGE_BUCKET", "patient-images")
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
    class_labels: tuple[str, ...] = tuple(x.strip() for x in os.getenv("CLASS_LABELS", "Non-Metastatic,Metastatic").split(",") if x.strip())

settings = Settings()
