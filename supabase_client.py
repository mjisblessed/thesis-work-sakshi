from uuid import uuid4
from supabase import Client, create_client
from config import settings

def get_client() -> Client:
    if not settings.supabase_url or not settings.supabase_anon_key:
        raise RuntimeError("Supabase is not configured. Add SUPABASE_URL and SUPABASE_ANON_KEY.")
    return create_client(settings.supabase_url, settings.supabase_anon_key)

def save_prediction(client: Client, user_id: str, image_bytes: bytes, result: dict) -> None:
    path = f"{user_id}/{uuid4()}.png"
    client.storage.from_(settings.image_bucket).upload(path, image_bytes, {"content-type": "image/png", "upsert": "false"})
    client.table("predictions").insert({"user_id": user_id, "image_path": path, "model_version": settings.model_path, "predicted_label": result["label"], "confidence": result["confidence"], "probabilities": result["probabilities"]}).execute()
