from pathlib import Path
from typing import Any
import numpy as np
from PIL import Image
from config import settings

class ModelNotConfigured(RuntimeError):
    pass

def _image_batch(image: Image.Image) -> np.ndarray:
    # Replace this with the exact resize/normalization used during training.
    return np.asarray(image.convert("RGB"), dtype=np.float32)[None, ...] / 255.0

def predict(image: Image.Image) -> dict[str, Any]:
    path = Path(settings.model_path)
    if not path.exists():
        raise ModelNotConfigured(f"Model artifact not found at {path}. Add the approved artifact and preprocessing first.")
    if settings.model_kind != "joblib":
        raise ModelNotConfigured(f"MODEL_KIND={settings.model_kind!r} is not enabled until its runtime is installed and adapter is implemented.")
    import joblib
    model = joblib.load(path)
    batch = _image_batch(image)
    if hasattr(model, "predict_proba"):
        probs = np.asarray(model.predict_proba(batch))[0]
        index = int(np.argmax(probs))
        probability_map = {settings.class_labels[i] if i < len(settings.class_labels) else str(i): float(p) for i, p in enumerate(probs)}
        return {"label": probability_map.get(str(index), settings.class_labels[index] if index < len(settings.class_labels) else str(index)), "confidence": float(probs[index]), "probabilities": probability_map}
    pred = np.asarray(model.predict(batch)).reshape(-1)
    value = pred[0]
    index = int(value) if isinstance(value, (int, np.integer, float, np.floating)) else 0
    label = settings.class_labels[index] if index < len(settings.class_labels) else str(value)
    return {"label": label, "confidence": None, "probabilities": {label: None}}
