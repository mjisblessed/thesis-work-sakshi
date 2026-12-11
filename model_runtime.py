"""CPU inference for the recovered kk-final-analysis v4 checkpoint."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import random
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import models, transforms
from config import settings

LABELS = ("Non-Metastatic", "Metastatic")
CHECKPOINT_SHA256 = "093d3fc6df3bfeb862759e304a492b60ef731ad5376b9a05c7c69233fcb47730"
MODEL_VERSION = "kk-final-analysis-resnet18-v4"
TRANSFORM = transforms.Compose([transforms.ToTensor(), transforms.Normalize(
    [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

class ModelNotConfigured(RuntimeError):
    pass

@lru_cache(maxsize=1)
def load_model():
    path = Path(settings.v4_model_path)
    if not path.is_absolute():
        path = Path(__file__).parent / path
    if not path.is_file():
        raise ModelNotConfigured("The v4 model file is missing from the app deployment.")
    if sha256(path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
        raise ModelNotConfigured("The model file does not match the verified v4 checkpoint.")
    torch.set_num_threads(2)
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Sequential(torch.nn.Dropout(0.4), torch.nn.Linear(512, 2))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()

def extract_patches(image: Image.Image) -> list[Image.Image]:
    """Training tissue grid, deterministic sample, original OpenCV JPEG encoding.

    Existing 224px patches bypass JPEG recompression. Full-image patches use
    the JPEG roundtrip present in the original training dataset creation.
    """
    if image.width * image.height > 25_000_000:
        raise ValueError("Image exceeds the 25-megapixel limit.")
    if min(image.size) < 224:
        raise ValueError("Use an H&E image at least 224 × 224 pixels.")
    rgb = image.convert("RGB")
    gray = cv2.cvtColor(np.asarray(rgb), cv2.COLOR_RGB2GRAY)
    candidates = []
    for y in range(0, image.height - 223, 200):
        for x in range(0, image.width - 223, 200):
            g = gray[y:y+224, x:x+224]
            if ((g > 30) & (g < 220)).mean() >= 0.5 and g.std() > 15:
                candidates.append((x, y))
    if not candidates:
        raise ValueError("No suitable tissue patches found. Upload a clear H&E microscopy field.")
    if image.size == (224, 224):
        return [rgb]
    selected = random.Random(42).sample(candidates, 12) if len(candidates) > 12 else candidates
    patches = []
    for x, y in selected:
        bgr = cv2.cvtColor(np.asarray(rgb.crop((x, y, x+224, y+224))), cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", bgr)
        if not ok:
            raise ValueError("Could not process image patch.")
        with Image.open(BytesIO(encoded.tobytes())) as patch:
            patches.append(patch.convert("RGB"))
    return patches

def predict_patches(patches: list[Image.Image]) -> np.ndarray:
    if not patches:
        raise ValueError("No patches supplied.")
    model = load_model()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(patches), 12):
            batch = torch.stack([TRANSFORM(p.convert("RGB")) for p in patches[start:start+12]])
            outputs.append(torch.softmax(model(batch), dim=1).cpu().numpy())
    return np.concatenate(outputs)

def predict(image: Image.Image) -> dict:
    patches = extract_patches(image)
    patch_probs = predict_patches(patches)
    probs = patch_probs.mean(axis=0)
    index = int(probs.argmax())
    return {"label": LABELS[index], "confidence": float(probs[index]),
        "probabilities": dict(zip(LABELS, map(float, probs))), "patch_count": len(patches),
        "patch_votes": {label: int((patch_probs.argmax(axis=1) == i).sum()) for i, label in enumerate(LABELS)},
        "model_version": MODEL_VERSION,
        "aggregation": "Mean patch scores; image-level aggregation is not validated"}
