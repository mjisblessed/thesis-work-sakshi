"""Read-only local verification. Pass the kk-final-analysis directory as argv[1].

Only aggregated results are printed; no patient images or filenames are exported.
These are historical dataset smoke tests, NOT independent accuracy estimates.
"""
import ast
from io import BytesIO
from pathlib import Path
import random
import sys
import time
import json
import cv2
import numpy as np
from PIL import Image
from model_runtime import load_model, predict, predict_patches, extract_patches

root = Path(sys.argv[1])
print("Imports complete; loading checkpoint", flush=True)
load_model()
print("Checkpoint loaded", flush=True)
report = {"checkpoint_strict_load": True, "patch_tests": [], "full_image_tests": []}
for i, folder in enumerate(["without_metastasis", "with_metastasis"]):
    files = sorted((root / "patches_v4" / folder).glob("*.jpg"))
    selected = random.Random(42).sample(files, min(20, len(files)))
    images = []
    for path in selected:
        with Image.open(path) as im:
            images.append(im.convert("RGB"))
    scores = predict_patches(images)
    assert np.isfinite(scores).all()
    assert np.allclose(scores.sum(axis=1), 1, atol=1e-6)
    report["patch_tests"].append({"folder_class": folder, "tested": len(images),
        "matching_folder_label": int((scores.argmax(axis=1) == i).sum())})

# Isolate only pure data-reading functions, never execute the training script.
source = ast.parse((root / "analysis_code" / "pipeline_v4.py").read_text(encoding="utf-8"))
names = {"extract_tissue_patches"}
isolated = ast.Module(body=[n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names], type_ignores=[])
scope = {"cv2": cv2, "np": np, "Path": Path, "Image": Image, "random": random}
exec(compile(isolated, "original_read_only_functions", "exec"), scope)
groups = {"with_metastasis": [], "without_metastasis": []}
for directory, key in [("WITH METASTASIS", "with_metastasis"), ("WITHOUT METASTASIS", "without_metastasis"), ("NEW WITHOUT METASTASIS", "without_metastasis")]:
    for path in (root / "final-images-good-quality" / directory).rglob("*"):
        name = path.name.lower()
        # Use explicitly named H&E source images, avoiding the expensive and
        # uncertain colour heuristic used for unlabelled training inputs.
        if path.suffix.lower() not in [".jpg", ".jpeg", ".png"] or "he" not in name:
            continue
        if any(word in name for word in ["ihc", "comparison", "comparision", "screenshot"]):
            continue
        with Image.open(path) as im:
            if im.width >= 1000:
                groups[key].append(path)
print("Source H&E candidates", {k:len(v) for k,v in groups.items()}, flush=True)
for i, folder in enumerate(["without_metastasis", "with_metastasis"]):
    files = sorted(groups[folder])
    selected = random.Random(42).sample(files, min(3, len(files)))
    for index, path in enumerate(selected):
        with Image.open(path) as im:
            image = im.convert("RGB")
        start = time.perf_counter()
        result = predict(image)
        repeated = predict(image)
        assert result == repeated, "Repeated results changed"
        # Verify sampled patches against the original function + JPEG save path.
        random.seed(42)
        originals = scope["extract_tissue_patches"](path)
        reference = []
        for patch in originals:
            ok, data = cv2.imencode(".jpg", patch)
            assert ok
            reference.append(np.asarray(Image.open(BytesIO(data.tobytes())).convert("RGB")))
        ours = extract_patches(image)
        parity = len(ours) == len(reference) and all(np.array_equal(np.asarray(a), b) for a, b in zip(ours, reference))
        assert parity, "Patch preprocessing differs from original"
        report["full_image_tests"].append({"folder_class": folder, "sample": index+1,
            "prediction": result["label"], "score": round(result["confidence"],4),
            "patches": result["patch_count"], "preprocessing_exact_match": parity,
            "two_predictions_seconds": round(time.perf_counter()-start,2)})
for name, im in [("blank", Image.new("RGB", (512,512), "white")), ("too_small", Image.new("RGB", (100,100)))]:
    try:
        predict(im)
    except ValueError:
        report[name + "_rejected"] = True
    else:
        raise AssertionError(name + " should have been rejected")
print(json.dumps(report, indent=2))
