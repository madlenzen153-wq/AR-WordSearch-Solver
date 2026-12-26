"""Reproducible measurements quoted in the report. Writes measurements.json."""
import collections, json, sys, time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ar_wordsearch.ocr.reader import prepare_template_bank, recognize_cell
from ar_wordsearch.ocr.templates import generate_templates
from ar_wordsearch.pipeline import WordSearchPipeline
from ar_wordsearch.preproc.filters import benchmark_filter

rng = np.random.default_rng(0)
templates = generate_templates()
bank = prepare_template_bank(templates)
out = {}

# 1) Reader on synthetic cells with known letters (noise, blur, rotation).
confusion = collections.Counter()
total = correct = 0
fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
         cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX]
for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
    for font in fonts:
        for trial in range(10):
            cell = np.full((64, 64), 235, np.uint8)
            thick = int(rng.integers(1, 4))
            (w, h), _ = cv2.getTextSize(letter, font, 1.4, thick)
            cv2.putText(cell, letter, ((64 - w) // 2, (64 + h) // 2), font,
                        1.4, 20, thick, cv2.LINE_AA)
            matrix = cv2.getRotationMatrix2D((32, 32), rng.uniform(-8, 8), 1)
            cell = cv2.warpAffine(cell, matrix, (64, 64), borderValue=235)
            cell = cv2.GaussianBlur(cell, (0, 0), rng.uniform(0.3, 1.8))
            cell = np.clip(cell + rng.normal(0, 14, cell.shape), 0, 255).astype(np.uint8)
            predicted = recognize_cell(cell, templates, prepared_templates=bank)[0][0][0]
            total += 1
            correct += predicted == letter
            if predicted != letter:
                confusion[f"{letter}->{predicted}"] += 1
out["reader"] = {"cells": total, "accuracy": correct / total,
                 "top_errors": confusion.most_common(5)}

# 2) Filters.
gray = cv2.imread(str(ROOT / "data/example_1.png"), 0)
out["filters"] = {}
for name in ("gaussian", "median", "bilateral"):
    r = benchmark_filter(gray, name)
    out["filters"][name] = {"ms": r["time_ms"], "psnr": r["psnr"]}

# 3) Limits on the 12x12 puzzle.
folder = ROOT / "test_images_12x12"
pipeline = WordSearchPipeline(folder / "words_12x12.txt")
image = cv2.copyMakeBorder(cv2.imread(str(folder / "puzzle_12x12.png")),
                           200, 200, 200, 200, 0, value=(70, 100, 140))
h, w = image.shape[:2]
base = pipeline.process_image(image)

def solved(result):
    return result["success"] and len(result["found"]) == len(pipeline.words)

scales = []
for s in (1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.25, 0.2):
    result = pipeline.process_image(cv2.resize(image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    if not solved(result):
        break
    c = result["corners"]
    scales.append(float(np.linalg.norm(c[1] - c[0]) / 12))
out["min_cell_px"] = min(scales) if scales else None

tilts, errors = [], []
f = max(w, h) * 1.2
quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
for angle in (10, 20, 30, 40, 50, 60):
    a = np.radians(angle)
    pts = []
    for x, y in quad - (w / 2, h / 2):
        z = f + y * np.sin(a)
        pts.append((f * x / z + w / 2, f * y * np.cos(a) / z + h / 2))
    M = cv2.getPerspectiveTransform(quad, np.float32(pts))
    result = pipeline.process_image(cv2.warpPerspective(image, M, (w, h), borderValue=(70, 100, 140)))
    if not solved(result):
        break
    tilts.append(angle)
    truth = cv2.perspectiveTransform(base["corners"].reshape(1, 4, 2), M)[0]
    errors.append(float(np.mean([np.min(np.linalg.norm(truth - p, axis=1)) for p in result["corners"]])))
out["max_tilt_deg"] = max(tilts) if tilts else 0
out["corner_error_px"] = float(np.mean(errors)) if errors else None

# 4) Uneven lighting and motion blur.
ramp = np.linspace(0.35, 1.0, w)[None, :, None]
out["solved_uneven_light"] = solved(pipeline.process_image((image * ramp).astype(np.uint8)))
out["solved_motion_blur"] = {}
for k in (5, 11, 21):
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2] = 1 / k
    out["solved_motion_blur"][k] = solved(pipeline.process_image(cv2.filter2D(image, -1, kernel)))

(ROOT / "measurements.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out))
