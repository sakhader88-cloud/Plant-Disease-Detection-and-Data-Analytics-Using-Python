"""Serverless inference endpoint (Google Cloud Functions, Python, HTTP trigger).

Request : POST multipart/form-data with a file field named "image"
          (or raw image bytes in the body).
Response: {"predictions": [{"label": ..., "confidence": ...}, ...]}

Needs plant_model.tflite and labels.json next to this file (copy from ../models).
"""
import io
import json
from pathlib import Path

import functions_framework
import numpy as np
from PIL import Image
from tflite_runtime.interpreter import Interpreter  # or: from tensorflow.lite import Interpreter

HERE = Path(__file__).parent
LABELS = json.loads((HERE / "labels.json").read_text())

# Loaded once per container (cold start), reused across invocations.
_interp = Interpreter(model_path=str(HERE / "plant_model.tflite"))
_interp.allocate_tensors()
_in = _interp.get_input_details()[0]
_out = _interp.get_output_details()[0]
_H, _W = int(_in["shape"][1]), int(_in["shape"][2])

CORS = {"Access-Control-Allow-Origin": "*"}


def _predict(img_bytes: bytes, top_k: int = 3):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB").resize((_W, _H))
    x = np.asarray(img, dtype=np.float32)[None]  # raw 0-255; model rescales inside
    _interp.set_tensor(_in["index"], x)
    _interp.invoke()
    probs = _interp.get_tensor(_out["index"])[0]
    top = np.argsort(probs)[::-1][:top_k]
    return [{"label": LABELS[i], "confidence": round(float(probs[i]), 4)} for i in top]


@functions_framework.http
def predict(request):
    if request.method == "OPTIONS":
        return ("", 204, {**CORS, "Access-Control-Allow-Methods": "POST",
                          "Access-Control-Allow-Headers": "Content-Type"})
    if request.method != "POST":
        return (json.dumps({"error": "Use POST"}), 405, CORS)

    data = request.files["image"].read() if "image" in request.files else request.get_data()
    if not data:
        return (json.dumps({"error": "No image provided"}), 400, CORS)
    try:
        preds = _predict(data)
    except Exception as e:  # bad/corrupt image
        return (json.dumps({"error": f"Could not process image: {e}"}), 400, CORS)

    body = {"predictions": preds, "low_confidence": preds[0]["confidence"] < 0.6}
    return (json.dumps(body), 200, {**CORS, "Content-Type": "application/json"})
