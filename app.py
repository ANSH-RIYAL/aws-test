import base64
import io
import json
import os
from typing import Any, Dict, List

from flask import Flask, jsonify, request
from PIL import Image
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from models.cnn import (
    DEFAULT_IMAGE_SIZE,
    build_model,
    get_inference_transform,
    load_class_names,
    load_weights_if_available,
)


def create_app() -> Flask:
    app = Flask(__name__)

    # Load environment variables from .env if present
    load_dotenv()

    weights_path = os.environ.get("WEIGHTS_PATH", os.path.join("scalars", "weights.pth"))
    class_names_path = os.environ.get("CLASS_NAMES_PATH", os.path.join("scalars", "class_names.json"))
    metrics_path = os.environ.get("METRICS_PATH", os.path.join("scalars", "metrics.json"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load class names and model
    class_names: List[str] = load_class_names(class_names_path)
    num_classes = len(class_names)

    model = build_model(num_classes=num_classes, device=device)
    model = load_weights_if_available(model, weights_path=weights_path, device=device)
    model.eval()

    transform = get_inference_transform(DEFAULT_IMAGE_SIZE)

    def read_image_from_request() -> Image.Image:
        if "file" in request.files:
            file_storage = request.files["file"]
            image_bytes = file_storage.read()
            return Image.open(io.BytesIO(image_bytes)).convert("RGB")
        if request.is_json:
            data = request.get_json(silent=True) or {}
            if isinstance(data, dict) and "image_base64" in data:
                try:
                    image_bytes = base64.b64decode(data["image_base64"])
                    return Image.open(io.BytesIO(image_bytes)).convert("RGB")
                except Exception as e:
                    raise ValueError(f"Invalid base64 image: {e}")
        raise ValueError("No image provided. Use multipart form 'file' or JSON 'image_base64'.")

    @app.get("/health")
    def health() -> Any:
        return jsonify({"status": "ok"})

    @app.get("/model/info")
    def model_info() -> Any:
        return jsonify(
            {
                "num_classes": num_classes,
                "class_names": class_names,
                "input_size": list(DEFAULT_IMAGE_SIZE),
                "device": device.type,
                "weights_loaded": bool(os.path.exists(weights_path)),
            }
        )

    @app.get("/metrics")
    def metrics() -> Any:
        if os.path.exists(metrics_path):
            with open(metrics_path, "r", encoding="utf-8") as f:
                return jsonify(json.load(f))
        return jsonify({"message": "No metrics available yet."})

    @app.post("/predict")
    def predict() -> Any:
        try:
            image = read_image_from_request()
        except ValueError as e:
            return jsonify({"error": str(e)}), 400

        tensor = transform(image).unsqueeze(0)
        tensor = tensor.to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = F.softmax(logits, dim=1)[0]

        top_k = int(request.args.get("top_k", "3"))
        top_k = max(1, min(top_k, len(class_names)))
        values, indices = torch.topk(probs, k=top_k)

        results: List[Dict[str, Any]] = []
        for score, idx in zip(values.tolist(), indices.tolist()):
            results.append({
                "class": class_names[idx] if idx < len(class_names) else str(idx),
                "prob": float(score),
                "index": int(idx),
            })

        return jsonify({
            "predictions": results,
        })

    return app


app = create_app()

if __name__ == "__main__":
    # load .env here as well when running directly
    load_dotenv()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host=host, port=port, debug=debug)


