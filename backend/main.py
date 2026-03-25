"""
Skin Disease Detection — FastAPI Backend
==========================================
Loads the trained model (model.h5) and label mapping (labels.json),
exposes a POST /predict endpoint for image classification.
"""

import os
import json
import numpy as np
from io import BytesIO

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from tensorflow.keras.models import load_model
from PIL import Image

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # project root
MODEL_PATH  = os.path.join(BASE_DIR, "AIModel", "model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "AIModel", "labels.json")

IMG_SIZE           = (224, 224)
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}

# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title="Skin Disease Detection API",
    description="AI-powered skin disease classifier",
    version="1.0.0",
)

# Enable CORS so the React frontend can call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # allow all origins (dev mode)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ──────────────────────────────────────────────
# Model & label loading (once at startup)
# ──────────────────────────────────────────────
_model  = None
_labels = None


@app.on_event("startup")
def load_assets():
    """Load model and labels when the server starts."""
    global _model, _labels

    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading model from {MODEL_PATH}")
        _model = load_model(MODEL_PATH)
    else:
        print(f"[WARNING] Model not found at {MODEL_PATH}")

    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r") as f:
            raw = json.load(f)
        _labels = {int(k): v for k, v in raw.items()}
        print(f"[INFO] Loaded {len(_labels)} class labels")
    else:
        print(f"[WARNING] Labels file not found at {LABELS_PATH}")


# ──────────────────────────────────────────────
# Preprocessing (must match training pipeline)
# ──────────────────────────────────────────────
def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize → RGB → normalise → add batch dim."""
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    arr   = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────
@app.get("/", summary="Health check")
def root():
    return {
        "status": "running",
        "model_loaded": _model is not None,
    }


@app.post("/predict", summary="Predict skin disease from an image")
async def predict(file: UploadFile = File(...)):
    # Check model availability
    if _model is None or _labels is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Ensure model.h5 and labels.json exist in the project root.",
        )

    # Validate extension
    filename  = file.filename or ""
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{extension}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Read & decode image
    try:
        contents = await file.read()
        image    = Image.open(BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    # Predict
    img_array       = preprocess_image(image)
    predictions     = _model.predict(img_array, verbose=0)
    predicted_index = int(np.argmax(predictions[0]))
    confidence      = float(predictions[0][predicted_index])
    predicted_label = _labels.get(predicted_index, "Unknown")

    return JSONResponse(content={
        "prediction": predicted_label,
        "confidence": round(confidence, 4),
    })
