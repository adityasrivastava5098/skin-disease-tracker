"""
Skin Disease Detection System
==============================
A CNN-based skin disease classifier using Transfer Learning (MobileNetV2)
with a FastAPI prediction endpoint.

Usage:
  Training:   python main.py --train
  Serving:    uvicorn main:app --reload
"""

# ──────────────────────────────────────────────
# 1. IMPORTS
# ──────────────────────────────────────────────
import os
import sys
import json
import argparse
import numpy as np
from io import BytesIO

# TensorFlow / Keras imports
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# FastAPI imports
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse

# PIL for image handling during prediction
from PIL import Image

# ──────────────────────────────────────────────
# 2. CONFIGURATION
# ──────────────────────────────────────────────

# Paths
DATASET_DIR   = os.path.join(os.path.dirname(__file__), "dataset")
TRAIN_DIR     = os.path.join(DATASET_DIR, "train_set")
TEST_DIR      = os.path.join(DATASET_DIR, "test_set")
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "model.h5")
LABELS_PATH   = os.path.join(os.path.dirname(__file__), "labels.json")

# Image settings
IMG_SIZE       = (224, 224)       # MobileNetV2 default input size
BATCH_SIZE     = 32
EPOCHS         = 20               # Max epochs (early stopping may halt sooner)
LEARNING_RATE  = 0.0001

# Allowed upload extensions
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "bmp", "webp"}


# ──────────────────────────────────────────────
# 3. TRAINING LOGIC
# ──────────────────────────────────────────────

def train_model():
    """
    Loads images from the dataset folders, builds a MobileNetV2-based
    transfer-learning model, trains it, and saves the result to model.h5.
    """

    # --- 3a. Verify dataset directories exist ---
    if not os.path.isdir(TRAIN_DIR):
        print(f"[ERROR] Training directory not found: {TRAIN_DIR}")
        sys.exit(1)
    if not os.path.isdir(TEST_DIR):
        print(f"[ERROR] Test directory not found: {TEST_DIR}")
        sys.exit(1)

    # --- 3b. Data generators with augmentation ---
    # Training data gets light augmentation to improve generalisation
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,              # Normalise pixels to [0, 1]
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    # Validation / test data only gets normalisation (no augmentation)
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    # Load images from folders — class names are read from subfolder names
    train_generator = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True,
    )

    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=IMG_SIZE,
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False,
    )

    # Number of classes detected dynamically
    num_classes = train_generator.num_classes
    class_indices = train_generator.class_indices          # e.g. {'BA-cellulitis': 0, ...}
    # Invert so we can map index → label later
    index_to_label = {v: k for k, v in class_indices.items()}

    print(f"\n[INFO] Detected {num_classes} classes: {list(class_indices.keys())}")
    print(f"[INFO] Training samples : {train_generator.samples}")
    print(f"[INFO] Validation samples: {test_generator.samples}\n")

    # --- 3c. Build the model ---
    # Load MobileNetV2 pretrained on ImageNet, without the top classification head
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )

    # Freeze the base model so its weights aren't updated initially
    base_model.trainable = False

    # Add custom classification head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)        # Flatten spatial features
    x = Dense(128, activation="relu")(x)   # Fully-connected layer
    x = Dropout(0.3)(x)                    # Regularisation
    predictions = Dense(num_classes, activation="softmax")(x)  # Output layer

    model = Model(inputs=base_model.input, outputs=predictions)

    # Compile with Adam optimiser and categorical cross-entropy loss
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.summary()

    # --- 3d. Callbacks ---
    callbacks = [
        # Stop early if validation loss stops improving
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        # Reduce learning rate when validation loss plateaus
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # --- 3e. Train ---
    print("\n[INFO] Starting training...\n")
    history = model.fit(
        train_generator,
        epochs=EPOCHS,
        validation_data=test_generator,
        callbacks=callbacks,
    )

    # --- 3f. Evaluate ---
    loss, accuracy = model.evaluate(test_generator)
    print(f"\n[RESULT] Test Loss: {loss:.4f}")
    print(f"[RESULT] Test Accuracy: {accuracy:.4f}")

    # --- 3g. Save model and label mapping ---
    model.save(MODEL_PATH)
    print(f"\n[INFO] Model saved to {MODEL_PATH}")

    with open(LABELS_PATH, "w") as f:
        json.dump(index_to_label, f, indent=2)
    print(f"[INFO] Label mapping saved to {LABELS_PATH}")

    return history


# ──────────────────────────────────────────────
# 4. PREDICTION HELPERS
# ──────────────────────────────────────────────

def load_trained_model():
    """Load the saved Keras model from disk. Returns None if not found."""
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading model from {MODEL_PATH}")
        return load_model(MODEL_PATH)
    return None


def load_labels():
    """Load index-to-label mapping. Returns None if not found."""
    if os.path.exists(LABELS_PATH):
        with open(LABELS_PATH, "r") as f:
            raw = json.load(f)
        # JSON keys are strings; convert back to int keys
        return {int(k): v for k, v in raw.items()}
    return None


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Apply the SAME preprocessing used during training:
      1. Resize to 224×224
      2. Convert to RGB (in case of RGBA / grayscale)
      3. Normalise pixel values to [0, 1]
      4. Add batch dimension
    """
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = np.array(image, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # shape: (1, 224, 224, 3)
    return img_array


# ──────────────────────────────────────────────
# 5. FASTAPI APPLICATION
# ──────────────────────────────────────────────

app = FastAPI(
    title="Skin Disease Detection API",
    description="Upload a skin image to get a disease prediction.",
    version="1.0.0",
)

# Load model and labels once at startup (lazy — only when serving API)
_model = None
_labels = None


@app.on_event("startup")
def startup_event():
    """Attempt to load the trained model when the API server starts."""
    global _model, _labels
    _model = load_trained_model()
    _labels = load_labels()
    if _model is None:
        print("[WARNING] No trained model found. Train first with: python main.py --train")
    if _labels is None:
        print("[WARNING] No label mapping found. Train first to generate labels.json")


@app.get("/", summary="Health check")
def root():
    """Simple health-check endpoint."""
    return {
        "status": "running",
        "model_loaded": _model is not None,
        "message": "POST an image to /predict to get a diagnosis.",
    }


@app.post("/predict", summary="Predict skin disease from an uploaded image")
async def predict(file: UploadFile = File(...)):
    """
    Accepts an image file upload and returns the predicted skin disease
    along with a confidence score.
    """

    # --- 5a. Check model availability ---
    if _model is None or _labels is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train the model first using: python main.py --train",
        )

    # --- 5b. Validate file extension ---
    filename = file.filename or ""
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{extension}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # --- 5c. Read and decode image ---
    try:
        contents = await file.read()
        image = Image.open(BytesIO(contents))
    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Could not read the uploaded file as an image. Please upload a valid image.",
        )

    # --- 5d. Preprocess and predict ---
    img_array = preprocess_image(image)
    predictions = _model.predict(img_array, verbose=0)  # shape: (1, num_classes)

    predicted_index = int(np.argmax(predictions[0]))
    confidence = float(predictions[0][predicted_index])
    predicted_label = _labels.get(predicted_index, "Unknown")

    # --- 5e. Return result ---
    return JSONResponse(content={
        "prediction": predicted_label,
        "confidence": round(confidence, 4),
    })


# ──────────────────────────────────────────────
# 6. MAIN ENTRY POINT (CLI)
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Skin Disease Detection System")
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train the CNN model on the dataset",
    )
    args = parser.parse_args()

    if args.train:
        train_model()
    else:
        # If no flag is passed, print usage help
        print("Usage:")
        print("  Train model :  python main.py --train")
        print("  Start API   :  uvicorn main:app --reload")
