import os
import json
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# ──────────────────────────────────────────────
# Paths (same as main.py)
# ──────────────────────────────────────────────
BASE_DIR    = os.path.dirname(__file__)
MODEL_PATH  = os.path.join(BASE_DIR, "model.h5")
LABELS_PATH = os.path.join(BASE_DIR, "labels.json")
TEST_DIR    = os.path.join(BASE_DIR, "dataset", "test_set")

IMG_SIZE   = (224, 224)
BATCH_SIZE = 32

# ──────────────────────────────────────────────
# Load model & labels
# ──────────────────────────────────────────────
print("[INFO] Loading model...")
model = load_model(MODEL_PATH)

with open(LABELS_PATH, "r") as f:
    labels = json.load(f)
labels = {int(k): v for k, v in labels.items()}

# ──────────────────────────────────────────────
# Prepare test data generator
# ──────────────────────────────────────────────
test_datagen = ImageDataGenerator(rescale=1.0 / 255)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False,
)

total_images = test_generator.samples
filenames    = test_generator.filenames       # relative paths like "BA-cellulitis/img001.jpg"
true_classes = test_generator.classes         # integer class indices

# ──────────────────────────────────────────────
# Overall evaluation
# ──────────────────────────────────────────────
print(f"\n[INFO] Evaluating model on {total_images} test images...\n")
loss, accuracy = model.evaluate(test_generator)

print(f"\n🔥 Overall Test Accuracy: {accuracy:.4f}")
print(f"🔥 Overall Test Loss:     {loss:.4f}")

# ──────────────────────────────────────────────
# Predict ALL images
# ──────────────────────────────────────────────
print(f"\n[INFO] Predicting all {total_images} images...\n")
predictions = model.predict(test_generator)

pred_classes = np.argmax(predictions, axis=1)
confidences  = np.max(predictions, axis=1)

# ──────────────────────────────────────────────
# Per-image results
# ──────────────────────────────────────────────
correct = 0
wrong   = 0

print("=" * 70)
print(f"{'#':<5} {'FILE':<45} {'PREDICTED':<25} {'ACTUAL':<25} {'CONF':>6}  {'✓/✗'}")
print("=" * 70)

for i in range(total_images):
    pred_label = labels[pred_classes[i]]
    true_label = labels[true_classes[i]]
    conf       = confidences[i]
    is_correct = pred_classes[i] == true_classes[i]

    if is_correct:
        correct += 1
        status = "✓"
    else:
        wrong += 1
        status = "✗"

    print(f"{i+1:<5} {filenames[i]:<45} {pred_label:<25} {true_label:<25} {conf:>5.2%}  {status}")

print("=" * 70)

# ──────────────────────────────────────────────
# Per-class accuracy breakdown
# ──────────────────────────────────────────────
num_classes = len(labels)

# Collect per-class counts
class_correct = {c: 0 for c in range(num_classes)}
class_total   = {c: 0 for c in range(num_classes)}

for i in range(total_images):
    true_idx = true_classes[i]
    class_total[true_idx] += 1
    if pred_classes[i] == true_idx:
        class_correct[true_idx] += 1

print("\n" + "=" * 55)
print(f"{'CLASS':<35} {'CORRECT':>8} {'TOTAL':>7} {'ACC':>8}")
print("=" * 55)

for idx in sorted(labels.keys()):
    name = labels[idx]
    c    = class_correct[idx]
    t    = class_total[idx]
    acc  = (c / t * 100) if t > 0 else 0.0
    print(f"{name:<35} {c:>8} {t:>7} {acc:>7.2f}%")

print("=" * 55)

# ──────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────
print(f"\n📊 SUMMARY")
print(f"   Total images : {total_images}")
print(f"   Correct      : {correct}")
print(f"   Wrong        : {wrong}")
print(f"   Accuracy     : {correct / total_images:.4f} ({correct / total_images * 100:.2f}%)")