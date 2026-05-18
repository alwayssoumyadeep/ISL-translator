"""
Full ISL Training Pipeline
==========================
1. Download ASL Alphabet dataset from Kaggle
2. Extract MediaPipe hand landmarks → CSV
3. Train MLP classifier
4. Export to TensorFlow.js format
"""

import os
import sys
import json
import shutil
import numpy as np
import pandas as pd
import cv2
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm

# ─── Config ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
LANDMARKS_CSV = DATASET_DIR / "landmarks.csv"
MODEL_DIR = PROJECT_ROOT / "model"
TFJS_MODEL_DIR = MODEL_DIR / "tfjs_model"
MAX_IMAGES_PER_CLASS = 800  # Limit to speed up training (set None for all)
TEST_SPLIT = 0.2
RANDOM_STATE = 42

# MediaPipe settings
MP_CONFIDENCE = 0.5

print("=" * 60)
print("ISL Sign Language Training Pipeline")
print("=" * 60)

# ─── Step 1: Download Dataset ────────────────────────────────────────────────
print("\n[Step 1] Downloading ASL Alphabet dataset from Kaggle...")

import kagglehub

try:
    dataset_path = kagglehub.dataset_download("grassknoted/asl-alphabet")
    print(f"Downloaded to: {dataset_path}")

    # Find the actual image directory
    dataset_path = Path(dataset_path)
    # Look for the training folder
    possible_dirs = list(dataset_path.rglob("asl_alphabet_train"))
    if possible_dirs:
        train_dir = possible_dirs[0]
    else:
        # Maybe it's directly in the download path
        train_dir = dataset_path / "asl_alphabet_train"
        if not train_dir.exists():
            # List contents to find it
            contents = list(dataset_path.iterdir())
            print(f"Dataset contents: {[c.name for c in contents]}")
            for c in contents:
                if c.is_dir() and any(d.is_dir() for d in c.iterdir()):
                    train_dir = c
                    break

    print(f"Training data directory: {train_dir}")

    # List classes
    classes = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])
    print(f"Found {len(classes)} classes: {classes}")

    for cls in classes:
        count = len(list((train_dir / cls).iterdir()))
        print(f"  {cls}: {count} images")

except Exception as e:
    print(f"Error downloading dataset: {e}")
    print("Please download manually from: https://www.kaggle.com/datasets/grassknoted/asl-alphabet")
    print(f"Extract to: {DATASET_DIR / 'asl_alphabet_train'}")
    sys.exit(1)

# ─── Step 2: Extract MediaPipe Hand Landmarks ────────────────────────────────
print("\n[Step 2] Extracting hand landmarks with MediaPipe...")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    min_detection_confidence=MP_CONFIDENCE
)

def normalize_landmarks(landmarks):
    """
    Normalize hand landmarks to be translation and scale invariant.
    - Subtract wrist (landmark 0) for translation invariance
    - Divide by max distance from wrist for scale invariance
    """
    points = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])

    # Subtract wrist
    wrist = points[0]
    points = points - wrist

    # Scale normalization
    distances = np.linalg.norm(points, axis=1)
    max_dist = np.max(distances)
    if max_dist > 0:
        points = points / max_dist

    return points.flatten()  # 63-dim vector

def extract_landmarks_from_image(image_path):
    """Extract and normalize hand landmarks from an image."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
        return normalize_landmarks(results.multi_hand_landmarks[0].landmark)

    return None

# Process all images
all_features = []
all_labels = []
failed_count = 0

for cls in classes:
    cls_path = train_dir / cls
    images = list(cls_path.glob('*'))

    # Filter to image files
    images = [img for img in images if img.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp')]

    if MAX_IMAGES_PER_CLASS:
        images = images[:MAX_IMAGES_PER_CLASS]

    print(f"  Processing '{cls}' ({len(images)} images)...", end=" ", flush=True)

    cls_failed = 0
    for img_path in images:
        features = extract_landmarks_from_image(img_path)
        if features is not None:
            all_features.append(features)
            all_labels.append(cls)
        else:
            cls_failed += 1
            failed_count += 1

    print(f"OK ({len(images) - cls_failed} extracted, {cls_failed} failed)")

hands.close()

print(f"\nTotal: {len(all_features)} samples extracted, {failed_count} failed")

# Create DataFrame
feature_cols = []
for i in range(21):
    for coord in ['x', 'y', 'z']:
        feature_cols.append(f'landmark_{i}_{coord}')

df = pd.DataFrame(all_features, columns=feature_cols)
df['label'] = all_labels

# Save CSV
DATASET_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(LANDMARKS_CSV, index=False)
print(f"Saved landmarks CSV: {LANDMARKS_CSV} ({df.shape[0]} rows, {df.shape[1]} columns)")

# ─── Step 3: Train MLP Classifier ────────────────────────────────────────────
print("\n[Step 3] Training MLP classifier...")

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

# Prepare data
X = df[feature_cols].values.astype(np.float32)
y = df['label'].values

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
num_classes = len(label_encoder.classes_)

# Save label mapping
label_mapping = {i: cls for i, cls in enumerate(label_encoder.classes_)}

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=TEST_SPLIT, random_state=RANDOM_STATE, stratify=y_encoded
)

print(f"Train: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
print(f"Classes: {num_classes} ({list(label_encoder.classes_)})")

# Build model
model = keras.Sequential([
    keras.layers.Input(shape=(63,)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# Train
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor='val_accuracy',
        patience=10,
        restore_best_weights=True
    ),
    keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=100,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# Evaluate
test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
print(f"Test Loss: {test_loss:.4f}")

# Classification report
y_pred = model.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)
print("\nClassification Report:")
print(classification_report(y_test, y_pred_classes, target_names=label_encoder.classes_))

# ─── Step 4: Save Keras Model ────────────────────────────────────────────────
print("\n[Step 4] Saving Keras model...")

MODEL_DIR.mkdir(parents=True, exist_ok=True)

keras_path = MODEL_DIR / "sign_language_model.keras"
model.save(keras_path)
print(f"Saved Keras model: {keras_path}")

# Save label mapping
mapping_path = MODEL_DIR / "label_mapping.json"
with open(mapping_path, 'w') as f:
    json.dump(label_mapping, f, indent=2)
print(f"Saved label mapping: {mapping_path}")

# ─── Step 5: Export to TensorFlow.js ─────────────────────────────────────────
print("\n[Step 5] Exporting to TensorFlow.js format...")

# Clean up old TF.js model if exists
if TFJS_MODEL_DIR.exists():
    shutil.rmtree(TFJS_MODEL_DIR)
TFJS_MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Use tensorflowjs converter
result = os.system(
    f'{sys.executable} -m tensorflowjs.converters.keras_saved_model_to_tfjs '
    f'"{keras_path}" "{TFJS_MODEL_DIR}"'
)

if result != 0:
    # Try alternative conversion method
    print("Trying alternative conversion...")
    import tensorflowjs as tfjs
    tfjs.converters.save_keras_model(model, str(TFJS_MODEL_DIR))

# List output files
print("\nTF.js model files:")
for f in sorted(TFJS_MODEL_DIR.iterdir()):
    size = f.stat().st_size
    if size > 1024 * 1024:
        print(f"  {f.name}: {size / (1024*1024):.2f} MB")
    else:
        print(f"  {f.name}: {size / 1024:.1f} KB")

# Copy model files to model/ root for easy web access
for f in TFJS_MODEL_DIR.iterdir():
    dst = MODEL_DIR / f.name
    if dst.exists():
        dst.unlink()
    shutil.copy2(f, dst)
    print(f"  Copied {f.name} → model/")

print("\n" + "=" * 60)
print("Training pipeline complete!")
print(f"Test Accuracy: {test_accuracy*100:.2f}%")
print(f"Model files in: {MODEL_DIR}")
print("=" * 60)
print("\nNext steps:")
print("1. Start local server: npx serve . -l 3000")
print("2. Open http://localhost:3000")
print("3. Click 'Start Translating' and allow camera access")
