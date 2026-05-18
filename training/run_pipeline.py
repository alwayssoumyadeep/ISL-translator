"""Streamlined training pipeline — run this single script."""
import os, sys, json, shutil, time
import numpy as np
import pandas as pd
import cv2
from pathlib import Path

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT / "dataset"
CSV_PATH = DATASET_DIR / "landmarks.csv"
MODEL_DIR = PROJECT / "model"
TFJS_DIR = MODEL_DIR / "tfjs_model"
TRAIN_DIR = Path(r"C:\Users\ghose\.cache\kagglehub\datasets\grassknoted\asl-alphabet\versions\1\asl_alphabet_train\asl_alphabet_train")
LETTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
MAX_PER_CLASS = 500  # 500 × 26 = 13,000 samples

# ─── 1. Extract Landmarks ────────────────────────────────────────────────────
print("=" * 50)
print("STEP 1: Extracting landmarks")
print("=" * 50)

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# Download the hand landmarker model
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
HANDLER_MODEL = PROJECT / "training" / "hand_landmarker.task"

if not HANDLER_MODEL.exists():
    print("Downloading HandLandmarker model...")
    import urllib.request
    urllib.request.urlretrieve(MODEL_URL, HANDLER_MODEL)
    print(f"Downloaded to {HANDLER_MODEL}")

# Create HandLandmarker
base_options = mp_python.BaseOptions(model_asset_path=str(HANDLER_MODEL))
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5
)
detector = vision.HandLandmarker.create_from_options(options)

def normalize(lm_list):
    """Normalize landmarks: wrist-centered, scale-invariant."""
    pts = np.array([[l.x, l.y, l.z] for l in lm_list])
    pts -= pts[0]  # Center on wrist
    d = np.linalg.norm(pts, axis=1).max()
    if d > 0:
        pts /= d
    return pts.flatten()

features, labels = [], []
t0 = time.time()
total_failed = 0

for letter in LETTERS:
    imgs = list((TRAIN_DIR / letter).glob("*.jpg"))[:MAX_PER_CLASS]
    ok = 0
    for p in imgs:
        img = cv2.imread(str(p))
        if img is None:
            total_failed += 1
            continue

        # Convert BGR to RGB then to MediaPipe Image
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        result = detector.detect(mp_image)

        if result.hand_landmarks and len(result.hand_landmarks) > 0:
            features.append(normalize(result.hand_landmarks[0]))
            labels.append(letter)
            ok += 1
        else:
            total_failed += 1

    print(f"  {letter}: {ok}/{len(imgs)}")

detector.close()
print(f"\nExtracted {len(features)} samples ({total_failed} failed) in {time.time()-t0:.0f}s")

# Save CSV
DATASET_DIR.mkdir(exist_ok=True)
cols = [f"lm_{i}_{c}" for i in range(21) for c in "xyz"]
df = pd.DataFrame(features, columns=cols)
df["label"] = labels
df.to_csv(CSV_PATH, index=False)
print(f"Saved: {CSV_PATH}")

# ─── 2. Train Model ─────────────────────────────────────────────────────────
print("\n" + "=" * 50)
print("STEP 2: Training MLP")
print("=" * 50)

import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

X = df[cols].values.astype(np.float32)
le = LabelEncoder()
y = le.fit_transform(df["label"].values)
n_cls = len(le.classes_)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Train: {len(X_train)}, Test: {len(X_test)}, Classes: {n_cls}")

model = keras.Sequential([
    keras.layers.Input(shape=(63,)),
    keras.layers.Dense(128, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation='relu'),
    keras.layers.Dense(n_cls, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=80, batch_size=64,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6)
    ],
    verbose=1
)

acc = model.evaluate(X_test, y_test, verbose=0)[1]
print(f"\nTest Accuracy: {acc*100:.2f}%")

yp = np.argmax(model.predict(X_test, verbose=0), axis=1)
print(classification_report(y_test, yp, target_names=le.classes_))

# ─── 3. Save & Export ───────────────────────────────────────────────────────
print("=" * 50)
print("STEP 3: Exporting to TF.js")
print("=" * 50)

MODEL_DIR.mkdir(exist_ok=True)
keras_path = MODEL_DIR / "model.keras"
model.save(keras_path)

# Label mapping
lm = {str(i): c for i, c in enumerate(le.classes_)}
with open(MODEL_DIR / "label_mapping.json", "w") as f:
    json.dump(lm, f, indent=2)

# TF.js export
if TFJS_DIR.exists():
    shutil.rmtree(TFJS_DIR)
TFJS_DIR.mkdir(parents=True)

import tensorflowjs as tfjs
tfjs.converters.save_keras_model(model, str(TFJS_DIR))

# Copy to model/ root
for f in TFJS_DIR.iterdir():
    shutil.copy2(f, MODEL_DIR / f.name)
    print(f"  {f.name}")

print(f"\n{'='*50}")
print(f"DONE! Test Accuracy: {acc*100:.2f}%")
print(f"Model files in: {MODEL_DIR}")
print(f"{'='*50}")
