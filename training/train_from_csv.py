"""Train MLP on existing landmarks CSV and export to TF.js."""
import json, shutil, sys
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT / "dataset" / "landmarks.csv"
MODEL_DIR = PROJECT / "model"
TFJS_DIR = MODEL_DIR / "tfjs_model"

# ─── Load data ────────────────────────────────────────────────────────────────
print("Loading landmarks CSV...")
df = pd.read_csv(CSV_PATH)
feature_cols = [c for c in df.columns if c != "label"]
X = df[feature_cols].values.astype(np.float32)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(df["label"].values)
n_cls = len(le.classes_)
print(f"Samples: {len(X)}, Features: {X.shape[1]}, Classes: {n_cls}")

# ─── Train/test split ─────────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)}, Test: {len(X_test)}")

# ─── Build & train model ──────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras

model = keras.Sequential([
    keras.layers.Input(shape=(63,)),
    keras.layers.Dense(128, activation="relu"),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.3),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.BatchNormalization(),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(32, activation="relu"),
    keras.layers.Dense(n_cls, activation="softmax"),
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

history = model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=80, batch_size=64,
    callbacks=[
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=10, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
    ],
    verbose=1,
)

acc = model.evaluate(X_test, y_test, verbose=0)[1]
print(f"\nTest Accuracy: {acc*100:.2f}%")

# ─── Save label mapping ──────────────────────────────────────────────────────
MODEL_DIR.mkdir(exist_ok=True)
lm = {str(i): c for i, c in enumerate(le.classes_)}
with open(MODEL_DIR / "label_mapping.json", "w") as f:
    json.dump(lm, f, indent=2)

# ─── Export to TF.js (manual — tensorflowjs package is broken with Keras 3) ──
def simplify_value(v):
    """Recursively simplify Keras 3 config values for TF.js compatibility."""
    if isinstance(v, dict):
        if "module" in v and "class_name" in v:
            cls = v["class_name"]
            if cls == "DTypePolicy":
                return v.get("config", {}).get("name", "float32")
            init_map = {
                "GlorotUniform": {"class_name": "GlorotUniform", "config": {"seed": None}},
                "Zeros": {"class_name": "Zeros", "config": {}},
                "Ones": {"class_name": "Ones", "config": {}},
            }
            if cls in init_map:
                return init_map[cls]
            return cls
        return {k: simplify_value(vv) for k, vv in v.items()}
    if isinstance(v, list):
        return [simplify_value(x) for x in v]
    return v

# Collect weights
weight_entries = []
weight_blobs = []
for layer in model.layers:
    ws = layer.get_weights()
    if not ws:
        continue
    for i, w in enumerate(ws):
        w32 = w.astype(np.float32)
        name = layer.name + "/" + ("kernel" if i == 0 and len(ws) == 2 else
                                    "bias"   if i == 1 and len(ws) == 2 else
                                    "gamma"  if i == 0 and len(ws) == 4 else
                                    "beta"   if i == 1 and len(ws) == 4 else
                                    "moving_mean" if i == 2 else
                                    "moving_variance" if i == 3 else "weight")
        weight_entries.append({"name": name, "shape": list(w32.shape), "dtype": "float32"})
        weight_blobs.append(w32.tobytes())

# Build TF.js-compatible topology
layers_config = []
first_dense = True
for layer in model.layers:
    cfg = simplify_value(layer.get_config())
    for key in ["quantization_config", "synchronized"]:
        cfg.pop(key, None)
    # TF.js needs batch_input_shape on first layer (Keras 3 uses separate Input layer)
    if first_dense and layer.__class__.__name__ == "Dense":
        cfg["batch_input_shape"] = [None, 63]
        first_dense = False
    layers_config.append({
        "class_name": layer.__class__.__name__,
        "config": cfg,
        "name": layer.name,
        "inbound_nodes": []
    })

model_json = {
    "format": "layers-model",
    "generatedBy": "manual-export",
    "convertedBy": None,
    "modelTopology": {
        "class_name": "Sequential",
        "config": {"name": "sequential", "layers": layers_config},
        "keras_version": "2.4.0",
        "backend": "tensorflow",
    },
    "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": weight_entries}],
}

# Write files
if TFJS_DIR.exists():
    shutil.rmtree(TFJS_DIR)
TFJS_DIR.mkdir(parents=True)

with open(TFJS_DIR / "model.json", "w") as f:
    json.dump(model_json, f)
with open(TFJS_DIR / "group1-shard1of1.bin", "wb") as f:
    for blob in weight_blobs:
        f.write(blob)

for f in TFJS_DIR.iterdir():
    dst = MODEL_DIR / f.name
    if dst.exists():
        dst.unlink()
    shutil.copy2(f, dst)
    print(f"  {f.name}: {f.stat().st_size / 1024:.1f} KB")

print(f"\nDone! Accuracy: {acc*100:.2f}%")
print(f"Model files in: {MODEL_DIR}")
