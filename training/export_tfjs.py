"""Manually export a Keras Sequential model to TF.js layers-model format.

Bypasses the tensorflowjs Python package entirely (it's broken with Keras 3).
Writes model.json (topology + weight manifest) and a single .bin shard.
"""
import json, shutil
import numpy as np
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT / "model"
KERAS_PATH = MODEL_DIR / "model.keras"
TFJS_DIR = MODEL_DIR / "tfjs_model"

# ─── Load model ───────────────────────────────────────────────────────────────
import tensorflow as tf
from tensorflow import keras

model = keras.models.load_model(KERAS_PATH)
print("Loaded model:")
model.summary()

# ─── Collect weights ──────────────────────────────────────────────────────────
weight_entries = []   # for the manifest
weight_blobs = []     # raw bytes
byte_offset = 0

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
                                    "moving_variance" if i == 3 else
                                    "weight")
        nbytes = w32.nbytes
        weight_entries.append({
            "name": name,
            "shape": list(w32.shape),
            "dtype": "float32",
        })
        weight_blobs.append(w32.tobytes())
        byte_offset += nbytes

# ─── Build topology ───────────────────────────────────────────────────────────
def simplify_value(v):
    """Recursively simplify Keras 3 config values for TF.js compatibility."""
    if isinstance(v, dict):
        # Keras 3 nested dtype/initializer objects → simplify
        if "module" in v and "class_name" in v:
            cls = v["class_name"]
            # DTypePolicy → just the string
            if cls == "DTypePolicy":
                return v.get("config", {}).get("name", "float32")
            # Initializers → simplified class name dict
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

def layer_to_config(layer):
    """Convert a Keras layer to TF.js-compatible config dict."""
    cfg = layer.get_config()
    cfg = simplify_value(cfg)
    # Remove Keras 3-only fields
    for key in ["quantization_config", "synchronized"]:
        cfg.pop(key, None)
    return cfg

layers_config = []
first_dense = True
for layer in model.layers:
    cfg = layer_to_config(layer)
    # TF.js needs batch_input_shape on first layer (Keras 3 uses separate Input layer)
    if first_dense and layer.__class__.__name__ == "Dense":
        cfg["batch_input_shape"] = [None, 63]
        first_dense = False
    entry = {
        "class_name": layer.__class__.__name__,
        "config": cfg,
        "name": layer.name,
        "inbound_nodes": []
    }
    layers_config.append(entry)

topology = {
    "class_name": "Sequential",
    "config": {
        "name": "sequential",
        "layers": layers_config,
    },
    "keras_version": "2.4.0",
    "backend": "tensorflow",
}

manifest = [{
    "paths": ["group1-shard1of1.bin"],
    "weights": weight_entries,
}]

model_json = {
    "format": "layers-model",
    "generatedBy": "manual-export",
    "convertedBy": None,
    "modelTopology": topology,
    "weightsManifest": manifest,
}

# ─── Write files ──────────────────────────────────────────────────────────────
if TFJS_DIR.exists():
    shutil.rmtree(TFJS_DIR)
TFJS_DIR.mkdir(parents=True)

with open(TFJS_DIR / "model.json", "w") as f:
    json.dump(model_json, f)

with open(TFJS_DIR / "group1-shard1of1.bin", "wb") as f:
    for blob in weight_blobs:
        f.write(blob)

# Copy to model/ root
for f in TFJS_DIR.iterdir():
    dst = MODEL_DIR / f.name
    if dst.exists():
        dst.unlink()
    shutil.copy2(f, dst)
    print(f"  {f.name}: {f.stat().st_size / 1024:.1f} KB")

# Clean up Keras file
KERAS_PATH.unlink(missing_ok=True)

print(f"\nTF.js model exported to {MODEL_DIR}")
