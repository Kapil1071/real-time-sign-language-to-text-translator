"""
src/model_evaluation_experiment.py
Phase 3: Evaluate & compare three sign recognition architectures on the SAME unseen test data:
  1. Approach A (Existing CNN): MediaPipe ROI Crop -> 64x64x3 -> Existing model.keras
  2. Approach B (Landmark + Geometric MLP): MediaPipe 21 Landmarks -> 103 Geometric Features -> Lightweight NN
  3. Approach C (Hybrid Fusion Model): 64x64x3 ROI CNN Branch + 103 Geometric Branch -> Feature Fusion -> Softmax

Existing production models (model.keras, landmark_model.keras) are NOT overwritten.
Experimental models are saved inside models/experiments/.
"""

import os
import json
import time
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import tensorflow as tf
import keras
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from src import config
from src.landmarks import create_hands_detector, extract_hand_data, FEATURE_DIM

# Experiment output directories (keeps existing models safe)
EXP_MODELS_DIR = config.MODELS_DIR / "experiments"
EXP_MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = config.RANDOM_SEED
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Sample counts per class (disjoint index ranges prevent consecutive-frame data leakage)
TRAIN_SAMPLES_PER_CLASS = 110
TEST_SAMPLES_PER_CLASS = 30
IMG_SIZE = config.IMG_SIZE


def preprocess_roi_bgr(frame_bgr, bbox):
    """
    Crop the MediaPipe hand bounding box, center-square pad/crop, apply CLAHE
    contrast normalization, and resize to 64x64x3 RGB scaled to [0, 1].
    Matches app.py's live ROI preprocessing.
    """
    x1, y1, x2, y2 = bbox
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None

    h, w = crop.shape[:2]
    side = min(h, w)
    x0, y0 = (w - side) // 2, (h - side) // 2
    crop = crop[y0:y0 + side, x0:x0 + side]

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=config.CLAHE_TILE_GRID,
    )
    enhanced = cv2.cvtColor(
        cv2.merge((clahe.apply(l_ch), a_ch, b_ch)),
        cv2.COLOR_LAB2BGR,
    )
    rgb = cv2.cvtColor(
        cv2.resize(enhanced, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )
    return rgb.astype(np.float32) / 255.0


def numeric_sort_key(path_obj):
    """Sort files numerically (e.g. A1.jpg, A2.jpg ... A3000.jpg) by trailing digits."""
    stem = path_obj.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    return (int(digits) if digits else 0, stem)


def collect_disjoint_dataset():
    """
    Load disjoint Train/Val samples (from indices 0..2100) and completely unseen
    Test samples (from indices 2400..3000) so consecutive frames never leak.
    """
    dataset_dir = config.BASE_DATASET_DIR
    classes = sorted([
        d.name for d in dataset_dir.iterdir()
        if d.is_dir() and d.name.lower() != "nothing"
    ])

    hands = create_hands_detector(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.50,
    )

    X_img_tr, X_feat_tr, y_tr = [], [], []
    X_img_te, X_feat_te, y_te = [], [], []

    print(f"Preparing disjoint Train/Test samples for {len(classes)} hand classes...")
    for idx, label in enumerate(classes):
        folder = dataset_dir / label
        files = sorted(
            [f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".png", ".jpeg"}],
            key=numeric_sort_key,
        )

        # Train slice: first 70% of ordered images (0..2100)
        train_pool = files[:int(len(files) * 0.70)]
        step_tr = max(1, len(train_pool) // (TRAIN_SAMPLES_PER_CLASS * 2))
        tr_count = 0
        for f in train_pool[::step_tr]:
            if tr_count >= TRAIN_SAMPLES_PER_CLASS:
                break
            img = cv2.imread(str(f))
            if img is None:
                continue
            data = extract_hand_data(img, hands, padding=config.ROI_PADDING)
            if not data["detected"]:
                continue
            roi = preprocess_roi_bgr(img, data["bbox"])
            if roi is None:
                continue
            X_img_tr.append(roi)
            X_feat_tr.append(data["features"])
            y_tr.append(idx)
            tr_count += 1

        # Unseen Test slice: strictly last 20% (indices 2400..3000), separated by a gap
        test_pool = files[int(len(files) * 0.80):]
        step_te = max(1, len(test_pool) // (TEST_SAMPLES_PER_CLASS * 2))
        te_count = 0
        for f in test_pool[::step_te]:
            if te_count >= TEST_SAMPLES_PER_CLASS:
                break
            img = cv2.imread(str(f))
            if img is None:
                continue
            data = extract_hand_data(img, hands, padding=config.ROI_PADDING)
            if not data["detected"]:
                continue
            roi = preprocess_roi_bgr(img, data["bbox"])
            if roi is None:
                continue
            X_img_te.append(roi)
            X_feat_te.append(data["features"])
            y_te.append(idx)
            te_count += 1

        print(f"  [{label:6s}] train={tr_count:3d} | unseen_test={te_count:2d}")

    hands.close()

    # Shuffle training samples cleanly
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(y_tr))
    X_img_tr = np.asarray(X_img_tr, dtype=np.float32)[perm]
    X_feat_tr = np.asarray(X_feat_tr, dtype=np.float32)[perm]
    y_tr = np.asarray(y_tr, dtype=np.int32)[perm]

    X_img_te = np.asarray(X_img_te, dtype=np.float32)
    X_feat_te = np.asarray(X_feat_te, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.int32)

    return classes, (X_img_tr, X_feat_tr, y_tr), (X_img_te, X_feat_te, y_te)


def build_landmark_model(input_dim, num_classes):
    """Approach B: Lightweight Neural Network on 103 geometric landmark features."""
    inp = layers.Input(shape=(input_dim,), name="landmark_input")
    x = layers.GaussianNoise(0.015)(inp)
    x = layers.Dense(160, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.30)(x)

    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Dense(64, activation="relu")(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inp, outputs=out, name="Landmark_Geometric_MLP")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_hybrid_model(img_size, feat_dim, num_classes):
    """
    Approach C: Hybrid Fusion Architecture
      - Branch 1 (CNN): 64x64x3 ROI image -> spatial conv features
      - Branch 2 (MLP): 103 geometric landmark features -> compact vector
      - Fusion: Concatenated -> Dense -> Softmax
    """
    img_in = layers.Input(shape=(img_size, img_size, 3), name="roi_image_input")
    c = layers.Conv2D(24, (3, 3), padding="same", activation="relu")(img_in)
    c = layers.BatchNormalization()(c)
    c = layers.MaxPooling2D((2, 2))(c)
    c = layers.Conv2D(48, (3, 3), padding="same", activation="relu")(c)
    c = layers.BatchNormalization()(c)
    c = layers.MaxPooling2D((2, 2))(c)
    c = layers.Conv2D(64, (3, 3), padding="same", activation="relu")(c)
    c = layers.GlobalAveragePooling2D()(c)
    c = layers.Dropout(0.30)(c)

    feat_in = layers.Input(shape=(feat_dim,), name="landmark_feat_input")
    f = layers.GaussianNoise(0.015)(feat_in)
    f = layers.Dense(128, activation="relu")(f)
    f = layers.BatchNormalization()(f)
    f = layers.Dropout(0.25)(f)

    # Feature fusion layer combining image cues and geometric landmarks
    fused = layers.Concatenate()([c, f])
    fused = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(fused)
    fused = layers.Dropout(0.30)(fused)
    out = layers.Dense(num_classes, activation="softmax")(fused)

    model = models.Model(inputs=[img_in, feat_in], outputs=out, name="Hybrid_CNN_Landmark")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def benchmark_model(name, predict_fn, y_true, num_timing_runs=100, single_input_fn=None, model_path=None):
    """Measure accuracy, precision, recall, F1, single-frame inference latency, and file size."""
    y_pred = predict_fn()

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Measure real-time single-frame latency (warmup + timed runs)
    if single_input_fn is not None:
        for _ in range(5):
            single_input_fn(0)
        t0 = time.perf_counter()
        for i in range(num_timing_runs):
            single_input_fn(i % len(y_true))
        avg_ms = ((time.perf_counter() - t0) / num_timing_runs) * 1000.0
    else:
        avg_ms = 0.0

    size_mb = round(os.path.getsize(model_path) / (1024 * 1024), 2) if model_path and os.path.exists(model_path) else 0.0

    return {
        "model": name,
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1_score": round(f1 * 100, 2),
        "inference_ms": round(avg_ms, 2),
        "size_mb": size_mb,
    }


def main():
    classes, train_data, test_data = collect_disjoint_dataset()
    X_img_tr, X_feat_tr, y_tr = train_data
    X_img_te, X_feat_te, y_te = test_data

    # Reserve 15% of train slice as validation
    val_split = int(len(y_tr) * 0.85)
    X_img_train, X_img_val = X_img_tr[:val_split], X_img_tr[val_split:]
    X_feat_train, X_feat_val = X_feat_tr[:val_split], X_feat_tr[val_split:]
    y_train, y_val = y_tr[:val_split], y_tr[val_split:]

    print(f"\nDataset Ready -> Train: {len(y_train)} | Val: {len(y_val)} | Unseen Test: {len(y_te)}")
    results = []

    # ── APPROACH A: Existing CNN (model.keras) on 64x64x3 ROI crops ───────────
    existing_cnn_path = config.BASE_DIR / "model.keras"
    existing_labels_path = config.BASE_DIR / "labels.json"
    if existing_cnn_path.exists() and existing_labels_path.exists():
        print("\n[1/3] Evaluating Existing CNN (model.keras) on 64x64x3 ROI crops...")
        cnn_model = keras.models.load_model(str(existing_cnn_path), compile=False)
        with open(existing_labels_path, encoding="utf-8") as f:
            cnn_labels = json.load(f)
        cnn_idx_to_exp = {i: classes.index(lbl) for i, lbl in enumerate(cnn_labels) if lbl in classes}

        def predict_cnn():
            probs = cnn_model.predict(X_img_te, batch_size=64, verbose=0)
            raw_preds = np.argmax(probs, axis=1)
            mapped = [cnn_idx_to_exp.get(int(p), -1) for p in raw_preds]
            return np.array(mapped, dtype=np.int32)

        def single_cnn(i):
            _ = cnn_model(X_img_te[i:i + 1], training=False).numpy()

        results.append(
            benchmark_model(
                "A. Existing CNN (ROI 64x64)",
                predict_cnn,
                y_te,
                single_input_fn=single_cnn,
                model_path=existing_cnn_path,
            )
        )

    # ── APPROACH B: Landmark + Geometric Feature NN (103 features) ────────────
    print("\n[2/3] Training & Evaluating Landmark + Geometric NN (103 features)...")
    lm_model = build_landmark_model(FEATURE_DIM, len(classes))
    lm_callbacks = [
        EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0),
    ]
    lm_model.fit(
        X_feat_train, y_train,
        validation_data=(X_feat_val, y_val),
        epochs=35,
        batch_size=32,
        callbacks=lm_callbacks,
        verbose=0,
    )
    lm_exp_path = EXP_MODELS_DIR / "exp_landmark_geom.keras"
    lm_model.save(str(lm_exp_path))

    def predict_lm():
        probs = lm_model.predict(X_feat_te, batch_size=64, verbose=0)
        return np.argmax(probs, axis=1)

    def single_lm(i):
        _ = lm_model(X_feat_te[i:i + 1], training=False).numpy()

    results.append(
        benchmark_model(
            "B. Landmark + Geometric NN",
            predict_lm,
            y_te,
            single_input_fn=single_lm,
            model_path=lm_exp_path,
        )
    )

    # ── APPROACH C: Hybrid Fusion Model (CNN + Geometric Landmarks) ───────────
    print("\n[3/3] Training & Evaluating Hybrid Fusion Model (CNN + 103 Geometric)...")
    hybrid_model = build_hybrid_model(IMG_SIZE, FEATURE_DIM, len(classes))
    hy_callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=0),
    ]
    hybrid_model.fit(
        [X_img_train, X_feat_train], y_train,
        validation_data=([X_img_val, X_feat_val], y_val),
        epochs=18,
        batch_size=32,
        callbacks=hy_callbacks,
        verbose=0,
    )
    hy_exp_path = EXP_MODELS_DIR / "exp_hybrid_fusion.keras"
    hybrid_model.save(str(hy_exp_path))

    def predict_hybrid():
        probs = hybrid_model.predict([X_img_te, X_feat_te], batch_size=64, verbose=0)
        return np.argmax(probs, axis=1)

    def single_hybrid(i):
        _ = hybrid_model([X_img_te[i:i + 1], X_feat_te[i:i + 1]], training=False).numpy()

    results.append(
        benchmark_model(
            "C. Hybrid (CNN + Landmarks)",
            predict_hybrid,
            y_te,
            single_input_fn=single_hybrid,
            model_path=hy_exp_path,
        )
    )

    # Save experiment labels & results JSON
    with open(EXP_MODELS_DIR / "exp_labels.json", "w", encoding="utf-8") as f:
        json.dump(classes, f)
    with open(config.ANALYTICS_DIR / "phase3_comparison.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Print formatted comparison table
    print("\n" + "=" * 86)
    print(f"{'Model Architecture':<28} {'Acc%':>7} {'Prec%':>7} {'Rec%':>7} {'F1%':>7} {'Lat(ms)':>9} {'Size(MB)':>9}")
    print("-" * 86)
    for r in results:
        print(
            f"{r['model']:<28} {r['accuracy']:>7.2f} {r['precision']:>7.2f} "
            f"{r['recall']:>7.2f} {r['f1_score']:>7.2f} {r['inference_ms']:>9.2f} {r['size_mb']:>9.2f}"
        )
    print("=" * 86)

    # Plot visual comparison
    names = [r["model"] for r in results]
    accs = [r["accuracy"] for r in results]
    lats = [r["inference_ms"] for r in results]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(names, accs, color=["#64748b", "#10b981", "#06b6d4"][:len(names)])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Unseen Test Accuracy (%)")
    ax1.set_title("Accuracy on Unseen Disjoint Split")
    ax1.tick_params(axis="x", rotation=12)

    ax2.bar(names, lats, color=["#f43f5e", "#10b981", "#f59e0b"][:len(names)])
    ax2.set_ylabel("Single-Frame Inference Time (ms)")
    ax2.set_title("Inference Latency (Lower is Faster)")
    ax2.tick_params(axis="x", rotation=12)

    plt.tight_layout()
    plt.savefig(config.ANALYTICS_DIR / "model_comparison.png", dpi=150)
    plt.close()
    print(f"Saved chart -> {config.ANALYTICS_DIR / 'model_comparison.png'}")


if __name__ == "__main__":
    main()
