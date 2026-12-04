"""
src/performance_eval.py
Phase 6: Full End-to-End Pipeline Performance & Accuracy Benchmark

Compares all available recognition implementations on the EXACT SAME unseen test
images and hardware using SignRecognitionEngine.process_single_frame():
  1. cnn_64x64          (Existing CNN model.keras on cropped 64x64 ROI)
  2. landmark_63        (Legacy 63-coordinate landmark_model.keras)
  3. landmark_geom_103  (New 21-landmark + 103 geometric feature NN)
  4. hybrid_cnn_landmark (New Hybrid CNN + 103 geometric fusion model)

Measures:
  - Hand detection time (ms)
  - Landmark extraction time (ms)
  - Geometric feature calculation time (ms)
  - Model prediction time (ms)
  - Total frame processing time (ms) and effective FPS
  - Accuracy, Precision, Recall, F1-score, and confusion matrix (unseen data only)
"""

import json
from pathlib import Path
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src import config
from src.landmarks import create_hands_detector
from src.realtime_engine import SignRecognitionEngine

SAMPLES_PER_CLASS = 20
UNSEEN_EXTERNAL_DIR = Path(r"C:\Users\ASUS\Downloads\SIGN_DATA\asl_alphabet_test\asl_alphabet_test")


def numeric_sort_key(path_obj):
    digits = "".join(ch for ch in path_obj.stem if ch.isdigit())
    return (int(digits) if digits else 0, path_obj.stem)


def load_unseen_frames(classes):
    """
    Load unseen images strictly from the last 20% of each class folder
    (never touched during training in Phase 3).
    """
    frames = []
    labels = []
    for label in classes:
        folder = config.BASE_DATASET_DIR / label
        if not folder.exists():
            continue
        files = sorted(
            [f for f in folder.iterdir() if f.suffix.lower() in {".jpg", ".png", ".jpeg"}],
            key=numeric_sort_key,
        )
        tail = files[int(len(files) * 0.80):]
        step = max(1, len(tail) // SAMPLES_PER_CLASS)
        for f in tail[::step][:SAMPLES_PER_CLASS]:
            img = cv2.imread(str(f))
            if img is not None:
                frames.append(img)
                labels.append(label)
    return frames, labels


def evaluate_engine(mode_name, frames, true_labels):
    """Run SignRecognitionEngine.process_single_frame() across all unseen frames."""
    engine = SignRecognitionEngine(model_mode=mode_name)
    hands = create_hands_detector(
        static_image_mode=True,
        max_num_hands=1,
        min_detection_confidence=0.50,
    )

    y_true, y_pred = [], []
    det_ms, ext_ms, feat_ms, inf_ms, tot_ms = [], [], [], [], []

    for frame, true_lbl in zip(frames, true_labels):
        res = engine.process_single_frame(frame, hands)
        if not res["detected"]:
            continue

        det_ms.append(res["hand_detection_ms"])
        ext_ms.append(res["landmark_extraction_ms"])
        feat_ms.append(res["feature_calc_ms"])
        inf_ms.append(res["inference_ms"])
        tot_ms.append(res["total_ms"])

        y_true.append(true_lbl)
        y_pred.append(res["label"])

    hands.close()

    if not y_true:
        return None

    avg_total = float(np.mean(tot_ms))
    summary = {
        "mode": mode_name,
        "resolved_model": engine.active_mode,
        "detected_samples": len(y_true),
        "total_images": len(frames),
        "accuracy_pct": round(accuracy_score(y_true, y_pred) * 100.0, 2),
        "precision_pct": round(precision_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0, 2),
        "recall_pct": round(recall_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0, 2),
        "f1_pct": round(f1_score(y_true, y_pred, average="weighted", zero_division=0) * 100.0, 2),
        "hand_detection_ms": round(float(np.mean(det_ms)), 2),
        "landmark_extraction_ms": round(float(np.mean(ext_ms)), 3),
        "feature_calc_ms": round(float(np.mean(feat_ms)), 3),
        "inference_ms": round(float(np.mean(inf_ms)), 2),
        "total_ms": round(avg_total, 2),
        "effective_fps": round(1000.0 / max(avg_total, 1e-6), 1),
    }
    return summary, y_true, y_pred


def evaluate_external_test_dir(mode_name):
    """Evaluate on the external asl_alphabet_test images where MediaPipe detects a hand."""
    if not UNSEEN_EXTERNAL_DIR.exists():
        return None
    engine = SignRecognitionEngine(model_mode=mode_name)
    hands = create_hands_detector(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.50)

    detected, correct, total = 0, 0, 0
    for f in sorted(UNSEEN_EXTERNAL_DIR.iterdir()):
        if f.suffix.lower() not in {".jpg", ".png"}:
            continue
        true_lbl = f.stem.split("_")[0]
        if true_lbl.lower() == "nothing":
            continue
        total += 1
        img = cv2.imread(str(f))
        res = engine.process_single_frame(img, hands)
        if res["detected"]:
            detected += 1
            if res["label"].lower() == true_lbl.lower():
                correct += 1
    hands.close()
    return {
        "detected": detected,
        "total": total,
        "correct": correct,
        "accuracy_on_detected_pct": round((correct / detected * 100.0) if detected else 0.0, 2),
    }


def main():
    exp_labels_path = config.MODELS_DIR / "experiments" / "exp_labels.json"
    with open(exp_labels_path, encoding="utf-8") as f:
        classes = json.load(f)

    print("Loading completely unseen tail dataset frames...")
    frames, true_labels = load_unseen_frames(classes)
    print(f"Loaded {len(frames)} unseen test images across {len(classes)} hand classes.\n")

    modes_to_test = ["cnn_64x64", "landmark_63", "landmark_geom", "hybrid"]
    all_summaries = []
    best_data = None

    for mode in modes_to_test:
        print(f"Evaluating pipeline: {mode} ...")
        out = evaluate_engine(mode, frames, true_labels)
        if out is None:
            continue
        summary, yt, yp = out
        ext = evaluate_external_test_dir(mode)
        summary["external_asl_test"] = ext
        all_summaries.append(summary)

        if mode == "landmark_geom":
            best_data = (summary, yt, yp)

    # Print formatted performance report
    print("\n" + "=" * 112)
    print(
        f"{'Pipeline':<20} {'Acc%':>7} {'Prec%':>7} {'Rec%':>7} {'F1%':>7} "
        f"{'Det(ms)':>8} {'LM(ms)':>8} {'Geom(ms)':>9} {'Inf(ms)':>8} {'Tot(ms)':>8} {'FPS':>6}"
    )
    print("-" * 112)
    for s in all_summaries:
        print(
            f"{s['resolved_model']:<20} {s['accuracy_pct']:>7.2f} {s['precision_pct']:>7.2f} "
            f"{s['recall_pct']:>7.2f} {s['f1_pct']:>7.2f} "
            f"{s['hand_detection_ms']:>8.2f} {s['landmark_extraction_ms']:>8.3f} "
            f"{s['feature_calc_ms']:>9.3f} {s['inference_ms']:>8.2f} "
            f"{s['total_ms']:>8.2f} {s['effective_fps']:>6.1f}"
        )
    print("=" * 112)

    # Save JSON report
    report_path = config.ANALYTICS_DIR / "phase6_performance_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2)

    # Save classification report & confusion matrix for the winning landmark_geom_103 model
    if best_data is not None:
        best_summary, yt, yp = best_data
        print("\nClassification Report (landmark_geom_103 on unseen slice):")
        print(classification_report(yt, yp, labels=classes, zero_division=0, digits=4))

        cm = confusion_matrix(yt, yp, labels=classes)
        fig, ax = plt.subplots(figsize=(13, 11))
        ConfusionMatrixDisplay(cm, display_labels=classes).plot(
            ax=ax, cmap="Blues", colorbar=False, values_format="d"
        )
        plt.title(f"Unseen Test Confusion Matrix: landmark_geom_103 ({best_summary['accuracy_pct']}%)")
        plt.xticks(rotation=45, ha="right", fontsize=8)
        plt.yticks(fontsize=8)
        plt.tight_layout()
        plt.savefig(config.ANALYTICS_DIR / "winning_confusion_matrix.png", dpi=150)
        plt.close()

    # Save 4-way benchmark chart
    names = [s["resolved_model"] for s in all_summaries]
    accs = [s["accuracy_pct"] for s in all_summaries]
    fps_vals = [s["effective_fps"] for s in all_summaries]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    ax1.bar(names, accs, color=["#64748b", "#3b82f6", "#10b981", "#06b6d4"][:len(names)])
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Unseen Accuracy (%)")
    ax1.set_title("Phase 6: Pipeline Accuracy")
    ax1.tick_params(axis="x", rotation=12)

    ax2.bar(names, fps_vals, color=["#f43f5e", "#3b82f6", "#10b981", "#f59e0b"][:len(names)])
    ax2.set_ylabel("End-to-End Processing FPS")
    ax2.set_title("Phase 6: Processing Speed (FPS)")
    ax2.tick_params(axis="x", rotation=12)

    plt.tight_layout()
    plt.savefig(config.ANALYTICS_DIR / "phase6_benchmark_chart.png", dpi=150)
    plt.close()
    print(f"\nSaved report & plots in {config.ANALYTICS_DIR}")


if __name__ == "__main__":
    main()
