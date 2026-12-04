"""
src/realtime_engine.py
Phase 4: Decoupled Real-Time Camera & Inference Engine

Key optimizations:
  1. Separate Camera Reader Thread -> keeps live webcam preview smooth at full FPS.
  2. Separate Inference Worker Thread -> runs MediaPipe + Keras without blocking camera.
  3. Always drops stale frames (processes only the newest captured frame).
  4. Loads and warms up the Keras model ONCE at startup (zero repeated loading).
  5. Supports our Phase 3 Landmark+Geometric model (103 features), legacy 63-feature
     landmark model, Hybrid fusion model, or 64x64x3 CNN model.
  6. Records exact stage timings (hand_detection_ms, landmark_extraction_ms,
     feature_calc_ms, inference_ms, total_ms, camera_fps, inference_fps).
"""

import os
import json
import time
import threading
import cv2
import numpy as np
import keras

from src import config
from src.landmarks import (
    create_hands_detector,
    extract_hand_data,
    mp_hands,
    mp_draw,
)


def crop_roi_for_cnn(frame_bgr, bbox, img_size=config.IMG_SIZE):
    """Consistent 64x64x3 RGB + CLAHE preprocessing for CNN / Hybrid branches."""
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
        cv2.resize(enhanced, (img_size, img_size), interpolation=cv2.INTER_LINEAR),
        cv2.COLOR_BGR2RGB,
    )
    return np.expand_dims(rgb.astype(np.float32) / 255.0, axis=0)


class SignRecognitionEngine:
    """
    Two-thread real-time engine:
      - _camera_loop(): grabs frames continuously and triggers MJPEG publish.
      - _inference_loop(): processes latest frame with MediaPipe & model, saving
        detected landmarks/prediction for overlay without stalling camera reads.
    """

    def __init__(self, model_mode="auto", camera_index=config.DEFAULT_CAMERA_INDEX):
        self.camera_index = camera_index
        self.model_mode = model_mode

        # Thread synchronization primitives
        self._state_lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._jpeg_cond = threading.Condition()

        self._running = False
        self._camera_active = True
        self._detection_active = True

        # Shared latest raw frame between camera reader and inference worker
        self._raw_frame = None
        self._raw_frame_id = 0

        # Latest MediaPipe overlay data drawn onto preview frames without blocking
        self._latest_landmarks = None
        self._latest_bbox = None
        self._latest_hand_detected = False

        # Latest JPEG bytes for Flask/HTTP preview streaming
        self._latest_jpeg = None
        self._jpeg_seq = 0
        self._standby_jpeg = self._build_standby_jpeg()

        # Runtime performance & prediction telemetry
        self.metrics = {
            "sign": "",
            "confidence": 0.0,
            "status": "Engine Initialized",
            "camera_fps": 0.0,
            "inference_fps": 0.0,
            "hand_detection_ms": 0.0,
            "landmark_extraction_ms": 0.0,
            "feature_calc_ms": 0.0,
            "inference_ms": 0.0,
            "total_ms": 0.0,
            "camera_active": True,
            "detection_active": True,
            "model_name": "",
        }

        # Load model and labels ONCE at startup
        self.model, self.labels, self.active_mode = self._load_model(model_mode)
        self.metrics["model_name"] = self.active_mode
        self._warmup_model()

    def _build_standby_jpeg(self):
        img = np.full((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), (42, 23, 15), dtype=np.uint8)
        cv2.putText(img, "Camera Paused", (170, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (220, 220, 220), 2)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()

    def _load_model(self, requested_mode):
        """Select and load the requested model once into memory."""
        exp_dir = config.MODELS_DIR / "experiments"
        geom_path = exp_dir / "exp_landmark_geom.keras"
        hybrid_path = exp_dir / "exp_hybrid_fusion.keras"
        exp_labels = exp_dir / "exp_labels.json"

        legacy_lm_path = config.BASE_DIR / "landmark_model.keras"
        legacy_lm_labels = config.BASE_DIR / "landmark_labels.json"

        cnn_path = config.BASE_DIR / "model.keras"
        cnn_labels = config.BASE_DIR / "labels.json"

        if requested_mode in ("auto", "landmark_geom") and geom_path.exists() and exp_labels.exists():
            m = keras.models.load_model(str(geom_path), compile=False)
            with open(exp_labels, encoding="utf-8") as f:
                lbls = json.load(f)
            return m, lbls, "landmark_geom_103"

        if requested_mode == "hybrid" and hybrid_path.exists() and exp_labels.exists():
            m = keras.models.load_model(str(hybrid_path), compile=False)
            with open(exp_labels, encoding="utf-8") as f:
                lbls = json.load(f)
            return m, lbls, "hybrid_cnn_landmark"

        if requested_mode in ("auto", "landmark_63") and legacy_lm_path.exists() and legacy_lm_labels.exists():
            m = keras.models.load_model(str(legacy_lm_path), compile=False)
            with open(legacy_lm_labels, encoding="utf-8") as f:
                lbls = json.load(f)
            return m, lbls, "landmark_63"

        if cnn_path.exists() and cnn_labels.exists():
            m = keras.models.load_model(str(cnn_path), compile=False)
            with open(cnn_labels, encoding="utf-8") as f:
                lbls = json.load(f)
            return m, lbls, "cnn_64x64"

        raise FileNotFoundError("No trained model found in models/ or project root.")

    def _warmup_model(self):
        """Run one dummy forward pass so TensorFlow builds its CPU graph before live frames arrive."""
        if self.active_mode == "landmark_geom_103":
            _ = self.model(np.zeros((1, 103), dtype=np.float32), training=False)
        elif self.active_mode == "landmark_63":
            _ = self.model(np.zeros((1, 63), dtype=np.float32), training=False)
        elif self.active_mode == "hybrid_cnn_landmark":
            _ = self.model(
                [np.zeros((1, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.float32),
                 np.zeros((1, 103), dtype=np.float32)],
                training=False,
            )
        else:
            _ = self.model(np.zeros((1, config.IMG_SIZE, config.IMG_SIZE, 3), dtype=np.float32), training=False)

    def _predict_from_hand_data(self, frame_bgr, hand_data):
        """Run model inference for one detected hand and measure inference_ms."""
        t0 = time.perf_counter()
        scores = None

        if self.active_mode == "landmark_geom_103":
            vec = np.expand_dims(hand_data["features"], axis=0)
            scores = self.model(vec, training=False).numpy()[0]

        elif self.active_mode == "landmark_63":
            # First 63 values are wrist-relative normalized coordinates
            coords = hand_data["coords"]
            centered = coords - coords[0]
            max_v = float(np.max(np.abs(centered)))
            if max_v > 0:
                centered = centered / max_v
            vec = np.expand_dims(centered.reshape(-1), axis=0).astype(np.float32)
            scores = self.model(vec, training=False).numpy()[0]

        elif self.active_mode == "hybrid_cnn_landmark":
            roi = crop_roi_for_cnn(frame_bgr, hand_data["bbox"])
            if roi is not None:
                vec = np.expand_dims(hand_data["features"], axis=0)
                scores = self.model([roi, vec], training=False).numpy()[0]

        else:  # cnn_64x64
            roi = crop_roi_for_cnn(frame_bgr, hand_data["bbox"])
            if roi is not None:
                scores = self.model(roi, training=False).numpy()[0]

        inference_ms = (time.perf_counter() - t0) * 1000.0
        if scores is None:
            return "", 0.0, inference_ms

        idx = int(np.argmax(scores))
        return self.labels[idx], float(scores[idx]), inference_ms

    def process_single_frame(self, frame_bgr, hands_detector):
        """
        Process a single BGR frame (usable both by the live worker thread and
        offline unit tests). Returns a structured dictionary with timings & prediction.
        """
        t_start = time.perf_counter()
        hand_data = extract_hand_data(frame_bgr, hands_detector, padding=config.ROI_PADDING)

        if not hand_data["detected"]:
            total_ms = (time.perf_counter() - t_start) * 1000.0
            return {
                "detected": False,
                "label": "",
                "confidence": 0.0,
                "hand_landmarks": None,
                "bbox": None,
                "hand_detection_ms": hand_data["hand_detection_ms"],
                "landmark_extraction_ms": 0.0,
                "feature_calc_ms": 0.0,
                "inference_ms": 0.0,
                "total_ms": total_ms,
            }

        label, conf, inf_ms = self._predict_from_hand_data(frame_bgr, hand_data)
        total_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "detected": True,
            "label": label,
            "confidence": conf,
            "hand_landmarks": hand_data["hand_landmarks"],
            "bbox": hand_data["bbox"],
            "hand_detection_ms": hand_data["hand_detection_ms"],
            "landmark_extraction_ms": hand_data["landmark_extraction_ms"],
            "feature_calc_ms": hand_data["feature_calc_ms"],
            "inference_ms": inf_ms,
            "total_ms": total_ms,
        }

    def _publish_jpeg(self, jpeg_bytes):
        with self._jpeg_cond:
            self._latest_jpeg = jpeg_bytes
            self._jpeg_seq += 1
            self._jpeg_cond.notify_all()

    def _camera_loop(self):
        """Thread 1: Continuously capture webcam frames at full FPS without waiting on AI."""
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            with self._state_lock:
                self.metrics["status"] = "Cannot open webcam. Check camera permissions/index."
            self._publish_jpeg(self._standby_jpeg)
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FPS, 30)

        last_t = time.monotonic()
        was_paused = False

        try:
            while self._running:
                with self._state_lock:
                    cam_on = self._camera_active
                    det_on = self._detection_active
                    landmarks = self._latest_landmarks if (det_on and self._latest_hand_detected) else None
                    bbox = self._latest_bbox if (det_on and self._latest_hand_detected) else None

                if not cam_on:
                    was_paused = True
                    with self._state_lock:
                        self.metrics.update(sign="", confidence=0.0, camera_fps=0.0, status="Camera Paused")
                    self._publish_jpeg(self._standby_jpeg)
                    time.sleep(0.12)
                    continue

                # Drain stale buffered frame after resuming from pause
                if was_paused:
                    cap.grab()
                    was_paused = False

                ok, frame = cap.read()
                if not ok:
                    with self._state_lock:
                        self.metrics["status"] = "Camera read failed"
                    time.sleep(0.03)
                    continue

                now = time.monotonic()
                cam_fps = 1.0 / max(now - last_t, 1e-6)
                last_t = now

                frame = cv2.flip(frame, 1)

                # Hand latest clean frame to inference worker if detection is active
                if det_on:
                    with self._frame_cond:
                        self._raw_frame = frame
                        self._raw_frame_id += 1
                        self._frame_cond.notify()

                # Draw latest non-blocking overlay onto a display copy for smooth preview
                display = frame if not (landmarks and bbox) else frame.copy()
                if landmarks is not None and bbox is not None:
                    mp_draw.draw_landmarks(display, landmarks, mp_hands.HAND_CONNECTIONS)
                    cv2.rectangle(display, bbox[:2], bbox[2:], (16, 185, 129), 2)

                with self._state_lock:
                    self.metrics["camera_fps"] = round(cam_fps, 1)

                ok_enc, encoded = cv2.imencode(".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 70])
                if ok_enc:
                    self._publish_jpeg(encoded.tobytes())
        finally:
            cap.release()

    def _inference_loop(self):
        """Thread 2: Process only the newest captured frame for landmarks + model inference."""
        last_processed_id = 0
        last_inf_t = time.monotonic()

        with create_hands_detector(
            static_image_mode=False,
            max_num_hands=config.MP_MAX_HANDS,
            min_detection_confidence=config.MP_MIN_DETECTION_CONF,
            min_tracking_confidence=config.MP_MIN_TRACKING_CONF,
        ) as hands:
            while self._running:
                with self._frame_cond:
                    self._frame_cond.wait_for(
                        lambda: (not self._running) or (self._raw_frame_id != last_processed_id),
                        timeout=0.5,
                    )
                    if not self._running:
                        break
                    if self._raw_frame is None or self._raw_frame_id == last_processed_id:
                        continue
                    # Take latest frame reference; copy once so camera thread can safely overwrite
                    frame_bgr = self._raw_frame.copy()
                    last_processed_id = self._raw_frame_id

                with self._state_lock:
                    if not (self._camera_active and self._detection_active):
                        self._latest_hand_detected = False
                        continue

                res = self.process_single_frame(frame_bgr, hands)

                now = time.monotonic()
                inf_fps = 1.0 / max(now - last_inf_t, 1e-6)
                last_inf_t = now

                with self._state_lock:
                    self._latest_hand_detected = res["detected"]
                    self._latest_landmarks = res["hand_landmarks"]
                    self._latest_bbox = res["bbox"]
                    self.metrics.update(
                        sign=res["label"],
                        confidence=round(res["confidence"], 4),
                        inference_fps=round(inf_fps, 1),
                        hand_detection_ms=round(res["hand_detection_ms"], 2),
                        landmark_extraction_ms=round(res["landmark_extraction_ms"], 2),
                        feature_calc_ms=round(res["feature_calc_ms"], 2),
                        inference_ms=round(res["inference_ms"], 2),
                        total_ms=round(res["total_ms"], 2),
                        status=(
                            f"Detected: {res['label']} ({res['confidence']:.0%})"
                            if res["detected"]
                            else "No hand detected"
                        ),
                    )

    def start(self):
        """Start both background camera and inference threads."""
        if self._running:
            return
        self._running = True
        self._cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._inf_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._cam_thread.start()
        self._inf_thread.start()

    def stop(self):
        """Stop threads cleanly."""
        self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()

    def toggle_camera(self):
        with self._state_lock:
            self._camera_active = not self._camera_active
            self.metrics["camera_active"] = self._camera_active
            return self._camera_active

    def toggle_detection(self):
        with self._state_lock:
            self._detection_active = not self._detection_active
            self.metrics["detection_active"] = self._detection_active
            if not self._detection_active:
                self._latest_hand_detected = False
                self.metrics.update(sign="", confidence=0.0, status="AI Detection Paused")
            return self._detection_active

    def get_metrics(self):
        with self._state_lock:
            return dict(self.metrics)

    def stream_mjpeg(self):
        """Generator yielding latest encoded JPEG frames without backlog queuing."""
        seen = -1
        while True:
            with self._jpeg_cond:
                self._jpeg_cond.wait_for(lambda: self._jpeg_seq != seen, timeout=1.0)
                seen = self._jpeg_seq
                data = self._latest_jpeg or self._standby_jpeg
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n"
