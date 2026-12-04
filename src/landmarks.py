"""
src/landmarks.py - Optimized MediaPipe 21-Landmark Extraction & Geometric Features
Keeps MediaPipe's exact 21 hand landmarks and derives scale-invariant geometric
features (distances, joint angles, relative finger positions) using fast NumPy ops.
"""

import time
import cv2
import numpy as np
import mediapipe as mp

# MediaPipe module handles (reused across calls)
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# Standard 21 MediaPipe hand landmark indices
WRIST_INDEX = 0
MIDDLE_MCP_INDEX = 9
FINGERTIP_INDICES = np.array([4, 8, 12, 16, 20], dtype=np.int32)
FINGER_MCP_INDICES = np.array([2, 5, 9, 13, 17], dtype=np.int32)

# All 10 unique pairs of fingertips (pair 0 is thumb tip 4 <-> index tip 8)
TIP_PAIR_A = np.array([4, 4, 4, 4, 8, 8, 8, 12, 12, 16], dtype=np.int32)
TIP_PAIR_B = np.array([8, 12, 16, 20, 12, 16, 20, 16, 20, 20], dtype=np.int32)

# 15 joint triplets (A -> B -> C) to compute 3 bending/joint angles per finger
ANGLE_A = np.array([0, 1, 2, 0, 5, 6, 0, 9, 10, 0, 13, 14, 0, 17, 18], dtype=np.int32)
ANGLE_B = np.array([1, 2, 3, 5, 6, 7, 9, 10, 11, 13, 14, 15, 17, 18, 19], dtype=np.int32)
ANGLE_C = np.array([2, 3, 4, 6, 7, 8, 10, 11, 12, 14, 15, 16, 18, 19, 20], dtype=np.int32)

# 63 coords + 10 fingertip distances + 5 wrist-tip distances + 15 joint angles + 10 relative tip positions
FEATURE_DIM = 103


def create_hands_detector(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.55,
    min_tracking_confidence=0.50,
):
    """Create a configured MediaPipe Hands instance (21 landmarks per hand)."""
    return mp_hands.Hands(
        static_image_mode=static_image_mode,
        max_num_hands=max_num_hands,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )


def landmarks_to_array(hand_landmarks):
    """Convert MediaPipe NormalizedLandmarkList (21 points) to a (21, 3) float32 array."""
    return np.array(
        [(lm.x, lm.y, lm.z) for lm in hand_landmarks.landmark],
        dtype=np.float32,
    )


def compute_landmark_features(coords_21x3):
    """
    Build a 103-element normalized feature vector from 21 (x, y, z) landmarks.

    Breakdown (all computed in vectorized NumPy):
      1. 63 wrist-centered, palm-scale-normalized (x, y, z) coordinates
      2. 10 pairwise fingertip distances (index 0 is thumb-to-index tip distance)
      3.  5 wrist-to-fingertip distances
      4. 15 finger bending & joint angles (normalized to [0, 1])
      5. 10 relative fingertip-minus-knuckle (x, y) positions
    """
    # 1. Translate all 21 points so the wrist (landmark 0) sits at (0, 0, 0)
    wrist = coords_21x3[WRIST_INDEX]
    centered = coords_21x3 - wrist

    # Scale by palm size (wrist -> middle finger MCP) for distance invariance
    palm_size = float(np.linalg.norm(centered[MIDDLE_MCP_INDEX]))
    if palm_size < 1e-5:
        palm_size = float(np.max(np.abs(centered)))
    if palm_size < 1e-5:
        palm_size = 1.0

    norm_coords = centered / palm_size
    flat_coords = norm_coords.reshape(-1)  # 63 values

    # 2. Pairwise fingertip distances (starts with thumb tip 4 <-> index tip 8)
    tip_diffs = norm_coords[TIP_PAIR_A] - norm_coords[TIP_PAIR_B]
    tip_distances = np.linalg.norm(tip_diffs, axis=1)  # 10 values

    # 3. Wrist-to-fingertip distances (wrist is at 0,0,0 in norm_coords)
    wrist_to_tip = np.linalg.norm(norm_coords[FINGERTIP_INDICES], axis=1)  # 5 values

    # 4. Joint & finger bending angles via vectorized dot products at each joint B
    v1 = norm_coords[ANGLE_A] - norm_coords[ANGLE_B]
    v2 = norm_coords[ANGLE_C] - norm_coords[ANGLE_B]
    v1_norm = np.linalg.norm(v1, axis=1) + 1e-6
    v2_norm = np.linalg.norm(v2, axis=1) + 1e-6
    cos_angles = np.sum(v1 * v2, axis=1) / (v1_norm * v2_norm)
    cos_angles = np.clip(cos_angles, -1.0, 1.0)
    joint_angles = np.arccos(cos_angles) / np.pi  # 15 values in [0, 1]

    # 5. Relative fingertip positions compared to each finger's base knuckle (x, y)
    rel_tip_xy = (
        norm_coords[FINGERTIP_INDICES, :2] - norm_coords[FINGER_MCP_INDICES, :2]
    ).reshape(-1)  # 10 values

    features = np.concatenate(
        [flat_coords, tip_distances, wrist_to_tip, joint_angles, rel_tip_xy]
    ).astype(np.float32)

    return features


def get_hand_bbox(coords_21x3, frame_width, frame_height, padding=25):
    """Compute a clipped pixel bounding box (x1, y1, x2, y2) around the 21 landmarks."""
    xs = coords_21x3[:, 0] * frame_width
    ys = coords_21x3[:, 1] * frame_height
    x1 = max(0, int(np.min(xs)) - padding)
    y1 = max(0, int(np.min(ys)) - padding)
    x2 = min(frame_width, int(np.max(xs)) + padding)
    y2 = min(frame_height, int(np.max(ys)) + padding)
    return (x1, y1, x2, y2)


def extract_hand_data(frame_bgr, hands_detector, padding=25):
    """
    Run MediaPipe on one BGR frame and return landmarks, bounding box,
    103-dim feature vector, and exact millisecond timings.
    """
    h, w = frame_bgr.shape[:2]

    t0 = time.perf_counter()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False  # Avoid extra internal copy inside MediaPipe
    results = hands_detector.process(rgb)
    t1 = time.perf_counter()
    hand_detection_ms = (t1 - t0) * 1000.0

    if not results.multi_hand_landmarks:
        return {
            "detected": False,
            "hand_landmarks": None,
            "coords": None,
            "bbox": None,
            "features": None,
            "hand_detection_ms": hand_detection_ms,
            "landmark_extraction_ms": 0.0,
            "feature_calc_ms": 0.0,
        }

    t2 = time.perf_counter()
    hand_landmarks = results.multi_hand_landmarks[0]
    coords = landmarks_to_array(hand_landmarks)
    bbox = get_hand_bbox(coords, w, h, padding=padding)
    t3 = time.perf_counter()
    landmark_extraction_ms = (t3 - t2) * 1000.0

    t4 = time.perf_counter()
    features = compute_landmark_features(coords)
    t5 = time.perf_counter()
    feature_calc_ms = (t5 - t4) * 1000.0

    return {
        "detected": True,
        "hand_landmarks": hand_landmarks,
        "coords": coords,
        "bbox": bbox,
        "features": features,
        "hand_detection_ms": hand_detection_ms,
        "landmark_extraction_ms": landmark_extraction_ms,
        "feature_calc_ms": feature_calc_ms,
    }
