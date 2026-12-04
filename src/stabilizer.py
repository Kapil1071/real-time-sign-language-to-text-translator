"""
src/stabilizer.py
Phase 5: Lightweight Temporal Prediction Stabilization & Repeat Protection

Features:
  1. Rolling prediction window (deque) + majority voting (Counter).
  2. Confidence thresholding: low-confidence predictions are rejected cleanly.
  3. Cooldown timer between consecutive character insertions.
  4. Hold-repeat lock: holding the same sign steady inserts it ONCE, never "AAAA".
  5. Safe release detection: dropping hand briefly (or signing 'nothing') unlocks
     double letters (e.g., "L" -> brief pause -> "L" for "HELLO").
"""

import time
from collections import deque, Counter

from src import config


class PredictionStabilizer:
    """
    Smooths raw frame-by-frame predictions into stable gestures and
    safe character commits using a rolling majority-vote buffer.
    """

    def __init__(
        self,
        window_size=config.STABILIZATION_WINDOW,
        min_votes=config.MIN_VOTES_FOR_STABLE,
        confidence_threshold=config.CONFIDENCE_THRESHOLD,
        cooldown_sec=config.LETTER_COOLDOWN_SEC,
        release_frames_required=4,
    ):
        self.window_size = max(1, int(window_size))
        self.min_votes = min(self.window_size, max(1, int(min_votes)))
        self.confidence_threshold = float(confidence_threshold)
        self.cooldown_sec = float(cooldown_sec)
        self.release_frames_required = max(1, int(release_frames_required))

        # Rolling history of (label_or_None, confidence)
        self._window = deque(maxlen=self.window_size)
        self._no_hand_streak = 0
        self._last_commit_time = 0.0
        self._hold_locked_label = None

    def reset(self):
        """Clear rolling history and repeat lock."""
        self._window.clear()
        self._no_hand_streak = 0
        self._hold_locked_label = None

    def update(self, detected, raw_label, raw_confidence, now=None):
        """
        Process one frame's raw prediction and return stabilized state.

        Returns a dict with:
          - stable_sign (str): Majority-voted sign, or "" if unstable/unknown
          - confidence (float): Smoothed confidence score
          - committed_label (str | None): Newly accepted gesture to act on, or None
          - action (str | None): 'append', 'space', 'backspace', or None
          - status (str): Beginner-friendly status text for the UI
          - votes (int): Number of supporting votes in the window
        """
        if now is None:
            now = time.monotonic()

        # 1. Handle no hand in frame (unlock hold lock after a short gap)
        if not detected:
            self._no_hand_streak += 1
            self._window.append((None, 0.0))
            if self._no_hand_streak >= self.release_frames_required:
                self._hold_locked_label = None
                self._window.clear()
            return {
                "stable_sign": "",
                "confidence": 0.0,
                "committed_label": None,
                "action": None,
                "status": "No hand detected",
                "votes": 0,
            }

        self._no_hand_streak = 0

        # 2. Confidence thresholding: reject weak guesses cleanly
        if not raw_label or raw_confidence < self.confidence_threshold:
            self._window.append((None, float(raw_confidence)))
        else:
            self._window.append((raw_label, float(raw_confidence)))

        # Count only valid (above-threshold) predictions in the rolling window
        valid_labels = [lbl for lbl, _ in self._window if lbl is not None]
        if not valid_labels:
            return {
                "stable_sign": "",
                "confidence": float(raw_confidence),
                "committed_label": None,
                "action": None,
                "status": "Unknown Gesture - Please Try Again.",
                "votes": 0,
            }

        # 3. Majority voting across the rolling window
        top_label, top_votes = Counter(valid_labels).most_common(1)[0]
        matching_confs = [conf for lbl, conf in self._window if lbl == top_label]
        avg_conf = sum(matching_confs) / len(matching_confs)

        # If signer shows 'nothing', treat as neutral pause and unlock repeat lock
        if top_label.lower() == "nothing" and top_votes >= self.min_votes:
            self._hold_locked_label = None
            return {
                "stable_sign": "nothing",
                "confidence": round(avg_conf, 4),
                "committed_label": None,
                "action": None,
                "status": "Neutral hand pose",
                "votes": top_votes,
            }

        # Not enough consistent votes yet -> still stabilizing
        if top_votes < self.min_votes:
            return {
                "stable_sign": "",
                "confidence": round(avg_conf, 4),
                "committed_label": None,
                "action": None,
                "status": f"Stabilizing: {top_label} ({top_votes}/{self.min_votes})",
                "votes": top_votes,
            }

        # 4. Hold-repeat protection: same gesture held continuously is not re-inserted
        if self._hold_locked_label == top_label:
            return {
                "stable_sign": top_label,
                "confidence": round(avg_conf, 4),
                "committed_label": None,
                "action": None,
                "status": f"Holding: {top_label} (switch or pause to repeat)",
                "votes": top_votes,
            }

        # 5. Cooldown check before accepting a new gesture
        remaining = self.cooldown_sec - (now - self._last_commit_time)
        if remaining > 0:
            return {
                "stable_sign": top_label,
                "confidence": round(avg_conf, 4),
                "committed_label": None,
                "action": None,
                "status": f"Cooldown ({remaining:.1f}s): {top_label}",
                "votes": top_votes,
            }

        # 6. Commit the stabilized gesture
        self._last_commit_time = now
        self._hold_locked_label = top_label

        lower_lbl = top_label.lower()
        if lower_lbl == "space":
            action = "space"
        elif lower_lbl == "del":
            action = "backspace"
        else:
            action = "append"

        return {
            "stable_sign": top_label,
            "confidence": round(avg_conf, 4),
            "committed_label": top_label,
            "action": action,
            "status": f"Confirmed: {top_label}",
            "votes": top_votes,
        }
