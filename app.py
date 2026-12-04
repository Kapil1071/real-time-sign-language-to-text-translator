"""
app.py
Phase 7: Integrated Real-Time Sign Language Converter (Flask Web Application)

Integrates:
  - src/realtime_engine.py (2-thread non-blocking camera & landmark/model engine)
  - src/landmarks.py       (21 MediaPipe landmarks -> 103 geometric features)
  - src/stabilizer.py      (10-frame majority voting, thresholding, hold-repeat lock)

Preserves full compatibility with templates/index.html and all existing endpoints:
  /, /video_feed, /get_status, /camera/toggle, /detection/toggle,
  /action/<action_name>, /set_sentence
"""

import threading
import pyttsx3
from flask import Flask, render_template, Response, jsonify, request

from src import config
from src.realtime_engine import SignRecognitionEngine
from src.stabilizer import PredictionStabilizer

app = Flask(__name__)
tts_lock = threading.Lock()


class StabilizedSignEngine(SignRecognitionEngine):
    """
    Connects SignRecognitionEngine (2-thread capture + inference) with
    PredictionStabilizer (rolling majority vote + cooldown + hold-repeat lock)
    and thread-safe sentence state.
    """

    def __init__(self, model_mode="auto", camera_index=config.DEFAULT_CAMERA_INDEX):
        self.stabilizer = PredictionStabilizer(
            window_size=config.STABILIZATION_WINDOW,
            min_votes=config.MIN_VOTES_FOR_STABLE,
            confidence_threshold=config.CONFIDENCE_THRESHOLD,
            cooldown_sec=config.LETTER_COOLDOWN_SEC,
            release_frames_required=4,
        )
        self._sentence = ""
        self._stable_sign = ""
        self._stable_conf = 0.0
        self._stable_status = "Ready - Position hand in view"
        super().__init__(model_mode=model_mode, camera_index=camera_index)

    def process_single_frame(self, frame_bgr, hands_detector):
        """Run base detection/inference, then apply temporal prediction stabilization."""
        res = super().process_single_frame(frame_bgr, hands_detector)
        stab = self.stabilizer.update(
            detected=res["detected"],
            raw_label=res["label"],
            raw_confidence=res["confidence"],
        )

        with self._state_lock:
            self._stable_sign = stab["stable_sign"]
            self._stable_conf = stab["confidence"]
            self._stable_status = stab["status"]
            if stab["action"] == "append" and stab["committed_label"]:
                self._sentence += stab["committed_label"]
            elif stab["action"] == "space":
                self._sentence += " "
            elif stab["action"] == "backspace":
                self._sentence = self._sentence[:-1]

        # Expose stabilized gesture & smoothed confidence back to engine metrics
        res["raw_label"] = res["label"]
        res["label"] = stab["stable_sign"]
        res["confidence"] = stab["confidence"]
        res["votes"] = stab["votes"]
        return res

    def toggle_detection(self):
        active = super().toggle_detection()
        if not active:
            self.stabilizer.reset()
        return active

    def toggle_camera(self):
        active = super().toggle_camera()
        if not active:
            self.stabilizer.reset()
        return active

    def handle_sentence_action(self, action_name):
        with self._state_lock:
            if action_name == "clear":
                self._sentence = ""
                self._stable_status = "Sentence Cleared"
                self.stabilizer.reset()
            elif action_name == "space":
                self._sentence += " "
            elif action_name == "backspace":
                self._sentence = self._sentence[:-1]
            return self._sentence

    def set_sentence(self, text):
        with self._state_lock:
            self._sentence = text[:10000]
            return self._sentence

    def get_status_payload(self):
        """Return existing template fields plus detailed latency telemetry."""
        with self._state_lock:
            payload = dict(self.metrics)
            payload["sentence"] = self._sentence
            payload["fps"] = payload.get("camera_fps", 0.0)
            if payload.get("camera_active") and payload.get("detection_active"):
                payload["sign"] = self._stable_sign
                payload["confidence"] = self._stable_conf
                payload["status"] = self._stable_status
            return payload


# Initialize engine ONCE at startup (prevents repeated model loading)
engine = StabilizedSignEngine(model_mode="auto", camera_index=config.DEFAULT_CAMERA_INDEX)
print(f"[App] Active recognition pipeline: {engine.active_mode}")


def speak_async(message):
    """Speak text offline using pyttsx3 on a background thread."""
    if not tts_lock.acquire(blocking=False):
        return
    try:
        engine_tts = pyttsx3.init()
        engine_tts.say(message)
        engine_tts.runAndWait()
        engine_tts.stop()
    finally:
        tts_lock.release()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        engine.stream_mjpeg(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.route("/get_status")
def get_status():
    return jsonify(engine.get_status_payload())


@app.route("/camera/toggle", methods=["POST"])
def toggle_camera():
    return jsonify(camera_active=engine.toggle_camera())


@app.route("/detection/toggle", methods=["POST"])
def toggle_detection():
    return jsonify(detection_active=engine.toggle_detection())


@app.route("/action/<action_name>", methods=["POST"])
def handle_action(action_name):
    if action_name not in {"clear", "space", "backspace", "speak"}:
        return jsonify(error="Unknown action"), 400
    sentence = engine.handle_sentence_action(action_name)
    if action_name == "speak" and sentence.strip():
        threading.Thread(target=speak_async, args=(sentence.strip(),), daemon=True).start()
    return jsonify(success=True, sentence=sentence)


@app.route("/set_sentence", methods=["POST"])
def set_sentence():
    data = request.get_json(silent=True) or {}
    sentence = data.get("sentence", "")
    if not isinstance(sentence, str):
        return jsonify(error="sentence must be a string"), 400
    updated = engine.set_sentence(sentence)
    return jsonify(success=True, sentence=updated)


if __name__ == "__main__":
    engine.start()
    print("Open http://127.0.0.1:5000")
    try:
        app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
    finally:
        engine.stop()
