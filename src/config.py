"""
src/config.py - Central configuration settings for the entire project.
Keeping all paths and tunable parameters in one place makes the project
easy to understand, configure, and maintain.
"""

from pathlib import Path

# ── 1. PROJECT DIRECTORIES ────────────────────────────────────────────────────
# BASE_DIR points to the main project root folder
BASE_DIR = Path(__file__).resolve().parent.parent

# Existing base dataset (Kaggle ASL Alphabet junction/folder)
BASE_DATASET_DIR = BASE_DIR / "dataset"

# Clean webcam-collected dataset folder (saved with consistent ROI preprocessing)
CUSTOM_DATASET_DIR = BASE_DIR / "custom_dataset"

# Organized output folders
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"
ANALYTICS_DIR = BASE_DIR / "analytics"
DATABASE_DIR = BASE_DIR / "database"

# Make sure all required folders exist
for _folder in (CUSTOM_DATASET_DIR, MODELS_DIR, LOGS_DIR, ANALYTICS_DIR, DATABASE_DIR):
    _folder.mkdir(parents=True, exist_ok=True)

# Key data/metadata file paths
REGISTRY_PATH = MODELS_DIR / "model_registry.json"
DEFAULT_LABELS_PATH = MODELS_DIR / "labels.json"
DB_PATH = DATABASE_DIR / "sign_language_app.db"

# ── 2. IMAGE PREPROCESSING & HAND DETECTION SETTINGS ──────────────────────────
IMG_SIZE = 64                  # CNN input width and height (64x64 pixels)
ROI_PADDING = 25               # Extra pixels around the hand bounding box
CLAHE_CLIP_LIMIT = 2.0         # Contrast limit for lighting normalization
CLAHE_TILE_GRID = (8, 8)       # Grid size for local contrast enhancement

# MediaPipe Hands defaults
MP_MAX_HANDS = 1
MP_MIN_DETECTION_CONF = 0.55
MP_MIN_TRACKING_CONF = 0.50

# ── 3. WEBCAM & REAL-TIME PREDICTION SETTINGS ─────────────────────────────────
DEFAULT_CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONFIDENCE_THRESHOLD = 0.75    # Below this -> "Unknown Gesture - Please Try Again."
STABILIZATION_WINDOW = 10      # Number of recent frames used for majority voting
MIN_VOTES_FOR_STABLE = 6       # Minimum matching votes inside the window
LETTER_COOLDOWN_SEC = 1.2      # Wait time before adding the same letter again

# ── 4. TRAINING DEFAULTS ──────────────────────────────────────────────────────
DEFAULT_EPOCHS = 12
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 0.0005
RANDOM_SEED = 42

# ── 5. MULTILINGUAL COMMUNICATION SETTINGS ────────────────────────────────────
# Supported languages mapped to deep-translator language codes
SUPPORTED_LANGUAGES = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr",
}
