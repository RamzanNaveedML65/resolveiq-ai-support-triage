"""Central settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "models" / "resolveiq.joblib"
DATA_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/"
ENCODER_NAME = "all-MiniLM-L6-v2"
SEED = 42
TARGET_ACCURACY = 0.95
