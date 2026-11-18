"""Shared constants for the Deep Learning (M4) module."""

from pathlib import Path

LABELS = ("Low", "Medium", "High", "Critical")
FEATURES = ("hr", "bp_sys", "spo2")  # column order inside each reading (contract)

SEQ_LEN = 5  # the model always sees exactly 5 readings
MIN_READINGS = 3  # below this, DL is skipped and the agent relies on ML only

SEED = 42

# One fixed pool of sequences; val/test are fixed 15% slices of it and the
# number of training sequences actually used is a tuned hyperparameter.
DATASET_SIZE = 40000

# Physiological clipping ranges used by the generator and input validation.
RANGES = {"hr": (20, 250), "bp_sys": (40, 250), "spo2": (50, 100)}

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "dl" / "models"
DATASET_PATH = ROOT / "data" / "timeseries" / "vitals_sequences.csv"
FIGURES_DIR = ROOT / "report" / "figures" / "dl"
RESULTS_PATH = ROOT / "report" / "dl_results.md"
EXPERIMENTS_PATH = ROOT / "report" / "dl_experiments.md"
# Hyperparameters (written by dl.experiments) + main model (written by dl.train).
BEST_CONFIG_PATH = MODEL_DIR / "best_config.json"
# Fallback only: dl_predict uses "main_model" from best_config.json (written by
# dl.train) when it exists. Kept equal to the model chosen there.
DEFAULT_MODEL = "gru"

# KB rule threshold: DL_Risk(x,Critical,p) AND p>0.8 -> CriticalRisk(x)
CRITICAL_THRESHOLD = 0.8
