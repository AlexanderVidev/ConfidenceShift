from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = (
    "distilbert/"
    "distilbert-base-uncased-finetuned-sst-2-english"
)

MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"

SST2_DATASET = "stanfordnlp/sst2"
IMDB_DATASET = "stanfordnlp/imdb"

SEED = 42
BATCH_SIZE = 16
MAX_LENGTH = 512

CALIBRATION_SIZE = 436
SST2_TEST_SIZE = 436
IMDB_TEST_SIZE = 2000

ECE_BINS = 15
BOOTSTRAP_SAMPLES = 2000

THRESHOLDS = [
    0.50, 0.60, 0.70, 0.80,
    0.90, 0.95, 0.99
]

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
DATASET_REVISIONS = {
    SST2_DATASET: "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb",
    IMDB_DATASET: "e6281661ce1c48d982bc483cf8a173c1bbeb5d31",
}
