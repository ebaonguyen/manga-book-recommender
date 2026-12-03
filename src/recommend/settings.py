from pathlib import Path

# <repo>/data is gitignored and also holds the Open Library description cache.
DATA_DIR = Path(__file__).resolve().parents[2] / "data"

MODEL_NAME = "BAAI/bge-small-en-v1.5"

# Items with a shorter description are left out: there is too little text to
# embed meaningfully.
MIN_DESCRIPTION_CHARS = 60

# Long blurbs are cut before embedding (the model truncates at ~512 tokens).
MAX_TEXT_CHARS = 1500

# Terms appended to the text in the "terms" variant.
MAX_TERMS_IN_TEXT = 25
