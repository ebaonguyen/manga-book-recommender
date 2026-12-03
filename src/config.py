import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Credentials / identity -------------------------------------------------
DATABASE_URL = os.getenv("DATABASE_URL")
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "your_email@example.com")
USER_AGENT = f"CrossMediaRecommender/1.0 ({CONTACT_EMAIL})"

# --- Dataset size -----------------------------------------------------------
TARGET_BOOKS = 3000  # books WITH a description; extraction refills until met
TARGET_MANGA = 3000

# Themes that tend to line up with manga genres/tags.
SUBJECTS = [
    "Fantasy",
    "Science Fiction",
    "Romance",
    "Mystery",
    "Horror",
    "Historical Fiction",
    "Adventure",
    "Thriller",
    "Drama",
    "Philosophy",
    "Humor",
    "Coming of age",
    "Supernatural",
    "Psychological fiction",
    "Dystopias",
    "Magic",
    "Mythology",
    "War stories",
    "Crime",
    "Friendship",
    "Family",
    "School stories",
    "Sports",
    "Superheroes",
    "Time travel",
    "Vampires",
    "Fairy tales",
    "Survival",
    "Love stories",
    "Ghost stories",
]

# Work descriptions are one request per book (slow), so they are cached here
# and re-runs only fetch what is new. Delete the file to refresh everything.
DESCRIPTION_CACHE_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "ol_descriptions.json"
)

# --- Term quality -----------------------------------------------------------
MAX_SUBJECTS_PER_BOOK = 25
MIN_TAG_RANK = 50  # AniList tag relevance (0-100); drops noisy low-rank tags

# --- API pacing (seconds between requests, shared across threads) -----------
ANILIST_MIN_INTERVAL = 2.1
OPEN_LIBRARY_MIN_INTERVAL = 0.4
HTTP_WORKERS = 4

# --- Loading ----------------------------------------------------------------
LOAD_BATCH_SIZE = 200
