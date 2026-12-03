import html
import re

from config import MAX_SUBJECTS_PER_BOOK

_BR = re.compile(r"<\s*br\s*/?\s*>", re.I)
_TAG = re.compile(r"<[^>]+>")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_REF_LINE = re.compile(r"^\s*\[\d+\]:.*$", re.M)
# Open Library appends "-----\nContains: ..." style blocks after the blurb.
_OL_SEPARATOR = re.compile(r"\r?\n\s*-{3,}\s*(?:\r?\n|$)")
# AniList/MAL credit suffixes, e.g. "(Source: Viz Media)".
_CREDIT = re.compile(
    r"\s*[\(\[]\s*(?:source|written by)[^)\]]*[\)\]]\s*$", re.I
)
_SPACES = re.compile(r"\s+")

_JUNK_SUBJECT_PARTS = (
    "accessible book",
    "protected daisy",
    "in library",
    "large type",
    "lending library",
    "overdrive",
    "internet archive",
    "new york times",
    "reading level",
    "open library",
)


def clean_description(value):
    """Plain-text a description from AniList HTML or the light markdown
    Open Library uses. Returns None if nothing useful remains."""
    if isinstance(value, dict):  # Open Library: {"type": ..., "value": ...}
        value = value.get("value")

    if not value or not isinstance(value, str):
        return None

    text = _OL_SEPARATOR.split("\n" + value, maxsplit=1)[0]
    text = _REF_LINE.sub("", text)
    text = _MD_LINK.sub(r"\1", text)
    text = _BR.sub(" ", text)
    text = _TAG.sub("", text)
    text = html.unescape(text)
    text = _SPACES.sub(" ", text).strip()
    text = _CREDIT.sub("", text)

    return text or None


def normalize_term(name):
    return _SPACES.sub(" ", str(name)).strip().lower()


def clean_subjects(subjects, limit=MAX_SUBJECTS_PER_BOOK):
    """Normalize Open Library subjects: lowercase, dedupe, drop catalogue
    junk ("Accessible book", "nyt:series_books=...", very long strings)."""
    cleaned = {}

    for subject in subjects or []:
        name = normalize_term(subject) if subject else ""

        if (
            not name
            or len(name) > 40
            or ":" in name
            or "=" in name
            or any(part in name for part in _JUNK_SUBJECT_PARTS)
        ):
            continue

        cleaned.setdefault(name)

        if len(cleaned) >= limit:
            break

    return list(cleaned)
