"""Raw API records -> the common media record the loader understands."""

from config import MIN_TAG_RANK
from transformation.text_utils import (
    clean_description,
    clean_subjects,
    normalize_term,
)


def _terms(term_type, names):
    return [{"term_type": term_type, "name": name} for name in names]


def transform_book(work):
    """Open Library work -> common media record."""
    key = work.get("key")
    title = work.get("title")

    if not key or not title:
        return None

    return {
        "media_type": "book",
        "source": "open_library",
        "external_id": key,
        "title": title.strip(),
        "description": clean_description(work.get("description")),
        "publication_year": work.get("first_publish_year"),
        "authors": work.get("author_name") or [],
        "languages": work.get("language") or [],
        "edition_count": work.get("edition_count"),
        "terms": _terms("subject", clean_subjects(work.get("subject"))),
        "raw": work,
    }


def transform_anilist(record):
    manga_id = record.get("id")

    if not manga_id:
        return None

    title = record.get("title") or {}
    start_date = record.get("startDate") or {}

    genres = dict.fromkeys(
        normalize_term(genre) for genre in record.get("genres") or [] if genre
    )
    tags = dict.fromkeys(
        normalize_term(tag["name"])
        for tag in record.get("tags") or []
        if tag.get("name")
        and not tag.get("isMediaSpoiler")
        and (tag.get("rank") or 0) >= MIN_TAG_RANK
    )

    description = clean_description(record.get("description"))

    return {
        "media_type": "manga",
        "source": "anilist",
        "external_id": str(manga_id),
        "title": (
            title.get("english")
            or title.get("romaji")
            or title.get("native")
            or "Unknown Title"
        ),
        "description": description,
        "publication_year": start_date.get("year"),
        "chapters": record.get("chapters"),
        "volumes": record.get("volumes"),
        "average_score": record.get("averageScore"),
        "popularity": record.get("popularity"),
        "favourites": record.get("favourites"),
        "status": record.get("status"),
        "country_of_origin": record.get("countryOfOrigin"),
        "terms": _terms("genre", genres) + _terms("tag", tags),
        "raw": record,
    }
