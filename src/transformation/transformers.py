import re
from bs4 import BeautifulSoup


def clean_html(text):
    if not text:
        return None

    return BeautifulSoup(text, "html.parser").get_text(" ", strip=True)


def transform_google_books(record):
    volume_id = record.get("key")

    if not volume_id:
        return None

    return {
        "media_type": "book",
        "source": "google_books",
        "external_id": volume_id,
        "title": record.get("title") or "Unknown Title",
        "description": record.get("description"),
        "publication_year": record.get("first_publish_year"),
        "authors": record.get("author_name", []),
        "languages": record.get("language", []),
        "edition_count": None,
        "terms": [
            {"term_type": "subject", "name": subject}
            for subject in record.get("subject", [])
            if subject
        ],
        "raw": record
    }


def transform_open_library(record):
    key = record.get("key")

    if not key:
        return None

    first_sentence = record.get("first_sentence")

    if isinstance(first_sentence, list):
        first_sentence = " ".join(first_sentence)

    return {
        "media_type": "book",
        "source": "open_library",
        "external_id": key,

        "title": record.get("title") or "Unknown Title",
        "description": first_sentence,

        "publication_year": record.get("first_publish_year"),

        "authors": record.get("author_name", []),
        "languages": record.get("language", []),
        "edition_count": record.get("edition_count"),

        "terms": [
            {"term_type": "subject", "name": subject}
            for subject in record.get("subject", [])
            if subject
        ],

        "raw": record
    }


def transform_anilist(record):
    manga_id = record.get("id")

    if not manga_id:
        return None

    title_data = record.get("title") or {}

    title = (
        title_data.get("english")
        or title_data.get("romaji")
        or title_data.get("native")
        or "Unknown Title"
    )

    description = clean_html(record.get("description"))

    start_date = record.get("startDate") or {}

    terms = []

    for genre in record.get("genres", []):
        if genre:
            terms.append({
                "term_type": "genre",
                "name": genre
            })

    for tag in record.get("tags", []):
        if tag.get("name") and not tag.get("isMediaSpoiler"):
            terms.append({
                "term_type": "tag",
                "name": tag["name"]
            })

    return {
        "media_type": "manga",
        "source": "anilist",
        "external_id": str(manga_id),

        "title": title,
        "description": description,

        "publication_year": start_date.get("year"),

        "chapters": record.get("chapters"),
        "volumes": record.get("volumes"),
        "average_score": record.get("averageScore"),
        "popularity": record.get("popularity"),
        "favourites": record.get("favourites"),
        "status": record.get("status"),
        "country_of_origin": record.get("countryOfOrigin"),

        "terms": terms,

        "raw": record
    }