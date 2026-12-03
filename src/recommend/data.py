"""Load items (books and manga) from the ETL database."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text

from recommend.genres import shared_genres
from recommend.settings import (
    MAX_TERMS_IN_TEXT,
    MAX_TEXT_CHARS,
    MIN_DESCRIPTION_CHARS,
)


@dataclass(frozen=True)
class Item:
    media_id: int
    media_type: str  # "book" | "manga"
    title: str
    description: str
    year: int | None
    terms: tuple  # ((term_type, name), ...): genre / tag / subject
    popularity: float  # AniList popularity or Open Library edition count
    genres: frozenset  # shared genres, see recommend.genres


LOAD_SQL = text("""
    SELECT m.media_id, m.media_type, m.title, m.description,
           m.publication_year AS year,
           COALESCE(md.popularity, bd.edition_count, 0) AS popularity,
           COALESCE(
               ARRAY_AGG(t.term_type || ':' || t.name)
                   FILTER (WHERE t.term_id IS NOT NULL),
               ARRAY[]::text[]
           ) AS terms
    FROM media_item m
    LEFT JOIN manga_details md ON md.media_id = m.media_id
    LEFT JOIN book_details bd ON bd.media_id = m.media_id
    LEFT JOIN media_term mt ON mt.media_id = m.media_id
    LEFT JOIN taxonomy_term t ON t.term_id = mt.term_id
    WHERE m.description IS NOT NULL AND LENGTH(m.description) >= :min_chars
    GROUP BY m.media_id, md.popularity, bd.edition_count
    ORDER BY m.media_id
""")


def _parse_terms(raw_terms):
    return tuple(tuple(raw.split(":", 1)) for raw in raw_terms or [])


def load_items(min_chars=MIN_DESCRIPTION_CHARS):
    """All books and manga with a usable description."""
    from database import engine  # lazy: needs DATABASE_URL

    with engine.connect() as connection:
        rows = connection.execute(LOAD_SQL, {"min_chars": min_chars}).mappings()

        items = []

        for row in rows:
            terms = _parse_terms(row["terms"])

            items.append(Item(
                media_id=row["media_id"],
                media_type=row["media_type"],
                title=row["title"],
                description=row["description"],
                year=row["year"],
                terms=terms,
                popularity=float(row["popularity"] or 0),
                genres=shared_genres(name for _kind, name in terms),
            ))

    return items


def item_text(item, variant="desc"):
    """Text that gets embedded.

    "desc": the description only.
    "terms": the description plus its genres/tags/subjects as text.
    """
    body = item.description[:MAX_TEXT_CHARS]

    if variant == "terms" and item.terms:
        names = [name for _kind, name in item.terms][:MAX_TERMS_IN_TEXT]
        body += " Themes: " + ", ".join(names) + "."

    return body
