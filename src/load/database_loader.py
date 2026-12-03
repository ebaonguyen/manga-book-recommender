"""Batched upserts: a few statements per batch instead of per record."""

import json
import logging

from sqlalchemy import text

from config import LOAD_BATCH_SIZE
from database import engine

log = logging.getLogger(__name__)

UPSERT_RAW = text("""
    INSERT INTO raw_api_record (provider, external_id, response)
    VALUES (:source, :external_id, CAST(:raw AS JSONB))
    ON CONFLICT (provider, external_id) DO UPDATE SET
        response = EXCLUDED.response,
        fetched_at = CURRENT_TIMESTAMP
""")

UPSERT_MEDIA = text("""
    INSERT INTO media_item (
        media_type, source, external_id, title,
        description, publication_year
    )
    VALUES (
        :media_type, :source, :external_id, :title,
        :description, :publication_year
    )
    ON CONFLICT (source, external_id) DO UPDATE SET
        title = EXCLUDED.title,
        description = COALESCE(EXCLUDED.description, media_item.description),
        publication_year = EXCLUDED.publication_year,
        updated_at = CURRENT_TIMESTAMP
    RETURNING media_id
""")

UPSERT_BOOK = text("""
    INSERT INTO book_details (media_id, authors, languages, edition_count)
    VALUES (
        :media_id, CAST(:authors AS JSONB),
        CAST(:languages AS JSONB), :edition_count
    )
    ON CONFLICT (media_id) DO UPDATE SET
        authors = EXCLUDED.authors,
        languages = EXCLUDED.languages,
        edition_count = EXCLUDED.edition_count
""")

UPSERT_MANGA = text("""
    INSERT INTO manga_details (
        media_id, chapters, volumes, average_score,
        popularity, favourites, status, country_of_origin
    )
    VALUES (
        :media_id, :chapters, :volumes, :average_score,
        :popularity, :favourites, :status, :country_of_origin
    )
    ON CONFLICT (media_id) DO UPDATE SET
        chapters = EXCLUDED.chapters,
        volumes = EXCLUDED.volumes,
        average_score = EXCLUDED.average_score,
        popularity = EXCLUDED.popularity,
        favourites = EXCLUDED.favourites,
        status = EXCLUDED.status,
        country_of_origin = EXCLUDED.country_of_origin
""")

INSERT_TERMS = text("""
    INSERT INTO taxonomy_term (term_type, name)
    SELECT * FROM unnest(CAST(:types AS text[]), CAST(:names AS text[]))
    ON CONFLICT (term_type, name) DO NOTHING
""")

SELECT_TERM_IDS = text("""
    SELECT t.term_id, t.term_type, t.name
    FROM taxonomy_term t
    JOIN unnest(CAST(:types AS text[]), CAST(:names AS text[]))
        AS wanted(term_type, name)
      ON wanted.term_type = t.term_type AND wanted.name = t.name
""")

DELETE_LINKS = text(
    "DELETE FROM media_term WHERE media_id = ANY(CAST(:media_ids AS bigint[]))"
)

INSERT_LINKS = text("""
    INSERT INTO media_term (media_id, term_id)
    SELECT * FROM unnest(
        CAST(:media_ids AS bigint[]), CAST(:term_ids AS bigint[])
    )
    ON CONFLICT DO NOTHING
""")


def _book_params(record, media_id):
    return {
        "media_id": media_id,
        "authors": json.dumps(record.get("authors") or []),
        "languages": json.dumps(record.get("languages") or []),
        "edition_count": record.get("edition_count"),
    }


def _manga_params(record, media_id):
    return {
        "media_id": media_id,
        **{
            field: record.get(field)
            for field in (
                "chapters", "volumes", "average_score", "popularity",
                "favourites", "status", "country_of_origin",
            )
        },
    }


def _replace_terms(connection, records, media_ids):
    wanted = {
        (term["term_type"], term["name"])
        for record in records
        for term in record["terms"]
    }

    if wanted:
        types, names = (list(column) for column in zip(*wanted))
        connection.execute(INSERT_TERMS, {"types": types, "names": names})

        term_ids = {
            (row.term_type, row.name): row.term_id
            for row in connection.execute(
                SELECT_TERM_IDS, {"types": types, "names": names}
            )
        }
    else:
        term_ids = {}

    connection.execute(DELETE_LINKS, {"media_ids": media_ids})

    links = {
        (media_id, term_ids[(term["term_type"], term["name"])])
        for record, media_id in zip(records, media_ids)
        for term in record["terms"]
    }

    if links:
        link_media, link_terms = (list(column) for column in zip(*links))
        connection.execute(
            INSERT_LINKS, {"media_ids": link_media, "term_ids": link_terms}
        )


def save_media_batch(records):
    """Upsert one batch (a single media_type or a mix) in one transaction."""
    if not records:
        return []

    with engine.begin() as connection:
        connection.execute(
            UPSERT_RAW,
            [
                {
                    "source": r["source"],
                    "external_id": r["external_id"],
                    "raw": json.dumps(r["raw"]),
                }
                for r in records
            ],
        )

        media_ids = [
            connection.execute(UPSERT_MEDIA, record).scalar_one()
            for record in records
        ]

        books = [
            _book_params(r, mid)
            for r, mid in zip(records, media_ids)
            if r["media_type"] == "book"
        ]
        manga = [
            _manga_params(r, mid)
            for r, mid in zip(records, media_ids)
            if r["media_type"] == "manga"
        ]

        if books:
            connection.execute(UPSERT_BOOK, books)

        if manga:
            connection.execute(UPSERT_MANGA, manga)

        _replace_terms(connection, records, media_ids)

    return media_ids


def load_records(records, label="records", batch_size=LOAD_BATCH_SIZE):
    for start in range(0, len(records), batch_size):
        save_media_batch(records[start:start + batch_size])
        log.info(
            "Loaded %d/%d %s",
            min(start + batch_size, len(records)), len(records), label,
        )
