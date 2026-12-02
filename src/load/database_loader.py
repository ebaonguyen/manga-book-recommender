import json

from sqlalchemy import text
from database import engine


def save_media(record):
    with engine.begin() as connection:

        # 1. Save the original API response.
        connection.execute(
            text("""
                INSERT INTO raw_api_record (
                    provider,
                    external_id,
                    response
                )
                VALUES (
                    :provider,
                    :external_id,
                    CAST(:response AS JSONB)
                )
                ON CONFLICT (provider, external_id)
                DO UPDATE SET
                    response = EXCLUDED.response,
                    fetched_at = CURRENT_TIMESTAMP
            """),
            {
                "provider": record["source"],
                "external_id": record["external_id"],
                "response": json.dumps(record["raw"])
            }
        )

        # 2. Insert or update the common media record.
        result = connection.execute(
            text("""
                INSERT INTO media_item (
                    media_type,
                    source,
                    external_id,
                    title,
                    description,
                    publication_year
                )
                VALUES (
                    :media_type,
                    :source,
                    :external_id,
                    :title,
                    :description,
                    :publication_year
                )
                ON CONFLICT (source, external_id)
                DO UPDATE SET
                    title = EXCLUDED.title,
                    description = EXCLUDED.description,
                    publication_year = EXCLUDED.publication_year,
                    updated_at = CURRENT_TIMESTAMP
                RETURNING media_id
            """),
            record
        )

        media_id = result.scalar_one()

        # 3. Insert the appropriate media-specific details.
        if record["media_type"] == "book":
            connection.execute(
                text("""
                    INSERT INTO book_details (
                        media_id,
                        authors,
                        languages,
                        edition_count
                    )
                    VALUES (
                        :media_id,
                        CAST(:authors AS JSONB),
                        CAST(:languages AS JSONB),
                        :edition_count
                    )
                    ON CONFLICT (media_id)
                    DO UPDATE SET
                        authors = EXCLUDED.authors,
                        languages = EXCLUDED.languages,
                        edition_count = EXCLUDED.edition_count
                """),
                {
                    "media_id": media_id,
                    "authors": json.dumps(record.get("authors", [])),
                    "languages": json.dumps(record.get("languages", [])),
                    "edition_count": record.get("edition_count")
                }
            )

        elif record["media_type"] == "manga":
            connection.execute(
                text("""
                    INSERT INTO manga_details (
                        media_id,
                        chapters,
                        volumes,
                        average_score,
                        popularity,
                        favourites,
                        status,
                        country_of_origin
                    )
                    VALUES (
                        :media_id,
                        :chapters,
                        :volumes,
                        :average_score,
                        :popularity,
                        :favourites,
                        :status,
                        :country_of_origin
                    )
                    ON CONFLICT (media_id)
                    DO UPDATE SET
                        chapters = EXCLUDED.chapters,
                        volumes = EXCLUDED.volumes,
                        average_score = EXCLUDED.average_score,
                        popularity = EXCLUDED.popularity,
                        favourites = EXCLUDED.favourites,
                        status = EXCLUDED.status,
                        country_of_origin = EXCLUDED.country_of_origin
                """),
                {
                    "media_id": media_id,
                    "chapters": record.get("chapters"),
                    "volumes": record.get("volumes"),
                    "average_score": record.get("average_score"),
                    "popularity": record.get("popularity"),
                    "favourites": record.get("favourites"),
                    "status": record.get("status"),
                    "country_of_origin": record.get("country_of_origin")
                }
            )

        # 4. Replace the media record's existing taxonomy links.
        connection.execute(
            text("""
                DELETE FROM media_term
                WHERE media_id = :media_id
            """),
            {"media_id": media_id}
        )

        # 5. Insert taxonomy terms and link them to the media.
        for term in record.get("terms", []):
            name = term["name"].strip()

            if not name:
                continue

            term_result = connection.execute(
                text("""
                    INSERT INTO taxonomy_term (
                        term_type,
                        name
                    )
                    VALUES (
                        :term_type,
                        :name
                    )
                    ON CONFLICT (term_type, name)
                    DO UPDATE SET name = EXCLUDED.name
                    RETURNING term_id
                """),
                {
                    "term_type": term["term_type"],
                    "name": name
                }
            )

            term_id = term_result.scalar_one()

            connection.execute(
                text("""
                    INSERT INTO media_term (
                        media_id,
                        term_id
                    )
                    VALUES (
                        :media_id,
                        :term_id
                    )
                    ON CONFLICT DO NOTHING
                """),
                {
                    "media_id": media_id,
                    "term_id": term_id
                }
            )

    return media_id