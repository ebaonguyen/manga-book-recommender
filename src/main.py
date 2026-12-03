import logging

from config import TARGET_BOOKS, TARGET_MANGA
from database import test_connection
from extraction.manga_extract import extract_manga
from extraction.open_library import extract_open_library
from load.database_loader import load_records
from transformation.transformers import transform_anilist, transform_book

log = logging.getLogger("etl")


def build_books():
    works = extract_open_library(TARGET_BOOKS)
    return [book for book in map(transform_book, works) if book]


def build_manga():
    manga = map(transform_anilist, extract_manga(TARGET_MANGA))
    return [record for record in manga if record]


def run_etl():
    test_connection()

    # Load each dataset as soon as it is built, so a late failure in one
    # source (e.g. AniList) does not discard the other's work.
    books = build_books()
    load_records(books, "books")

    manga = build_manga()
    load_records(manga, "manga")

    log.info("ETL complete: %d books, %d manga", len(books), len(manga))


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_etl()
