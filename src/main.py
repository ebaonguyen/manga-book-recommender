from database import test_connection

from extraction.book_extract import (
    extract_books_google as extract_books_google
)

from extraction.book_extract import (
    extract_books_openlibrary as extract_books_openlibrary
)

from extraction.manga_extract import extract_manga

from transformation.dataset_merger import merge_book_datasets

from transformation.transformers import (
    transform_google_books,
    transform_anilist
)

from load.database_loader import save_media




# Dataset targets
TARGET_BOOKS = 500
TARGET_MANGA = 3000


def run_etl():
    print("Starting Cross-Media ETL Pipeline", flush=True)

    # 1. Test database connection
    print("\nTesting PostgreSQL connection...", flush=True)

    test_connection()

    print("PostgreSQL connection successful!", flush=True)

    # 2. Extract books
    print("\nStarting Google Books extraction...", flush=True)

    google_books = extract_books_google(
        target_books=TARGET_BOOKS,
        per_subject=50
    )

    print(f"Google Books extracted: {len(google_books)}", flush=True)


    print("\nStarting Open Library extraction...", flush=True)

    open_library_books = extract_books_openlibrary(
        target_books=TARGET_BOOKS,
        per_subject=50
    )

    print(
        f"Open Library extracted: {len(open_library_books)}",
        flush=True
    )


    print("\nCombining book datasets using ISBN...", flush=True)

    books = merge_book_datasets(
        google_books,
        open_library_books
)
    # 3. Extract manga
    print("\nStarting AniList extraction...", flush=True)

    manga = extract_manga(
        target_manga=TARGET_MANGA,
        per_page=50
    )

    print(f"Manga extracted: {len(manga)}", flush=True)

    # 4. Load books
    print("\nLoading combined books into PostgreSQL...", flush=True)

    for index, record in enumerate(books, start=1):

        transformed = transform_google_books(record)

        if transformed:
            save_media(transformed)

        if index % 100 == 0:
            print(f"Loaded {index}/{len(books)} books", flush=True)
    # 5. Load manga
    print("\nLoading manga into PostgreSQL...", flush=True)

    for index, record in enumerate(manga, start=1):
        transformed = transform_anilist(record)

        if transformed:
            save_media(transformed)

        if index % 100 == 0:
            print(f"Loaded {index}/{len(manga)} manga", flush=True)

    print("\nETL Pipeline Complete!", flush=True)


if __name__ == "__main__":
    run_etl()
