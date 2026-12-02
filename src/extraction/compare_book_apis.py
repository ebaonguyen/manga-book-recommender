
import csv
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv


load_dotenv()

GOOGLE_BOOKS_URL = "https://www.googleapis.com/books/v1/volumes"
OPEN_LIBRARY_URL = "https://openlibrary.org/search.json"

GOOGLE_API_KEY = os.getenv("GOOGLE_BOOKS_API_KEY")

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
    "Philosophy"
]

BOOKS_PER_SUBJECT = 20

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)


def get_google_books(session, subject, target=10):
    """Collect Google Books volume records for one subject."""

    books = {}
    start_index = 0

    while len(books) < target:
        params = {
            "q": f"subject:{subject}",
            "printType": "books",
            "maxResults": 40,
            "startIndex": start_index,
            "key": GOOGLE_API_KEY
        }

        response = session.get(
            GOOGLE_BOOKS_URL,
            params=params,
            timeout=30
        )
        response.raise_for_status()

        data = response.json()
        items = data.get("items", [])

        if not items:
            break

        for item in items:
            volume_id = item.get("id")

            if not volume_id:
                continue

            info = item.get("volumeInfo", {})

            books[volume_id] = {
                "provider": "google_books",
                "subject_query": subject,
                "external_id": volume_id,
                "title": info.get("title"),
                "authors": info.get("authors", []),
                "publication_year": (
                    info.get("publishedDate", "")[:4] or None
                ),
                "description": info.get("description"),
                "first_sentence": None,
                "subjects": info.get("categories", [])
            }

            if len(books) >= target:
                break

        start_index += 40
        time.sleep(0.2)

        if start_index >= data.get("totalItems", 0):
            break

    return list(books.values())


def get_open_library_books(session, subject, target=10):
    """Collect Open Library work records for one subject."""

    books = {}
    page = 1

    fields = [
        "key",
        "title",
        "author_name",
        "first_publish_year",
        "subject",
        "first_sentence"
    ]

    while len(books) < target:
        params = {
            "q": f'subject:"{subject}"',
            "fields": ",".join(fields),
            "limit": 50,
            "page": page
        }

        response = session.get(
            OPEN_LIBRARY_URL,
            params=params,
            timeout=30
        )
        response.raise_for_status()

        data = response.json()
        records = data.get("docs", [])

        if not records:
            break

        for record in records:
            work_key = record.get("key")

            if not work_key:
                continue

            first_sentence = record.get("first_sentence", [])

            if isinstance(first_sentence, list):
                first_sentence = " ".join(first_sentence)

            books[work_key] = {
                "provider": "open_library",
                "subject_query": subject,
                "external_id": work_key,
                "title": record.get("title"),
                "authors": record.get("author_name", []),
                "publication_year": record.get(
                    "first_publish_year"
                ),
                "description": None,
                "first_sentence": first_sentence,
                "subjects": record.get("subject", [])
            }

            if len(books) >= target:
                break

        page += 1
        time.sleep(1.1)

        if len(records) < 50:
            break

    return list(books.values())


def normalize_list(value):
    if isinstance(value, list):
        return value
    return []


def calculate_metrics(records, provider):
    total = len(records)

    if total == 0:
        return {
            "provider": provider,
            "total_books": 0
        }

    with_title = sum(bool(r["title"]) for r in records)
    with_authors = sum(bool(r["authors"]) for r in records)
    with_year = sum(bool(r["publication_year"]) for r in records)
    with_description = sum(bool(r["description"]) for r in records)
    with_first_sentence = sum(
        bool(r["first_sentence"]) for r in records
    )
    with_subjects = sum(bool(r["subjects"]) for r in records)

    subject_counts = [
        len(normalize_list(r["subjects"]))
        for r in records
    ]

    return {
        "provider": provider,
        "total_books": total,
        "title_coverage_pct": round(with_title / total * 100, 2),
        "author_coverage_pct": round(with_authors / total * 100, 2),
        "year_coverage_pct": round(with_year / total * 100, 2),
        "description_coverage_pct": round(
            with_description / total * 100, 2
        ),
        "first_sentence_coverage_pct": round(
            with_first_sentence / total * 100, 2
        ),
        "text_coverage_pct": round(
            (with_description + with_first_sentence) / total * 100, 2
        ),
        "subject_coverage_pct": round(
            with_subjects / total * 100, 2
        ),
        "average_subjects_per_book": round(
            sum(subject_counts) / total, 2
        )
    }


def save_results(records):
    output_file = OUTPUT_DIR / "book_api_comparison.csv"

    columns = [
        "provider",
        "subject_query",
        "external_id",
        "title",
        "authors",
        "publication_year",
        "description",
        "first_sentence",
        "subjects"
    ]

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for record in records:
            row = record.copy()
            row["authors"] = " | ".join(
                normalize_list(row["authors"])
            )
            row["subjects"] = " | ".join(
                normalize_list(row["subjects"])
            )
            writer.writerow(row)

    return output_file


def save_summary(metrics):
    output_file = OUTPUT_DIR / "book_api_summary.csv"

    columns = list(metrics[0].keys())

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(metrics)

    return output_file


def main():
    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_BOOKS_API_KEY is missing from your .env file."
        )

    session = requests.Session()

    session.headers.update({
        "User-Agent": "CrossMediaRecommender/1.0"
    })

    all_records = []

    print("Starting book API comparison...\n")

    for subject in SUBJECTS:
        print(f"Testing subject: {subject}")

        google_books = get_google_books(
            session,
            subject,
            BOOKS_PER_SUBJECT
        )

        open_library_books = get_open_library_books(
            session,
            subject,
            BOOKS_PER_SUBJECT
        )

        all_records.extend(google_books)
        all_records.extend(open_library_books)

        print(
            f"Google Books: {len(google_books)} | "
            f"Open Library: {len(open_library_books)}\n"
        )

    google_records = [
        r for r in all_records
        if r["provider"] == "google_books"
    ]

    open_library_records = [
        r for r in all_records
        if r["provider"] == "open_library"
    ]

    metrics = [
        calculate_metrics(google_records, "google_books"),
        calculate_metrics(open_library_records, "open_library")
    ]

    csv_file = save_results(all_records)
    summary_file = save_summary(metrics)

    print("\n========== COMPARISON RESULTS ==========")

    for metric in metrics:
        print(f"\n{metric['provider'].upper()}")

        for key, value in metric.items():
            if key != "provider":
                print(f"{key}: {value}")

    print("\nFiles created:")
    print(csv_file)
    print(summary_file)


if __name__ == "__main__":
    main()
