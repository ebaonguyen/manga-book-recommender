
import os
import time
import random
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

OPEN_LIBRARY_FIELDS = [
    "key",
    "title",
    "author_name",
    "first_publish_year",
    "subject",
    "first_sentence",
    "language",
    "cover_i",
    "edition_count",
    "isbn"
]


# --------------------------------------------------
# Generic API request helper
# --------------------------------------------------

def make_api_request(
    session,
    url,
    params,
    provider,
    max_retries=5
):
    for attempt in range(max_retries):

        try:
            response = session.get(
                url,
                params=params,
                timeout=30
            )

        except requests.RequestException as error:

            if attempt == max_retries - 1:
                raise RuntimeError(
                    f"{provider} request failed: {error}"
                ) from error

            wait_time = min(2 ** (attempt + 1), 60)
            wait_time += random.uniform(0, 1)

            print(
                f"{provider} connection error. "
                f"Retrying in {wait_time:.1f} seconds...",
                flush=True
            )

            time.sleep(wait_time)
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code in (429, 500, 502, 503, 504):

            if attempt == max_retries - 1:
                response.raise_for_status()

            retry_after = response.headers.get("Retry-After")

            if retry_after:
                try:
                    wait_time = float(retry_after)
                except ValueError:
                    wait_time = min(2 ** (attempt + 1), 60)
            else:
                wait_time = min(2 ** (attempt + 1), 60)

            wait_time += random.uniform(0, 1)

            print(
                f"{provider} returned HTTP "
                f"{response.status_code}. "
                f"Retrying in {wait_time:.1f} seconds "
                f"({attempt + 1}/{max_retries})...",
                flush=True
            )

            time.sleep(wait_time)
            continue

        response.raise_for_status()

    raise RuntimeError(f"{provider} request failed.")


# --------------------------------------------------
# Google Books extraction
# --------------------------------------------------

def extract_books_google(target_books=500, per_subject=50):

    if not GOOGLE_API_KEY:
        raise ValueError(
            "GOOGLE_BOOKS_API_KEY is missing from .env"
        )

    session = requests.Session()

    session.headers.update({
        "User-Agent": "CrossMediaRecommender/1.0 (student project)"
    })

    books = {}

    for subject in SUBJECTS:

        if len(books) >= target_books:
            break

        print(
            f"Extracting Google Books: {subject}",
            flush=True
        )

        start_index = 0
        collected_for_subject = 0

        while collected_for_subject < per_subject:

            remaining = min(
                per_subject - collected_for_subject,
                target_books - len(books)
            )

            params = {
                "q": f"subject:{subject}",
                "printType": "books",
                "maxResults": min(40, remaining),
                "startIndex": start_index,
                "key": GOOGLE_API_KEY
            }

            data = make_api_request(
                session,
                GOOGLE_BOOKS_URL,
                params,
                "Google Books"
            )

            items = data.get("items", [])

            if not items:
                break

            for item in items:

                volume_id = item.get("id")

                if not volume_id or volume_id in books:
                    continue

                info = item.get("volumeInfo", {})

                published_date = info.get("publishedDate")
                publication_year = None

                if published_date:
                    try:
                        publication_year = int(
                            published_date[:4]
                        )
                    except ValueError:
                        pass

                books[volume_id] = {
                    "key": volume_id,
                    "title": info.get("title"),
                    "author_name": info.get("authors", []),
                    "first_publish_year": publication_year,
                    "subject": info.get("categories", []),
                    "description": info.get("description"),
                    "language": (
                        [info.get("language")]
                        if info.get("language") else []
                    ),
                    "cover_i": None,
                    "edition_count": None,

                    "isbns": [
                        identifier.get("identifier")
                        for identifier in info.get(
                            "industryIdentifiers", []
                        )
                        if identifier.get("identifier")
                    ],

                    "raw_response": item
                }

                collected_for_subject += 1

                if (
                    collected_for_subject >= per_subject
                    or len(books) >= target_books
                ):
                    break

            start_index += len(items)

            if start_index >= data.get("totalItems", 0):
                break

            time.sleep(1)

        print(
            f"Google Books collected: "
            f"{len(books)}/{target_books}",
            flush=True
        )

    print(
        f"Finished Google Books: {len(books)}",
        flush=True
    )

    return list(books.values())


# --------------------------------------------------
# Open Library extraction
# --------------------------------------------------

def extract_books_openlibrary(target_books=500, per_subject=50):

    session = requests.Session()

    session.headers.update({
        "User-Agent": (
            "BookMangaRecommender/1.0 "
            "(your_email@example.com)"
        )
    })

    books = {}

    for subject in SUBJECTS:

        if len(books) >= target_books:
            break

        print(
            f"Extracting Open Library: {subject}",
            flush=True
        )

        params = {
            "q": f'subject:"{subject}"',
            "fields": ",".join(OPEN_LIBRARY_FIELDS),
            "limit": min(
                per_subject,
                target_books - len(books)
            )
        }

        data = make_api_request(
            session,
            OPEN_LIBRARY_URL,
            params,
            "Open Library"
        )

        for record in data.get("docs", []):

            key = record.get("key")

            if key:
                books[key] = record

        print(
            f"Open Library collected: "
            f"{len(books)}/{target_books}",
            flush=True
        )

        # Open Library: conservative request spacing
        time.sleep(2)

    print(
        f"Finished Open Library: {len(books)}",
        flush=True
    )

    return list(books.values())
