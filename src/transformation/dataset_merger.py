from collections import defaultdict

from transformation.isbn_utils import normalize_isbn_list


def merge_book_datasets(google_books, open_library_books):
    """
    Google Books is the primary dataset.

    Open Library subjects are added to matching Google Books records
    using normalized ISBN-13 identifiers.

    Unmatched Google Books records are retained.
    """

    # 1. Build an Open Library ISBN index
    open_library_index = defaultdict(list)

    for book in open_library_books:
        isbns = normalize_isbn_list(book.get("isbn", []))

        for isbn in isbns:
            open_library_index[isbn].append(book)

    # 2. Merge Open Library subjects into Google Books
    merged_books = []

    matched_count = 0
    unmatched_count = 0

    for google_book in google_books:

        google_isbns = normalize_isbn_list(
            google_book.get("isbns", [])
        )

        # Find matching Open Library records
        matches = {}

        for isbn in google_isbns:
            for ol_book in open_library_index.get(isbn, []):
                ol_key = ol_book.get("key")

                if ol_key:
                    matches[ol_key] = ol_book

        matched_records = list(matches.values())

        # Extract original Google Books categories
        google_categories = google_book.get("subject", []) or []

        # Extract Open Library subjects
        open_library_subjects = []

        for ol_book in matched_records:
            open_library_subjects.extend(
                ol_book.get("subject", []) or []
            )

        # Remove duplicates while preserving order
        combined_subjects = list(dict.fromkeys(
            google_categories + open_library_subjects
        ))

        # Copy Google Books record
        merged_book = google_book.copy()

        # Keep the original categories separately
        merged_book["google_categories"] = google_categories

        # Keep Open Library subjects separately
        merged_book["open_library_subjects"] = list(
            dict.fromkeys(open_library_subjects)
        )

        # Combined classification list
        merged_book["subject"] = combined_subjects

        # Preserve matching information
        merged_book["matched_open_library_keys"] = list(matches.keys())

        # Preserve normalized ISBNs
        merged_book["isbns"] = sorted(google_isbns)

        if matched_records:
            matched_count += 1
        else:
            unmatched_count += 1

        merged_books.append(merged_book)

    print("\nDataset merging complete!")
    print(f"Google Books records: {len(google_books)}")
    print(f"Open Library records: {len(open_library_books)}")
    print(f"Google Books records matched: {matched_count}")
    print(f"Google Books records unmatched: {unmatched_count}")
    print(f"Combined records: {len(merged_books)}")

    return merged_books