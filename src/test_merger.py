from extraction.book_extract import extract_books_google, extract_books_openlibrary
from transformation.dataset_merger import merge_book_datasets

google_books = extract_books_google(target_books=20, per_subject=10)

open_library_books = extract_books_openlibrary(target_books=20, per_subject=10)

merged = merge_book_datasets(
    google_books,
    open_library_books
)

for book in merged[:5]:
    print("\nTitle:", book["title"])
    print("ISBNs:", book["isbns"])
    print("Google categories:", book["google_categories"])
    print("Open Library subjects:", book["open_library_subjects"])