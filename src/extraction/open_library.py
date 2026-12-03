"""Open Library: primary book source (subjects + descriptions).

Only works that have a description are kept: candidates are pulled from the
subject searches, described, and the ones without a description are replaced
by further candidates until the target count is reached (or the subjects run
out).
"""

import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

from config import (
    DESCRIPTION_CACHE_PATH,
    HTTP_WORKERS,
    OPEN_LIBRARY_MIN_INTERVAL,
    SUBJECTS,
    TARGET_BOOKS,
)
from http_client import ApiClient, ApiError
from transformation.text_utils import clean_description

log = logging.getLogger(__name__)

BASE_URL = "https://openlibrary.org"
SEARCH_URL = f"{BASE_URL}/search.json"

SEARCH_FIELDS = ",".join([
    "key",
    "title",
    "author_name",
    "first_publish_year",
    "subject",
    "language",
    "edition_count",
])

# Fixed page size so a subject can be resumed on a later refill round.
SEARCH_PAGE_SIZE = 100
MAX_PAGES_PER_SUBJECT = 10

# Refill sizing: ask for needed / observed-description-rate, plus a margin.
MIN_ACCEPT_RATE = 0.1
OVERSAMPLE = 1.1


def _subject_stream(client, subject, seen):
    """Lazily yield works for one subject that no subject has yielded yet.

    A generator, so each refill round resumes where the last one stopped.
    """
    for page in range(1, MAX_PAGES_PER_SUBJECT + 1):
        data = client.get_json(
            SEARCH_URL,
            params={
                "q": f'subject:"{subject}" AND language:eng',
                "fields": SEARCH_FIELDS,
                "limit": SEARCH_PAGE_SIZE,
                "page": page,
            },
        )

        docs = data.get("docs", [])

        if not docs:
            return

        for doc in docs:
            key = doc.get("key")

            if key and doc.get("title") and key not in seen:
                seen.add(key)
                yield doc


# --- description cache --------------------------------------------------------
def _load_cache():
    try:
        with open(DESCRIPTION_CACHE_PATH, encoding="utf-8") as file:
            data = json.load(file)
    except (OSError, ValueError):
        return {}

    return data if isinstance(data, dict) else {}


def _save_cache(cache):
    path = Path(DESCRIPTION_CACHE_PATH)
    temp = path.with_suffix(".tmp")

    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp.write_text(json.dumps(cache), encoding="utf-8")
        temp.replace(path)
    except OSError as error:
        log.warning("Could not save description cache: %s", error)


def _fetch_description(client, key):
    """Returns (ok, description). Open Library gives a str or {"value": ...}.

    ok is False when the request failed, so a failure is never cached as
    "this work has no description".
    """
    try:
        work = client.get_json(f"{BASE_URL}{key}.json", allow_404=True)
    except ApiError as error:
        log.warning("Open Library work %s skipped: %s", key, error)
        return False, None

    return True, (work or {}).get("description")


def _attach_descriptions(client, works, cache, log_every=100):
    """Attach `description` to every work, fetching only what isn't cached."""
    todo = []

    for work in works:
        if work["key"] in cache:
            work["description"] = cache[work["key"]]
        else:
            todo.append(work)

    log.info(
        "Descriptions: %d cached, %d to fetch (about %.0fs at the "
        "configured pace)",
        len(works) - len(todo), len(todo),
        len(todo) * OPEN_LIBRARY_MIN_INTERVAL,
    )

    if not todo:
        return

    # No `with` block: its exit waits for every queued request, which would
    # make Ctrl+C hang for the rest of the run. Progress is cached as we go.
    pool = ThreadPoolExecutor(max_workers=HTTP_WORKERS)

    try:
        results = pool.map(
            lambda work: _fetch_description(client, work["key"]), todo
        )

        for done, (work, (ok, description)) in enumerate(zip(todo, results), 1):
            work["description"] = description

            if ok:
                cache[work["key"]] = description

            if done % log_every == 0 or done == len(todo):
                log.info("Open Library descriptions: %d/%d", done, len(todo))
                _save_cache(cache)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        _save_cache(cache)


def extract_open_library(target_books=TARGET_BOOKS):
    """Return `target_books` works that all have a description.

    Fewer are returned (with a warning) only if every subject is exhausted.
    """
    client = ApiClient("Open Library", min_interval=OPEN_LIBRARY_MIN_INTERVAL)
    cache = _load_cache()
    seen = set()
    streams = {s: _subject_stream(client, s, seen) for s in SUBJECTS}

    accepted = []
    tried = 0
    round_number = 0

    while len(accepted) < target_books and streams:
        round_number += 1
        needed = target_books - len(accepted)
        rate = max(len(accepted) / tried, MIN_ACCEPT_RATE) if tried else 1.0
        wanted = math.ceil(needed / rate * OVERSAMPLE)
        per_subject = math.ceil(wanted / len(streams))

        log.info(
            "Round %d: need %d more with descriptions; requesting ~%d "
            "candidates from %d subjects",
            round_number, needed, wanted, len(streams),
        )

        candidates = []

        for subject in list(streams):
            got = list(islice(streams[subject], per_subject))
            candidates.extend(got)

            if len(got) < per_subject:  # subject ran out of works
                del streams[subject]
                log.info("Open Library %s exhausted", subject)

        if not candidates:
            break

        _attach_descriptions(client, candidates, cache)

        described = [
            work for work in candidates
            if clean_description(work.get("description"))
        ]
        accepted.extend(described)
        tried += len(candidates)

        log.info(
            "Round %d: %d/%d candidates had descriptions (total %d/%d)",
            round_number, len(described), len(candidates),
            len(accepted), target_books,
        )

    if len(accepted) < target_books:
        log.warning(
            "Only %d of %d books with descriptions were available",
            len(accepted), target_books,
        )

    return accepted[:target_books]
