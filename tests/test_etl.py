"""Offline tests: all HTTP is faked, no database needed."""

import pytest
import requests

import http_client
from extraction import manga_extract, open_library
from http_client import ApiClient, ApiError
from transformation.text_utils import (
    clean_description,
    clean_subjects,
)
from transformation.transformers import transform_anilist, transform_book


@pytest.fixture(autouse=True)
def isolated_description_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(
        open_library, "DESCRIPTION_CACHE_PATH", tmp_path / "ol_cache.json"
    )

# ---------------------------------------------------------------- text utils
def test_clean_description_html_and_credit():
    raw = "Hello<br>world &amp; <i>more</i>.<br><br>(Source: Viz Media)"
    assert clean_description(raw) == "Hello world & more."


def test_clean_description_open_library_markdown():
    raw = {"type": "/type/text", "value": (
        "A [great](http://x.y) story.\r\n\r\n----------\r\n"
        "Contains: Book 1\r\n\r\n[1]: http://example.com"
    )}
    assert clean_description(raw) == "A great story."


@pytest.mark.parametrize("value", [None, "", "   ", {"value": None}, 5])
def test_clean_description_empty(value):
    assert clean_description(value) is None


def test_clean_subjects_drops_junk_and_dedupes():
    subjects = [
        "Fantasy", "fantasy ", "Accessible book", "Protected DAISY",
        "nyt:series_books=2020-01-01", "series:harry_potter",
        "x" * 60, "Magic", "", None,
    ]
    assert clean_subjects(subjects) == ["fantasy", "magic"]
    assert clean_subjects(["a", "b", "c"], limit=2) == ["a", "b"]


# ----------------------------------------------------------------- transforms
def test_transform_book():
    work = {
        "key": "/works/OL1W", "title": " Dune ",
        "description": {"type": "/type/text", "value": "<b>Spice</b> &amp; sand."},
        "subject": ["Science Fiction", "Accessible book"],
        "author_name": ["Frank Herbert"], "first_publish_year": 1965,
        "language": ["eng"], "edition_count": 120,
    }

    record = transform_book(work)

    assert record["title"] == "Dune"
    assert record["source"] == "open_library"
    assert record["external_id"] == "/works/OL1W"
    assert record["description"] == "Spice & sand."
    assert record["authors"] == ["Frank Herbert"]
    assert record["publication_year"] == 1965
    assert record["terms"] == [{"term_type": "subject", "name": "science fiction"}]
    assert record["raw"] is work


def test_transform_book_missing_fields():
    record = transform_book({"key": "/works/OL2W", "title": "T"})
    assert record["description"] is None
    assert record["terms"] == []
    assert record["authors"] == []

    assert transform_book({"key": "/works/OL3W"}) is None
    assert transform_book({"title": "no key"}) is None


def test_transform_anilist():
    record = transform_anilist({
        "id": 1,
        "title": {"english": None, "romaji": "Berserk", "native": "ベルセルク"},
        "description": "Dark<br>fantasy. (Source: Dark Horse)",
        "genres": ["Fantasy", "Horror"],
        "tags": [
            {"name": "Gore", "rank": 90, "isMediaSpoiler": False},
            {"name": "Twist", "rank": 95, "isMediaSpoiler": True},
            {"name": "Noise", "rank": 5, "isMediaSpoiler": False},
        ],
        "startDate": {"year": 1989},
    })
    assert record["title"] == "Berserk"
    assert record["description"] == "Dark fantasy."
    assert record["terms"] == [
        {"term_type": "genre", "name": "fantasy"},
        {"term_type": "genre", "name": "horror"},
        {"term_type": "tag", "name": "gore"},
    ]
    assert transform_anilist({}) is None


# -------------------------------------------------------------- http client
class FakeResponse:
    def __init__(self, status, payload=None, headers=None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")


def make_client(monkeypatch, responses):
    monkeypatch.setattr(http_client.time, "sleep", lambda *_: None)
    client = ApiClient("Test", max_retries=3)
    queue = list(responses)
    client.session.request = lambda *a, **k: queue.pop(0)
    return client


def test_client_retries_then_succeeds(monkeypatch):
    client = make_client(monkeypatch, [
        FakeResponse(429, headers={"Retry-After": "1"}),
        FakeResponse(503),
        FakeResponse(200, {"ok": True}),
    ])
    assert client.get_json("http://x") == {"ok": True}


def test_client_raises_after_repeated_429(monkeypatch):
    client = make_client(monkeypatch, [FakeResponse(429)] * 3)
    with pytest.raises(ApiError):
        client.get_json("http://x")


def test_client_404_handling(monkeypatch):
    assert make_client(monkeypatch, [FakeResponse(404)]).get_json(
        "http://x", allow_404=True) is None
    with pytest.raises(ApiError):
        make_client(monkeypatch, [FakeResponse(404)]).get_json("http://x")


# ------------------------------------------------------------- extractors
class FakeClient:
    """Routes get_json/post_json calls to a handler function."""

    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def get_json(self, url, params=None, allow_404=False):
        self.calls.append((url, params))
        return self.handler(url, params)

    def post_json(self, url, payload):
        self.calls.append((url, payload))
        return self.handler(url, payload)





def test_anilist_pagination_and_target(monkeypatch):
    pages = {
        1: {"media": [{"id": 1}, {"id": 2}], "pageInfo": {"hasNextPage": True}},
        2: {"media": [{"id": 2}, {"id": 3}], "pageInfo": {"hasNextPage": True}},
        3: {"media": [{"id": 4}], "pageInfo": {"hasNextPage": False}},
    }
    fake = FakeClient(
        lambda url, payload: {"data": {"Page": pages[payload["variables"]["page"]]}}
    )
    monkeypatch.setattr(manga_extract, "ApiClient", lambda *a, **k: fake)

    assert [m["id"] for m in manga_extract.extract_manga(10)] == [1, 2, 3, 4]
    assert len(manga_extract.extract_manga(3)) == 3


def test_anilist_graphql_errors_raise(monkeypatch):
    fake = FakeClient(lambda url, payload: {"errors": [{"message": "bad"}]})
    monkeypatch.setattr(manga_extract, "ApiClient", lambda *a, **k: fake)
    with pytest.raises(ApiError):
        manga_extract.extract_manga(5)


# ------------------------------------------------------ shared rate limiting
def test_rate_limiter_delay_pauses_all_callers(monkeypatch):
    slept = []
    monkeypatch.setattr(http_client.time, "sleep", slept.append)
    limiter = http_client.RateLimiter(min_interval=0.0)

    limiter.delay(30)  # e.g. one worker saw a 429
    limiter.wait()  # a different worker's next request must wait it out

    assert slept and 29 < slept[0] <= 30


def test_429_triggers_shared_cooldown(monkeypatch):
    slept = []
    monkeypatch.setattr(http_client.time, "sleep", slept.append)
    monkeypatch.setattr(http_client.random, "uniform", lambda *_: 0)
    client = ApiClient("Test", max_retries=2)
    queue = [FakeResponse(429, headers={"Retry-After": "7"}), FakeResponse(200, {"ok": 1})]
    client.session.request = lambda *a, **k: queue.pop(0)

    assert client.get_json("http://x") == {"ok": 1}
    assert any(6 < s <= 7 for s in slept)  # waited ~Retry-After once


# ------------------------------------------------------ open library extraction
def run_ol(monkeypatch, supply, described, target, calls=None,
           crash=(), fail=(), page_size=2):
    """supply: {subject: [work keys in search order]}.
    described: keys whose work record has a description.
    crash: keys whose work fetch raises an unexpected error.
    fail: keys whose work fetch fails with ApiError."""
    calls = [] if calls is None else calls

    def handler(url, params):
        if "search" in url:
            keys = supply[params["q"].split('"')[1]]
            start = (params["page"] - 1) * params["limit"]
            chunk = keys[start:start + params["limit"]]
            return {"docs": [{"key": k, "title": k} for k in chunk]}

        key = url.replace(open_library.BASE_URL, "").removesuffix(".json")
        calls.append(key)

        if key in crash:
            raise RuntimeError("boom")
        if key in fail:
            raise ApiError("down")

        return {"description": f"desc {key}"} if key in described else {}

    monkeypatch.setattr(open_library, "SUBJECTS", list(supply))
    monkeypatch.setattr(open_library, "SEARCH_PAGE_SIZE", page_size)
    monkeypatch.setattr(open_library, "ApiClient", lambda *a, **k: FakeClient(handler))

    return open_library.extract_open_library(target_books=target)


def keys_of(works):
    return [w["key"] for w in works]


def test_refills_until_exact_target_with_descriptions(monkeypatch):
    supply = {
        "Fantasy": [f"/works/F{i}" for i in range(10)],
        "Romance": [f"/works/R{i}" for i in range(10)],
    }
    # only even-numbered works have a description: 10 usable in total
    described = {k for keys in supply.values() for k in keys if int(k[-1]) % 2 == 0}

    works = run_ol(monkeypatch, supply, described, target=6)

    assert len(works) == 6
    assert len(set(keys_of(works))) == 6
    assert all(w["description"] for w in works)


def test_returns_exactly_target_when_more_are_available(monkeypatch):
    supply = {"Fantasy": [f"/works/F{i}" for i in range(20)]}
    works = run_ol(monkeypatch, supply, set(supply["Fantasy"]), target=5)
    assert len(works) == 5


def test_returns_what_exists_when_subjects_run_out(monkeypatch):
    supply = {
        "Fantasy": [f"/works/F{i}" for i in range(6)],
        "Romance": [f"/works/R{i}" for i in range(6)],
    }
    described = {"/works/F0", "/works/R3", "/works/R5"}

    works = run_ol(monkeypatch, supply, described, target=10)  # must terminate

    assert sorted(keys_of(works)) == sorted(described)


def test_nothing_described_returns_empty(monkeypatch):
    supply = {"Fantasy": [f"/works/F{i}" for i in range(5)]}
    assert run_ol(monkeypatch, supply, set(), target=3) == []


def test_works_shared_between_subjects_are_counted_once(monkeypatch):
    shared = ["/works/X1", "/works/X2"]
    supply = {
        "Fantasy": shared + ["/works/F1", "/works/F2"],
        "Romance": shared + ["/works/R1", "/works/R2"],
    }
    everything = {k for keys in supply.values() for k in keys}

    works = run_ol(monkeypatch, supply, everything, target=6)

    assert sorted(keys_of(works)) == sorted(everything)  # 6 unique, no dupes


# ------------------------------------------------------------ description cache
def test_description_cache_skips_refetch(monkeypatch):
    supply = {"Fantasy": ["/works/A", "/works/B", "/works/C"]}
    described = set(supply["Fantasy"])
    calls = []

    first = run_ol(monkeypatch, supply, described, 3, calls)
    assert sorted(calls) == ["/works/A", "/works/B", "/works/C"]

    calls.clear()
    second = run_ol(monkeypatch, supply, described, 3, calls)

    assert calls == []  # everything came from the cache
    assert sorted(keys_of(second)) == sorted(keys_of(first))


def test_failed_fetch_is_not_cached_but_retried(monkeypatch):
    supply = {"Fantasy": ["/works/A", "/works/B", "/works/C"]}
    described = set(supply["Fantasy"])
    calls = []

    first = run_ol(monkeypatch, supply, described, 3, calls, fail={"/works/B"})
    assert sorted(keys_of(first)) == ["/works/A", "/works/C"]

    calls.clear()
    second = run_ol(monkeypatch, supply, described, 3, calls)

    assert calls == ["/works/B"]  # only the failed one is re-fetched
    assert sorted(keys_of(second)) == ["/works/A", "/works/B", "/works/C"]


def test_progress_saved_when_run_is_interrupted(monkeypatch):
    supply = {"Fantasy": ["/works/A", "/works/B", "/works/C"]}
    described = set(supply["Fantasy"])

    with pytest.raises(RuntimeError):
        run_ol(monkeypatch, supply, described, 3, crash={"/works/C"})

    calls = []
    run_ol(monkeypatch, supply, described, 3, calls)
    assert calls == ["/works/C"]  # A and B were saved before the crash
