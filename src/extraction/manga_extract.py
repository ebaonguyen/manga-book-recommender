
import time
import requests

ANILIST_URL = "https://graphql.anilist.co"

QUERY = """
query ($page: Int, $perPage: Int) {
    Page(page: $page, perPage: $perPage) {
        pageInfo {
            hasNextPage
        }
        media(
            type: MANGA,
            sort: POPULARITY_DESC,
            isAdult: false
        ) {
            id
            title {
                english
                romaji
                native
            }
            description
            genres
            tags {
                name
                rank
                isMediaSpoiler
            }
            averageScore
            popularity
            favourites
            startDate {
                year
            }
            chapters
            volumes
            countryOfOrigin
            status
            isAdult
        }
    }
}
"""


def extract_manga(target_manga=3000, per_page=50):
    session = requests.Session()

    manga_records = {}
    page = 1
    max_retries = 5

    while len(manga_records) < target_manga:
        print(
            f"Extracting AniList page {page} "
            f"({len(manga_records)}/{target_manga})",
            flush=True
        )

        variables = {
            "page": page,
            "perPage": per_page
        }

        for attempt in range(max_retries):
            try:
                response = session.post(
                    ANILIST_URL,
                    json={
                        "query": QUERY,
                        "variables": variables
                    },
                    timeout=30
                )

                if response.status_code == 429:
                    wait_time = int(
                        response.headers.get("Retry-After", 60)
                    )
                    print(
                        f"Rate limited. Waiting {wait_time} seconds.",
                        flush=True
                    )
                    time.sleep(wait_time)
                    continue

                response.raise_for_status()

                data = response.json()

                if data.get("errors"):
                    raise RuntimeError(data["errors"])

                break

            except (requests.RequestException, RuntimeError) as error:
                if attempt == max_retries - 1:
                    raise RuntimeError(
                        f"Failed to retrieve AniList page {page}"
                    ) from error

                wait_time = min(2 ** (attempt + 1), 30)

                print(
                    f"Request failed: {error}. "
                    f"Retrying in {wait_time} seconds.",
                    flush=True
                )

                time.sleep(wait_time)

        page_data = data["data"]["Page"]
        records = page_data["media"]

        if not records:
            break

        for record in records:
            if record.get("id") and not record.get("isAdult", True):
                manga_records[record["id"]] = record

            if len(manga_records) >= target_manga:
                break

        has_next_page = page_data["pageInfo"]["hasNextPage"]

        print(
            f"Unique manga collected: "
            f"{len(manga_records)}/{target_manga}",
            flush=True
        )

        if not has_next_page:
            break

        page += 1
        time.sleep(2.1)

    print(
        f"Finished: {len(manga_records)} unique manga",
        flush=True
    )

    return list(manga_records.values())
