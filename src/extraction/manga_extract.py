import logging

from config import ANILIST_MIN_INTERVAL, TARGET_MANGA
from http_client import ApiClient, ApiError

log = logging.getLogger(__name__)

ANILIST_URL = "https://graphql.anilist.co"

# format_in: [MANGA] excludes light novels (format NOVEL), which would
# otherwise overlap with the book side of the dataset.
QUERY = """
query ($page: Int, $perPage: Int) {
    Page(page: $page, perPage: $perPage) {
        pageInfo { hasNextPage }
        media(
            type: MANGA,
            format_in: [MANGA],
            sort: POPULARITY_DESC,
            isAdult: false
        ) {
            id
            title { english romaji native }
            description
            genres
            tags { name rank isMediaSpoiler }
            averageScore
            popularity
            favourites
            startDate { year }
            chapters
            volumes
            countryOfOrigin
            status
        }
    }
}
"""


def extract_manga(target_manga=TARGET_MANGA, per_page=50):
    client = ApiClient("AniList", min_interval=ANILIST_MIN_INTERVAL)

    manga = {}
    page = 1

    while len(manga) < target_manga:
        data = client.post_json(
            ANILIST_URL,
            {"query": QUERY, "variables": {"page": page, "perPage": per_page}},
        )

        if data.get("errors"):
            raise ApiError(f"AniList: {data['errors']}")

        page_data = data["data"]["Page"]

        for record in page_data["media"]:
            if record.get("id"):
                manga[record["id"]] = record

        log.info("AniList page %d: %d/%d manga", page, len(manga), target_manga)

        if not page_data["media"] or not page_data["pageInfo"]["hasNextPage"]:
            break

        page += 1

    return list(manga.values())[:target_manga]
