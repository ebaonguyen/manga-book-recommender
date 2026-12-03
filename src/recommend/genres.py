"""Crosswalk between AniList genres/tags and Open Library subjects.

Open Library subjects are fragmented ("science fiction", "fiction, science
fiction, general", "american science fiction", ...) and include false friends
("history", "psychology"), so shared genres are found with pattern rules, not
exact strings. Only genres that exist on both sides are mapped; AniList's
slice of life, ecchi, music, mahou shoujo and mecha have no book equivalent
and are intentionally left to the description embeddings.
"""

import re

# genre -> (pattern that must match the lowercase term, pattern that vetoes it)
_RULES = {
    "romance": (r"\bromance\b", r"\blanguages?\b"),
    "comedy": (r"\bhumou?r(ous)?\b|\bcomed(y|ies)\b", r"\bdrama\b"),
    "fantasy": (r"\bfantasy\b", None),
    "drama": (r"^drama$", None),
    "action": (r"\baction\b", None),
    "adventure": (r"\badventure\b", None),
    "supernatural": (r"\bsupernatural\b", None),
    "psychological": (
        r"^psychological$|\bpsychological (fiction|thriller)\b"
        r"|^fiction, psychological\b",
        None,
    ),
    "mystery": (r"\bmystery\b|\bmysteries\b", None),
    "horror": (r"\bhorror\b", None),
    "sci-fi": (r"\bscience[- ]fiction\b|^sci-fi$", None),
    "thriller": (r"\bthrillers?\b", None),
    "sports": (r"^sports?( romance| stories| fiction)?$", None),
}

GENRES = tuple(_RULES)

_COMPILED = {
    genre: (re.compile(match), re.compile(veto) if veto else None)
    for genre, (match, veto) in _RULES.items()
}


def shared_genres(terms):
    """Shared genres found in an iterable of lowercase term strings."""
    found = set()

    for term in terms:
        for genre, (match, veto) in _COMPILED.items():
            if (
                genre not in found
                and match.search(term)
                and not (veto and veto.search(term))
            ):
                found.add(genre)

    return frozenset(found)
