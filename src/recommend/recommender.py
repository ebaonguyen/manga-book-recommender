"""Content-based cross-medium recommendations (books <-> manga).

score = desc  * cosine(query, candidate)
      - hub   * hubness(candidate)       candidates similar to *everything*
      + genre * genre_agreement          IDF-weighted overlap of shared genres
      + pop   * popularity_percentile    small nudge toward better-known works

then the top `pool` are diversified with MMR down to k results.
"""

import difflib
import re
from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from recommend.genres import GENRES

Recommendation = namedtuple(
    "Recommendation",
    "item score similarity genre_agreement shared_genres",
)


@dataclass(frozen=True)
class Weights:
    desc: float = 1.0
    genre: float = 0.15
    pop: float = 0.03
    hub: float = 0.5
    mmr: float = 0.7  # 1.0 = no diversification
    pool: int = 50


# Pure description similarity, for baselines.
DESC_ONLY = Weights(genre=0.0, pop=0.0, hub=0.0, mmr=1.0)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_title(title):
    return _NON_ALNUM.sub(" ", title.lower()).strip()


def _percentiles(values):
    """Percentile rank in [0, 1]; ties share a rank."""
    if len(values) < 2:
        return np.full(len(values), 0.5, dtype=np.float32)

    ordered = np.sort(values)
    below = np.searchsorted(ordered, values, side="left")
    return (below / (len(values) - 1)).astype(np.float32)


class Recommender:
    HUB_K = 10  # neighbours averaged when measuring how "hubby" an item is

    def __init__(self, items, vectors):
        if len(items) != len(vectors):
            raise ValueError("items and vectors must align")

        self.items = list(items)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.types = np.array([item.media_type for item in self.items])
        self.by_id = {item.media_id: n for n, item in enumerate(self.items)}
        self.titles = [normalize_title(item.title) for item in self.items]
        self.is_ecchi = np.array(
            [("genre", "ecchi") in item.terms for item in self.items], dtype=bool
        )

        # genre matrix + IDF: a match on mystery says more than one on romance
        self.genre_matrix = np.array(
            [[genre in item.genres for genre in GENRES] for item in self.items],
            dtype=np.float32,
        ).reshape(len(self.items), len(GENRES))
        doc_freq = self.genre_matrix.sum(axis=0)
        self.genre_idf = (
            np.log((len(self.items) + 1) / (doc_freq + 1)) + 1e-3
        ).astype(np.float32)

        # popularity percentile within each medium (their scales differ)
        self.pop_pct = np.zeros(len(self.items), dtype=np.float32)

        for media_type in set(self.types):
            where = np.flatnonzero(self.types == media_type)
            raw = np.log1p([self.items[n].popularity for n in where])
            self.pop_pct[where] = _percentiles(np.asarray(raw))

        self._hub_cache = {}

    # --- lookup -----------------------------------------------------------
    def find(self, query, media_type=None, limit=5):
        """Items whose title matches: exact, then prefix, then substring."""
        wanted = normalize_title(query)

        if not wanted:
            return []

        ranked = []

        for n, title in enumerate(self.titles):
            if media_type and self.items[n].media_type != media_type:
                continue

            if title == wanted:
                tier = 0
            elif title.startswith(wanted):
                tier = 1
            elif wanted in title:
                tier = 2
            else:
                continue

            ranked.append((tier, -self.pop_pct[n], n))

        ranked.sort()
        return [self.items[n] for _tier, _pop, n in ranked[:limit]]

    def suggest(self, query, media_type=None, limit=3):
        """Titles that look like a mistyped `query` ("did you mean ...")."""
        best = {}  # normalized title -> most popular item index with it

        for n, title in enumerate(self.titles):
            if media_type and self.items[n].media_type != media_type:
                continue

            if title not in best or self.pop_pct[n] > self.pop_pct[best[title]]:
                best[title] = n

        close = difflib.get_close_matches(
            normalize_title(query), list(best), n=limit, cutoff=0.6
        )
        return [self.items[best[title]] for title in close]

    # --- scoring ----------------------------------------------------------
    def _hub_penalty(self, candidate_type, query_type):
        """Per item: mean similarity to its HUB_K nearest items of the query
        medium. Large for "hubs" that look similar to everything."""
        key = (candidate_type, query_type)

        if key not in self._hub_cache:
            candidates = np.flatnonzero(self.types == candidate_type)
            queries = np.flatnonzero(self.types == query_type)
            penalty = np.zeros(len(self.items), dtype=np.float32)

            if len(candidates) and len(queries):
                sims = self.vectors[candidates] @ self.vectors[queries].T
                k = min(self.HUB_K, sims.shape[1])
                nearest = np.partition(sims, -k, axis=1)[:, -k:]
                penalty[candidates] = nearest.mean(axis=1)

            self._hub_cache[key] = penalty

        return self._hub_cache[key]

    def _genre_agreement(self, query, candidates):
        """IDF-weighted Jaccard of shared genres (0 when neither has any)."""
        g_query = self.genre_matrix[query]
        g_cand = self.genre_matrix[candidates]
        inter = (g_cand * g_query) @ self.genre_idf
        union = np.maximum(g_cand, g_query) @ self.genre_idf

        return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)

    def recommend(self, media_id, to_type, k=10, weights=Weights(),
                  no_ecchi=False):
        query = self.by_id[media_id]
        query_item = self.items[query]

        candidates = np.flatnonzero(self.types == to_type)
        keep = [
            n for n in candidates
            if n != query
            and self.titles[n] != self.titles[query]  # e.g. the adaptation
            and not (no_ecchi and self.is_ecchi[n])
        ]
        candidates = np.asarray(keep, dtype=int)

        if not len(candidates):
            return []

        sims = self.vectors[candidates] @ self.vectors[query]
        score = weights.desc * sims

        if weights.hub:
            hub = self._hub_penalty(to_type, query_item.media_type)
            score = score - weights.hub * hub[candidates]

        agreement = self._genre_agreement(query, candidates)

        if weights.genre:
            score = score + weights.genre * agreement

        if weights.pop:
            score = score + weights.pop * self.pop_pct[candidates]

        order = np.argsort(-score)[:max(weights.pool, k)]
        chosen = self._diversify(candidates[order], score[order], k, weights.mmr)

        results = []

        for position in chosen:
            n = order[position]
            item = self.items[candidates[n]]
            results.append(Recommendation(
                item=item,
                score=float(score[n]),
                similarity=float(sims[n]),
                genre_agreement=float(agreement[n]),
                shared_genres=tuple(sorted(query_item.genres & item.genres)),
            ))

        return results

    def _diversify(self, pool, relevance, k, mmr):
        """MMR over a score-ordered pool; returns positions within the pool."""
        if mmr >= 1.0 or len(pool) <= 1:
            return list(range(min(k, len(pool))))

        spread = relevance.max() - relevance.min()
        scaled = (relevance - relevance.min()) / (spread or 1.0)
        pair_sims = self.vectors[pool] @ self.vectors[pool].T

        selected = [0]
        remaining = list(range(1, len(pool)))

        while remaining and len(selected) < k:
            best = max(
                remaining,
                key=lambda j: mmr * scaled[j]
                - (1 - mmr) * pair_sims[j, selected].max(),
            )
            selected.append(best)
            remaining.remove(best)

        return selected


def build_recommender(variant="desc", embedder=None, items=None):
    """Load items from the database and embed them (cached)."""
    from recommend.data import load_items
    from recommend.embedding import FastEmbedder, build_embeddings

    items = load_items() if items is None else items
    embedder = embedder or FastEmbedder()

    return Recommender(items, build_embeddings(items, embedder, variant))
