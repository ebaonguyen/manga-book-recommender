"""Text embeddings with an incremental on-disk cache."""

import hashlib
import logging
import re
import zlib

import numpy as np

from recommend.data import item_text
from recommend.settings import DATA_DIR, MODEL_NAME

log = logging.getLogger(__name__)


def _normalize(vectors):
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / np.maximum(norms, 1e-12)).astype(np.float32)


class FastEmbedder:
    """Local ONNX sentence embeddings (no API, no GPU, no torch)."""

    def __init__(self, model_name=MODEL_NAME):
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise RuntimeError("Install it with: pip install fastembed") from error

        self.name = model_name.split("/")[-1]
        self.model = TextEmbedding(model_name=model_name)

    def embed(self, texts):
        vectors = list(self.model.embed(texts, batch_size=32))
        return _normalize(np.asarray(vectors, dtype=np.float32))


_TOKEN = re.compile(r"[a-z]{3,}")
_STOPWORDS = frozenset(
    "the and for with that his her they this from are was were has have had "
    "who whom their them into out about but not you your can will when what "
    "which while after before over under than then its all one two".split()
)


class HashingEmbedder:
    """Offline bag-of-words vectors. Not semantic: for tests, or as a quick
    smoke test of the pipeline without downloading a model."""

    def __init__(self, dims=512):
        self.name = f"hashing{dims}"
        self.dims = dims

    def embed(self, texts):
        vectors = np.zeros((len(texts), self.dims), dtype=np.float32)

        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                if token not in _STOPWORDS:
                    vectors[row, zlib.crc32(token.encode()) % self.dims] += 1.0

        return _normalize(np.log1p(vectors))


def _digest(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def _load_cache(path):
    try:
        with np.load(path, allow_pickle=False) as data:
            return {
                int(media_id): (str(digest), vector)
                for media_id, digest, vector in zip(
                    data["ids"], data["digests"], data["vectors"]
                )
            }
    except (OSError, ValueError, KeyError):
        return {}


def _save_cache(path, ids, digests, vectors):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.stem + ".tmp.npz")

    np.savez_compressed(
        temp,
        ids=np.asarray(ids, dtype=np.int64),
        digests=np.asarray(digests, dtype="U16"),
        vectors=np.asarray(vectors, dtype=np.float32),
    )
    temp.replace(path)


def build_embeddings(items, embedder, variant="desc", cache_dir=DATA_DIR,
                     chunk=256):
    """(n, d) normalized vectors aligned with `items`.

    Only items that are new or whose text changed are embedded; the rest come
    from the cache, so re-running after a data refresh is cheap.
    """
    texts = [item_text(item, variant) for item in items]
    digests = [_digest(text) for text in texts]

    path = cache_dir / f"emb_{embedder.name}_{variant}.npz"
    cache = _load_cache(path)

    vectors = [None] * len(items)
    todo = []

    for position, item in enumerate(items):
        cached = cache.get(item.media_id)

        if cached and cached[0] == digests[position]:
            vectors[position] = cached[1]
        else:
            todo.append(position)

    log.info(
        "Embeddings (%s/%s): %d cached, %d to embed",
        embedder.name, variant, len(items) - len(todo), len(todo),
    )

    for start in range(0, len(todo), chunk):
        batch = todo[start:start + chunk]
        embedded = embedder.embed([texts[position] for position in batch])

        for position, vector in zip(batch, embedded):
            vectors[position] = vector

        log.info("Embedded %d/%d", min(start + chunk, len(todo)), len(todo))

    if not items:
        return np.zeros((0, 0), dtype=np.float32)

    matrix = np.vstack(vectors).astype(np.float32)

    if todo:
        _save_cache(path, [i.media_id for i in items], digests, matrix)

    return matrix
