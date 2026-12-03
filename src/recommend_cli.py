"""Recommend manga for a book, or books for a manga.

    python src/recommend_cli.py "the hobbit"
    python src/recommend_cli.py "berserk" --to book -k 5
    python src/recommend_cli.py "dune" --preset desc --variant terms
    python src/recommend_cli.py "dune" --model hashing    # offline smoke test

The first run embeds every description (a few minutes on CPU) and caches the
vectors in <repo>/data, so later runs start in seconds.
"""

import argparse
import logging
import sys
import textwrap
from dataclasses import replace

from recommend.embedding import FastEmbedder, HashingEmbedder
from recommend.recommender import DESC_ONLY, Weights, build_recommender

OPPOSITE = {"book": "manga", "manga": "book"}
PRESETS = {"hybrid": Weights(), "desc": DESC_ONLY}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("title", help="title (or part of it) to start from")
    parser.add_argument("--from", dest="source", choices=OPPOSITE,
                        help="only look for the title among books or manga")
    parser.add_argument("--to", choices=OPPOSITE,
                        help="what to recommend (default: the other medium)")
    parser.add_argument("-k", type=int, default=10, help="number of results")
    parser.add_argument("--pick", type=int, default=1,
                        help="which title match to use (1 = best)")
    parser.add_argument("--variant", choices=["desc", "terms"], default="desc",
                        help="embed the description only, or plus its terms")
    parser.add_argument("--preset", choices=PRESETS, default="hybrid")
    parser.add_argument("--model", choices=["bge", "hashing"], default="bge")
    parser.add_argument("--no-ecchi", action="store_true",
                        help="drop manga tagged ecchi from the results")

    for name in ("genre", "hub", "pop", "mmr"):
        parser.add_argument(f"--{name}", type=float,
                            help=f"override the {name} weight")

    return parser.parse_args(argv)


def weights_from(args):
    overrides = {
        name: getattr(args, name)
        for name in ("genre", "hub", "pop", "mmr")
        if getattr(args, name) is not None
    }
    return replace(PRESETS[args.preset], **overrides)


def describe(item):
    year = f" ({item.year})" if item.year else ""
    return f"{item.title}{year} [{item.media_type}]"


def main(argv=None):
    args = parse_args(argv)

    # Manga descriptions contain non-ASCII text; Windows consoles default to cp1252.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    embedder = HashingEmbedder() if args.model == "hashing" else FastEmbedder()
    recommender = build_recommender(args.variant, embedder)

    matches = recommender.find(args.title, args.source, limit=5)

    if not matches:
        print(f'\nNo title matching "{args.title}" among items with descriptions.')
        return 1

    query = matches[min(args.pick, len(matches)) - 1]
    to_type = args.to or OPPOSITE[query.media_type]

    print(f"\nBecause you picked: {describe(query)}")
    print(f"  shared genres found: {', '.join(sorted(query.genres)) or 'none'}")

    if len(matches) > 1:
        others = [f"{n}. {describe(m)}" for n, m in enumerate(matches, 1)]
        print("  title matches (use --pick N): " + " | ".join(others))

    results = recommender.recommend(
        query.media_id, to_type, args.k, weights_from(args), args.no_ecchi
    )

    print(f"\nTop {len(results)} {to_type}s:\n")

    for rank, result in enumerate(results, 1):
        shared = ", ".join(result.shared_genres) or "-"
        print(f"{rank:2}. {describe(result.item)}")
        print(f"    score {result.score:.3f}  similarity {result.similarity:.3f}"
              f"  shared genres: {shared}")
        print(textwrap.indent(
            textwrap.shorten(result.item.description, 170, placeholder="..."),
            "    "))

    return 0


if __name__ == "__main__":
    sys.exit(main())
