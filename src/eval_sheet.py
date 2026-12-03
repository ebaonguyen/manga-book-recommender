"""Hand-evaluation of the recommender.

1. make:  pick seed titles, pool the results of several variants into one
          shuffled sheet (no variant labels), plus a key file.
2. rate:  open the CSV, fill the `rating` column: 0 = bad, 1 = okay, 2 = great.
3. score: precision@5 / @10 per variant, from your ratings.

    python src/eval_sheet.py make --seeds seeds.txt --from book
    python src/eval_sheet.py make --random 30 --from book
    python src/eval_sheet.py score
"""

import argparse
import csv
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

from recommend.data import load_items
from recommend.embedding import FastEmbedder, HashingEmbedder, build_embeddings
from recommend.recommender import DESC_ONLY, Recommender, Weights
from recommend.settings import DATA_DIR

OPPOSITE = {"book": "manga", "manga": "book"}

# name -> (text variant that gets embedded, scoring weights)
VARIANTS = {
    "desc": ("desc", DESC_ONLY),
    "terms": ("terms", DESC_ONLY),
    "hybrid": ("desc", Weights()),
}

COLUMNS = ["seed_id", "seed_title", "candidate_id", "candidate_title",
           "candidate_year", "candidate_description", "rating"]


def pick_seeds(recommender, from_type, titles=(), random_n=0, rng=None):
    """Seeds from explicit titles, plus random well-known items."""
    rng = rng or random.Random(0)
    seeds = []

    for title in titles:
        found = recommender.find(title, from_type, limit=1)

        if found:
            seeds.append(found[0].media_id)
        else:
            print(f'  not found (or no description): "{title}"')

    if random_n:
        pool = sorted(
            (item for item in recommender.items if item.media_type == from_type),
            key=lambda item: -item.popularity,
        )
        pool = pool[: max(random_n, len(pool) // 4)]  # recognizable ones
        seeds += [item.media_id for item in rng.sample(pool, min(random_n, len(pool)))]

    return list(dict.fromkeys(seeds))


def make_sheet(recommenders, seeds, to_type, k, out_dir, rng=None):
    """recommenders: {variant: (Recommender, Weights)} over the same items."""
    rng = rng or random.Random(0)
    out_dir.mkdir(parents=True, exist_ok=True)

    first = next(iter(recommenders.values()))[0]
    key = {"to": to_type, "k": k, "variants": {name: {} for name in recommenders}}
    rows = []

    for seed in seeds:
        seed_item = first.items[first.by_id[seed]]
        union = {}

        for name, (recommender, weights) in recommenders.items():
            results = recommender.recommend(seed, to_type, k, weights)
            key["variants"][name][str(seed)] = [r.item.media_id for r in results]

            for result in results:
                union[result.item.media_id] = result.item

        candidates = list(union.values())
        rng.shuffle(candidates)  # no order that reveals the variant

        for item in candidates:
            rows.append({
                "seed_id": seed,
                "seed_title": seed_item.title,
                "candidate_id": item.media_id,
                "candidate_title": item.title,
                "candidate_year": item.year or "",
                "candidate_description": item.description[:240].replace("\n", " "),
                "rating": "",
            })

    # utf-8-sig so Excel shows non-ASCII titles correctly
    with open(out_dir / "sheet.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "key.json").write_text(json.dumps(key), encoding="utf-8")

    return len(rows)


def score_sheet(sheet_path, key_path, cutoffs=(5, 10)):
    """Per variant: mean precision@n (rating >= 1) and mean rating@k."""
    key = json.loads(open(key_path, encoding="utf-8").read())
    ratings = {}

    with open(sheet_path, newline="", encoding="utf-8-sig", errors="replace") as file:
        for row in csv.DictReader(file):
            value = (row.get("rating") or "").strip()

            if value in {"0", "1", "2"}:
                ratings[(row["seed_id"], row["candidate_id"])] = int(value)

    report = {}

    for name, per_seed in key["variants"].items():
        precision = defaultdict(list)
        mean_rating = []

        for seed, candidates in per_seed.items():
            rated = [ratings.get((seed, str(c))) for c in candidates]

            for n in cutoffs:
                scored = [r for r in rated[:n] if r is not None]

                if scored:
                    precision[n].append(sum(r >= 1 for r in scored) / len(scored))

            scored_all = [r for r in rated if r is not None]

            if scored_all:
                mean_rating.append(sum(scored_all) / len(scored_all))

        report[name] = {
            **{f"p@{n}": _mean(precision[n]) for n in cutoffs},
            "avg_rating": _mean(mean_rating),
            "seeds": len(mean_rating),
        }

    return report


def _mean(values):
    return sum(values) / len(values) if values else None


def _recommenders(names, embedder):
    items = load_items()
    built = {}
    vectors = {}

    for name in names:
        text_variant, weights = VARIANTS[name]

        if text_variant not in vectors:
            vectors[text_variant] = build_embeddings(items, embedder, text_variant)

        built[name] = (Recommender(items, vectors[text_variant]), weights)

    return built


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("make", help="create the sheet to rate")
    make.add_argument("--seeds", help="text file, one title per line")
    make.add_argument("--random", type=int, default=0, help="add N random seeds")
    make.add_argument("--from", dest="source", choices=OPPOSITE, default="book")
    make.add_argument("-k", type=int, default=10)
    make.add_argument("--variants", default="desc,terms,hybrid")
    make.add_argument("--model", choices=["bge", "hashing"], default="bge")
    make.add_argument("--out", default=str(DATA_DIR / "eval"))
    make.add_argument("--seed", type=int, default=0, help="random seed")

    score = sub.add_parser("score", help="score a rated sheet")
    score.add_argument("--dir", default=str(DATA_DIR / "eval"))

    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "make":
        names = [n.strip() for n in args.variants.split(",")]
        embedder = HashingEmbedder() if args.model == "hashing" else FastEmbedder()
        recommenders = _recommenders(names, embedder)
        first = next(iter(recommenders.values()))[0]

        titles = []

        if args.seeds:
            with open(args.seeds, encoding="utf-8") as file:
                titles = [line.strip() for line in file if line.strip()]

        rng = random.Random(args.seed)
        seeds = pick_seeds(first, args.source, titles, args.random, rng)

        if not seeds:
            print("No seeds: pass --seeds FILE and/or --random N")
            return 1

        out = Path(args.out)
        count = make_sheet(recommenders, seeds, OPPOSITE[args.source],
                           args.k, out, rng)

        print(f"\n{len(seeds)} seeds, {count} rows -> {out / 'sheet.csv'}")
        print("Fill the `rating` column (0 bad, 1 okay, 2 great), save as CSV,")
        print("then run: python src/eval_sheet.py score")
        return 0

    folder = Path(args.dir)
    report = score_sheet(folder / "sheet.csv", folder / "key.json")

    print(f"\n{'variant':<10}{'seeds':>6}{'P@5':>8}{'P@10':>8}{'avg rating':>12}")

    for name, row in report.items():
        cells = [f"{row[c]:.2f}" if row[c] is not None else "-"
                 for c in ("p@5", "p@10", "avg_rating")]
        print(f"{name:<10}{row['seeds']:>6}{cells[0]:>8}{cells[1]:>8}{cells[2]:>12}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
