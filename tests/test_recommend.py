"""Recommender tests: hand-built vectors, no model download, no database."""

import csv
import json
import random

import numpy as np
import pytest

import eval_sheet
import recommend_cli
from recommend.data import Item, item_text
from recommend.embedding import HashingEmbedder, build_embeddings
from recommend.genres import shared_genres
from recommend.recommender import DESC_ONLY, Recommender, Weights, normalize_title


def make_item(media_id, media_type, title, terms=(), popularity=0,
              description=None, year=None):
    names = [name for _kind, name in terms]
    return Item(
        media_id, media_type, title,
        description or f"a long enough description of {title} " * 3,
        year, tuple(terms), float(popularity), shared_genres(names),
    )


def vec(*values):
    array = np.array(values, dtype=np.float32)
    return array / np.linalg.norm(array)


def angle(degrees):
    radians = np.radians(degrees)
    return vec(np.cos(radians), np.sin(radians))


def ids(results):
    return [r.item.media_id for r in results]


# ------------------------------------------------------------------- genres
@pytest.mark.parametrize("terms, expected", [
    (["fiction, science fiction, general"], {"sci-fi"}),
    (["american science fiction"], {"sci-fi"}),
    (["psychological thriller"], {"psychological", "thriller"}),
    (["fiction, psychological"], {"psychological"}),
    (["humorous stories"], {"comedy"}),
    (["wit and humor"], {"comedy"}),
    (["action & adventure"], {"action", "adventure"}),
    (["sports romance"], {"sports", "romance"}),
    (["fiction, romance, historical, regency"], {"romance"}),
    (["science fiction, fantasy, horror"], {"sci-fi", "fantasy", "horror"}),
    (["sci-fi", "slice of life"], {"sci-fi"}),
    # false friends must not match
    (["history", "history and criticism", "stage history", "historia"], set()),
    (["psychology", "identity (psychology)", "loss (psychology)",
      "psychological aspects"], set()),
    (["english drama (comedy)"], set()),
    (["romance languages"], set()),
    (["ecchi", "mecha", "music", "mahou shoujo"], set()),
])
def test_genre_crosswalk(terms, expected):
    assert shared_genres(terms) == expected


def test_item_text_variants():
    item = make_item(1, "book", "T", [("subject", "magic"), ("subject", "elves")],
                     description="A tale.")
    assert item_text(item, "desc") == "A tale."
    assert item_text(item, "terms") == "A tale. Themes: magic, elves."
    assert item_text(make_item(2, "book", "T", description="A tale."), "terms") == "A tale."


# --------------------------------------------------------------- embeddings
class CountingEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = []

    def embed(self, texts):
        self.calls.append(len(texts))
        return super().embed(texts)


def test_hashing_embedder_is_deterministic_and_topical():
    embedder = HashingEmbedder()
    a, b, c = embedder.embed([
        "a dragon guards the wizard tower with ancient magic",
        "the wizard fights a dragon using magic spells",
        "a detective investigates a murder and collects clues",
    ])
    assert np.allclose(np.linalg.norm([a, b, c], axis=1), 1.0, atol=1e-5)
    assert a @ b > a @ c
    assert np.array_equal(embedder.embed(["dragon magic"]), embedder.embed(["dragon magic"]))


def test_embedding_cache_only_embeds_new_or_changed(tmp_path):
    embedder = CountingEmbedder()
    items = [make_item(n, "book", f"Book {n}", description=f"story about topic {n} " * 4)
             for n in (1, 2, 3)]

    first = build_embeddings(items, embedder, cache_dir=tmp_path)
    assert embedder.calls == [3]

    again = build_embeddings(items, embedder, cache_dir=tmp_path)
    assert embedder.calls == [3]  # nothing re-embedded
    assert np.allclose(first, again)

    items[1] = make_item(2, "book", "Book 2", description="a completely different plot " * 4)
    items.append(make_item(4, "manga", "Manga 4", description="brand new item here " * 4))
    changed = build_embeddings(items, embedder, cache_dir=tmp_path)

    assert embedder.calls == [3, 2]  # the changed one + the new one
    assert np.allclose(changed[0], first[0]) and np.allclose(changed[2], first[2])
    assert not np.allclose(changed[1], first[1])


def test_embedding_cache_is_separate_per_variant(tmp_path):
    embedder = CountingEmbedder()
    items = [make_item(1, "book", "B", [("subject", "magic")])]
    build_embeddings(items, embedder, "desc", cache_dir=tmp_path)
    build_embeddings(items, embedder, "terms", cache_dir=tmp_path)
    assert embedder.calls == [1, 1]


# -------------------------------------------------------------- recommender
def book_and_manga(manga_vectors, **kwargs):
    items = [make_item(1, "book", "The Book")]
    vectors = [angle(0)]
    for n, (title, vector) in enumerate(manga_vectors, start=10):
        items.append(make_item(n, "manga", title, **kwargs))
        vectors.append(vector)
    return Recommender(items, np.array(vectors))


def test_ranks_by_similarity_and_only_returns_requested_medium():
    items = [
        make_item(1, "book", "Query Book"),
        make_item(2, "book", "Other Book"),  # very similar, but a book
        make_item(10, "manga", "Near"),
        make_item(11, "manga", "Far"),
    ]
    rec = Recommender(items, np.array([angle(0), angle(2), angle(10), angle(80)]))

    results = rec.recommend(1, "manga", k=5, weights=DESC_ONLY)

    assert ids(results) == [10, 11]
    assert results[0].similarity > results[1].similarity


def test_excludes_same_title_adaptations_ignoring_punctuation():
    items = [
        make_item(1, "book", "Dune"),
        make_item(10, "manga", "DUNE!"),  # same work in the other medium
        make_item(11, "manga", "Something Else"),
    ]
    rec = Recommender(items, np.array([angle(0), angle(1), angle(30)]))

    assert ids(rec.recommend(1, "manga", weights=DESC_ONLY)) == [11]
    assert normalize_title("DUNE!") == normalize_title("dune")


def test_no_candidates_returns_empty():
    rec = Recommender([make_item(1, "book", "Only Book")], np.array([angle(0)]))
    assert rec.recommend(1, "manga") == []


def test_hubness_penalty_demotes_items_similar_to_everything():
    books = [vec(1, 0, 0), vec(0.8, 0.6, 0), vec(0, 0, 1)]
    hub = vec(0.97, 0.243, 0)      # near the query and near the other books
    niche = vec(0.95, 0, 0.312)    # near the query only
    items = [make_item(n, "book", f"Book {n}") for n in (1, 2, 3)]
    items += [make_item(10, "manga", "Hub"), make_item(11, "manga", "Niche")]
    rec = Recommender(items, np.array(books + [hub, niche]))
    rec.HUB_K = 2

    plain = rec.recommend(1, "manga", weights=Weights(genre=0, pop=0, hub=0, mmr=1))
    corrected = rec.recommend(1, "manga", weights=Weights(genre=0, pop=0, hub=1, mmr=1))

    assert ids(plain) == [10, 11]
    assert ids(corrected) == [11, 10]


def test_mmr_replaces_near_duplicates_with_a_different_result():
    items = [make_item(1, "book", "Query")]
    vectors = [vec(1, 0, 0)]
    for media_id, vector in {
        10: vec(0.72, 0.694, 0),        # c1
        11: vec(0.70, 0.70, 0.14),      # c2: near-duplicate of c1
        12: vec(0.69, 0, 0.7239),       # c3: as relevant, but different
        13: vec(0.1, 0.99, 0),          # distractor
    }.items():
        items.append(make_item(media_id, "manga", f"M{media_id}"))
        vectors.append(vector)
    rec = Recommender(items, np.array(vectors))

    plain = ids(rec.recommend(1, "manga", k=2, weights=Weights(genre=0, pop=0, hub=0, mmr=1)))
    diverse = ids(rec.recommend(1, "manga", k=2, weights=Weights(genre=0, pop=0, hub=0, mmr=0.5)))

    assert set(plain) == {10, 11}
    assert 12 in diverse and len({10, 11} & set(diverse)) == 1


def test_genre_agreement_boosts_matching_genre():
    items = [
        make_item(1, "book", "Whodunit", [("subject", "mystery")]),
        make_item(10, "manga", "Romance Manga", [("genre", "romance")]),
        make_item(11, "manga", "Mystery Manga", [("genre", "mystery")]),
    ]
    rec = Recommender(items, np.array([angle(0), angle(10), angle(10)]))  # tied on text

    results = rec.recommend(1, "manga", weights=Weights(hub=0, pop=0, mmr=1))

    assert ids(results) == [11, 10]
    assert results[0].shared_genres == ("mystery",)
    assert results[1].shared_genres == ()
    assert results[0].genre_agreement > results[1].genre_agreement == 0


def test_rare_genres_count_more_than_common_ones():
    common = [make_item(100 + n, "manga", f"R{n}", [("genre", "romance")]) for n in range(8)]
    items = [
        make_item(1, "book", "Query", [("subject", "romance"), ("subject", "horror")]),
        make_item(10, "manga", "Shares romance", [("genre", "romance")]),
        make_item(11, "manga", "Shares horror", [("genre", "horror")]),
    ] + common
    rec = Recommender(items, np.array([angle(0)] + [angle(10)] * (len(items) - 1)))

    results = rec.recommend(1, "manga", k=2, weights=Weights(hub=0, pop=0, mmr=1))

    assert ids(results)[0] == 11  # horror is rarer than romance


def test_popularity_nudge_breaks_ties_toward_better_known():
    items = [
        make_item(1, "book", "Query"),
        make_item(10, "manga", "Obscure", popularity=5),
        make_item(11, "manga", "Famous", popularity=50000),
    ]
    rec = Recommender(items, np.array([angle(0), angle(10), angle(10)]))

    results = rec.recommend(1, "manga", weights=Weights(genre=0, hub=0, mmr=1))
    assert ids(results) == [11, 10]


def test_no_ecchi_filter_drops_flagged_manga():
    items = [
        make_item(1, "book", "Query"),
        make_item(10, "manga", "Fan Service", [("genre", "ecchi")]),
        make_item(11, "manga", "Clean"),
    ]
    rec = Recommender(items, np.array([angle(0), angle(5), angle(20)]))

    assert ids(rec.recommend(1, "manga", weights=DESC_ONLY)) == [10, 11]
    assert ids(rec.recommend(1, "manga", weights=DESC_ONLY, no_ecchi=True)) == [11]


def test_works_in_both_directions():
    items = [make_item(1, "book", "A Book"), make_item(10, "manga", "A Manga")]
    rec = Recommender(items, np.array([angle(0), angle(20)]))

    assert ids(rec.recommend(10, "book", weights=DESC_ONLY)) == [1]
    assert ids(rec.recommend(1, "manga", weights=DESC_ONLY)) == [10]


def test_find_orders_exact_prefix_substring_and_filters_medium():
    items = [
        make_item(1, "manga", "Death Note"),
        make_item(2, "book", "Death Note: Another Note"),
        make_item(3, "manga", "The Death Note Files"),
        make_item(4, "manga", "Unrelated"),
    ]
    rec = Recommender(items, np.array([angle(n) for n in (0, 10, 20, 30)]))

    assert [i.media_id for i in rec.find("death note")] == [1, 2, 3]
    assert [i.media_id for i in rec.find("DEATH-NOTE", "manga")] == [1, 3]
    assert rec.find("nonexistent") == []
    assert rec.find("   ") == []


def test_items_and_vectors_must_align():
    with pytest.raises(ValueError):
        Recommender([make_item(1, "book", "A")], np.zeros((2, 3)))


# --------------------------------------------------------------------- CLI
def cli_recommender():
    items = [
        make_item(1, "book", "Dune", [("subject", "science fiction")]),
        make_item(10, "manga", "Planetes", [("genre", "sci-fi")]),
        make_item(11, "manga", "Cooking Show", [("genre", "slice of life")]),
    ]
    return Recommender(items, np.array([angle(0), angle(10), angle(70)]))


def test_cli_prints_recommendations(monkeypatch, capsys):
    monkeypatch.setattr(recommend_cli, "build_recommender", lambda *a, **k: cli_recommender())

    assert recommend_cli.main(["dune", "--model", "hashing", "-k", "2"]) == 0
    out = capsys.readouterr().out

    assert "Because you picked: Dune [book]" in out
    assert out.index("Planetes") < out.index("Cooking Show")
    assert "shared genres: sci-fi" in out


def test_cli_title_not_found(monkeypatch, capsys):
    monkeypatch.setattr(recommend_cli, "build_recommender", lambda *a, **k: cli_recommender())

    assert recommend_cli.main(["zzz nothing", "--model", "hashing"]) == 1
    assert "No title matching" in capsys.readouterr().out


def test_cli_weight_overrides():
    args = recommend_cli.parse_args(["x", "--preset", "desc", "--genre", "0.4"])
    weights = recommend_cli.weights_from(args)
    assert weights.genre == 0.4 and weights.hub == 0.0 and weights.mmr == 1.0


# -------------------------------------------------------------- eval sheet
def eval_setup():
    items = [make_item(n, "book", f"Book {n}") for n in (1, 2)]
    items += [make_item(n, "manga", f"Manga {n}") for n in range(10, 18)]
    angles = [0, 90] + [5, 10, 15, 20, 25, 85, 80, 75]
    return Recommender(items, np.array([angle(a) for a in angles]))


def test_make_sheet_pools_variants_without_labels(tmp_path):
    rec = eval_setup()
    variants = {"plain": (rec, DESC_ONLY), "hybrid": (rec, Weights())}

    count = eval_sheet.make_sheet(variants, [1, 2], "manga", 3, tmp_path, random.Random(0))

    with open(tmp_path / "sheet.csv", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    key = json.loads((tmp_path / "key.json").read_text())

    assert count == len(rows) > 0
    assert set(rows[0]) == set(eval_sheet.COLUMNS)  # nothing names the variant
    assert all(r["rating"] == "" for r in rows)
    assert set(key["variants"]) == {"plain", "hybrid"}
    # each seed's rows are exactly the union of both variants' picks, once each
    for seed in (1, 2):
        wanted = set().union(*(key["variants"][v][str(seed)] for v in key["variants"]))
        got = [int(r["candidate_id"]) for r in rows if r["seed_id"] == str(seed)]
        assert sorted(got) == sorted(wanted)


def test_score_sheet_computes_precision_per_variant(tmp_path):
    rec = eval_setup()
    eval_sheet.make_sheet({"v": (rec, DESC_ONLY)}, [1], "manga", 5, tmp_path, random.Random(0))

    # replace the key with known rankings for two variants of seed 1
    key = {"to": "manga", "k": 5, "variants": {
        "good": {"1": [10, 11, 12, 13, 14]},
        "poor": {"1": [15, 16, 17, 10, 11]},
    }}
    (tmp_path / "key.json").write_text(json.dumps(key))

    great = {"10", "11", "12", "13", "14"}  # rated 2; the others rated 0
    with open(tmp_path / "sheet.csv", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    # the poor variant also ranks these, so they need rows to be rated
    rows += [{**rows[0], "candidate_id": str(c), "rating": ""} for c in (15, 16, 17)]
    for row in rows:
        row["rating"] = "2" if row["candidate_id"] in great else "0"
    with open(tmp_path / "sheet.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=eval_sheet.COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    report = eval_sheet.score_sheet(tmp_path / "sheet.csv", tmp_path / "key.json")

    assert report["good"]["p@5"] == 1.0 and report["good"]["avg_rating"] == 2.0
    assert report["poor"]["p@5"] == pytest.approx(2 / 5)  # 10 and 11 are in its top 5
    assert report["poor"]["seeds"] == 1


def test_score_sheet_ignores_unrated_rows(tmp_path):
    rec = eval_setup()
    eval_sheet.make_sheet({"v": (rec, DESC_ONLY)}, [1], "manga", 5, tmp_path, random.Random(0))
    report = eval_sheet.score_sheet(tmp_path / "sheet.csv", tmp_path / "key.json")
    assert report["v"]["p@5"] is None and report["v"]["seeds"] == 0


def test_pick_seeds_from_titles_and_random_well_known(capsys):
    items = [make_item(n, "book", f"Book {n}", popularity=n) for n in range(1, 21)]
    items.append(make_item(99, "manga", "Manga"))
    rec = Recommender(items, np.array([angle(n) for n in range(len(items))]))

    seeds = eval_sheet.pick_seeds(rec, "book", ["book 3", "missing title"], 3, random.Random(1))

    assert seeds[0] == 3 and len(seeds) == 4
    assert all(rec.items[rec.by_id[s]].media_type == "book" for s in seeds)
    assert 'not found' in capsys.readouterr().out


# ------------------------------------------------- FastEmbedder (stubbed library)
def test_fastembedder_wrapper_uses_the_library_api(monkeypatch):
    import sys
    import types

    calls = {}

    class StubTextEmbedding:
        def __init__(self, model_name):
            calls["model_name"] = model_name

        def embed(self, documents, batch_size=256):
            calls["batch_size"] = batch_size
            return iter([np.array([3.0, 4.0]) for _ in documents])  # a generator-like

    monkeypatch.setitem(sys.modules, "fastembed", types.SimpleNamespace(TextEmbedding=StubTextEmbedding))
    from recommend.embedding import FastEmbedder

    embedder = FastEmbedder("BAAI/bge-small-en-v1.5")
    vectors = embedder.embed(["a", "b"])

    assert calls == {"model_name": "BAAI/bge-small-en-v1.5", "batch_size": 32}
    assert embedder.name == "bge-small-en-v1.5"
    assert vectors.shape == (2, 2) and vectors.dtype == np.float32
    assert np.allclose(vectors[0], [0.6, 0.8])  # L2-normalized


def test_fastembedder_explains_missing_dependency(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "fastembed", None)  # makes `import fastembed` fail
    from recommend.embedding import FastEmbedder

    with pytest.raises(RuntimeError, match="pip install fastembed"):
        FastEmbedder()


# ------------------------------------------------- interactive console + typos
def scripted(*answers):
    """Stand-in for input(): replays answers, records prompts, then hits EOF."""
    queue = list(answers)

    def read(prompt=""):
        read.prompts.append(prompt)

        if not queue:
            raise EOFError

        return queue.pop(0)

    read.prompts = []
    return read


def run_session(monkeypatch, capsys, recommender, *answers):
    monkeypatch.setattr(recommend_cli, "build_recommender", lambda *a, **k: recommender)
    read = scripted(*answers)
    code = recommend_cli.main(["--model", "hashing"], read=read)
    return code, capsys.readouterr().out, read


def test_suggest_finds_mistyped_titles_within_a_medium():
    rec = cli_recommender()
    assert [i.title for i in rec.suggest("planets", "manga")] == ["Planetes"]
    assert [i.title for i in rec.suggest("dunee", "book")] == ["Dune"]
    assert rec.suggest("dunee", "manga") == []   # Dune is a book
    assert rec.suggest("zzzzqqq") == []


def test_ask_medium_accepts_aliases_and_reprompts(capsys):
    read = scripted("x", "BOOKS", "m", "", "q")
    assert recommend_cli.ask_medium(read) == "book"
    assert "Please type b" in capsys.readouterr().out
    assert recommend_cli.ask_medium(read) == "manga"
    assert recommend_cli.ask_medium(read) is None   # Enter quits
    assert recommend_cli.ask_medium(read) is None   # q quits


def test_interactive_session_works_in_both_directions(monkeypatch, capsys):
    code, out, read = run_session(
        monkeypatch, capsys, cli_recommender(), "b", "dune", "m", "planetes", "")

    assert code == 0
    assert "Because you picked: Dune [book]" in out
    assert "Top 2 manga:" in out
    assert "Because you picked: Planetes [manga]" in out
    assert "Top 1 books:" in out
    assert out.rstrip().endswith("Bye!")
    assert any("Title of the book" in p for p in read.prompts)


def test_title_is_searched_only_in_the_chosen_medium(monkeypatch, capsys):
    # "dune" is a book, so asking for it as a manga must not find it
    code, out, _ = run_session(monkeypatch, capsys, cli_recommender(), "m", "dune", "", "")

    assert 'No manga matching "dune"' in out
    assert "Because you picked" not in out


def test_typo_gets_a_suggestion_and_the_user_can_retry(monkeypatch, capsys):
    _, out, _ = run_session(
        monkeypatch, capsys, cli_recommender(), "b", "dunee", "dune", "")

    assert 'No book matching "dunee"' in out
    assert "Did you mean: Dune [book]?" in out
    assert "Because you picked: Dune [book]" in out


def ambiguous_recommender():
    items = [
        make_item(1, "book", "Some Book"),
        make_item(10, "manga", "Berserk"),
        make_item(11, "manga", "Berserk of Gluttony"),
        make_item(12, "manga", "Fantasy Quest"),
        make_item(13, "manga", "Fantasy Saga"),
    ]
    return Recommender(items, np.array([angle(n) for n in (0, 5, 10, 15, 20)]))


def test_exact_title_is_chosen_without_asking_which(monkeypatch, capsys):
    _, out, read = run_session(monkeypatch, capsys, ambiguous_recommender(), "m", "berserk", "")

    assert "Because you picked: Berserk [manga]" in out
    assert not any("Which one?" in p for p in read.prompts)


def test_several_matches_ask_which_one(monkeypatch, capsys):
    _, out, read = run_session(
        monkeypatch, capsys, ambiguous_recommender(), "m", "fantasy", "2", "")

    assert any("Which one?" in p for p in read.prompts)
    assert "1. Fantasy Quest [manga]" in out
    assert "Because you picked: Fantasy Saga [manga]" in out


def test_unclear_choice_defaults_to_the_first_match(monkeypatch, capsys):
    _, out, _ = run_session(
        monkeypatch, capsys, ambiguous_recommender(), "m", "fantasy", "zzz", "")

    assert "Because you picked: Fantasy Quest [manga]" in out


def test_empty_title_goes_back_and_eof_exits_cleanly(monkeypatch, capsys):
    code, out, read = run_session(monkeypatch, capsys, cli_recommender(), "b", "")
    # "b", then an empty title (back), then input ends (Ctrl+Z / Ctrl+D)

    assert code == 0 and "Bye!" in out
    assert sum("book or a manga" in p for p in read.prompts) == 2
