"""Controls for the PPL-3.0 held-out AUC: how much comes from the Testament, the book or the length of a verse?

    python3 scripts/belief_controls.py           # writes results/belief_controls.json
    python3 scripts/belief_controls.py --check   # runs again; exit 1 if the saved file differs

Labels, features, weights and AUC come from scripts/build_belief_weights.py. Anchor words are masked in
every test verse. The trained baselines are in scripts/belief_baselines.py (they need scikit-learn). Old Testament = books 1-39, New Testament = books 40-66. Standard library only.
"""

import hashlib
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_belief_weights import ROOT, SEED, auc, fit, is_test, label, mean_weight, verses  # noqa: E402
from ppl.belief import ANCHOR_RE, features  # noqa: E402

OUT = ROOT / "results" / "belief_controls.json"
FIRST_NT_BOOK = 40
BOOK_SEEDS = range(1, 11)
TEST_BOOKS = 13  # 20% of 66
RESAMPLES = 2000
SPLIT_SEEDS = range(1, 21)  # the 20 other splits of build_belief_weights.py
FOLDS = 5


def masked(text):
    """The tokens of a verse without the anchor words."""
    return [t for t in features(text) if not ANCHOR_RE.fullmatch(t)]


def cross_fit(vs, labelled):
    """{verse index: mean weight}. The weights for a verse come from the 4 folds that do not hold it."""
    q = {}
    for k in range(FOLDS):
        def held(i):
            return int(hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest(), 16) % FOLDS == k

        w = fit(vs, labelled, SEED, held)[0]
        q.update((i, mean_weight(masked(vs[i][3]), w)) for i, y in labelled if y is not None and held(i))
    return q


def spread(a):
    mean = sum(a) / len(a)
    sd = math.sqrt(sum((x - mean) ** 2 for x in a) / (len(a) - 1))
    return {"mean": round(mean, 4), "sd": round(sd, 4), "min": round(min(a), 4), "max": round(max(a), 4)}


def hits(pos, neg):
    """Shares at the line score = 0.5 (mean weight = 0). A score of 0.5 counts as Belief."""
    return {
        "belief_verses_at_or_above_half": round(sum(s >= 0 for s in pos) / len(pos), 4),
        "fear_verses_below_half": round(sum(s < 0 for s in neg) / len(neg), 4),
    }


def build():
    vs = verses()
    labelled = [(i, label(t)) for i, (_, _, _, t) in enumerate(vs)]

    def new(i):
        return vs[i][0] >= FIRST_NT_BOOK

    def testament_auc(rows):
        """The score of a verse is 1 in the New Testament and 0 in the Old. No words are read."""
        return auc([new(i) for i, y in rows if y == 1], [new(i) for i, y in rows if y == 0])

    test = [(i, y) for i, y in labelled if y is not None and is_test(i)]
    pos_id, neg_id = [i for i, y in test if y == 1], [i for i, y in test if y == 0]
    _, pos, neg, _ = fit(vs, labelled, SEED)

    def inside(testament):
        p = [s for s, i in zip(pos, pos_id) if new(i) == testament]
        n = [s for s, i in zip(neg, neg_id) if new(i) == testament]
        return {"auc": round(auc(p, n), 4), "belief": len(p), "fear": len(n)}

    def held(held_out):
        _, p, n, _ = fit(vs, labelled, SEED, held_out)
        return {"auc": round(auc(p, n), 4), "belief": len(p), "fear": len(n)}

    def summary(splits):
        a = [s["auc"] for s in splits]
        return {"mean": round(sum(a) / len(a), 4), "min": min(a), "max": max(a), "splits": splits}

    drawn = []
    for seed in BOOK_SEEDS:
        books = set(random.Random(seed).sample(range(1, 67), TEST_BOOKS))
        drawn.append(dict(held(lambda i: vs[i][0] in books), seed=seed, test_books=sorted(books)))
    hashed = [dict(held(lambda i: is_test(vs[i][0], seed)), seed=seed) for seed in BOOK_SEEDS]

    def simple_baselines():
        """2 scores that read no words, on the 20 splits: the book of the verse, and its length."""
        rows = [(i, y) for i, y in labelled if y is not None]
        out = {"ppl": [], "book": [], "length": []}
        for seed in SPLIT_SEEDS:
            _, p, n, _ = fit(vs, labelled, seed)
            train, held_rows = [r for r in rows if not is_test(r[0], seed)], [r for r in rows if is_test(r[0], seed)]
            share = sum(y for _, y in train) / len(train)
            in_book = {}
            for i, y in train:
                in_book.setdefault(vs[i][0], []).append(y)

            def book(i):
                ys = in_book.get(vs[i][0], [])
                return (sum(ys) + 2 * share) / (len(ys) + 2)

            def length(i):
                return -len(masked(vs[i][3]))

            out["ppl"].append(auc(p, n))
            for name, f in (("book", book), ("length", length)):
                out[name].append(auc([f(i) for i, y in held_rows if y == 1], [f(i) for i, y in held_rows if y == 0]))
        return {k: spread(v) for k, v in out.items()}

    q = cross_fit(vs, labelled)
    q_pos, q_neg = [q[i] for i, y in labelled if y == 1], [q[i] for i, y in labelled if y == 0]
    rng, boots = random.Random(SEED), []
    for _ in range(RESAMPLES):
        boots.append(auc(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg))))
    boots.sort()
    return {
        "rules": {
            "testaments": "Old = books 1-39, New = books 40-66",
            "split_777": "test = verses where sha256('777:<index>') mod 5 == 0",
            "whole_book_splits": "test = 13 books, random.Random(seed).sample(range(1, 67), 13), seeds 1-10",
            "whole_book_splits_hash_rule": "test = books where sha256('<seed>:<book>') mod 5 == 0, seeds 1-10",
            "interval": "2.5% and 97.5% of 2,000 resamples, random.Random(777), Belief and Fear verses drawn separately",
            "baselines_20_splits": "test = verses where sha256('<seed>:<index>') mod 5 == 0, seeds 1-20",
            "book": "share of Belief in the training verses of the same book, plus 2 verses at the overall share",
            "length": "minus the number of words, anchor words removed: a short verse scores as Belief",
            "score_half": "5-fold cross-fit, fold = sha256('777:<index>') mod 5, all labelled verses, folds pooled",
        },
        "split_777": {
            "auc": round(auc(pos, neg), 4),
            "interval_95": [round(boots[int(RESAMPLES * 0.025)], 4), round(boots[int(RESAMPLES * 0.975) - 1], 4)],
            "new_testament_yes_no_auc": round(testament_auc(test), 4),
            "inside_old_testament": inside(False),
            "inside_new_testament": inside(True),
        },
        "new_testament_yes_no_auc_all_labelled_verses": round(
            testament_auc([(i, y) for i, y in labelled if y is not None]), 4
        ),
        "train_old_test_new": held(new),
        "train_new_test_old": held(lambda i: not new(i)),
        "whole_book_splits": summary(drawn),
        "whole_book_splits_hash_rule": summary(hashed),
        "baselines_20_splits": simple_baselines(),
        "score_half": dict(hits(q_pos, q_neg), belief=len(q_pos), fear=len(q_neg)),
    }


def main():
    data = build()
    s = data["split_777"]
    print(f"split 777: AUC {s['auc']} interval {s['interval_95']}")
    print(f"New Testament yes/no: {s['new_testament_yes_no_auc']} on split 777, "
          f"{data['new_testament_yes_no_auc_all_labelled_verses']} on all labelled verses")
    for k in ("inside_old_testament", "inside_new_testament"):
        print(k, s[k])
    for k in ("train_old_test_new", "train_new_test_old"):
        print(k, data[k])
    for k in ("whole_book_splits", "whole_book_splits_hash_rule"):
        print(k, {x: data[k][x] for x in ("mean", "min", "max")})
    for k, v in data["baselines_20_splits"].items():
        print("20 splits", k, v)
    print("at score 0.5:", data["score_half"])
    if "--check" in sys.argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == data
        print(f"saved file matches a fresh run: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
