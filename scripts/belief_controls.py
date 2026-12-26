"""Controls for the PPL-3.0 held-out AUC: how much comes from the Testament or the book of a verse?

    python3 scripts/belief_controls.py           # writes results/belief_controls.json
    python3 scripts/belief_controls.py --check   # runs again; exit 1 if the saved file differs

Labels, features, weights and AUC come from scripts/build_belief_weights.py. Anchor words are masked in
every test verse. Old Testament = books 1-39, New Testament = books 40-66. Standard library only.
"""

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_belief_weights import ROOT, SEED, auc, fit, is_test, label, verses  # noqa: E402

OUT = ROOT / "results" / "belief_controls.json"
FIRST_NT_BOOK = 40
BOOK_SEEDS = range(1, 11)
TEST_BOOKS = 13  # 20% of 66
RESAMPLES = 2000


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
    if "--check" in sys.argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == data
        print(f"saved file matches a fresh run: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
