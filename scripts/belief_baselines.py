"""3 trained baselines for the PPL-3.0 held-out AUC, on the same 20 splits as scripts/belief_controls.py.

    python3 scripts/belief_baselines.py           # writes results/belief_baselines.json
    python3 scripts/belief_baselines.py --check   # runs again; exit 1 if an AUC moves by more than 0.005

This file needs scikit-learn. Its result can change a little with the version, so it is not in
results/belief_controls.json. The anchor words are removed from the training and the test verses.
"""

import json
import sys
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))
from belief_controls import SPLIT_SEEDS, masked, spread  # noqa: E402
from build_belief_weights import ROOT, auc, fit, is_test, label, verses  # noqa: E402

OUT = ROOT / "results" / "belief_baselines.json"
TOLERANCE = 0.005
WORDS = dict(token_pattern=r"\S+", min_df=2)


def models():
    return {
        "word_pairs": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, **WORDS), LogisticRegression(C=3, max_iter=500)
        ),
        "naive_bayes": make_pipeline(CountVectorizer(binary=True, **WORDS), MultinomialNB()),
        "words": make_pipeline(CountVectorizer(binary=True, **WORDS), LogisticRegression(C=0.3, max_iter=500)),
    }


def build():
    vs = verses()
    labelled = [(i, label(t)) for i, (_, _, _, t) in enumerate(vs)]
    rows = [(i, y, " ".join(masked(vs[i][3]))) for i, y in labelled if y is not None]
    aucs, wins = {k: [] for k in models()}, dict.fromkeys(models(), 0)
    for seed in SPLIT_SEEDS:
        train = [r for r in rows if not is_test(r[0], seed)]
        test = [r for r in rows if is_test(r[0], seed)]
        _, pos, neg, _ = fit(vs, labelled, seed)
        ppl = auc(pos, neg)
        for name, model in models().items():
            model.fit([t for _, _, t in train], [y for _, y, _ in train])
            p = [float(x) for x in model.predict_proba([t for _, _, t in test])[:, 1]]
            a = auc([s for s, r in zip(p, test) if r[1] == 1], [s for s, r in zip(p, test) if r[1] == 0])
            aucs[name].append(a)
            wins[name] += a > ppl
    return {
        "scikit_learn": sklearn.__version__,
        "rules": {
            "splits": "test = verses where sha256('<seed>:<index>') mod 5 == 0, seeds 1-20",
            "text": "anchor words removed from training and test verses; words and pairs with >= 2 verses",
            "word_pairs": "logistic regression, C = 3, on TF-IDF of words and word pairs",
            "naive_bayes": "multinomial Naive Bayes on word presence",
            "words": "logistic regression, C = 0.3, on word presence",
        },
        "auc_20_splits": {k: dict(spread(v), splits_above_ppl=wins[k]) for k, v in aucs.items()},
    }


def main():
    data = build()
    print("scikit-learn", data["scikit_learn"])
    for k, v in data["auc_20_splits"].items():
        print(k, v)
    if "--check" in sys.argv:
        saved = json.loads(OUT.read_text(encoding="utf-8"))["auc_20_splits"] if OUT.exists() else {}
        same = saved.keys() == data["auc_20_splits"].keys() and all(
            abs(saved[k][x] - v[x]) <= TOLERANCE for k, v in data["auc_20_splits"].items() for x in ("mean", "sd", "min", "max")
        )
        print(f"saved AUCs match a fresh run within {TOLERANCE}: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
