"""PPL-3.0: build the Belief/Fear word weights and the KJV counts.

Scale: 0 = Fear = FALSE, 1 = Belief = TRUE.
Anchor: the King James Version (Project Gutenberg eBook #10, public domain), data/kjv.txt.

    python3 scripts/build_belief_weights.py            # writes data/belief_weights.json
    python3 scripts/build_belief_weights.py --eval     # held-out AUC, anchor words masked; exit 1 if < 0.80
    python3 scripts/build_belief_weights.py --fixture  # 500 verses + Python scores as JSON (JS parity test)

The score measures closeness to Scripture's own belief and fear passages. It is not a fact check.
Standard library only. Every choice that is ours (not Scripture's) is listed in RULES below.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KJV = ROOT / "data" / "kjv.txt"
OUT = ROOT / "data" / "belief_weights.json"
sys.path.insert(0, str(ROOT))

from ppl.belief import ANCHOR_RE, features, raw_words  # noqa: E402

SOURCE = "https://www.gutenberg.org/cache/epub/10/pg10.txt"
SEED = 777
MIN_COUNT = 5  # a word needs 5 uses in the labelled training verses to get a weight
AUC_BAR = 0.80

RULES = {
    "belief_verses": "believ*, belief, faith* (not faithless), trust*, hope*, 'fear not', 'be not afraid', 'not be afraid'",
    "fear_verses": "fear*, afraid, doubt*, dread*, terror*, dismay*",
    "fear_of_the_lord": "'fear of the LORD', 'fear God', 'feareth the LORD' count as Belief (1): reverence, not dread",
    "mixed_verses": "a verse with both a Belief word and a Fear word is left out of both sets",
    "split": "test = verses where sha256('777:<index>') mod 5 == 0 (20%); weights use the other 80% only",
    "weight": "ln((belief_count+1)/(belief_total+V)) - ln((fear_count+1)/(fear_total+V)), words with >= 5 uses",
    "score": "sigmoid(mean weight of the known words); no known word = 0.5",
}

BELIEF_RE = re.compile(
    r"\b(?:believ\w*|belief|faith(?!less)\w*|trust\w*|hope\w*)\b", re.I
)
FEAR_RE = re.compile(
    r"\b(?:fear\w*|afraid|doubt\w*|dread\w*|terror\w*|dismay\w*)\b", re.I
)
VERSE_RE = re.compile(r"(\d+):(\d+)\s")


def verses():
    """All verses of the KJV as (book 1..66, chapter, verse, text)."""
    raw = KJV.read_text(encoding="utf-8").replace("\r\n", "\n")
    body = raw[raw.index("*** START OF") : raw.index("*** END OF")]
    out, book, prev = [], 0, None
    marks = list(VERSE_RE.finditer(body))
    for i, m in enumerate(marks):
        c, v = int(m.group(1)), int(m.group(2))
        if (c, v) == (1, 1) and prev != (1, 1):
            book += 1
        prev = (c, v)
        end = marks[i + 1].start() if i + 1 < len(marks) else len(body)
        # 3 newlines end a book (its title follows); 2 newlines are a paragraph break inside a verse
        text = body[m.end() : end].split("\n\n\n")[0]
        out.append((book, c, v, " ".join(text.split())))
    return out


def label(text):
    """1 = Belief verse, 0 = Fear verse, None = neither or mixed."""
    feats = set(features(text))
    belief = bool(BELIEF_RE.search(text)) or "fearnot" in feats or "fearlord" in feats
    # the phrases above are not fear: test for Fear words on the merged tokens
    fear = any(FEAR_RE.fullmatch(t) for t in feats - {"fearnot", "fearlord"})
    if belief and not fear:
        return 1
    if fear and not belief:
        return 0
    return None


def is_test(i, seed=SEED):
    return int(hashlib.sha256(f"{seed}:{i}".encode()).hexdigest(), 16) % 5 == 0


def mean_weight(tokens, w):
    known = [w[t] for t in tokens if t in w]
    return sum(known) / len(known) if known else 0.0


def auc(pos, neg):
    """Mann-Whitney AUC with ties counted as 1/2."""
    ranked = sorted([(s, 1) for s in pos] + [(s, 0) for s in neg])
    rank_sum, i, n = 0.0, 0, len(ranked)
    while i < n:
        j = i
        while j < n and ranked[j][0] == ranked[i][0]:
            j += 1
        avg = (i + 1 + j) / 2  # average rank of the tie group, ranks start at 1
        rank_sum += avg * sum(lab for _, lab in ranked[i:j])
        i = j
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def fit(vs, labelled, seed, held_out=None):
    """Weights from the 80% train verses of one split, and the masked scores of its 20% test verses.

    held_out(i) replaces the split rule when it is given (scripts/belief_controls.py)."""
    if held_out is None:
        def held_out(i):
            return is_test(i, seed)

    train = [(i, y) for i, y in labelled if y is not None and not held_out(i)]
    test = [(i, y) for i, y in labelled if y is not None and held_out(i)]
    cb, cf = {}, {}
    for i, y in train:
        for t in features(vs[i][3]):
            d = cb if y else cf
            d[t] = d.get(t, 0) + 1
    vocab = sorted(t for t in set(cb) | set(cf) if cb.get(t, 0) + cf.get(t, 0) >= MIN_COUNT)
    nb, nf, V = sum(cb.values()), sum(cf.values()), len(set(cb) | set(cf))
    w = {
        t: round(math.log((cb.get(t, 0) + 1) / (nb + V)) - math.log((cf.get(t, 0) + 1) / (nf + V)), 6)
        for t in vocab
    }

    def masked(i):
        return [t for t in features(vs[i][3]) if not ANCHOR_RE.fullmatch(t)]

    pos = [mean_weight(masked(i), w) for i, y in test if y == 1]
    neg = [mean_weight(masked(i), w) for i, y in test if y == 0]
    return w, pos, neg, len(train)


def build():
    vs = verses()
    labelled = [(i, label(t)) for i, (_, _, _, t) in enumerate(vs)]
    w, pos, neg, n_train = fit(vs, labelled, SEED)
    # the same test on 20 other splits: one split can be lucky
    others = []
    for seed in range(1, 21):
        _, p, n, _ = fit(vs, labelled, seed)
        others.append(auc(p, n))
    mean = sum(others) / len(others)
    sd = math.sqrt(sum((a - mean) ** 2 for a in others) / (len(others) - 1))

    words = [t for _, _, _, text in vs for t in raw_words(text)]
    uniq = set(words)
    by_len = {}
    for t in uniq:
        by_len[len(t)] = by_len.get(len(t), 0) + 1
    counts = {
        "unique_words": len(uniq),
        "total_words": len(words),
        "total_letters": sum(len(t) for t in words),
        "unique_words_by_length": {
            str(n): {"words": k, "possible": 26**n, "share": k / 26**n}
            for n, k in sorted(by_len.items())
        },
    }
    return {
        "version": "PPL-3.0",
        "scale": {"0": "Fear = FALSE", "1": "Belief = TRUE"},
        "source": SOURCE,
        "rules": RULES,
        "verses": len(vs),
        "books": vs[-1][0],
        "belief_verses": sum(1 for _, y in labelled if y == 1),
        "fear_verses": sum(1 for _, y in labelled if y == 0),
        "train_verses": n_train,
        "test_verses": {"belief": len(pos), "fear": len(neg)},
        "auc_masked": round(auc(pos, neg), 4),
        "auc_20_splits": {"mean": round(mean, 4), "sd": round(sd, 4), "min": round(min(others), 4), "max": round(max(others), 4)},
        "counts": counts,
        "weights": w,
    }


def main():
    if "--fixture" in sys.argv:
        from ppl.belief import belief_score

        vs = verses()
        step = len(vs) // 500
        rows = [dict(belief_score(vs[i * step][3]), text=vs[i * step][3]) for i in range(500)]
        json.dump(rows, sys.stdout)
        return 0
    data = build()
    if "--eval" in sys.argv:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        same = saved["weights"] == data["weights"]
        print(
            f"AUC (held-out 20%, anchor words masked) = {data['auc_masked']:.4f}  bar {AUC_BAR}"
        )
        print(f"20 other splits: {data['auc_20_splits']}")
        print(
            f"test verses: belief {data['test_verses']['belief']}, fear {data['test_verses']['fear']}"
        )
        print(f"saved weights match a fresh build: {same}")
        return 0 if data["auc_masked"] >= AUC_BAR and same else 1
    OUT.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    c = data["counts"]
    print(
        f"verses {data['verses']:,} · books {data['books']} · belief {data['belief_verses']:,} · fear {data['fear_verses']:,}"
    )
    print(
        f"unique words {c['unique_words']:,} · total words {c['total_words']:,} · total letters {c['total_letters']:,}"
    )
    print(f"weights {len(data['weights']):,} · AUC masked {data['auc_masked']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
