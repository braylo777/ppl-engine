"""Word library against the USAS word list: does a religion word get a higher value than other words?

    python3 scripts/words_usas.py USAS.tsv glove.6B.zip           # writes results/words_usas.json
    python3 scripts/words_usas.py USAS.tsv glove.6B.zip --check   # runs again; exit 1 if the saved file differs

BAR, committed before the first run: AUC >= 0.80 on the predicted words AND on the 900 test words = PASS.
Rule: a word is a religion word when the first tag of 1 or more of its USAS rows starts with S9 (religion and the
supernatural). Upper and lower case are the same. Words that USAS does not list are left out.
Control, no bar: for each religion word, the 5 other words with the nearest frequency rank, each used once.
The rank is the line number in GloVe 6B, which lists words from most to least frequent.

Limits: USAS holds topic categories set by experts, not human ratings of the 0-0.75 scale. A high AUC shows that
the values find the religion topic. It does not show that a value is right. The library stays UNTESTED.

USAS.tsv = English/semantic_lexicon_en.tsv, github.com/UCREL/Multilingual-USAS at d2b639e, licence CC BY-NC-SA 4.0.
It is not in this repository: only totals are published. Standard library only.
"""

import csv
import hashlib
import json
import random
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_belief_weights import ROOT, SEED, auc  # noqa: E402

OUT = ROOT / "results" / "words_usas.json"
USAS_SHA256 = "2cbb4fbb7c1f2893c1b50153b1a1115ae8931b8811ee68ee7584557112deec99"
BAR = 0.80
NEAREST = 5
RESAMPLES = 2000
S9 = re.compile(r"S9(?![0-9.])")


def religion(tsv):
    """{lower-case word: True if the first tag of 1 or more of its rows starts with S9}"""
    out = {}
    for line in tsv.splitlines()[1:]:
        lemma, _, tags = line.split("\t")
        out[lemma.lower()] = out.get(lemma.lower(), False) or bool(S9.match(tags))
    return out


def ranks(path, want):
    """{word: line number in GloVe}"""
    out = {}
    with zipfile.ZipFile(path) as z, z.open("glove.6B.300d.txt") as f:
        for n, line in enumerate(f, 1):
            w = line.split(b" ", 1)[0].decode("utf-8")
            if w in want:
                out[w] = n
    return out


def matched(rows, rank, k=NEAREST):
    """The religion words, and for each the k free other words with the nearest rank. Order: rank, then word."""
    rows = sorted((r for r in rows if r[0] in rank), key=lambda r: (rank[r[0]], r[0]))
    faith, free = [r for r in rows if r[1]], [r for r in rows if not r[1]]
    out = list(faith)
    for r in faith:
        near = sorted(free, key=lambda o: (abs(rank[o[0]] - rank[r[0]]), o[0]))[:k]
        out += near
        free = [o for o in free if o not in near]
    return out


def score(rows):
    pos, neg = [v for _, y, v in rows if y], [v for _, y, v in rows if not y]
    rng = random.Random(SEED)
    boots = sorted(
        auc(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg)))
        for _ in range(RESAMPLES)
    )
    ends = [
        round(boots[int(RESAMPLES * 0.025)], 4),
        round(boots[int(RESAMPLES * 0.975) - 1], 4),
    ]
    return {
        "words": len(rows),
        "religion_words": len(pos),
        "auc": round(auc(pos, neg), 4),
        "interval_95": ends,
    }


def verdict(sets):
    return (
        "PASS"
        if all(sets[k]["auc"] >= BAR for k in ("predicted", "test_900"))
        else "FAIL"
    )


def build(usas, glove):
    raw = Path(usas).read_bytes()
    if hashlib.sha256(raw).hexdigest() != USAS_SHA256:
        raise SystemExit("this is not the pinned USAS file")
    tag = religion(raw.decode("utf-8"))

    def rows(name, column, keep=lambda r: True):
        with open(ROOT / "words" / "data" / name, newline="", encoding="utf-8") as f:
            return [
                (r["word"], tag[r["word"]], float(r[column]))
                for r in csv.DictReader(f)
                if r["word"] in tag and keep(r)
            ]

    sets = {
        "predicted": rows("words.csv", "source", lambda r: r["from"] == "predicted"),
        "test_900": rows("test-900.csv", "value"),
    }
    rank = ranks(glove, {w for part in sets.values() for w, _, _ in part})
    out = {k: score(v) for k, v in sets.items()}
    control = {k: score(matched(v, rank)) for k, v in sets.items()}
    return {
        "source": "USAS English lexicon, github.com/UCREL/Multilingual-USAS at d2b639e, CC BY-NC-SA 4.0; totals only",
        "sha256": USAS_SHA256,
        "rule": "religion word = the first tag of 1 or more USAS rows of the word starts with S9",
        "bar": {"auc": BAR, "on": ["predicted", "test_900"]},
        "interval": "2.5% and 97.5% of 2,000 resamples, random.Random(777), the 2 groups drawn separately",
        "sets": out,
        "same_frequency_control": control,
        "limit": "expert topic categories, not human ratings; the word library stays UNTESTED",
        "result": verdict(out),
    }


def main(argv):
    paths = [a for a in argv if a != "--check"]
    if len(paths) != 2:
        print(
            "use: python3 scripts/words_usas.py USAS.tsv glove.6B.zip [--check]",
            file=sys.stderr,
        )
        return 2
    data = build(*paths)
    for part in ("sets", "same_frequency_control"):
        for k, v in data[part].items():
            print(part, k, v)
    print(f"bar AUC {BAR}: {data['result']}")
    if "--check" in argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == data
        print(f"saved file matches a fresh run: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
