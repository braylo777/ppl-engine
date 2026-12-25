"""Word model: kernel ridge on GloVe 300d. Refits on data/labels-4500.csv and compares with data/test-900.csv.

Usage: python3 model.py PATH/glove.6B.zip
"""
import csv
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FORMS = re.compile("worship|hallelu|allelu|doctrin|longing")  # forms of 4 test words, kept out of training
SHARE, G = 0.5, 0.5  # picked by 5-fold test on the train words


def rows(name):
    with open(HERE / "data" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fit(x, y, s=SHARE, g=G):
    """Returns a function: vectors -> values 0-0.75. Faith words hold share s of the weight."""
    mu = x.mean(0)

    def unit(v):
        return (v - mu) / np.linalg.norm(v - mu, axis=1, keepdims=True)

    z, pos = unit(x), y > 0
    w = np.where(pos, s / (1 - s) * (~pos).sum() / pos.sum(), 1.0)

    def k(a):
        return np.exp(-g * (2 - 2 * unit(a) @ z.T))

    c = np.linalg.solve(k(x) + np.diag(0.5 / w), y)
    return lambda v: np.clip(k(v) @ c, 0, 0.75)


def vectors(path, want):
    out = {}
    with zipfile.ZipFile(path) as z, z.open("glove.6B.300d.txt") as f:
        for line in f:
            w, rest = line.decode("utf-8").split(" ", 1)
            if w in want:
                out[w] = np.array(rest.split(), dtype=float)
    return out


def main(path):
    test = {r["word"]: r for r in rows("test-900.csv")}
    label = {r["word"]: (float(r["reader_a"]) + float(r["reader_b"])) / 2 for r in rows("labels-4500.csv")}
    vec = vectors(path, set(label))
    train = [w for w in label if w not in test and w in vec and not FORMS.match(w)]
    f = fit(np.array([vec[w] for w in train]), np.array([label[w] for w in train]))
    got = f(np.array([vec[w] for w in test]))
    y, saved = (np.array([float(r[k]) for r in test.values()]) for k in ("label", "value"))
    print("train", len(train), "test", len(test))
    print("largest difference from data/test-900.csv: %.5f" % np.abs(got - saved).max())
    print("mean error: all %.3f, labels 0.50 and more %.3f" % (np.abs(got - y).mean(), np.abs(got - y)[y >= 0.5].mean()))


if __name__ == "__main__":
    main(sys.argv[1])
