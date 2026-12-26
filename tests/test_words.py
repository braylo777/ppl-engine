"""Checks of the word library in words/. `python3 tests/test_words.py` prints the controls."""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "words"
sys.path.insert(0, str(ROOT.parent / "scripts"))
from build_belief_weights import auc  # noqa: E402

RESAMPLES = 2000


def rows(name):
    with open(ROOT / "data" / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_library_is_whole_and_in_range():
    words = rows("words.csv")
    assert len(words) == len({r["word"] for r in words}) == 68847
    assert all(0 <= float(r["low"]) <= float(r["source"]) <= float(r["high"]) <= 0.75 for r in words)
    assert sum(r["from"] == "labeled" for r in words) == 4500


def test_labeled_words_keep_the_mean_of_the_2_readings():
    by = {r["word"]: float(r["source"]) for r in rows("words.csv")}
    labels = rows("labels-4500.csv")
    assert len(labels) == 4500
    assert all(abs(by[r["word"]] - (float(r["reader_a"]) + float(r["reader_b"])) / 2) < 1e-4 for r in labels)


def test_numbers_in_the_readme():
    test = rows("test-900.csv")
    y, v = [float(r["label"]) for r in test], [float(r["value"]) for r in test]
    err = [abs(a - b) for a, b in zip(y, v)]
    strong = [e for e, a in zip(err, y) if a >= 0.5]
    zero = [b for a, b in zip(y, v) if a == 0]
    pairs = [(b > z) + (b == z) / 2 for a, b in zip(y, v) if a > 0 for z in zero]
    assert len(test) == 900
    assert round(sum(err) / 900, 3) == 0.076
    assert round(sum(strong) / len(strong), 3) == 0.172
    assert round(sum(pairs) / len(pairs), 3) == 0.915


def faith_auc(pairs):
    return auc([v for y, v in pairs if y > 0], [v for y, v in pairs if y == 0])


def ranks(xs):
    """Ranks from 1; equal values share the mean rank."""
    at = {}
    for i, x in enumerate(sorted(xs), 1):
        at.setdefault(x, []).append(i)
    return [sum(at[x]) / len(at[x]) for x in xs]


def spearman(pairs):
    a, b = (ranks(xs) for xs in zip(*pairs))
    m = (len(a) + 1) / 2
    cov = sum((x - m) * (z - m) for x, z in zip(a, b))
    return cov / (sum((x - m) ** 2 for x in a) * sum((z - m) ** 2 for z in b)) ** 0.5


def interval(stat, pairs):
    """95% bootstrap interval: 2,000 resamples of the words, seed 777."""
    rng = random.Random(777)
    got = sorted(stat(rng.choices(pairs, k=len(pairs))) for _ in range(RESAMPLES))
    return got[int(RESAMPLES * 0.025)], got[int(RESAMPLES * 0.975) - 1]


def controls():
    cell = {r["word"]: r["cell"] for r in rows("labels-4500.csv")}
    test = [(cell[r["word"]], float(r["label"]), float(r["value"])) for r in rows("test-900.csv")]
    pairs = [(y, v) for _, y, v in test]
    strong = [y for y, _ in pairs if y >= 0.5]
    out = {
        "zero_error": sum(y for y, _ in pairs) / len(pairs),
        "model_error": sum(abs(y - v) for y, v in pairs) / len(pairs),
        "zero_error_strong": sum(strong) / len(strong),
        "auc_interval": interval(faith_auc, pairs),
        "spearman": spearman([p for p in pairs if p[0] > 0]),
        "spearman_interval": interval(spearman, [p for p in pairs if p[0] > 0]),
    }
    for c in ("NEAR", "COMMON"):
        part = [(y, v) for k, y, v in test if k == c]
        out[c] = {"auc": faith_auc(part), "words": len(part), "faith": sum(y > 0 for y, _ in part)}
    return out


def test_controls_match_the_published_numbers():
    c = controls()
    print(c)
    assert round(c["zero_error"], 4) == 0.0746 and round(c["model_error"], 4) == 0.0756
    assert round(c["zero_error_strong"], 3) == 0.518
    assert round(c["spearman"], 3) == 0.519
    shown = ["0.0746", "0.0756", "0.518"]
    for k in ("auc_interval", "spearman_interval"):
        shown.append("%.3f to %.3f" % c[k])
    for k in ("NEAR", "COMMON"):
        shown.append("%.3f" % c[k]["auc"])
    assert (c["NEAR"]["words"], c["NEAR"]["faith"]) == (600, 140)
    assert (c["COMMON"]["words"], c["COMMON"]["faith"]) == (200, 7)
    for name in ("README.md", "page.html"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert [n for n in shown if n not in text] == []


def test_page_has_the_warning_and_the_tested_numbers():
    page = (ROOT / "page.html").read_text(encoding="utf-8")
    assert "Untested by people" in page and "No person has checked these values yet." in page
    assert all(n in page for n in ("68,847", "4,500", "0.872", "0.915", "0.519", "0.076", "0.172"))
    assert page.count(">Failed<") == 3


if __name__ == "__main__":
    for name, value in controls().items():
        print(name, value)
