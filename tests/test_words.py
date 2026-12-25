"""Checks of the word library in words/."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "words"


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


def test_page_shows_the_same_values_and_the_warning():
    page = (ROOT / "site" / "index.html").read_text(encoding="utf-8")
    assert "Untested" in page and "No person has checked these values yet." in page
    data = page.split('id="d">\n')[1].split("\n</script>")[0].split("\n")
    assert [d.split("\t")[:2] for d in data] == [[r["word"], r["source"]] for r in rows("words.csv")]
