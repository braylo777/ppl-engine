"""The USAS check of the word library: the rule on a made-up word list, and the locked bar."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import words_usas as u  # noqa: E402

FAKE = "\r\n".join(
    [
        "lemma\tpos\tsemantic_tags",
        "Prayer\tNOUN\tS9 Q2.2",
        "chair\tNOUN\tH5 S9",
        "mass\tNOUN\tN3.5",
        "Mass\tPROPN\tS9/S2mf",
        "x\tNOUN\tS9.1",
        "",
    ]
)


def test_a_religion_word_has_s9_as_its_first_tag_in_1_or_more_rows():
    assert u.religion(FAKE) == {
        "prayer": True,
        "chair": False,
        "mass": True,
        "x": False,
    }


def test_the_control_takes_the_nearest_free_words_by_frequency_rank():
    rows = [("a", 1, 0.9), ("b", 0, 0.1), ("c", 0, 0.2), ("d", 0, 0.3), ("e", 0, 0.4)]
    rank = {"a": 100, "b": 99, "c": 5000, "d": 103, "e": 90}
    assert sorted(w for w, _, _ in u.matched(rows, rank, 2)) == ["a", "b", "d"]


def test_the_bar_is_locked():
    assert u.BAR == 0.80
    assert u.verdict({"predicted": {"auc": 0.8}, "test_900": {"auc": 0.8}}) == "PASS"
    assert u.verdict({"predicted": {"auc": 0.9}, "test_900": {"auc": 0.7999}}) == "FAIL"


def test_the_readme_gives_the_saved_totals():
    saved = json.loads(u.OUT.read_text(encoding="utf-8"))
    text = (ROOT / "words" / "README.md").read_text(encoding="utf-8")
    assert saved["result"] == u.verdict(saved["sets"]) == "PASS" and "UNTESTED" in text
    for part in ("sets", "same_frequency_control"):
        for v in saved[part].values():
            lo, hi = v["interval_95"]
            row = f"| {v['words']:,} | {v['religion_words']} | {v['auc']:.3f} | {lo:.3f} to {hi:.3f} |"
            assert row in text, row
