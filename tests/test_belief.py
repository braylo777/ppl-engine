"""PPL-3.0 Belief score: 0 = Fear = FALSE, 1 = Belief = TRUE. Weights come from the KJV."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppl.belief import WEIGHTS_PATH, belief_score, features  # noqa: E402

DATA = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))


def test_score_stays_between_0_and_1():
    for text in [
        "Fear not",
        "terror dread dismay afraid",
        "faith hope trust believe",
        "x" * 500,
    ]:
        assert 0.0 <= belief_score(text)["score"] <= 1.0


def test_no_known_word_is_half():
    for text in ["", "zzzz qqqq", "12345 !!!"]:
        r = belief_score(text)
        assert r["score"] == 0.5 and r["known"] == 0


def test_belief_text_is_above_half():
    assert belief_score("Fear not: believe only")["score"] > 0.5
    assert belief_score("Now faith is the substance of things hoped for")["score"] > 0.5


def test_fear_text_is_below_half():
    assert belief_score("I am afraid and I doubt")["score"] < 0.5
    assert belief_score("And they were sore afraid.")["score"] < 0.5


def test_fear_of_the_lord_is_belief():
    assert features("The fear of the LORD is the beginning of wisdom")[1] == "fearlord"
    assert (
        belief_score("The fear of the LORD is the beginning of wisdom")["score"] > 0.5
    )


def test_phrases_and_possessive():
    assert features("Fear ye not") == ["fearnot"]
    assert features("Thou shalt not be afraid") == ["thou", "shalt", "fearnot"]
    assert features("the LORD's house") == ["the", "lord", "house"]
    assert features("they fear not God") == ["they", "fear", "not", "god"]
    assert features("fear\u00a0not") == ["fearnot"]


def test_weights_file_meets_the_bar():
    assert DATA["verses"] == 31102 and DATA["books"] == 66
    assert DATA["belief_verses"] >= 300 and DATA["fear_verses"] >= 300
    assert DATA["auc_masked"] >= 0.80
    assert DATA["counts"]["total_words"] == 789645  # every paragraph of every verse is read


def test_counts_add_up():
    c = DATA["counts"]
    assert set(c) == {
        "unique_words",
        "total_words",
        "total_letters",
        "unique_words_by_length",
    }
    by_len = c["unique_words_by_length"]
    assert sum(v["words"] for v in by_len.values()) == c["unique_words"]
    assert all(
        v["possible"] == 26 ** int(n) and v["words"] <= v["possible"]
        for n, v in by_len.items()
    )
    assert c["total_letters"] > c["total_words"] > c["unique_words"] > 0
