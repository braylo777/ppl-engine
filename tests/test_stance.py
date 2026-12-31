"""PPL stance score: the denial rule, the sentence table and the saved test results."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import stance_eval  # noqa: E402
from ppl.belief import belief_score, features, load_weights  # noqa: E402
from ppl.lines import HEAD, rows  # noqa: E402
from ppl.stance import stance_score, stance_tokens  # noqa: E402
from ppl.stats import wilson  # noqa: E402

FIXTURE = ROOT / "tests" / "fixtures" / "lines20.tsv"


@pytest.fixture(scope="module")
def fresh():
    return stance_eval.build()


@pytest.mark.parametrize(
    "text",
    [
        "I do not trust the bridge",
        "She doesn't trust the map",
        "She doesn\u2019t trust the map",
        "We can't believe the report",
        "We cannot trust the boiler",
        "They have no hope for the harvest",
        "They never believed the report",
        "He has lost all faith in the engine",
        "They stopped trusting the clock",
        "They walked on without hope",
        "The crew refuses to trust the ladder",
        "I doubt the ladder",
        "He believed not the letter",
        "They believed him not",
        "Trust ye not in the bridge",
        "The clock works, but I do not trust it",
    ],
)
def test_denials_go_below_half(text):
    s = stance_score(text)
    assert s["denied"] and s["score"] < 0.5


@pytest.mark.parametrize(
    "text",
    [
        "I trust the bridge",
        "They never lost hope",
        "I do not doubt the ladder",
        "He is not without hope",
        "I not only trust the bridge",
        "I trust the bridge, not the ladder",
        "It is not late because I trust the clock",
        "fear not",
        "Fear not, only believe",
        "Be not afraid and trust the bridge",
        "the fear of the LORD",
        "fear not God",
        "It is not a table",
        "",
    ],
)
def test_no_denial_keeps_the_belief_score(text):
    s = stance_score(text)
    assert not s["denied"] and s["score"] == belief_score(text)["score"]


def test_a_denied_clause_is_1_minus_its_belief_score():
    denied = stance_score("I do not trust the bridge")["score"]
    assert abs(denied - (1 - belief_score("I do trust the bridge")["score"])) < 1e-12


@pytest.mark.parametrize(
    "text",
    [
        "I am not afraid",
        "I do not fear the storm",
        "I have no fear of the storm",
        "I don't fear the storm",
        "They feared not the storm",
        "She walked on without fear",
        "We never feared the ladder",
        "He is not scared of the ladder",
        "The crew stopped fearing the ladder",
    ],
)
def test_denied_fear_goes_above_half(text):
    s = stance_score(text)
    assert s["denied"] and s["score"] > 0.5 and s["score"] > 1 - s["score"]


@pytest.mark.parametrize(
    "text",
    [
        "I am afraid",
        "I fear the storm",
        "No doubt I fear the storm",
        "I do not doubt that I fear the storm",
        "I am never without fear",
        "I am not only afraid",
        "They feared not God",
        "They feared not the LORD",
        "There is no fear of God",
        "I do not fear God",
        "Fear ye not, neither be afraid",
        "He is not fearless",
    ],
)
def test_fear_that_is_not_denied_keeps_the_belief_score(text):
    s = stance_score(text)
    assert not s["denied"] and s["score"] == belief_score(text)["score"]


def test_a_denied_fear_clause_is_1_minus_its_belief_score():
    assert abs(stance_score("I am not afraid")["score"] - (1 - belief_score("I am afraid")["score"])) < 1e-12


def test_the_reach_is_3_words():
    assert stance_tokens("not a b trust")[1]
    assert not stance_tokens("not a b c trust")[1]


def test_200_blind_pairs(fresh):
    p = fresh["main_test_pairs"]
    assert p["pairs"] == 200 and len(p["right_by_form"]) == 10
    assert p["right_with_stance_score"] >= 160


def test_rule_alone_control(fresh):
    """The rule with no word weights: 0 if it finds a denial, 1 if not."""
    p = fresh["main_test_pairs"]
    assert p["rule_alone"] == {"right": 164, "ties": 36, "right_with_ties_as_half": 182.0, "interval_95": [0.7609, 0.8671]}
    ref = wilson(164, 200)
    assert p["rule_alone"]["interval_95"] == [round(float(ref["lo"]), 4), round(float(ref["hi"]), 4)]
    assert (p["ties_with_stance_score"], p["stance_right_with_ties_as_half"]) == (4, 177.0)
    m = p["mcnemar_stance_against_belief_score"]
    assert (m["only_stance_right"], m["only_belief_right"]) == (84, 1) and m["exact_p"] < 1e-20
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "The hand-written rule does the work" in readme and "164 right and 36 ties" in readme


def test_60_blind_fear_pairs_are_reported_as_found(fresh):
    f = fresh["fear_test_pairs"]
    assert f["pairs"] == 60 and len(f["right_by_form"]) == 18
    assert (f["right_with_stance_score"], f["right_with_belief_score"]) == (36, 23)
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "in 36 of 60" in readme and "The Belief score alone gets 23" in readme


def test_kjv_denials_and_fear_not(fresh):
    k = fresh["circular_test_kjv"]
    assert k["before_belief_score"]["auc"] == 0.5235 and k["before_belief_score"]["denials"] == 83
    assert k["after_stance_score"]["auc"] >= 0.80
    assert k["fear_not_verses"]["verses"] == 110 and k["fear_not_verses"]["changed"] == 0


def test_saved_stance_results_match_a_fresh_run(fresh):
    assert json.loads(stance_eval.OUT.read_text(encoding="utf-8")) == fresh


def test_lines_table_equals_20_hand_checked_rows(tmp_path):
    """The word lists in the fixture were written by hand; belief and stance were worked out from those lists."""
    want = list(csv.DictReader(FIXTURE.read_text(encoding="utf-8").splitlines(), delimiter="\t"))
    assert len(want) == 20
    w = load_weights()
    for r in want:
        assert [t for t in features(r["sentence"]) if t in w] == r["known_words"].split(), r["sentence"]
        assert stance_score(r["sentence"])["denied"] == (r["denied"] == "y"), r["sentence"]
    file = tmp_path / "lines.txt"
    file.write_text(" ".join(r["sentence"] for r in want[:10]) + "\n" + "\n".join(r["sentence"] for r in want[10:]), encoding="utf-8")
    run = subprocess.run([sys.executable, "-m", "ppl.lines", str(file)], cwd=ROOT, capture_output=True, text=True, check=True)
    got = run.stdout.splitlines()
    assert got[0] == HEAD == "Scores text, never a person"
    assert got[2:] == ["\t".join(r[k] for k in ("sentence", "belief", "stance", "known")) for r in want]


def test_lines_with_no_known_word_or_no_file():
    assert rows("Qwerty zxcvb.\n\n") == [("Qwerty zxcvb.", None, None, 0)]
    run = subprocess.run([sys.executable, "-m", "ppl.lines", "no-such-file"], cwd=ROOT, capture_output=True, text=True)
    assert run.returncode == 2 and "cannot read" in run.stderr
