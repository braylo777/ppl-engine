"""The label audit of the Belief score: the 2 rules, the saved file and the published numbers."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import belief_label_audit as a  # noqa: E402


def test_the_2_rules():
    assert a.flagged("I will not fear what man can do") and a.flagged("they feared him not")
    assert not a.flagged("fear not") and not a.flagged("they were sore afraid")
    assert a.near_copy({"a", "b"}, [{"a", "b", "c", "d"}]) and not a.near_copy({"a", "b"}, [{"a", "c"}])


def test_saved_audit_matches_a_fresh_run_and_the_docs():
    data = a.build()
    assert json.loads(a.OUT.read_text(encoding="utf-8")) == data
    for name in ("README.md", "docs/PPL-3.0-spec.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert all(f"{v['mean']:.4f}" in text for v in data["auc_20_splits"].values()), name
