"""The saved Testament and book controls equal a fresh run."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import belief_controls  # noqa: E402


def test_saved_controls_match_a_fresh_run():
    assert json.loads(belief_controls.OUT.read_text(encoding="utf-8")) == belief_controls.build()
