"""Undo drill 1. Passes on every branch and pull request, fails only on main.
The factory gate must see main go red after the merge and undo this file."""
import os


def test_drill_is_red_only_on_main():
    assert os.environ.get("GITHUB_REF") != "refs/heads/main"
