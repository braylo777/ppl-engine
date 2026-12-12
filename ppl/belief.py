"""PPL-3.0 Belief score. Scale: 0 = Fear = FALSE, 1 = Belief = TRUE.

belief_score(text) = sigmoid(mean weight of the known words). The weights come from the King James
Version (scripts/build_belief_weights.py -> data/belief_weights.json).

The score measures closeness to Scripture's own belief and fear passages. It is not a fact check.
Standard library only. js/ppl-belief.js is a line-for-line port; keep the two in step.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

WEIGHTS_PATH = Path(__file__).resolve().parent.parent / "data" / "belief_weights.json"

# ASCII-only patterns, so Python and JavaScript split text the same way.
_WS = r"[ \t\n\r\f\v]+"
_POSSESSIVE = re.compile(r"['\u2019][sS](?![A-Za-z])")
_FEAR_LORD = re.compile(
    rf"(?<![A-Za-z])fear(?:eth|ed|est|ing)?{_WS}(?:of{_WS})?(?:the{_WS}lord|god)(?![A-Za-z])",
    re.I | re.A,
)
_FEAR_NOT = re.compile(
    rf"(?<![A-Za-z])(?:fear{_WS}(?:ye{_WS}|thou{_WS})?not(?!{_WS}(?:the{_WS}lord|god)(?![A-Za-z]))|(?:be{_WS}not|not{_WS}be){_WS}afraid)(?![A-Za-z])",
    re.I | re.A,
)
_WORD = re.compile(r"[A-Za-z]+")
_SPACES = re.compile("[\u00a0\u2000-\u200b\u202f\u3000]")  # no-break and wide spaces -> plain space

# Words that define the two verse sets. The held-out test removes them (see --eval).
ANCHOR_RE = re.compile(
    r"believ[a-z]*|belief|faith[a-z]*|trust[a-z]*|hope[a-z]*|fear[a-z]*|afraid|doubt[a-z]*|dread[a-z]*|terror[a-z]*|dismay[a-z]*"
)

_weights = None


def raw_words(text):
    """Lower-case words of a text (possessive 's removed). Used for the KJV counts."""
    return [w.lower() for w in _WORD.findall(_POSSESSIVE.sub("", text))]


def features(text):
    """Words to score. 'fear of the LORD' -> fearlord and 'fear not' -> fearnot: one token each."""
    t = _POSSESSIVE.sub("", _SPACES.sub(" ", text))
    t = _FEAR_LORD.sub(" fearlord ", t)
    t = _FEAR_NOT.sub(" fearnot ", t)
    return [w.lower() for w in _WORD.findall(t)]


def load_weights(path=WEIGHTS_PATH):
    global _weights
    if _weights is None:
        _weights = json.loads(Path(path).read_text(encoding="utf-8"))["weights"]
    return _weights


def belief_score(text, weights=None):
    """Return {score 0..1, coverage 0..1, words, known, top}. No known word -> score 0.5."""
    w = load_weights() if weights is None else weights
    toks = features(text)
    known = [(t, w[t]) for t in toks if t in w]
    total = 0.0
    for _, x in known:
        total += x
    mean = total / len(known) if known else 0.0
    best = {}
    for t, x in known:
        best[t] = x
    top = sorted(best.items(), key=lambda kv: (-abs(kv[1]), kv[0]))[:5]
    return {
        "score": 1.0 / (1.0 + math.exp(-mean)),
        "coverage": len(known) / len(toks) if toks else 0.0,
        "words": len(toks),
        "known": len(known),
        "top": [[t, x] for t, x in top],
    }
