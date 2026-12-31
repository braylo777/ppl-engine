"""PPL stance score: the Belief score with a denial rule. 0 = denies belief or states fear, 1 = affirms belief or denies fear.

    stance_score(clause) = 1 - belief_score(clause without the denial word)   if the clause denies belief or fear
                         = belief_score(clause)                               if not

A clause denies belief when 1 of these is true:
1. A denial word stands 1-3 words before a belief word: "do not trust", "no hope", "lost all faith".
2. "not" stands right after a belief verb, with 0 or 1 pronoun between: "believed not", "believed him not".
3. It holds "doubt", which reads as "not trust": "I doubt the plan".
"not", "no" or "never" before "lost", "stopped", "refuse", "without" or "doubt" cancels it: "never lost hope".
A clause denies fear when a denial word stands 1-3 words before a fear word ("not afraid", "no fear of"), or "not"
stands right after a fear verb ("feared him not"). A fear word that the King James Version lacks takes the weight
of "afraid". 3 exceptions: "doubt" between the 2 words ("no doubt I fear"), "feared not God" or "the LORD", and a
text that holds "fear not", which has its high score already.
"not only" is not a denial. "fear not" and "fear the LORD" are merged first by ppl/belief.py, so their "not"
is used up and their score stays the same.

A text with a denied clause gets the score of its denied clauses; the other clauses are left out. A text
with no denied clause gets its Belief score. Clauses end at punctuation and at "but", "because", "though",
"although" and "while".
Scores text, never a person. Not a fact check. The rule is written by hand and misses sarcasm, reported
speech, denials without a listed word ("trust is gone", "fearless", "I fear nothing") and a denial word 4 or more words away.
Standard library only. js/ppl-stance.js is a port; keep the two in step.
"""

from __future__ import annotations

import math
import re

from .belief import belief_score, features, load_weights

REACH = 3  # words between a denial word and its belief word, at most
BELIEF_WORD = re.compile(r"(believ|belief|faith(?!less)|trust(?!ee)|hop(?:e|ing)|confiden)[a-z]*")
BELIEF_VERB = re.compile(r"believ(?:e|ed|es|eth|est)|trust(?:s|ed|eth|est)?|hope(?:s|d|th|st)?")
FEAR_WORD = re.compile(r"fear(?:s|ed|eth|est|ing|ful)?|afraid|scared|frightened|affrighted|terrified|terrors?|dread(?:s|ed|ing)?|dismayed")
FEAR_VERB = re.compile(r"(?:fear|dread)(?:s|ed|eth|est)?")
GRAMMAR = re.compile(r"not|never|no|cannot|neither|nor|none|nobody")
LEXICAL = re.compile(r"without|los(?:t|e|es|ing)|stop(?:s|ped|ping)?|ceas(?:e|es|ed|ing)|refus(?:e|es|ed|ing)|doubt(?:s|ed|ing)?")
PRONOUN = frozenset("him them it me us you ye thou thee they he she we i her".split())
# A belief word that the King James Version does not hold takes the weight of this form (denied clauses only).
STEM = {
    "believ": "believe", "belief": "believe",
    "faith": "faith", "trust": "trust", "hope": "hope", "hoping": "hope",
    "confiden": "confidence",
}
_CLAUSE = re.compile(r"[.,;:!?()\[\]\"\u201c\u201d\u2014\n]|--|\b(?:but|because|though|although|while)\b", re.I | re.A)
_CONTRACTED = re.compile(r"\b(ca|wo|sha|[a-z]+)n['\u2019]t\b", re.I | re.A)
_FULL = {"ca": "can", "wo": "will", "sha": "shall"}


def _tokens(clause):
    """features() of a clause, with "don't" as "do not" and "can't" as "can not"."""
    return features(_CONTRACTED.sub(lambda m: _FULL.get(m[1].lower(), m[1]) + " not", clause))


def _after(toks, i, verb):
    """[position of "not"] when it stands right after the verb at i, with 0 or 1 pronoun between; else []."""
    if verb.fullmatch(toks[i]):
        k = i + 2 if toks[i + 1 : i + 2] and toks[i + 1] in PRONOUN else i + 1
        if toks[k : k + 1] == ["not"] and toks[k + 1 : k + 2] != ["only"]:
            return [k]
    return []


def _denial(toks, fear=True):
    """None, or the positions of the denial words of a clause that denies belief or (if fear) fear."""
    used, denied = set(), False
    for i, t in enumerate(toks):
        doubt = t.startswith("doubt")
        afraid = fear and FEAR_WORD.fullmatch(t)
        if not (doubt or afraid or BELIEF_WORD.fullmatch(t)):
            continue
        before = [j for j in range(max(0, i - REACH), i) if toks[j + 1] != "only"]
        if afraid:  # a "doubt" uses up itself and the denial words before it
            before = [j for j in before if not any(x.startswith("doubt") for x in toks[j:i])]
        grammar = [j for j in before if GRAMMAR.fullmatch(toks[j])]
        lexical = [j for j in before if LEXICAL.fullmatch(toks[j])] + ([i] if doubt else [])
        grammar += _after(toks, i, BELIEF_VERB)
        if afraid:
            grammar += [k for k in _after(toks, i, FEAR_VERB) if toks[k + 1 : k + 2] != ["god"] and toks[k + 1 : k + 3] != ["the", "lord"]]
        if bool(grammar) != bool(lexical):
            used.update(grammar + lexical)
            denied = True
    return used if denied else None


def stance_tokens(text):
    """(words to score, denied). Denied: the words of the denied clauses, without the denial word.

    A clause that says "doubt" with no belief word gets the word "trust". The rule reads all words, the belief
    words too. A caller that must hide the belief words drops them from this list (scripts/stance_eval.py)."""
    out, denied, fear = [], False, "fearnot" not in features(text)
    for clause in _CLAUSE.split(text):
        toks = _tokens(clause)
        used = _denial(toks, fear)
        if used is not None:
            denied = True
            rest = [t for j, t in enumerate(toks) if j not in used]
            doubt = any(toks[j].startswith("doubt") for j in used)
            out += rest + ["trust"] if doubt and not any(BELIEF_WORD.fullmatch(t) for t in rest) else rest
    return (out, True) if denied else (features(text), False)


def _known_form(token, weights):
    if token not in weights and FEAR_WORD.fullmatch(token):
        return "afraid"
    m = BELIEF_WORD.fullmatch(token)
    return STEM[m[1]] if m and token not in weights else token


def stance_score(text, weights=None):
    """Return {score 0..1, denied}. No known word -> score 0.5."""
    w = load_weights() if weights is None else weights
    toks, denied = stance_tokens(text)
    if not denied:
        return {"score": belief_score(text, w)["score"], "denied": False}
    known = [w[t] for t in (_known_form(t, w) for t in toks) if t in w]
    mean = sum(known) / len(known) if known else 0.0
    return {"score": 1.0 / (1.0 + math.exp(mean)), "denied": True}
