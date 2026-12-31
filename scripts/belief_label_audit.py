"""2 label checks of the PPL-3.0 held-out AUC. No weight in data/belief_weights.json changes.

    python3 scripts/belief_label_audit.py           # writes results/belief_label_audit.json
    python3 scripts/belief_label_audit.py --check   # runs again; exit 1 if the saved file differs

1. Wrong labels: some Fear verses deny fear ("I will not fear"). The broad pattern flags a Fear verse when a denial
   word stands 1-5 words before a fear word, or "not" stands 1-2 words after it. It is broad on purpose: it also
   flags verses that do state fear. The flagged verses leave the training and the test sets.
2. Near copies: a test verse is left out when its words overlap a training verse with Jaccard >= 0.5
   (shared words / all words of the 2 verses, anchor words removed). The training set does not change.
Splits: seeds 1-20 of scripts/build_belief_weights.py. Standard library only.
"""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from belief_controls import SPLIT_SEEDS, masked, spread  # noqa: E402
from build_belief_weights import (
    FEAR_RE,
    ROOT,
    auc,
    fit,
    is_test,
    label,
    verses,
)  # noqa: E402
from ppl.belief import features  # noqa: E402

OUT = ROOT / "results" / "belief_label_audit.json"
DENIAL = re.compile(r"not|no|never|neither|nor|none|cannot|without|nothing")
BEFORE, AFTER = 5, 2
JACCARD = 0.5


def flagged(text):
    """True if a denial word stands near a fear word."""
    toks = features(text)
    for i, t in enumerate(toks):
        if FEAR_RE.fullmatch(t) and t not in ("fearnot", "fearlord"):
            if (
                any(DENIAL.fullmatch(x) for x in toks[max(0, i - BEFORE) : i])
                or "not" in toks[i + 1 : i + 1 + AFTER]
            ):
                return True
    return False


def near_copy(words, training):
    """True if 1 or more training word sets overlap this one with Jaccard >= 0.5."""
    return any(
        len(words & t) >= JACCARD * len(words | t) for t in training if words | t
    )


def build():
    vs = verses()
    labelled = [(i, label(t)) for i, (_, _, _, t) in enumerate(vs)]
    flags = {i for i, y in labelled if y == 0 and flagged(vs[i][3])}
    clean = [(i, None if i in flags else y) for i, y in labelled]
    words = {i: frozenset(masked(vs[i][3])) for i, y in labelled if y is not None}
    aucs, dropped = {"all": [], "clean": [], "far": []}, []
    for seed in SPLIT_SEEDS:
        _, pos, neg, _ = fit(vs, labelled, seed)
        aucs["all"].append(auc(pos, neg))
        aucs["clean"].append(auc(*fit(vs, clean, seed)[1:3]))
        training = [words[i] for i in words if not is_test(i, seed)]
        held = [(i, y) for i, y in labelled if y is not None and is_test(i, seed)]
        copy = {i for i, _ in held if near_copy(words[i], training)}
        dropped.append(len(copy))
        # fit() returns the test scores in verse order, split by label
        p = [s for s, i in zip(pos, [i for i, y in held if y == 1]) if i not in copy]
        n = [s for s, i in zip(neg, [i for i, y in held if y == 0]) if i not in copy]
        aucs["far"].append(auc(p, n))
    return {
        "rules": {
            "splits": "test = verses where sha256('<seed>:<index>') mod 5 == 0, seeds 1-20",
            "flagged": f"Fear verse with a denial word ({DENIAL.pattern}) 1-{BEFORE} words before a fear word, or 'not' 1-{AFTER} words after it",
            "near_copy": f"test verse with Jaccard >= {JACCARD} to a training verse, word sets without anchor words",
        },
        "fear_verses": sum(y == 0 for _, y in labelled),
        "fear_verses_flagged": len(flags),
        "near_copies_per_split": {
            "mean": sum(dropped) / len(dropped),
            "min": min(dropped),
            "max": max(dropped),
        },
        "auc_20_splits": {
            "all_verses": spread(aucs["all"]),
            "without_flagged_fear_verses": spread(aucs["clean"]),
            "without_near_copies_in_the_test": spread(aucs["far"]),
        },
    }


def main():
    data = build()
    for k in ("fear_verses", "fear_verses_flagged", "near_copies_per_split"):
        print(k, data[k])
    for k, v in data["auc_20_splits"].items():
        print(k, v)
    if "--check" in sys.argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == data
        print(f"saved file matches a fresh run: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
