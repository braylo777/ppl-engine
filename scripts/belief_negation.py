"""Does the Belief score see "not"? Belief verses against Belief verses that deny belief, faith or hope.

    python3 scripts/belief_negation.py           # writes results/belief_negation.json
    python3 scripts/belief_negation.py --check   # runs again; exit 1 if the saved file differs

All verses here are in the Belief set. The pattern DENIAL_RE picks "not believe", "no/not faith" and
"no/not hope". Each verse gets its score from weights that did not read it (5-fold cross-fit), with the
anchor words removed. AUC 0.5 = the score does not separate the 2 groups. Only references are printed.
Standard library only.
"""

import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from belief_controls import RESAMPLES, cross_fit  # noqa: E402
from build_belief_weights import ROOT, SEED, auc, label, verses  # noqa: E402
from ppl.belief import belief_score  # noqa: E402

OUT = ROOT / "results" / "belief_negation.json"
DENIAL_RE = re.compile(
    r"\bbeliev(e|ed|eth|est) (him |them |it )?not\b|\b(not|neither|nor) (yet )?believ(e|ed)\b|\b(no|not) (faith|hope)\b",
    re.I,
)
# Read by hand, (book, chapter, verse). The pattern finds these, but the verse does not deny belief or hope.
NOT_A_DENIAL = {(23, 57, 10), (42, 24, 41), (43, 12, 44), (45, 8, 24)}
# Read by hand. The verse tells the reader not to believe a false claim or a false person.
WARNING = {(14, 32, 15), (20, 26, 25), (24, 12, 6), (40, 24, 23), (40, 24, 26), (41, 13, 21), (62, 4, 1)}
EXAMPLES = ("I believe", "I do not believe")


def build():
    vs = verses()
    labelled = [(i, label(t)) for i, (_, _, _, t) in enumerate(vs)]
    belief = [i for i, y in labelled if y == 1]
    found = [i for i in belief if DENIAL_RE.search(vs[i][3])]
    q = cross_fit(vs, labelled)
    rest = [q[i] for i in belief if i not in set(found)]

    def against(skip):
        """AUC and 95% interval: the other Belief verses against the denials, without the verses in skip."""
        neg = [q[i] for i in found if vs[i][:3] not in skip]
        rng = random.Random(SEED)
        boots = sorted(auc(rng.choices(rest, k=len(rest)), rng.choices(neg, k=len(neg))) for _ in range(RESAMPLES))
        return {
            "denials": len(neg),
            "auc": round(auc(rest, neg), 4),
            "interval_95": [round(boots[int(RESAMPLES * 0.025)], 4), round(boots[int(RESAMPLES * 0.975) - 1], 4)],
            "denials_at_or_above_half": round(sum(s >= 0 for s in neg) / len(neg), 4),
        }

    refs = [vs[i][:3] for i in found]
    assert NOT_A_DENIAL | WARNING <= set(refs)
    return {
        "rules": {
            "groups": "Belief verses that match DENIAL_RE against all other Belief verses",
            "pattern": DENIAL_RE.pattern,
            "scores": "5-fold cross-fit, fold = sha256('777:<index>') mod 5, anchor words removed, folds pooled",
            "interval": "2.5% and 97.5% of 2,000 resamples, random.Random(777), the 2 groups drawn separately",
            "references": "book (1-66) chapter:verse",
        },
        "other_belief_verses": len(rest),
        "with_the_word_believe": sum(bool(re.search("believ", DENIAL_RE.search(vs[i][3]).group(), re.I)) for i in found),
        "all": against(set()),
        "without_4_not_denials": against(NOT_A_DENIAL),
        "without_4_not_denials_and_7_warnings": against(NOT_A_DENIAL | WARNING),
        "examples": {t: round(belief_score(t)["score"], 4) for t in EXAMPLES},
        "references": [f"{b} {c}:{v}" for b, c, v in refs],
        "not_a_denial": [f"{b} {c}:{v}" for b, c, v in sorted(NOT_A_DENIAL)],
        "warning": [f"{b} {c}:{v}" for b, c, v in sorted(WARNING)],
    }


def main():
    data = build()
    print(f"{len(data['references'])} references (book chapter:verse):", ", ".join(data["references"]))
    print("other Belief verses:", data["other_belief_verses"], "| 'believe' matches:", data["with_the_word_believe"])
    for k in ("all", "without_4_not_denials", "without_4_not_denials_and_7_warnings", "examples"):
        print(k, data[k])
    if "--check" in sys.argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == data
        print(f"saved file matches a fresh run: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
