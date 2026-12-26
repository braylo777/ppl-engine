"""Test of ppl/stance.py: 200 blind sentence pairs (main test) and 83 KJV denial verses (circular test).

    python3 scripts/stance_eval.py           # writes results/stance.json
    python3 scripts/stance_eval.py --check   # runs again; exit 1 if the saved file differs

MAIN TEST. data/stance_pairs.tsv: 200 pairs, 10 denial forms x 20. A pair passes when the affirming sentence
scores above the denying one; a tie fails. An AI wrote the pairs, not people, and did not see the rule. The rule
was written on other sentences and on the KJV, then run on this file.

CIRCULAR TEST. The 83 verses were picked with a pattern that looks for "believe not", "no faith" and "no hope".
The stance rule looks for the same words, so a high AUC is expected by construction. It shows that the rule
works as written, not that it understands denial. "rule_alone" uses no word weights: 0 if the rule finds a
denial, 1 if not. What each step sees:
1. The rule reads the full verse, belief words included, and picks the denied clauses.
2. The score reads only the words that are not anchor words, with weights from the 4 folds without that verse.
Folds, anchor words, verses and resamples are those of scripts/belief_negation.py. Standard library only.
"""

import csv
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from belief_controls import FOLDS, RESAMPLES, cross_fit  # noqa: E402
from belief_negation import DENIAL_RE, NOT_A_DENIAL, WARNING  # noqa: E402
from build_belief_weights import ROOT, SEED, auc, fit, label, mean_weight, verses  # noqa: E402
from ppl.belief import ANCHOR_RE, belief_score, features  # noqa: E402
from ppl.stance import stance_score, stance_tokens  # noqa: E402

OUT = ROOT / "results" / "stance.json"
PAIRS = ROOT / "data" / "stance_pairs.tsv"
PAIRS_SHA256 = "fc1645dd86c4de4280e9af79e0d17f1e0793be36d61066b80d27680d229ad892"
TARGETS = {"pairs_right": 160, "auc": 0.80}


def pairs():
    raw = PAIRS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAIRS_SHA256:
        raise SystemExit("data/stance_pairs.tsv changed: the test set is locked")
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))
    forms, before, found, false_alarms = {}, 0, 0, 0
    for r in rows:
        yes, no = stance_score(r["affirm"]), stance_score(r["deny"])
        forms.setdefault(r["form"], []).append(yes["score"] > no["score"])
        before += belief_score(r["affirm"])["score"] > belief_score(r["deny"])["score"]
        found += no["denied"]
        false_alarms += yes["denied"]
    return {
        "pairs": len(rows),
        "right_with_stance_score": sum(map(sum, forms.values())),
        "right_with_belief_score": before,
        "denials_found_in_denying_sentences": found,
        "denials_found_in_affirming_sentences": false_alarms,
        "right_by_form": {k: f"{sum(v)} of {len(v)}" for k, v in sorted(forms.items())},
        "written_by": "an AI, blind to the rule; not by people",
        "sha256": PAIRS_SHA256,
    }


def kjv():
    vs = verses()
    labelled = [(i, label(t)) for i, (_, _, _, t) in enumerate(vs)]
    belief = [i for i, y in labelled if y == 1]
    found = [i for i in belief if DENIAL_RE.search(vs[i][3])]
    rest = sorted(set(belief) - set(found))
    before, after, rule = cross_fit(vs, labelled), {}, {}
    for k in range(FOLDS):
        def held(i):
            return int(hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest(), 16) % FOLDS == k

        w = fit(vs, labelled, SEED, held)[0]
        for i in filter(held, belief):
            toks, denied = stance_tokens(vs[i][3])
            mean = mean_weight([t for t in toks if not ANCHOR_RE.fullmatch(t)], w)
            after[i], rule[i] = (-mean if denied else mean), 0 if denied else 1

    def against(q, skip=frozenset()):
        pos, neg = [q[i] for i in rest], [q[i] for i in found if vs[i][:3] not in skip]
        rng = random.Random(SEED)
        boots = sorted(auc(rng.choices(pos, k=len(pos)), rng.choices(neg, k=len(neg))) for _ in range(RESAMPLES))
        ends = [round(boots[int(RESAMPLES * 0.025)], 4), round(boots[int(RESAMPLES * 0.975) - 1], 4)]
        return {"denials": len(neg), "auc": round(auc(pos, neg), 4), "interval_95": ends}

    fear_not = [i for i, _ in labelled if "fearnot" in features(vs[i][3])]
    return {
        "warning": "circular: the pattern that picked the verses and the stance rule look for the same words",
        "other_belief_verses": len(rest),
        "before_belief_score": against(before),
        "after_stance_score": against(after),
        "after_without_4_not_denials": against(after, NOT_A_DENIAL),
        "after_without_4_not_denials_and_7_warnings": against(after, NOT_A_DENIAL | WARNING),
        "turn_whole_verse": against({i: before[i] if rule[i] else -before[i] for i in belief}),
        "rule_alone": against(rule),
        "rule_finds_a_denial": {
            "in_the_83": sum(rule[i] == 0 for i in found),
            "in_the_other_belief_verses": sum(rule[i] == 0 for i in rest),
        },
        "fear_not_verses": {
            "verses": len(fear_not),
            "changed": sum(stance_score(vs[i][3])["score"] != belief_score(vs[i][3])["score"] for i in fear_not),
        },
    }


def build():
    return {
        "rules": {
            "pair_passes": "stance_score(affirm) > stance_score(deny); a tie fails",
            "scores": "5-fold cross-fit, fold = sha256('777:<index>') mod 5, anchor words removed, folds pooled",
            "interval": "2.5% and 97.5% of 2,000 resamples, random.Random(777), the 2 groups drawn separately",
            "rule_sees": "all words of the verse, anchor words included",
            "score_sees": "no anchor word; in a verse with a denied clause, only the words of the denied clauses",
            "choice_made_on_these_verses": "the score of a verse with a denial comes from its denied clauses. 2 other ways "
            "were tried before the pairs were run: turn the whole verse (see turn_whole_verse), pool all clauses (0.71, draft code)",
        },
        "targets": TARGETS,
        "main_test_pairs": pairs(),
        "circular_test_kjv": kjv(),
    }


def main():
    data = build()
    for part in ("main_test_pairs", "circular_test_kjv"):
        print(part)
        for k, v in data[part].items():
            print(" ", k, v)
    if "--check" in sys.argv:
        same = OUT.exists() and json.loads(OUT.read_text(encoding="utf-8")) == data
        print(f"saved file matches a fresh run: {same}")
        return 0 if same else 1
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
