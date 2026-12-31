"""Test of ppl/stance.py: 200 blind sentence pairs (main test), 60 blind fear pairs and 83 KJV denial verses (circular test).

    python3 scripts/stance_eval.py           # writes results/stance.json
    python3 scripts/stance_eval.py --check   # runs again; exit 1 if the saved file differs
    python3 scripts/stance_eval.py --fixture # 900 texts + Python scores as JSON (JS test)

MAIN TEST. data/stance_pairs.tsv: 200 pairs, 10 denial forms x 20. A pair passes when the affirming sentence
scores above the denying one; a tie fails. An AI wrote the pairs, not people, and did not see the rule. The rule
was written on other sentences and on the KJV, then run on this file.

FEAR TEST. data/fear_pairs.tsv: 60 pairs. A pair passes when the sentence that denies fear scores above the one
that states it; a tie fails. An AI wrote the pairs without reading the rule. The file was committed before the fear
rule was written, and the rule was not changed after the first run. The writer of the rule had seen the names of
the 18 forms, not the sentences.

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
import math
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
FEAR_PAIRS = ROOT / "data" / "fear_pairs.tsv"
FEAR_SHA256 = "d61da330522c89ceef65002fbd25fcfe1b1dc843e0e180e55b3e2eb5a1ab5317"
TARGETS = {"pairs_right": 160, "auc": 0.80}


def wilson(k, n, z=1.959963984540054):
    """95% Wilson interval of k right in n."""
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(mid - half, 4), round(mid + half, 4)]


def mcnemar(a, b):
    """Exact 2-sided McNemar p for 2 counts of pairs that only 1 of 2 scores gets right."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2**n) if n else 1.0


def locked(path, sha256):
    """The rows of a locked test file."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit(f"data/{path.name} changed: the test set is locked")
    return list(csv.DictReader(raw.decode("utf-8").splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))


def pairs():
    rows = locked(PAIRS, PAIRS_SHA256)
    forms, before, found, false_alarms = {}, 0, 0, 0
    rule_right = rule_ties = ties = only_stance = only_belief = 0
    for r in rows:
        yes, no = stance_score(r["affirm"]), stance_score(r["deny"])
        forms.setdefault(r["form"], []).append(yes["score"] > no["score"])
        old = belief_score(r["affirm"])["score"] > belief_score(r["deny"])["score"]
        before += old
        only_stance += forms[r["form"]][-1] and not old
        only_belief += old and not forms[r["form"]][-1]
        ties += yes["score"] == no["score"]
        rule_right += no["denied"] and not yes["denied"]
        rule_ties += no["denied"] == yes["denied"]
        found += no["denied"]
        false_alarms += yes["denied"]
    right = sum(map(sum, forms.values()))
    return {
        "pairs": len(rows),
        "right_with_stance_score": right,
        "stance_interval_95": wilson(right, len(rows)),
        "ties_with_stance_score": ties,
        "stance_right_with_ties_as_half": right + ties / 2,
        "rule_alone": {
            "right": rule_right,
            "ties": rule_ties,
            "right_with_ties_as_half": rule_right + rule_ties / 2,
            "interval_95": wilson(rule_right, len(rows)),
        },
        "mcnemar_stance_against_belief_score": {
            "only_stance_right": only_stance,
            "only_belief_right": only_belief,
            "exact_p": float(f"{mcnemar(only_stance, only_belief):.3g}"),
        },
        "right_with_belief_score": before,
        "denials_found_in_denying_sentences": found,
        "denials_found_in_affirming_sentences": false_alarms,
        "right_by_form": {k: f"{sum(v)} of {len(v)}" for k, v in sorted(forms.items())},
        "written_by": "an AI, blind to the rule; not by people",
        "sha256": PAIRS_SHA256,
    }


def fear_pairs():
    rows, forms = locked(FEAR_PAIRS, FEAR_SHA256), {}
    n = dict.fromkeys(("right", "before", "rule", "rule_ties", "ties", "above", "false_alarms"), 0)
    for r in rows:
        no, yes = stance_score(r["denied"]), stance_score(r["fear"])
        forms.setdefault(r["form"], []).append(no["score"] > yes["score"])
        n["right"] += no["score"] > yes["score"]
        n["ties"] += no["score"] == yes["score"]
        n["before"] += belief_score(r["denied"])["score"] > belief_score(r["fear"])["score"]
        n["rule"] += no["denied"] and not yes["denied"]
        n["rule_ties"] += no["denied"] == yes["denied"]
        n["above"] += no["score"] > 0.5
        n["false_alarms"] += yes["denied"]
    return {
        "pairs": len(rows),
        "right_with_stance_score": n["right"],
        "stance_interval_95": wilson(n["right"], len(rows)),
        "ties_with_stance_score": n["ties"],
        "right_with_belief_score": n["before"],
        "rule_alone": {"right": n["rule"], "ties": n["rule_ties"], "interval_95": wilson(n["rule"], len(rows))},
        "denying_sentences_above_half": n["above"],
        "denials_found_in_sentences_that_state_fear": n["false_alarms"],
        "right_by_form": {k: f"{sum(v)} of {len(v)}" for k, v in sorted(forms.items())},
        "written_by": "an AI, blind to the rule; not by people",
        "sha256": FEAR_SHA256,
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
            "pair_intervals": "95% Wilson interval of the pairs right; a tie is not right",
            "rule_alone": "no word weights: 0 if the rule finds a denial, 1 if not",
            "mcnemar": "exact, 2-sided, on the pairs that only 1 of the 2 scores gets right",
            "scores": "5-fold cross-fit, fold = sha256('777:<index>') mod 5, anchor words removed, folds pooled",
            "interval": "2.5% and 97.5% of 2,000 resamples, random.Random(777), the 2 groups drawn separately",
            "rule_sees": "all words of the verse, anchor words included",
            "score_sees": "no anchor word; in a verse with a denied clause, only the words of the denied clauses",
            "choice_made_on_these_verses": "the score of a verse with a denial comes from its denied clauses. 2 other ways "
            "were tried before the pairs were run: turn the whole verse (see turn_whole_verse), pool all clauses (0.71, draft code)",
        },
        "targets": TARGETS,
        "main_test_pairs": pairs(),
        "fear_test_pairs": fear_pairs(),
        "circular_test_kjv": kjv(),
    }


def fixture():
    """900 texts with their Python scores, for js/stance.test.js."""
    vs = verses()
    texts = [r[k] for r in locked(PAIRS, PAIRS_SHA256) for k in ("affirm", "deny")]
    texts += [vs[i * (len(vs) // 500)][3] for i in range(500)]
    return [dict(stance_score(t), text=t) for t in texts]


def main():
    if "--fixture" in sys.argv:
        json.dump(fixture(), sys.stdout)
        return 0
    data = build()
    for part in ("main_test_pairs", "fear_test_pairs", "circular_test_kjv"):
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
