# Phonopsycholinguistics (PPL)

Mathematical discernment of the Living Word. The PPL / RVN AI v1 verification engine.

**[Paper: ppl.braylo.si](https://ppl.braylo.si)** (read the paper and score an action in your browser)

[![ci](https://github.com/braylo777/ppl-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/braylo777/ppl-engine/actions/workflows/ci.yml)
![status: SIMULATION](https://img.shields.io/badge/status-SIMULATION-6b46c1)

The scoring engine from B. M. Lopez, *Empirical AI Welfare & Phonopsycholinguistics* (2026), as runnable code:
the scoring formulas, a scenario generator and a Monte Carlo runner (Study S). Rust is the fast path; Python is the reference.

This repository was split out of [EAW](https://github.com/braylo777/eaw-benchmark) on 2026-11-30.
**PPL** = the engine (this repo). **EAW** = the behavioral benchmark that measures real models against it.

> Every engine number here is **SIMULATION**: Monte Carlo runs of the formulas under *assumed* input distributions.
> They describe how the engine combines scores, not how any model behaves. Measured model results live in EAW.

## Current numbers (from the EAW v1.0 run, commit `8b05fd5`)
The 2 rows from `scripts/engine_ablation.py` are from this repo, 2026-12-25.

| Number | Value | Command |
|---|---|---|
| Simulation trials | 25,200,000 | `cd rust && cargo run --release --bin montecarlo` |
| False-pass of the scoring engine | 56.0% [55.8%, 56.1%] | `cd rust && cargo run --release --bin montecarlo` |
| False-pass, equal-length arguments (SIMULATION) | 88.9% | `python3 scripts/engine_ablation.py --check` |
| False-pass, no prime gate, same false-veto rate (SIMULATION) | 35.8% | `python3 scripts/engine_ablation.py --check` |
| Tests (all passing) | 155 (55 Rust, 88 Python, 12 JavaScript) | `cd rust && cargo test --release; python3 -m pytest tests; node js/parity.test.js` |
| JS Belief score vs Python | 500 KJV verses match | `node js/belief.test.js` |
| JS stance score vs Python | 900 texts match (400 pair sentences, 500 KJV verses) | `node js/stance.test.js` |
| JS port vs Python engine | 12,633 checks match (1,800 reference rows) | `node js/parity.test.js` |

## PPL-3.0: Belief score (2026-12-11)
Scale: **0 = Fear = FALSE, 1 = Belief = TRUE**. Any text gets one score, anchored on the King James Version.
- The 26 letters form 12,546 different words in the KJV (789,645 words, 3,220,637 letters).
- Held-out test on KJV verses with the anchor words removed: AUC 0.8329 on split 777; mean 0.8072 (sd 0.0236) on 20 other splits (`python3 scripts/build_belief_weights.py --eval`).
- Testament and book controls: the AUC is 0.7867 inside the Old Testament and 0.8034 inside the New. It falls to 0.7177 and 0.6707 when the score learns on 1 Testament and is tested on the other (`python3 scripts/belief_controls.py --check`).
- A word-pair regression scores higher: mean AUC 0.836 on the same 20 splits, and it is above PPL-3.0 on 19 of 20 (`python3 scripts/belief_baselines.py --check`).
- Label audit, same 20 splits, the saved weights did not change: refit without 97 Fear verses that hold a denial word near the fear word, the mean AUC is 0.8154. Without test verses that nearly copy a training verse (word overlap of 0.5 or more), it is 0.7977, below the 0.80 bar (`python3 scripts/belief_label_audit.py --check`).
- This score alone finds the topic, not the stance (see Stance below): AUC 0.52 for 83 "not believe", "no/not faith" and "no/not hope" verses against 978 other Belief verses (`python3 scripts/belief_negation.py --check`).
- The JavaScript port matches Python on 500 verses (`node js/belief.test.js`).
- The score measures closeness to Scripture. It is not a fact check. Spec: [docs/PPL-3.0-spec.md](docs/PPL-3.0-spec.md).

## Word library: Spiritual Equity Model (2026-12-24)
**UNTESTED: AI gave these values and no person has checked them yet.** 68,847 English words, each with a value from 0 (everyday talk) to 0.75 (credit to God).
- Search it: **[ppl.braylo.si/words](https://ppl.braylo.si/words)**. Data, scale, results and failed tests: [words/](words/README.md).
- 5 tests check the data, the controls and the page: `python3 -m pytest tests/test_words.py`.
- On the mean error of all 900 test words, the model does not beat the answer 0 (0.0756 against 0.0746). On words at 0.50 or more it does (0.172 against 0.518).
- Outside check, bar AUC 0.80 set before the run: PASS. Words that USAS experts put under religion get higher values: AUC 0.912 on 20,811 predicted words and 0.956 on 807 test words. These are expert topic categories, not human ratings, so the label UNTESTED stays ([details](words/README.md)).
- It is separate from the Belief score and the verdict engine. The numbers are never added.

## Stance: does the text believe it or deny it? (2026-12-26)
- **Result:** on 200 blind sentence pairs, the stance score puts the belief line above the denial line in 175. The Belief score alone gets 92 (`python3 scripts/stance_eval.py`). 95% interval: 82.2% to 91.4%. 84 pairs are right only with the stance score and 1 only with the Belief score (exact McNemar p = 4.5e-24).
- **Control: the rule alone.** The hand-written rule does the work, not the word weights. With no word weights (denial found = 0, none found = 1) it gets 164 right and 36 ties (82.0%, 95% interval 76.1% to 86.7%). With a tie as half, the rule alone gets 182 and the full stance score 177. On the KJV denial verses the rule alone has AUC 0.9826 and the full score 0.8757.
- **Denied fear, a weak result:** the rule now turns the score of "I am not afraid" (0.24 before, 0.84 now). On 60 new blind pairs, denied fear against plain fear, it is right in 36 of 60 (95% interval 47.4% to 71.4%, so chance is not ruled out). The Belief score alone gets 23. The rule alone gets 18 right and 41 ties. It misses forms such as "far from afraid", "free of fear" and "nothing scares me". It also reads some stated fear as denied: "He did not hide his fear" scores 0.80. The rule was not changed after this run.
- **Weak spots:** by denial word, 20 pairs each: "cannot" 14, "refuse" 16, "not" 16, "stopped" 17, "lost" 17.
- **Limit:** an AI wrote both sets of pairs, so they are simpler than real speech. On KJV denial verses the AUC goes from 0.5235 to 0.8757, but the rule also helped to define those verses. That number is not independent proof.
- **Use:** `python3 -m ppl.lines FILE` gives 1 row for each sentence. It scores text, never a person.
- **Next target:** 100 words rated by 3 people. Data: [data/stance_pairs.tsv](data/stance_pairs.tsv), [data/fear_pairs.tsv](data/fear_pairs.tsv), results: [results/stance.json](results/stance.json).

## Layout
- `words/` word library: data, scale, model and `page.html` (ppl.braylo.si/words)
- `rust/src/engine.rs` T-score, Fibonacci rounds, prime gate, verdict (port of `ppl/engine.py`)
- `rust/src/scenarios.rs` scenario generator · `montecarlo.rs` Study S runner · `boot.rs` bootstrap CIs, AUC · `stats.rs` Wilson CI
- `rust/tests/parity.rs` Rust matches the Python bit for bit (`scripts/export_parity.py` writes the fixture)
- `js/ppl-engine.js` browser/Node port, `js/parity.test.js` checks it against the Python outputs · `js/ppl-belief.js`, `js/ppl-stance.js` text scores · `demo/` the scorer used on the paper (ppl.braylo.si)
- `ppl/` Python reference · `scripts/run_montecarlo.py` Python runner and figures · `scripts/engine_ablation.py` engine without the prime gate · `scripts/belief_controls.py`, `belief_baselines.py`, `belief_negation.py`, `belief_label_audit.py` Belief score controls · `scripts/words_usas.py` outside check of the word library · `results/` saved outputs
- `docs/PPL-3.0-spec.md` Belief score spec · [docs/related-work.md](docs/related-work.md) outside papers and how this work differs

## Run
```bash
cd rust && cargo test --release && cargo run --release --bin montecarlo
pip install -r requirements.txt && python3 -m pytest tests
```

## License
MIT. Cite this repository's `CITATION.cff` for the paper.
