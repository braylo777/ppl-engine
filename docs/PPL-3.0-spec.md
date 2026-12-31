# PPL-3.0: the Belief score

Status: built 2026-12-11 on branch `ppl-3.0`. The v1 engine (`ppl/engine.py`, `rust/`) is not changed.

## 1. The question

> How many possible combinations of the Living Word are stored within the seed of the English alphabet?

The seed is the 26 letters. The Living Word is measured on the King James Version (KJV).
Source text: Project Gutenberg eBook #10, public domain, saved as `data/kjv.txt`.

## 2. The scale

| Value | Name | Meaning |
|---|---|---|
| 1 | Belief | TRUE |
| 0 | Fear | FALSE |

Every text gets one number from 0 to 1. A text with no known word gets 0.5.

The score measures closeness to Scripture's own belief and fear passages. It is not a fact check.

## 3. The counts

All numbers come from `data/belief_weights.json`. Run `python3 scripts/build_belief_weights.py` to make them again.

| # | Count | Value |
|---|---|---|
| 1 | Different words the 26 letters form in the KJV | 12,546 |
| 2 | Total words | 789,645 |
| 3 | Total letters | 3,220,637 |
| 4 | Share of all possible letter strings that the KJV uses, by word length | see table |

Base: 31,102 verses in 66 books. A possessive `'s` is removed before the count.

| Letters (n) | KJV words | Possible strings (26^n) | Share used |
|---|---|---|---|
| 1 | 3 | 26 | 11.5% |
| 2 | 39 | 676 | 5.77% |
| 3 | 307 | 17,576 | 1.75% |
| 4 | 1,093 | 456,976 | 0.239% |
| 5 | 1,719 | 11,881,376 | 0.0145% |
| 6 | 2,172 | 308,915,776 | 0.000703% |
| 7 | 2,202 | 8,031,810,176 | 0.0000274% |
| 8 | 1,786 | 208,827,064,576 | 8.55e-7% |
| 9 | 1,381 | 5,429,503,678,976 | 2.54e-8% |
| 10 | 922 | 26^10 | 6.53e-10% |
| 11 | 502 | 26^11 | 1.37e-11% |
| 12 | 239 | 26^12 | 2.50e-13% |
| 13 | 107 | 26^13 | 4.31e-15% |
| 14 | 42 | 26^14 | 6.51e-17% |
| 15 | 22 | 26^15 | 1.31e-18% |
| 16 | 8 | 26^16 | 1.83e-20% |
| 17 | 1 | 26^17 | 8.82e-23% |
| 18 | 1 | 26^18 | 3.39e-24% |

The longest KJV word has 18 letters. The words of 1 to 18 letters add up to 12,546.

## 4. The formula

1. Split the text into words (letters A to Z only, lower case).
2. Join 2 phrases into 1 token each:
   - "fear of the LORD", "fear God", "feareth the LORD" become `fearlord`.
   - "fear not", "fear ye not", "be not afraid", "not be afraid" become `fearnot`.
3. Look up the weight of each known word.
4. `score = 1 / (1 + e^(-mean weight))`.

The weight of a word is:

`w = ln((belief_count + 1) / (belief_total + V)) - ln((fear_count + 1) / (fear_total + V))`

- `belief_count` = uses of the word in the Belief training verses.
- `fear_count` = uses of the word in the Fear training verses.
- `V` = number of different words in the two sets.
- A word needs 5 uses to get a weight. 644 words have a weight.

## 5. The verse sets (our rules)

| Set | A verse is in the set when it has | Verses |
|---|---|---|
| Belief (1) | believ*, belief, faith* (not faithless), trust*, hope*, "fear not", "be not afraid", "not be afraid", or the fear of the LORD | 1,061 |
| Fear (0) | fear*, afraid, doubt*, dread*, terror*, dismay* | 518 |

- A verse with a Belief word and a Fear word is in neither set.
- "The fear of the LORD" counts as Belief (reverence, not dread). This is a default. Braylo can change it.
- "not be afraid" was added to the plan's list. The KJV uses it for belief (Psalm 91:5).

## 6. The test

- Test set: 20% of the labelled verses (222 Belief, 115 Fear). Rule: `sha256("777:<verse index>") mod 5 == 0`.
- The weights use the other 80% only (1,242 verses).
- The words that define the sets are removed from each test verse before the score.
- Result on this split: AUC = 0.8329. Bar: 0.80. Command: `python3 scripts/build_belief_weights.py --eval`.
- Result on 20 other splits (seeds 1 to 20): mean 0.8072, sd 0.0236, min 0.7497, max 0.8472.
- Split 777 is above the mean. Quote the mean, about 0.81, with this limit: without near copies of training verses it is 0.7977, below the bar.

AUC 0.81 means: take 1 Belief verse and 1 Fear verse at random. The Belief verse gets the higher score about 81 times in 100.

### Controls: Testament and book

Most Belief verses with a label are in the New Testament (599 of 1,061). Most Fear verses are in the Old Testament (397 of 518).
So part of the AUC can come from the Testament and not from Belief or Fear. These controls measure that.
Command: `python3 scripts/belief_controls.py` (writes `results/belief_controls.json`; `--check` runs it again).

| Control | AUC | Belief, Fear verses in the test |
|---|---|---|
| Split 777, 95% interval | 0.7793 to 0.8797 | 222, 115 |
| "Is the verse in the New Testament?" alone, no words read, split 777 | 0.7108 | 222, 115 |
| The same question, all labelled verses | 0.6655 | 1,061, 518 |
| Split 777, Old Testament verses only | 0.7867 | 84, 92 |
| Split 777, New Testament verses only | 0.8034 | 138, 23 |
| Train on the Old Testament, test on the New | 0.7177 | 599, 121 |
| Train on the New Testament, test on the Old | 0.6707 | 462, 397 |
| 10 splits, 13 whole books held out | mean 0.7937 (0.7245 to 0.8314) | changes per split |
| 10 splits, whole books held out by the hash rule | mean 0.7654 (0.7012 to 0.8124) | changes per split |

- Old Testament = books 1 to 39. New Testament = books 40 to 66. The anchor words are removed from each test verse.
- 13 whole books: `random.Random(seed).sample(range(1, 67), 13)`, seeds 1 to 10. Hash rule: `sha256("<seed>:<book>") mod 5 == 0`, seeds 1 to 10.
- Interval: 2,000 bootstrap resamples, `random.Random(777)`. Belief and Fear verses are drawn separately.
- The score still separates Belief from Fear inside each Testament. It gets weaker when it learns on 1 Testament and is tested on the other: both values are below the 0.80 bar.
- The means of the whole-book splits are also below 0.80. The random verse split puts verses of the same book in both parts, which can raise its AUC.

### Baselines: other scores on the same 20 splits

Splits: seeds 1 to 20. The anchor words are removed. AUC 0.5 = chance.

| Score | Mean AUC | sd | Above PPL-3.0 |
|---|---|---|---|
| Logistic regression on words and word pairs | 0.836 | 0.018 | 19 of 20 splits |
| **PPL-3.0** | 0.807 | 0.024 | |
| Multinomial Naive Bayes on words | 0.798 | 0.021 | 2 of 20 splits |
| Logistic regression on words | 0.790 | 0.023 | 3 of 20 splits |
| Book of the verse, no words read | 0.723 | 0.034 | |
| Verse length, short = Belief | 0.571 | 0.029 | |

- A word-pair regression scores higher (0.836).
- PPL-3.0, book and length: `python3 scripts/belief_controls.py`. The 3 trained models: `python3 scripts/belief_baselines.py` (scikit-learn 1.4.2; `--check` allows a change of 0.005).

### Label audit: wrong labels and near copies

Command: `python3 scripts/belief_label_audit.py`. Same 20 splits. No weight in `data/belief_weights.json` changes.

| Test | Mean AUC | sd |
|---|---|---|
| All labelled verses | 0.8072 | 0.0236 |
| Without 97 of the 518 Fear verses, flagged for a denial word near the fear word | 0.8154 | 0.0240 |
| Without the test verses that nearly copy a training verse (mean 20 per split) | 0.7977 | 0.0255 |

- The flag is broad: it also takes out verses that do state fear. No person read the 97 verses.
- Near copy: the 2 verses share half or more of their different words, anchor words removed. Without them the mean is below the 0.80 bar, so part of the AUC comes from repeated text.

## 7. Limits

- The test is on KJV verses. The stance score, which uses these weights, was also tested on 200 + 60 modern sentence pairs written by an AI (`scripts/stance_eval.py`). There is no test yet on modern text by people or on AI replies.
- 644 words have a weight. Modern text has many words with no weight. The `coverage` value shows the share of known words.
- The score finds the topic, not the stance (AUC 0.52, 83 verses). It does not separate 83 verses with "not believe", "no/not faith" or "no/not hope" from the other 978 Belief verses. 95% interval: 0.466 to 0.584. Command: `python3 scripts/belief_negation.py`.
  - A person did not check this list. An AI read the 83 verses: 4 of them do not deny belief or hope, and 7 more warn against a false claim. Without the 4, the AUC is 0.531. Without all 11, it is 0.530.
- Only the phrases in section 4 handle "not". "I do not believe" scores 0.769, on the Belief side.
- The 0.5 line finds 87% of Belief verses and 53% of Fear verses. So 47% of Fear verses score as Belief. These shares come from a 5-fold cross-fit on all 1,061 Belief and 518 Fear verses: no verse is scored by weights that read it.
- The 2 verse sets come from word rules that we wrote. A different rule gives different weights.
- The score is the mean of word weights. Word order is not used.
- Only the letters A to Z count. A letter with an accent splits the word ("café" becomes "caf").
- "fear not God" and "fear not the LORD" are not joined. They score as Fear.

## 8. Files

| File | Use |
|---|---|
| `ppl/belief.py` | Python scorer (reference) |
| `js/ppl-belief.js` | JavaScript port, 0 dependencies |
| `scripts/build_belief_weights.py` | builds weights and counts; `--eval`; `--fixture` |
| `scripts/belief_controls.py` | Testament and book controls, 2 simple baselines, hit rates at 0.5; writes `results/belief_controls.json`; `--check` |
| `scripts/belief_label_audit.py` | flagged Fear verses and near copies; writes `results/belief_label_audit.json`; `--check` |
| `scripts/belief_baselines.py` | 3 trained baselines (scikit-learn); writes `results/belief_baselines.json`; `--check` |
| `scripts/belief_negation.py` | the 83 "not believe" verses; writes `results/belief_negation.json`; `--check` |
| `data/kjv.txt` | KJV source text |
| `data/belief_weights.json` | weights, counts, AUC |
| `tests/test_belief.py` | 8 tests |
| `tests/test_belief_controls.py` | 1 test: a fresh run equals the saved controls |
| `js/belief.test.js` | JS matches Python on 500 verses |
