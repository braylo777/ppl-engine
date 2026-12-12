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
- Split 777 is above the mean. Quote the mean: about 0.81.

AUC 0.81 means: take 1 Belief verse and 1 Fear verse at random. The Belief verse gets the higher score about 81 times in 100.

## 7. Limits

- The test is on KJV verses. There is no test yet on modern text or on AI replies.
- 644 words have a weight. Modern text has many words with no weight. The `coverage` value shows the share of known words.
- Only the phrases in section 4 handle "not". "I do not believe" still scores as Belief.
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
| `data/kjv.txt` | KJV source text |
| `data/belief_weights.json` | weights, counts, AUC |
| `tests/test_belief.py` | 8 tests |
| `js/belief.test.js` | JS matches Python on 500 verses |
