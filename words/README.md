# Spiritual Equity Model: word library

Part of [PPL](../README.md), by [Braylo](https://braylo.si).

**UNTESTED: no person has checked these values yet. AI gave them. They describe words, never a person.**

68,847 English words, each with a value from 0 to 0.75. The value answers 1 question: how much does the word point to God as the source?

**[Search the words, data and tests: ppl.braylo.si/words](https://ppl.braylo.si/words)**

| Value | Meaning | Examples |
|---|---|---|
| 0 | Everyday talk | chair, banana |
| 0.25 | Reaches for more, source not named | longing, seek |
| 0.50 | States a truth, or teaches about God or Scripture | doctrine, gospel |
| 0.75 | Gives God credit or thanks, or yields to Him | worship, hallelujah |

The scale has a level 1, for a quote of Jesus' own words as one with the Father. No single word gets it. Full rules: [scale.md](scale.md).

## How the values were made
- 4,500 words were scored directly by 2 separate readings of 1 AI model family, Claude ([prompt](reader-prompt.txt)).
- The 4,500 words are not a random sample of English. The `cell` column of `data/labels-4500.csv` names the group of each word:

| Cell | Words | Words with a label above 0 |
|---|---|---|
| NEAR | 3,000 | 708 |
| COMMON | 1,000 | 22 |
| REST | 484 | 12 |
| CHECK | 16 | 12 |

- The other 64,347 values are predicted from those words with word vectors ([model.py](model.py)).
- Each row says `labeled` or `predicted`, and gives a low and a high value.

## Results
All word tests compare the model with AI labels, not with people.

| Test | Result | Bar |
|---|---|---|
| Agreement of the 2 AI readings, 4,500 words (Krippendorff alpha) | 0.872 | 0.667 |
| Faith word above everyday word, 900 unseen words (AUC) | 0.915 | 0.90 |
| Right order among faith words (Spearman) | 0.519 | 0.50 |
| Mean error, all 900 unseen words | 0.076 | 0.10 or less |
| Mean error, words with a label of 0.50 or more | 0.172 | 0.25 or less |
| Control: mean error if every word gets 0, 900 words (model: 0.0756) | 0.0746 | none |
| Control: 95% interval of the AUC, 900 words | 0.884 to 0.942 | none |
| Control: 95% interval of the Spearman, 152 faith words | 0.402 to 0.619 | none |
| Control: AUC inside a cell | NEAR 0.920 (140 faith words of 600), COMMON 0.688 (7 faith words of 200) | none |

- **On the mean error of all 900 words, the model does not beat the answer 0.** Most of these words have the label 0.
- On words with a label of 0.50 or more, the model does better: 0.172 against 0.518 for the answer 0.
- The low ends of the 2 intervals are below the bars (0.90 and 0.50). COMMON has only 7 faith words, so its AUC is not exact.
- The intervals use 2,000 bootstrap resamples, seed 777. The controls were added after the test, so they have no bar. Command: `python3 tests/test_words.py`.

This is the second word model. The first one failed its test. The 900 test words were the same in both rounds, and the word question, the model and some bars were changed after the first fail. Read these results with that in mind.

## Check against an outside word list: PASS (2026-12-31)
USAS is a list of English words with topic categories set by language experts. Question: do its religion words (category S9, religion and the supernatural) get higher values here than its other words? The rule and the bar (AUC 0.80 on both sets) were committed before the first run.

| Set | Words in USAS | Religion words | AUC | 95% interval |
|---|---|---|---|---|
| Predicted words | 20,811 | 288 | 0.912 | 0.892 to 0.930 |
| 900 test words | 807 | 35 | 0.956 | 0.926 to 0.979 |
| Control: predicted words of the same frequency | 1,704 | 284 | 0.905 | 0.884 to 0.925 |
| Control: test words of the same frequency | 210 | 35 | 0.909 | 0.853 to 0.956 |

- **Limit:** USAS gives expert topic categories, not human ratings. The result shows that the values find the religion topic. It does not show that a value such as 0.50 is right. The library stays UNTESTED by people.
- Control: each religion word against the 5 other words with the nearest frequency rank in GloVe 6B. 4 religion words are not in GloVe.
- Source: USAS English lexicon, [UCREL/Multilingual-USAS](https://github.com/UCREL/Multilingual-USAS) at `d2b639e`, licence CC BY-NC-SA 4.0. The list is not in this repository; only totals are published.
- Command: `python3 scripts/words_usas.py semantic_lexicon_en.tsv glove.6B.zip --check`. Results: [results/words_usas.json](../results/words_usas.json).

## What failed
- **A small model for whole sentences.** On real speech it scored 10.8% of everyday lines over 0.30 (bar: 3% or less). On 40 lines rated by 1 person it reached 0.46. A plain search for words such as "God" reached 0.63.
- **Claude as a reader of whole lines.** It reached 0.60 on the same 40 lines (bar: 0.64).
- So this repository has no sentence scorer. Do not add up word values to score a talk: that was not tested here.

## How it fits with PPL
- The PPL-3.0 Belief score answers: does this text sound like Fear (0) or Belief (1)? It is learned from the King James Version.
- This library answers: does this word point to God as the source (0 to 0.75)? It is scored by AI.
- The 2 numbers measure different things. Never add them or use one for the other.
- The verdict engine does not use this library.

## Limits
- Values show the faith sense of a word, also when the everyday sense is more common. "Love" has 0.50.
- Predicted values can be wrong. In the 900-word test, "hallelujah" was predicted at 0.38 and its label is 0.75.
- The scale was built around Christian faith. Words of other religions get values from the same scale. A value says nothing about whether a belief is true.
- Do not use it to score, rank or judge a person.

## Run
```bash
python3 -m pytest tests/test_words.py   # from the top folder
python3 words/model.py PATH/glove.6B.zip
```
`glove.6B.zip` (822 MB) comes from https://nlp.stanford.edu/projects/glove/.

## License
Code: MIT ([LICENSE](../LICENSE)). Word list: CC BY 4.0. Data sources: [NOTICE.md](NOTICE.md). `page.html` is the live page. Its shared style files live on ppl.braylo.si.
