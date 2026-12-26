# Related work

5 outside papers, each with 1 difference from this repository. Read on 2026-12-25: the abstract page of papers 1 to 4, the full article page of paper 5.

## Word weights from 2 sets of text (PPL-3.0 Belief score)

1. Monroe, Colaresi, Quinn (2008). *Fightin' Words: Lexical Feature Selection and Evaluation for Identifying the Content of Political Conflict*. Political Analysis 16(4). [doi 10.1093/pan/mpn018](https://doi.org/10.1093/pan/mpn018)
   - They find the words that separate political groups and measure how much each word matters, with Bayesian shrinkage and regularization.
   - **Difference:** PPL-3.0 uses a plain log ratio with 1 added to each count and a minimum of 5 uses. It has no Bayesian model of the word weights.

2. Hamilton, Clark, Leskovec, Jurafsky (2016). *Inducing Domain-Specific Sentiment Lexicons from Unlabeled Corpora*. [arXiv 1606.02820](https://arxiv.org/abs/1606.02820)
   - They start from small sets of seed words and spread the labels over word vectors to make a word list for 1 domain.
   - **Difference:** PPL-3.0 also starts from seed words, but it uses them to label Bible verses and then counts words. It uses no word vectors.

## Word values from AI (word library)

3. Conde and others (2025). *Adding LLMs to the psycholinguistic norming toolbox: A practical guide to getting the most out of human ratings*. [arXiv 2509.14405](https://arxiv.org/abs/2509.14405)
   - They estimate word values with language models and check them against human ratings. For word familiarity the Spearman correlation with people is 0.8 (base models) and 0.9 (fine-tuned models).
   - **Difference:** The word library has no human ratings yet. Its Spearman of 0.519 compares a word-vector model with AI labels, so the 2 results cannot be compared.

4. Conde and others (2025). *Psycholinguistic Word Features: a New Approach for the Evaluation of LLMs Alignment with Humans*. [arXiv 2506.22439](https://arxiv.org/abs/2506.22439)
   - They compare language models with human ratings of 13 word features, from the Glasgow and Lancaster norms.
   - **Difference:** They measure how well models match people on known features. The word library has 1 new feature (does the word point to God as the source?) and no human norm to match.

## Religion and word counts

5. Chen, Huang (2019). *Christians and Buddhists Are Comparably Happy on Twitter: A Large-Scale Linguistic Analysis of Religious Differences in Social, Cognitive, and Emotional Tendencies*. Frontiers in Psychology 10. [doi 10.3389/fpsyg.2019.00113](https://doi.org/10.3389/fpsyg.2019.00113)
   - They count words in fixed categories (LIWC) in tweets of 10,000 Christians and 10,000 Buddhists, and in excerpts of sacred texts.
   - **Difference:** They compare groups of people. PPL learns its weights from 1 book, the King James Version, and makes no claim about any person or group.
