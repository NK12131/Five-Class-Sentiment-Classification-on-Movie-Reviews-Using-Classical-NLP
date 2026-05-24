# 🎬 Movie Review Sentiment Classification

> NLP-based sentiment analysis on Rotten Tomatoes movie reviews using classical machine learning built as part of a Kaggle competition.

---

## Overview

This project classifies the sentiment of movie review phrases into five categories from *Negative* to *Positive*  using a range of NLP preprocessing techniques and supervised ML models. The dataset draws from Socher et al.'s Stanford Sentiment Treebank and Pang & Lee's movie review corpus.

The goal: build a robust, interpretable sentiment classifier that generalizes well across review styles and vocabulary.

---

## Dataset

| Split | Description |
|-------|-------------|
| Train | Labeled phrases with sentiment scores (0–4) |
| Test | Unlabeled phrases for Kaggle submission |

Sentiment labels span: `Negative · Somewhat Negative · Neutral · Somewhat Positive · Positive`

---

## Pipeline

### 1. Preprocessing

- **Punctuation removal**: regex-based noise reduction
- **Stop word filtering**: expanded NLTK stopword list removes low-signal tokens
- **Tokenization + Lemmatization**: words reduced to base forms for consistency
- **Bigram generation**: captures adjacent word relationships (e.g., *"not good"*)

### 2. Feature Engineering

| Feature | Description |
|---------|-------------|
| Unigrams (BoW) | Word frequency and presence |
| Bigrams | Adjacent word pair co-occurrence |
| POS Tags | Grammatical role of each token |
| Sentiment Lexicon | Prebuilt polarity scores per word |

### 3. Models Evaluated

- Naïve Bayes
- Decision Tree
- Support Vector Machine (SVM)
- Random Forest

All models evaluated using **5-fold cross-validation** across accuracy, precision, recall, and F1-score.

---

## Key Findings

- **Unfiltered unigrams + bigrams** were the strongest feature set overall
- **Filtered features** improved Decision Tree and Random Forest performance by reducing noise
- **Sentiment lexicon features** offered targeted boosts in edge-case classification
- **POS tagging** improved accuracy selectively — most impactful for negation and modifier detection
- **SVM** consistently outperformed other classifiers across feature combinations


## Challenges

- Custom feature extraction functions required careful integration with `scikit-learn` pipelines
- Preprocessing choices (especially stop word lists) had outsized downstream effects on model quality
- Class imbalance across sentiment labels required attention during evaluation

---

## Future Work

- [ ] Explore transformer-based models (BERT, RoBERTa) for improved contextual understanding
- [ ] Add negation handling in preprocessing
- [ ] Hyperparameter tuning with GridSearchCV
- [ ] Ensemble methods combining top-performing classifiers

---

## References

- Socher, R. et al. (2013). *Recursive Deep Models for Semantic Compositionality over a Sentiment Treebank.* EMNLP.
- Pang, B. & Lee, L. (2005). *Seeing stars: Exploiting class relationships for sentiment polarization.* ACL.

---

