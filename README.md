# SMS Spam Detection

A machine learning project that classifies SMS text messages as **spam** or **ham** (legitimate),
built on the classic [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
dataset.

The full workflow — loading, EDA, preprocessing, feature extraction, model training, and
evaluation — lives in a single, runnable notebook:
[`notebook/sms-spam-detection.ipynb`](notebook/sms-spam-detection.ipynb).

## Project structure

```
sms-spam-detection/
├── data/
│   └── smsspamcollection.zip   # original UCI dataset archive (read directly, no manual extraction)
├── notebook/
│   └── sms-spam-detection.ipynb
├── requirements.txt
└── README.md
```

## Dataset

- 5,572 SMS messages labeled `ham` (4,825) or `spam` (747) — about 86.6% / 13.4%.
- Source: UCI Machine Learning Repository, SMS Spam Collection v1.
- The notebook reads the tab-separated data directly out of `data/smsspamcollection.zip`
  with `pandas` + `zipfile`, so nothing needs to be unzipped by hand to reproduce results.

## Methodology

1. **EDA** — inspect class balance and message structure.
2. **Exploratory feature engineering** — word count, presence of currency symbols, presence
   of digits (used for insight only; the trained models use TF-IDF text features).
3. **Text cleaning** — a single `clean_text()` function (lowercasing, non-alphabetic
   character removal, stopword removal, lemmatization) used consistently everywhere text is
   processed: building the training corpus, the test corpus, *and* live predictions.
4. **Train/test split first** — the data is split 80/20 (stratified) **before** any
   oversampling or vectorization, so no information from the test set leaks into training.
5. **Oversampling the training set only** — the minority (spam) class is oversampled with
   replacement up to the ham count, applied strictly to the training split. The test set is
   left at its natural, real-world class distribution.
6. **TF-IDF vectorization** — fit only on the training corpus (`max_features=500`), then
   used to transform the test corpus.
7. **Two models trained and compared**: Multinomial Naive Bayes and a Decision Tree
   classifier.

### Reproducibility notes

A few small engineering details worth calling out (none of these change the features,
vectorizer, or algorithms used):

- The train/test split is **stratified** on the label, so both splits keep the dataset's
  real 86.6% / 13.4% ham/spam ratio.
- The training-set oversampling step uses a fixed `random_state`, so re-running the
  notebook reproduces the same resampled training set.
- `predict_spam()` takes an optional `model` argument (defaulting to the trained Naive
  Bayes model), so either trained model can be used for a quick prediction without editing
  the function.

## Results

Evaluated on the held-out, untouched 20% test split (966 ham / 149 spam):

| Model | Accuracy | Spam Precision | Spam Recall | Spam F1 |
|---|---|---|---|---|
| Multinomial Naive Bayes | 0.93 | 0.67 | 0.92 | 0.77 |
| Decision Tree | 0.95 | 0.77 | 0.85 | 0.81 |

Naive Bayes catches more actual spam (higher recall) at the cost of more false positives;
the Decision Tree is more precise but misses slightly more spam. Which trade-off matters
more depends on the use case (e.g. missing spam vs. misflagging a real message).

These numbers come from a leakage-free evaluation: the test set was held out before any
oversampling or vectorization, so it reflects performance on genuinely unseen data at the
real-world class distribution.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate      # on Windows
# source .venv/bin/activate # on macOS/Linux

pip install -r requirements.txt
```

The notebook downloads the NLTK `stopwords` and `wordnet` corpora on first run via
`nltk.download(...)`.

## Running

```bash
jupyter notebook notebook/sms-spam-detection.ipynb
```

Run all cells top to bottom. The last section demonstrates live predictions on new
messages using the trained Naive Bayes model.

## Limitations & possible extensions

- TF-IDF is capped at 500 features for speed/simplicity; a larger vocabulary or n-grams
  could improve results further.
- Oversampling by duplication is simple but doesn't add new information; techniques like
  SMOTE (on the TF-IDF vectors) are a natural next step.
- Only two classical models are compared here; logistic regression, linear SVM, or a
  small neural/transformer-based classifier would make interesting additional baselines.
- The exploratory features (word count, currency symbols, digit presence) are computed
  for insight but not currently fed into the trained models — combining them with the
  TF-IDF features is a possible improvement.
