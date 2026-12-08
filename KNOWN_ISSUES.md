# Known issues in the original thesis

My undergraduate thesis (Universitas Gadjah Mada, 2025) used a pre-trained BERT model to keep only
the Google Play reviews whose star rating it agreed with, then trained an RNN/LSTM hybrid to predict
the star from the review text. The thesis was defended and I graduated. This file lists what I
would fix. For each issue it cites the code, and the thesis page where the thesis explains or claims
the thing in question. A v2 rework is planned in [`docs/ROADMAP.md`](docs/ROADMAP.md); nothing
below is fixed yet unless it says so.

**How to read the citations**

- *Code*: notebook name and cell index, counted from 0. The cell index is the same in
  [`legacy/`](legacy/) (outputs stripped) and on the
  [`main`](https://github.com/farisznafis/unbiased-rating-calculation/tree/main) branch
  (commit `a379965`, the thesis as submitted), where the saved outputs quoted below live.
- *Thesis*: Nafis, F. Z. (2025), *Klasifikasi Rating Aplikasi Berdasarkan Ulasan Teks dengan Anotasi
  BERT dan Hibridisasi dari RNN dengan Bidirectional LSTM*. The PDF is not in this repo. Pages are
  the printed page numbers. The thesis numbers two sections "6.4"; I cite subsection numbers as
  printed.
- "Computed" marks a number I derived here from files on `main` or from the thesis's figures.
  The thesis numbers themselves are collected in [`docs/RESULTS.md`](docs/RESULTS.md).

## Summary

| ID | Issue | Severity | Affects reported results? |
|---|---|---|---|
| [A1](#a1--circular-label) | "Unbiased" means "agrees with one BERT model" | critical | yes |
| [A2](#a2--disagreeing-reviews-are-removed-before-the-split) | Disagreeing reviews removed before the split, so the test set has none | critical | yes |
| [A3](#a3--vader-pipeline-writes-polarity-to-the-wrong-rows) | VADER pipeline writes polarity to the wrong rows | major | no |
| [A4](#a4--a-63-word-vocabulary-and-4-dimensional-embeddings) | 63-word vocabulary and 4-dimensional embeddings | major | yes |
| [A5](#a5--roberta-with-an-untrained-head) | RoBERTa with an untrained head | minor | no |
| [A6](#a6--gaussian-naive-bayes-on-padded-token-ids) | Gaussian Naive Bayes on padded token IDs | minor | no |
| [A7](#a7--preprocessing-deletes-negations-and-emoji) | Preprocessing deletes negations and emoji | major | yes |
| [A8](#a8--3-counted-as-positive-in-the-same-side-filter) | 3★ counted as positive in the "same side" filter | minor | no |
| [A9](#a9--the-sample-is-the-first-20000-rows-not-a-random-one) | The sample is the first 20,000 rows, not a random one | major | yes |
| [A10](#a10--no-deduplication-before-the-split) | No deduplication before the split | major | likely |
| [A11](#a11--checkpoint-choice-and-metrics) | Checkpoint chosen on validation; one run; no ordinal metric | major | yes |
| [A12](#a12--repo-hygiene) | Repo hygiene: LFS outputs, pickles, local paths, broken pins | minor | no |
| [T1](#t1--the-thesis-pipeline-and-its-results-are-not-in-the-repo) | The thesis pipeline and its results are not in the repo | critical | yes |
| [T2](#t2--the-vocabulary-size-was-chosen-on-the-test-set) | The vocabulary size was chosen on the test set | major | yes |
| [T3](#t3--the-comparison-with-the-reference-paper-is-not-like-for-like) | The comparison with the reference paper is not like for like | major | yes |
| [T4](#t4--filtered-and-unfiltered-results-are-compared-as-if-comparable) | Filtered and unfiltered results are compared as if comparable | major | yes |
| [T5](#t5--the-curves-show-overfitting-the-text-says-there-is-none) | The curves show overfitting; the text says there is none | minor | no |
| [T6](#t6--the-motivating-example-is-a-case-the-method-cannot-catch) | The motivating example is a case the method cannot catch | major | no |
| [T7](#t7--class-imbalance-hides-behind-accuracy) | Class imbalance hides behind accuracy | major | yes |
| [T8](#t8--the-thesis-gives-two-dataset-sizes-neither-matches-the-files) | The thesis gives two dataset sizes; neither matches the files | minor | no |
| [T9](#t9--the-method-text-contradicts-itself) | The method text contradicts itself | minor | no |

A = item from the audit in [`docs/ROADMAP.md`](docs/ROADMAP.md#2-audit-of-the-original-thesis) §2.
T = found by comparing the thesis with the code.

---

## Audit items

### A1 — Circular label

**Severity:** critical

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cell 18 keeps a review only if the user's
star equals BERT's; [`sentiment-bilstm-test.ipynb`](legacy/sentiment-bilstm-test.ipynb) cell 2 trains on
BERT's output.
```python
if (X_data[data] not in X) and Y_data[data] == Y_score[data]:  # ds_type3, cell 18
    Y.append(Y_score[data])  # bilstm, cell 2
```

**In the thesis:** §4.4.2.1, p. 48: BERT is used "untuk menghasilkan rating bintang yang lebih
objektif" (to produce more objective star ratings), although Table 4.3 on the same page gives it
67% exact accuracy in English. §6.1, p. 79 drops "This is very helpful" (user 3★, BERT 5★) as biased.

**What happens:** A review counts as "unbiased" only if BERT predicts the same star. The LSTM trains
and tests on those reviews. Nothing shows that disagreeing with BERT means the star is wrong.

**Why it matters:** Every test number measures agreement with BERT and is bounded by it. An honest 3★
"This is very helpful" is thrown away.

**Evidence:** BERT matched the user's exact star on 8,160 of 19,996 scored reviews (40.8%): the
diagonal of `ds_type3.ipynb` cell 10, over 19,999 rows looped minus 3 errors (cell 6).

**v2:** Out-of-fold model scores (Phase 4) and a human-labelled gold set (Phase 5) replace BERT as
the reference.

### A2 — Disagreeing reviews are removed before the split

**Severity:** critical

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) filters in cell 18, then splits in cell 30.
```python
X_train, X_test, Y_train, Y_test = train_test_split(X_vec, Y, test_size=0.2, random_state=1)
```

**In the thesis:** §4.3, p. 45: "Sebelum dataset dibagi, proses anotasi sentimen dan komparasi
rating dilakukan" (Annotation and rating comparison happen before the split). Table 4.2, p. 46: the
12,404 kept reviews become 9,923 / 1,241 / 1,240.

**What happens:** Reviews where BERT and the user disagree are deleted first, so train, validation
and test hold only agreeing reviews.

**Why it matters:** The cases the project is about, where star and text disagree, never reach the
test set. The accuracy is measured on easy cases and says nothing about detecting mismatches.

**Evidence:** On `main`, 19,996 scored reviews become 6,669 (cell 18), then 667 test rows (cell 31).
13,327 reviews (66.6%) are never evaluated.

**v2:** Models are scored on all reviews, and the gold set samples both flagged and unflagged reviews
(Phase 5).

### A3 — VADER pipeline writes polarity to the wrong rows

**Severity:** major

**In the code:** [`sentiment-vader-test.ipynb`](legacy/sentiment-vader-test.ipynb) cell 11, run after
`shuffle(df)` in cell 8.
```python
review = df.iloc[i]["content"]  # by position
df.at[i, "polarity"] = sentiment["compound"]  # by index label
```

**In the thesis:** Not in the final method. The literature review (Bab II, p. 9) gives the rule this
notebook copies from Sadiq et al. (2021): "Jika rating aktual lebih dari 3 (> 3) dan memiliki
polaritas kurang dari -0.5 … rating yang bias." (Rating above 3 with polarity below −0.5 is biased.)

**What happens:** After the shuffle, position `i` and label `i` are different rows, so each score
lands on an unrelated review. The loop also starts at 2, so two rows are never scored.

**Why it matters:** The 10,552 reviews dropped as "biased" are an arbitrary set.

**Evidence:** Cell 11 prints compound 0.8977 for "Its amazing its super easy to use!❤️"; cell 12
shows that row stored as −0.3519. Cell 13 flags "Pleasant" (5★, −0.686) as biased. Cell 14: 10,552
rows.

**v2:** Phase 2 re-runs VADER with the bug fixed, as a baseline only.

### A4 — A 63-word vocabulary and 4-dimensional embeddings

**Severity:** major

**In the code:** Every LSTM/CNN notebook, e.g. [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cells 25 and 35.
```python
tokens_model = Tokenizer(num_words=64)
embedding_dim = 4
```

**In the thesis:** §4.6, p. 57: "num_words=64 … hanya 64 kata yang paling sering muncul dalam korpus
yang akan dipertimbangkan." (Only the 64 most frequent words are considered.) §6.3.1, p. 83: a review
becomes `[18, 8, 24, 1]` "dikarenakan parameter num_words yang hanya terbatas sampai 64" (because
num_words is limited to 64). Table 6.1, p. 82: embedding dimension 4.

**What happens:** Keras keeps only `num_words − 1` = 63 words; every other word is deleted. Each kept
word becomes 4 numbers.

**Why it matters:** Most sentiment words never reach the model. This applies to every 64-word number in
Tables 6.2–6.4.

**Evidence:** In `ds_type3.ipynb` cell 25 (a run without stopword removal), `'i'`, `'the'`, `'to'` take
ranks 1–3. `'fix'` (70), `'love'` (76) and `'problem'` (83) are cut.

**v2:** TF-IDF baselines and a fine-tuned transformer use the full vocabulary (Phases 2–3).

### A5 — RoBERTa with an untrained head

**Severity:** minor

**In the code:** [`sentiment-roberta-test.ipynb`](legacy/sentiment-roberta-test.ipynb) cells 3–4.
```python
model = AutoModelForSequenceClassification.from_pretrained("roberta-base")
    predicted_class = torch.argmax(logits).item()
```

**In the thesis:** Not in the thesis. RoBERTa is only named in the literature review (Bab II, p. 15)
as a model used by another study.

**What happens:** `roberta-base` has no sentiment head. Transformers adds a random 2-class head, so
predictions are 0 or 1, and they are compared with stars 1–5.

**Why it matters:** The 5.7% accuracy carries no information. It is not a baseline.

**Evidence:** Cell 8: every prediction falls in column 0 or 1; accuracy 0.0572. The exact-match filter
in cell 9 keeps 11,881 reviews, all of them 1★ (cell 12: `11881 0 0 0 0`).

**v2:** Phase 3 fine-tunes a transformer and scores it on the same split as the baselines.

### A6 — Gaussian Naive Bayes on padded token IDs

**Severity:** minor

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cells 32–34, where `X_train` is the padded
sequence of token IDs.
```python
classifier = GaussianNB()
classifier.fit(X_train, Y_train)
```

**In the thesis:** Not in the method or results. Naive Bayes appears only in the literature review
(Bab II, p. 10–11).

**What happens:** Each feature is "the word ID at position k", modelled as a Gaussian number. ID 30
is treated as close to ID 31, which means nothing.

**Why it matters:** The notebook accuracies (11–23%) say nothing about Naive Bayes on text.

**Evidence:** Cell 33: 665 of 667 validation reviews are predicted as class 3 (4★); accuracy 0.111
(cell 34). Always predicting the most common class (1★) would score 208 / 667 = 31.2%.

**v2:** TF-IDF + logistic regression baselines (Phase 2).

### A7 — Preprocessing deletes negations and emoji

**Severity:** major

**In the code:** [`ds_type3_l.ipynb`](legacy/ds_type3_l.ipynb) cell 10, the same in the other notebooks.
```python
all_stopwords.remove('not')
  review = re.sub('[^a-zA-Z]', ' ', str(X[i]))
```

**In the thesis:** §4.5.2, p. 55: "penghapusan semua karakter selain huruf alfabet" (removing every
character except letters). §5.5, p. 71 keeps "not" because it is "penting dalam perubahan makna
kalimat" (important for changing a sentence's meaning). The other negations stay in the NLTK list
(§4.5.1, p. 55).

**What happens:** NLTK's list contains `no`, `nor`, `don`, `doesn`, `isn`, `won` and more. The regex
splits "doesn't" into `doesn` + `t`, and both are stopwords. Emoji are deleted.

**Why it matters:** "doesn't work" becomes "work". Emoji, a strong signal in short reviews, are lost.

**Evidence:** [`sentiment-cnn-test.ipynb`](legacy/sentiment-cnn-test.ipynb) cell 2 output: "This app
doesn't work properly on my device" → `app work properly device`. Thesis Fig. 6.5, p. 83: "Excellent
app. Just love it 😍" → "excellent app love".

**v2:** Phase 1 keeps emoji and negations.

### A8 — 3★ counted as positive in the "same side" filter

**Severity:** minor

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cell 6 keeps "same side" reviews; cell 18
then keeps exact matches.
```python
        if Y_out >= 3 and Y_true >= 3:
        elif Y_out < 3 and Y_true < 3:
```

**In the thesis:** Algorithm 1 (§4.4.2.3, p. 54) and Fig. 5.4 (p. 70, `if Y_out == Y_true:`)
describe exact match only. §6.1, p. 79 agrees.

**What happens:** The code first groups 3★ with 4–5★, then filters to exact matches. For the
exact-match set the first step changes nothing. The BiLSTM and CNN notebooks, however, train on the
"same side" set directly.

**Why it matters:** In that set, a user's 3★ that BERT calls 5★ counts as agreement, and the BiLSTM
notebook then labels it 5★ (A1).

**Evidence:** `ds_type3.ipynb` cell 10: the same-side set (14,707 rows) holds 796 reviews rated 3★
by the user and 5★ by BERT, and 297 rated 5★ by the user and 3★ by BERT.

**v2:** Ordinal metrics, and binary F1 that excludes 3★ explicitly (Phase 2).

### A9 — The sample is the first 20,000 rows, not a random one

**Severity:** major

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cells 2–3.
```python
dataset = pd.read_csv("App_Reviews.csv", delimiter=",", nrows=20001)
df = shuffle(dataset)
```

**In the thesis:** §4.1, p. 42: "Dataset yang digunakan pada penelitian ini adalah 20000 baris pertama
dari gabungan 3 dataset" (The dataset is the first 20,000 rows of the 3 merged datasets), justified by
Islam et al. (2023), DS-3. Fig. 5.2, p. 69: `df = df.head(20000)`.

**What happens:** Rows are taken in file order and only then shuffled, so the sample is whatever the
first file holds.

**Why it matters:** Results describe a few apps, not "Google Play reviews", and the sample changes
with the order of the files (T1).

**Evidence (computed):** On `main`, the first 20,001 rows come from 18 apps, all Google's own
(Contacts, Dialer, Chrome, Docs, …). Star mix: 3★ 6,502, the others 3,226–3,509
(`ds_type3_l.ipynb` cell 2).

**v2:** Phase 1 loads all the data, splits it randomly with stratification, and adds a test set of
apps never seen in training.

### A10 — No deduplication before the split

**Severity:** major

**In the code:** [`sentiment-bilstm-test.ipynb`](legacy/sentiment-bilstm-test.ipynb) cells 2 and 14
filter, then split, with no dedup. `ds_type3.ipynb` dedups only inside cell 18's loop.
```python
X_train, X_test, Y_train, Y_test = train_test_split(X_vec, Y, test_size=0.2, random_state=1)
```

**In the thesis:** §4.5, p. 54–55 lists four cleaning steps (stopwords, punctuation, extra spaces,
lowercase); none removes duplicates. Fig. 5.4, p. 70 has no dedup either.

**What happens:** Identical short reviews land in both train and test.

**Why it matters:** The model is tested on texts it trained on. This inflates accuracy, mostly for
short positive reviews.

**Evidence (computed):** The 14,707-row same-side set contains 3,373 duplicate texts. Re-running the
notebook's split (`random_state=1`) gives 427 of 1,471 test reviews (29.0%) whose exact text is also in
train; "Good" alone accounts for 56. The repo's first 20,001 rows hold 4,401 duplicate texts.

**v2:** Phase 1 dedups by normalised text across splits.

### A11 — Checkpoint choice and metrics

**Severity:** major

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cell 37: two callbacks, same file pattern.
```python
checkpoint_acc = ModelCheckpoint(
    filepath=filepath, monitor="val_accuracy", verbose=1, save_best_only=True, mode="max"
)
checkpoint_loss = ModelCheckpoint(
    filepath=filepath, monitor="val_loss", verbose=1, save_best_only=True, mode="min"
)
```

**In the thesis:** Table 6.1, p. 82: "Callbacks: ModelCheckpoint (val_accuracy & val_loss)". §4.10,
p. 63–64 lists the metrics: accuracy, precision, recall, F1.

**What happens:** Each callback saves its own "best" model on validation. The thesis does not say
which checkpoint produced Tables 6.2–6.4. Each number is one run, one seed, no interval, no ordinal
metric.

**Why it matters:** Predicting 5★ for a 1★ review is worse than predicting 4★, but accuracy and F1
count both the same. With one run, gaps of a point or less (T3) cannot be told apart from noise.

**Evidence:** In Fig. 6.11 (p. 90), validation accuracy is ≈0.83 at epoch 3 and ≈0.80 at the last
epoch, so the choice of checkpoint moves the number by about 3 points.

**v2:** `metrics.py` with MAE, QWK, Spearman and bootstrap 95% CIs; the test set is used once per
final model (Phase 2).

### A12 — Repo hygiene

**Severity:** minor

**In the code:** `main` holds 7 notebooks (131 MB in Git LFS; `sentiment-vader-test.ipynb` alone is
105 MB from printing every row), 34 pickles, 112 model checkpoints, raw CSVs and `.DS_Store`. Outputs
show local paths such as `C:\Users\LENOVO\…` and `/Library/Frameworks/…`.
```python
%pip install -r requirements.txt
```

**In the thesis:** Not in the thesis.

**What happens:** Code, data and artifacts were mixed, and the notebooks depend on run order and on
local files.

**Why it matters:** Nobody can rebuild the results from a clean clone (see T1).

**Evidence:** `sentiment-vader-test.ipynb` cell 0: pip fails with `ResolutionImpossible`, because
`numpy==2.1.3` conflicts with `tensorflow==2.18.0`. Cells 19, 22 and 24 show `NameError` /
`EOFError` from out-of-order runs.

**v2:** Already done on this branch (Phase 0): no LFS, notebooks stripped, pinned dependencies,
pre-commit. Data moves to Kaggle / Hugging Face.

---

## Thesis vs. code

### T1 — The thesis pipeline and its results are not in the repo

**Severity:** critical

**In the code:** Every version of every notebook in the 29 commits of `main` uses the same
vocabulary size.
```python
tokens_model = Tokenizer(num_words=64)
```

**In the thesis:** The abstract (p. i) and §7.1 (p. 95) report 80.97% accuracy and 53.45% F1 with
`num_words = 1000` (Table 6.3, p. 89). Chapter 5 prints the code, e.g. Fig. 5.11 (p. 76):
`'models_fix/fix_bilstm_without_stem/25052025_model_bilstm-…-without-stem_12404.hdf5'`.

**What happens:** No committed notebook uses another `num_words`, has the 9,923 / 1,241 / 1,240
split, or matches Chapter 5. The 64-word model on `main` uses plain LSTM layers (`ds_type3.ipynb`
cell 35); the only BiLSTM run was interrupted at epoch 2 (`sentiment-bilstm-test` cell 19). The last
notebook commit is dated 2025-01-03; Fig. 5.11 names a May 2025 checkpoint.

**Why it matters:** Neither 80.97% nor 77.26% can be reproduced from this repo.

**Evidence:** The best of 112 checkpoint names shows validation accuracy 0.60; Fig. 6.11 shows
0.80–0.83. The data differs too. The thesis test set is 63.1% 5★ (782 / 1,240); the repo's
exact-match set is 24.0% 5★ (1,602 / 6,669, `ds_type3` cell 19). "game" is the thesis's 4th most
frequent word (1,572 uses, Fig. 6.4, p. 83) but appears 36 times in the repo's set (computed).

**v2:** Every number in v2 docs comes from a script output saved under `reports/` ([ROADMAP §7](docs/ROADMAP.md#7-principles)).

### T2 — The vocabulary size was chosen on the test set

**Severity:** major

**In the code:** Not in the repo (T1). The evidence is the thesis's own tables and figures.

**In the thesis:** §6.3.3, p. 89: "model dengan F1-score tertinggi yaitu pada setting num_words=1000
sebagai model dengan performa terbaik." (The model with the highest F1, num_words = 1000, is taken as
the best model.)

**What happens:** Table 6.3 holds test-set numbers: 77.26% = 958 / 1,240 and 80.97% = 1,004 / 1,240
are the diagonals of the test confusion matrices (Figs. 6.12, 6.13), whose macro-F1 is exactly 39.17%
and 53.45%. The winner is picked from these numbers and reported on the same test set. §6.3.2.5
(p. 87) picks stemming by accuracy, though no stemming has the higher F1 (40.06% vs 39.17%).

**Why it matters:** The headline is the best of four tries on the test set, so it is optimistic, and
the rule for choosing changes between steps.

**Evidence:** Arithmetic in [`docs/RESULTS.md`](docs/RESULTS.md#per-class-results-computed-from-figs-612-and-613).

**v2:** Tuning on validation only; the test set is evaluated once per final model ([ROADMAP §7](docs/ROADMAP.md#7-principles)).

### T3 — The comparison with the reference paper is not like for like

**Severity:** major

**In the code:** None. The Islam et al. numbers come from their paper.

**In the thesis:** §7.1, p. 95: "dengan peningkatan sekitar 6% untuk akurasi dan 0.2% untuk F1-score."
(An improvement of about 6% in accuracy and 0.2% in F1.) Table 6.4, p. 93.

**What happens:** The 71% / 38.9% baseline is copied from Islam et al. (2023), trained on their own
data and split. The thesis model ran on a different sample (A9, T1), one run each.

**Why it matters:** 39.17 − 38.9 = 0.27 F1 points, from one run with no variance, is not evidence of an
improvement. The 6.26-point accuracy gap mixes architecture, data and split. §6.5 (p. 93) also says
the gain holds "num_words=10000", but Table 6.4 lists 1000.

**v2:** Phase 2 runs every baseline in-house on the same split, with bootstrap CIs.

### T4 — Filtered and unfiltered results are compared as if comparable

**Severity:** major

**In the code:** Not in the repo (T1).

**In the thesis:** §6.3.2.4, p. 86: "Data yang digunakan lebih besar yaitu 20.000 data tanpa anotasi"
(The data is larger: 20,000 reviews without annotation). Table 6.2, p. 88 sets these next to the
annotated rows.

**What happens:** The "Tanpa Anotasi" rows train and test on unfiltered reviews. The "Anotasi" rows use
the 12,404 reviews where BERT agrees with the user. The test sets differ in size (about 2,000, if the
same 80/10/10 split was used, vs 1,240) and in difficulty.

**Why it matters:** The 77% vs 63% gap mainly shows that the filter removes hard reviews (A2). It does
not show that annotation helps a model.

**v2:** Every system is scored on the same test sets (Phase 2).

### T5 — The curves show overfitting; the text says there is none

**Severity:** minor

**In the code:** Not in the repo (T1).

**In the thesis:** §6.3.3, p. 89: "loss validasi mengalami sedikit fluktuasi, namun tidak menunjukkan
tanda overfitting yang ekstrim." (Validation loss fluctuates slightly but shows no sign of extreme
overfitting.)

**What happens:** In Fig. 6.11, training loss falls from ≈1.28 to ≈0.30. Validation loss is lowest
near epochs 2 and 8 (≈0.53–0.54) and reaches ≈0.68 at epochs 11 and 13. Training accuracy climbs to
≈0.88; validation accuracy peaks at ≈0.83 (epoch 3) and ends at ≈0.80.

**Why it matters:** Validation loss rising while training loss falls is the standard sign of
overfitting. Which checkpoint was tested (A11) then changes the reported number.

**Evidence:** [`docs/figures/fig-6-11_training-curves_num-words-1000.png`](docs/figures/fig-6-11_training-curves_num-words-1000.png);
values read off the plot, so approximate. The similar claim for 64 words (§6.3.2.1, p. 84; Fig. 6.7)
holds and is not part of this issue.

**v2:** Early stopping on validation QWK (Phase 3).

### T6 — The motivating example is a case the method cannot catch

**Severity:** major

**In the code:** [`ds_type3.ipynb`](legacy/ds_type3.ipynb) cell 18 keeps any review whose star equals
BERT's.

**In the thesis:** §1.1, p. 2: followers of a YouTuber "ikut memberikan rating bintang 1 meskipun
mereka mungkin tidak mengalami permasalahan yang sama" (also gave 1★, although they may not have had
the same problem). Fig. 1.2 (p. 3) shows their reviews as biased.

**What happens:** A follower who leaves an angry 1★ review writes angry text. Text and star agree,
BERT agrees with the star, and the filter keeps the review as "unbiased".

**Why it matters:** The method answers "does the star match the text?". The motivation asks "is the
rating manipulated?". Those are different questions.

**v2:** [ROADMAP §3](docs/ROADMAP.md#3-problem-definition) separates rating–text inconsistency (main focus) from coordinated reviews.
Phase 6 explores bursts with time signals and flags periods, never single reviews, as suspicious.

### T7 — Class imbalance hides behind accuracy

**Severity:** major

**In the code:** Not in the repo (T1); computed from Figs. 6.12 and 6.13.

**In the thesis:** §4.10, p. 64: "accuracy saja tidak cukup untuk mengevaluasi model secara
menyeluruh, terutama jika dataset tidak seimbang" (accuracy alone is not enough, especially on
imbalanced data). The abstract and §7.1 still lead with accuracy.

**What happens:** 782 of the 1,240 test reviews are 5★. Always predicting 5★ scores 782 / 1,240 =
63.06% accuracy.

**Why it matters:** 77.26% is 14.20 points above a model that reads nothing. The 64-word model never
predicts 2★ (the 2★ column of Fig. 6.12 is all zeros), and its 3★ F1 is 11.76%. With 1,000 words, 2★
F1 is 21.18% (precision 9 / 54, recall 9 / 31).

**Evidence:** Per-class table in [`docs/RESULTS.md`](docs/RESULTS.md#per-class-results-computed-from-figs-612-and-613).

**v2:** Majority and mean baselines, macro-F1, MAE and QWK reported together (Phase 2).

### T8 — The thesis gives two dataset sizes; neither matches the files

**Severity:** minor

**In the code:** [`sentiment-vader-test.ipynb`](legacy/sentiment-vader-test.ipynb) cell 5 prints
`(225439, 2)` for the merged file.

**In the thesis:** §4.1, p. 42: "Dataset gabungan terdiri dari 225438 ulasan" (The merged dataset has
225,438 reviews). §4.3, p. 44: "terdiri dari 224688 ulasan" (consists of 224,688 reviews).

**What happens:** The two sections disagree, and neither number matches the raw files.

**Why it matters:** Small, but the data section should describe the data that was used.

**Evidence (computed):** ds1 95,003 + ds2 114,344 + ds3 16,092 = 225,439 rows. 58 have empty text,
leaving 225,381. 39,786 rows repeat another row's text and star exactly.

**v2:** Phase 1 writes a data card with counts at each step.

### T9 — The method text contradicts itself

**Severity:** minor

**In the code:** Not applicable; these are contradictions inside the thesis.

**In the thesis:**
- §4.1, p. 42: "dilakukan pra-pemrosesan tanpa langkah stemming" (preprocessing without stemming), but
  the reported best models use stemming (Tables 6.2–6.3), and Fig. 5.11's checkpoint is named
  `without-stem`.
- §4.8, p. 59: "3 layer RNN dan 2 layer BiLSTM"; p. 61: "2 lapisan RNN dan 3 lapisan BiLSTM".
- Fig. 6.5, p. 83: the cleaned text still contains "i", "this", "me", which are NLTK stopwords that
  §4.5.1 says are removed.
- §6.4.2 (p. 92) and §6.5 (p. 93) mention `num_words=10000` where the selected model uses 1000.

**What happens:** The reader cannot tell which configuration produced which number.

**Why it matters:** Together with T1, the reported numbers cannot be tied to one configuration.

**v2:** The config is logged with each result ([ROADMAP §7](docs/ROADMAP.md#7-principles)).
