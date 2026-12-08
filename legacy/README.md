# Legacy: original thesis notebooks

These are the notebooks from the undergraduate thesis as submitted, kept here for transparency.
**The logic is unchanged.** The only edit is that outputs and execution counts were stripped
(the originals held about 137 MB of output, 105 MB of it in the VADER notebook alone).

- Full originals, with outputs, pickles and model checkpoints: the
  [`main`](https://github.com/farisznafis/unbiased-rating-calculation/tree/main) branch
  (the `main` branch is the same commit).
- Audit IDs (A1–A12) refer to the audit table in [`../docs/ROADMAP.md`](../docs/ROADMAP.md#2-audit-of-the-original-thesis).
  How v2 fixes each one will be documented in `CHANGELOG_FROM_THESIS.md`.
- Each issue, with the notebook cell, the saved output and the thesis page, is written up in
  [`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md). It also covers issues found by comparing the thesis
  with these notebooks (T1–T9). The most important one is T1: the thesis's reported results do not
  come from any notebook here.
- These notebooks are **not runnable from this branch**. They expect `App_Reviews.csv`, `Pickle/`,
  `models/` and other files in the repo root, which exist only on `main`.

Suggested reading order (the order the pipeline ran in):

### `sentiment-vader-test.ipynb`: data merge, VADER filter, LSTM
Merges `ds1`/`ds2`/`ds3` into `App_Reviews.csv` (keeping only `content` and `score`, so all
metadata is lost). It shuffles the data, scores each review with VADER, and drops reviews with
`score > 3` and `compound < -0.5` as "biased". It then stems, removes stopwords, tokenises, splits
80/10/10 and trains Gaussian NB and a BiLSTM. The polarity loop reads by position (`iloc`) but writes
by label (`at`) after the shuffle, so the polarity values land on the wrong rows (**A3**). It also
starts at row 2. Other issues: **A2, A4, A6, A7, A11, A12**. One more thing not in the audit: the
final model is `Dense(1, sigmoid)` with `sparse_categorical_crossentropy`, which does not match a
5-class target, and its `Embedding(input_dim=5000, input_length=100)` ignores the 64-word tokenizer.

### `test.ipynb`: script copy of the VADER/LSTM pipeline
A single-cell, script-style export of the same preprocessing → split → NB/LSTM → metrics
pipeline, reading and writing `Pickle_test/` instead of `Pickle/`. The issues are the same:
**A4, A6, A7, A11**, and the input comes from the A3-affected filter.

### `ds_type3.ipynb`: BERT agreement filter on 20k rows, LSTM
Reads the first 20,001 rows of `App_Reviews.csv` and only then shuffles them (**A9**). It labels
each review with `nlptown/bert-base-multilingual-uncased-sentiment` and keeps only reviews where
BERT and the user agree on the side of the scale (≥3 vs <3, so 3★ counts as positive, **A8**).
Later it keeps only exact matches (`Y_data == Y_score`), with in-loop text dedup. On that data it
trains Gaussian NB and an RNN/LSTM stack (`num_words=64`, `embedding_dim=4`). Applies: **A1, A2,
A4, A6, A7, A8, A9, A11, A12**.

### `ds_type3_l.ipynb`: variant of the above with Porter stemming
Same BERT-agreement pipeline as `ds_type3.ipynb`, with stemming switched on. It also includes a
second run that reloads the pickled BERT outputs and plots the training curves. Applies: **A1, A2, A4,
A6, A7, A8, A9, A11**.

### `sentiment-bilstm-test.ipynb`: BiLSTM trained on BERT's labels
Loads the pickled BERT-filtered data and keeps reviews where the user and BERT fall on the same
side of 3. It then uses **BERT's prediction (`Y_score`) as the training label**, which is the
clearest case of **A1**. It trains Gaussian NB and a BiLSTM. For an "external" check it scores 1,000
random rows of `App_Reviews.csv`. That file is the pool the training data came from, and there is
no dedup, so train and test overlap (**A10**). Applies: **A1, A2, A4, A6, A7, A10, A11**.

### `sentiment-cnn-test.ipynb`: 1D-CNN on the BERT-filtered data
Loads `Pickle/X_type3_2.pickle` (an earlier BERT-filtered set) and trains a
Conv1D + GlobalMaxPooling classifier with the same 64-word tokenizer. Applies: **A1, A2, A4, A7,
A10, A11**. One more thing not in the audit: it compiles with `categorical_crossentropy` but
passes integer (not one-hot) labels.

### `sentiment-roberta-test.ipynb`: untrained RoBERTa "baseline"
Runs `roberta-base` through `AutoModelForSequenceClassification`. Its classification head is
randomly initialised (never fine-tuned), and its outputs are 0-indexed while the labels are 1–5. It
then compares those predictions to the user stars. The resulting accuracy carries no information
(**A5**). Applies: **A5, A11, A12**.
