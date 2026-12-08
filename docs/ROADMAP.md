# Roadmap: `unbiased-rating-calculation` v2

## 1. Context

This repo started as my undergraduate thesis (Universitas Gadjah Mada, 2025, defended). v2 is not a
re-submission. It turns the thesis into a methodologically sound project with the same theme:
*star ratings on app stores do not always reflect what users actually wrote, so the average app
rating can be misleading.*

The original work has conceptual and implementation problems, listed in
[`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md). v2 fixes them and keeps the original unchanged on the
[`main`](https://github.com/farisznafis/unbiased-rating-calculation/tree/main) branch, with its
notebooks (outputs stripped) in [`../legacy/`](../legacy/). How each issue is fixed will be recorded
in `CHANGELOG_FROM_THESIS.md`.

Author: Faris Zaidan Nafis ([farisznafis](https://github.com/farisznafis)). Code and docs in English.

## 2. Audit of the original thesis

Short form. Each item, with the notebook cell, the saved output and the thesis page, is in
[`../KNOWN_ISSUES.md`](../KNOWN_ISSUES.md), which also lists T1–T9, the issues found by comparing the
thesis with the code.

| # | Problem | Fixed in |
|---|---|---|
| A1 | Circular label: "unbiased" means the star agrees with `nlptown/bert-base-multilingual-uncased-sentiment`; the BiLSTM notebook even trains on BERT's output. | Phases 4–5 |
| A2 | Disagreeing reviews are removed before the train/test split, so the test set has none. | Phases 4–5 |
| A3 | VADER pipeline reads text by position (`iloc`) but writes polarity by label (`at`) after a shuffle; the loop also skips 2 rows. | Phase 2 |
| A4 | `Tokenizer(num_words=64)` keeps 63 words; embedding dimension 4. | Phases 2–3 |
| A5 | `roberta-base` with a random 2-class head, compared with 1–5 stars. | Phase 3 |
| A6 | Gaussian Naive Bayes on padded token IDs. | Phase 2 |
| A7 | Stopword list deletes negations (`don`, `doesn`, `no`, …); regex `[^a-zA-Z]` deletes emoji. | Phase 1 |
| A8 | 3★ grouped with 4–5★ in the "same side" filter. | Phase 2 |
| A9 | `nrows=20001` read before shuffling: the sample is 18 Google apps, not a random one. | Phase 1 |
| A10 | No deduplication before the split (29% of one test split has an identical text in train). | Phase 1 |
| A11 | Checkpoints chosen on validation, one run, accuracy/F1 only, no ordinal metric. | Phase 2 |
| A12 | Repo hygiene: ~130 MB of notebook outputs in Git LFS, pickles, local paths, broken pins. | Phase 0 (done) |

## 3. Problem definition

"Bias" in the original work mixed three different things. v2 separates them:

1. **Rating–text inconsistency (main focus).** The text clearly expresses one opinion but the star
   says another: a misclick, a rating never updated, sarcasm, rating the developer's reply.
   Aralikatte et al. (2017) found about 20% inconsistent ratings in 8,600 manually checked Android
   reviews. This can be detected from text.
2. **Manipulation / coordinated reviews (secondary, exploratory).** Review bombing or fake reviews.
   Text and star usually *agree* (negative text + 1★), so a text model cannot catch them. This needs
   behavioural and time signals (bursts, near-duplicate text). Literature: Jindal & Liu (2008) on
   opinion spam; FairPlay (Rahman et al.) on Google Play bursts. v2 only **flags suspicious periods**
   and never claims that a review is fake.
3. **Self-selection bias (J-shaped distribution, context only).** Hu, Pavlou & Zhang: the mean rating
   is a biased estimator of quality. Used to motivate reporting distributions and medians, not only
   the mean. Not corrected.

**Research questions**

- RQ1: How well can a text model estimate the star rating a review's text implies (ordinal metrics)?
- RQ2: How accurately can rating–text inconsistency be detected, measured against a human-labelled
  gold set?
- RQ3: How much do app-level ratings and rankings change after down-weighting inconsistent reviews?
- RQ4 (exploratory): Are there time windows with suspicious bursts of near-duplicate negative reviews,
  and do they coincide with app version releases?

**Non-goals:** proving that any review is fake; identifying individual users; correcting
self-selection bias; languages other than English.

## 4. Data

Raw review files used by the thesis (read-only in v2):

- `ds1/Playstore_Google_Apps_User_Reviews.csv`: `reviewId, userName, userImage, content, score,
  thumbsUpCount, reviewCreatedVersion, at, replyContent, repliedAt, sortOrder, appId`
- `ds1/app_details.csv`: Google Play app metadata, including the official `score`, `ratings`,
  `histogram`, `version`, `released`, `updated`, `appId`
- `ds2/Reviews.csv` (+ `ds2/Apps.csv`): same review schema, with `app_Id` instead of `appId`
- `ds3/sentiment-analysis-dataset-google-play-app-reviews.csv`: same review schema
- `App_Reviews.csv`: the thesis's merged file (content + score only). Not used in v2; the merge is
  rebuilt from the raw files with metadata kept.

**To verify first (Phase 1):** the star distribution in the scraped data looks roughly balanced per
star (in the first 20,001 rows, 3★ = 6,502 and the other stars 3,226–3,509). That suggests the
scraper sampled per star (`google-play-scraper` `filter_score_with`; see `sortOrder`). If so, **the
per-app mean of this sample is not the real app rating**, and app-level analysis must reweight
reviews per star using the official `histogram` from `app_details.csv`.

### Storage (no Git LFS on this branch)

| What | Where | Notes |
|---|---|---|
| Raw datasets | Kaggle Datasets (primary), optional Hugging Face mirror | Only data I scraped myself is re-uploaded, with a data card and license note. Public third-party datasets are linked and credited, not re-uploaded. |
| Fine-tuned model weights | Hugging Face Hub, with a model card | Loaded by the demo via `from_pretrained`. |
| Interim data (clean parquet, out-of-fold scores) | Not stored; gitignored and regenerated by script | Expensive outputs are published as a new dataset version. |
| Gold set, result tables, figures, small configs | Git | These are the evidence. |
| Notebooks | Git, outputs stripped | |

- `scripts/00_download_data.py` downloads raw data via the Kaggle API (credentials from environment
  variables, never committed) or `huggingface_hub`, into `data/raw/`.
- `configs/data.yaml` stores dataset slugs, versions and SHA-256 checksums; the download script
  verifies them.

## 5. Target structure

```
.
├── README.md
├── KNOWN_ISSUES.md            # what is wrong with the original thesis
├── CHANGELOG_FROM_THESIS.md   # before → after, maps every A/T item to its fix
├── pyproject.toml / requirements*.txt (pinned)
├── configs/                   # yaml: paths, seeds, model params
├── data/
│   ├── raw/                   # downloaded by scripts/00_download_data.py (gitignored)
│   ├── interim/               # cleaned parquet (gitignored)
│   └── gold/                  # human-annotated gold set (committed, small)
├── docs/                      # ROADMAP.md, thesis RESULTS.md and figures
├── src/urc/                   # package "urc" = unbiased rating calculation
│   ├── data.py  preprocess.py  split.py
│   ├── baselines.py  train_transformer.py  oof.py
│   ├── inconsistency.py  bursts.py  app_rating.py
│   └── metrics.py  viz.py
├── scripts/                   # thin CLI entry points, one per phase
├── notebooks/                 # short, output-light analysis notebooks
├── annotation/                # guideline, sampling script, labelling tool
├── reports/figures/  reports/results.md
├── app/                       # Streamlit demo
├── tests/
└── legacy/                    # original thesis notebooks, outputs stripped, logic untouched
```

## 6. Phases

### Phase 0: repo hygiene and preservation (done)

- [x] `main` kept exactly as the thesis was submitted.
- [x] Orphan branch `portfolio` with no shared history, so none of the old large blobs or LFS
      pointers are in it. No LFS rule; pre-commit rejects files over 5 MB.
- [x] Original notebooks in `legacy/` with outputs stripped, logic unchanged; no CSVs, pickles or
      models.
- [x] `legacy/README.md`: one paragraph per notebook with the audit items that apply.
- [x] `.gitignore`, `pyproject.toml`, pinned dependencies, `ruff`, `pytest`, `pre-commit`
      (nbstripout + ruff + large-file check).
- [x] `KNOWN_ISSUES.md` and `docs/RESULTS.md`: what is wrong with the thesis and what it reported.

### Phase 1: data pipeline

- [ ] `data.py`: load ds1/ds2/ds3, harmonise columns (`app_Id` → `appId`), keep metadata, add a
      `source` column.
- [ ] Clean: drop null or empty text, normalise whitespace, **keep** emoji and negations, keep the
      original text column.
- [ ] Language filter to English (`fasttext lid.176` or `langdetect`); report how many are dropped.
- [ ] Deduplicate exact (normalised text + score + appId) and report counts; flag (not drop) very
      short generic texts ("good", "nice").
- [ ] Check the per-star sampling hypothesis (Section 4) against `histogram`; write the finding to
      `reports/results.md`.
- [ ] Split train/val/test **stratified by score and deduplicated by normalised text across
      splits**, fixed seed. Add an **app-held-out** test split (apps never seen in training).
- [ ] Unit tests for loaders, dedup and the split (no text overlap across splits).
- Done when: `scripts/01_build_dataset.py` produces `data/interim/*.parquet` and a data card
  (`reports/data_card.md`) with counts at each step.

### Phase 2: honest baselines (RQ1)

- [ ] Majority-class and "predict the mean" baselines.
- [ ] VADER with bug A3 fixed; compound mapped to 1–5 with thresholds tuned on validation only.
- [ ] `nlptown/bert-base-multilingual-uncased-sentiment` zero-shot (outputs 1–5 directly).
- [ ] TF-IDF (word 1–2 grams + char 3–5 grams) + logistic regression, plus an ordinal variant
      (e.g. `mord`, or regression + rounding).
- [ ] `metrics.py`: accuracy, macro-F1, **MAE**, **quadratic weighted kappa**, Spearman, and binary F1
      (1–2★ vs 4–5★, 3★ excluded). Bootstrap 95% CIs on test.
- Done when: `reports/results.md` has an "RQ1 baselines" table on the test and app-held-out splits.

### Phase 3: main text model (RQ1)

- [ ] Fine-tune a small transformer (`distilroberta-base` or `microsoft/deberta-v3-small`) for 5-class
      rating, max length 128–256, early stopping on validation QWK. Runs on a Kaggle GPU (T4/P100) in
      under 2–3 hours.
- [ ] Optional: CORAL/CORN ordinal head vs plain softmax.
- [ ] Publish the model on the Hugging Face Hub instead of committing weights.
- Done when: results are in the RQ1 table, with a confusion-matrix figure and an error analysis of the
  30 worst cases.

### Phase 4: inconsistency detection without circularity (RQ2)

- [ ] `oof.py`: 5-fold **out-of-fold** probabilities over the full cleaned set, so every review is
      scored by a model that never trained on it. TF-IDF + LR for the full set; transformer
      out-of-fold scores on a subset if compute allows.
- [ ] `inconsistency.py`, two scores per review:
  - `gap = |E[rating | text] − star|` from the out-of-fold probabilities (ordinal-aware);
  - `cleanlab` label-quality scores (confident learning).
- [ ] Flag rule with thresholds chosen on the **gold dev split only** (Phase 5).
- [ ] Optional: a zero-shot LLM judge on a small, cost-capped sample, as an extra comparison system,
      never as ground truth.
- Done when: every review in `data/interim` has `p_rating_1..5`, `expected_rating`, `gap` and
  `label_quality`.

### Phase 5: human gold set (makes RQ2 valid)

- [ ] `annotation/guideline.md`: definitions of *consistent / inconsistent / unclear*, with about 10
      worked examples each (sarcasm, mixed reviews, feature requests with 5★, "the update broke it"
      with an old 5★, rating the developer, non-English, spam).
- [ ] Sampling script: about 500 reviews, stratified across score × gap bins so flagged and
      unflagged reviews are both represented, plus a purely random slice to estimate prevalence.
- [ ] Minimal labelling tool (Streamlit page or Label Studio config). Two annotators label a shared
      150-review overlap independently; report **Cohen's κ**, resolve disagreements; one annotator
      labels the rest.
- [ ] Split gold into `dev` (threshold tuning) and `test` (final report). Gold labels are written by
      people only, never generated.
- Done when: `data/gold/gold_v1.csv` is committed with annotator columns and κ; precision, recall,
  F1 and PR-AUC of each detector on gold test; estimated prevalence of inconsistency in the random
  slice, compared with the ~20% of Aralikatte et al.

### Phase 6: suspicious burst exploration (RQ4, exploratory)

- [ ] `bursts.py`: per app, daily counts of 1–2★ reviews; rolling z-score or Poisson anomaly; mark
      windows above a threshold.
- [ ] In each window: near-duplicate rate (MinHash or TF-IDF cosine > 0.9), share of very short texts,
      mean thumbs-up, and whether the window starts within N days of a new `reviewCreatedVersion`
      (update backlash vs unexplained).
- [ ] Rank windows by a transparent suspicion score; inspect the top 20 by hand and write notes.
- [ ] Wording in all outputs: "suspicious", "anomalous", never "fake".
- Done when: a timeline figure per app (flagged windows and version markers), a table of top windows,
  and the inspection notes are in `reports/results.md`.

### Phase 7: corrected app rating (RQ3)

- [ ] `app_rating.py`: per app, the raw mean (reweighted by the official `histogram` if Phase 1
      confirms per-star sampling), median, distribution, and an **adjusted mean** where each review
      has weight `1 − p_inconsistent` (optionally also down-weighting reviews in suspicious windows,
      reported with and without).
- [ ] Bayesian shrinkage for apps with few reviews.
- [ ] Rank changes (Kendall τ between raw and adjusted rankings) and 5 case-study apps with the
      reviews that drove the change.
- [ ] Sensitivity of the results to the flag threshold.
- Done when: an RQ3 section with a figure (raw vs adjusted, with CIs) and the case studies is in the
  results.

### Phase 8: packaging

- [ ] `README.md`: one-line pitch, the problem, the three kinds of "bias" and what the project does
      and does not do, a pipeline diagram, RQ1–RQ4 results, limitations, how to reproduce, links to
      the demo and to `main`.
- [ ] `CHANGELOG_FROM_THESIS.md`: maps every A and T item to its fix.
- [ ] Streamlit demo in `app/`: paste a review and a star to get the predicted rating distribution, a
      consistency score and an explanation (top tokens from the LR model); a second tab shows raw vs
      adjusted rating and the burst timeline for an app. Deployed on Hugging Face Spaces.
- [ ] A ~1,500-word write-up (`reports/writeup.md`) for a blog or portfolio page.
- Done when: a stranger understands the project from the README in 2 minutes and can reproduce
  Phases 1–4 with documented commands.

## 7. Principles

- Raw data in `data/raw/` and the logic in `legacy/` are never modified.
- No number appears in the docs unless it comes from a script output saved under `reports/`.
- Random seeds are fixed, and the config is logged with each result.
- Thresholds and hyperparameters are tuned on validation or gold-dev only. Each test set is evaluated
  once per final model.
- Heavy compute (transformer training, transformer out-of-fold scores) runs on Kaggle; local runs are
  small smoke tests.
- Simple, readable code with type hints and docstrings on public functions.
- Steps that need human judgement (gold labels, burst inspection, case-study choice) are done by
  people and marked as such.

## 8. References

- Aralikatte, R. et al. (2017). *Fault in your stars: An Analysis of Android App Reviews.* arXiv:1708.04968.
- Sadiq, S. et al. (2021). *Discrepancy detection between actual user reviews and numeric ratings of Google App store using deep learning.* Expert Systems with Applications.
- Hazarika, B., Chen, K., Razi, M. (2021). *Are numeric ratings true representations of reviews? A study of inconsistency between reviews and ratings.* IJBIS 38(1).
- *Beyond Stars: Bridging the Gap Between Ratings and Review Sentiment with LLM* (2025). arXiv:2509.20953.
- Jindal, N., Liu, B. (2008). *Opinion Spam and Analysis.* WSDM.
- Ott, M. et al. (2011). *Finding Deceptive Opinion Spam by Any Stretch of the Imagination.* arXiv:1107.4557.
- Rahman, M. et al. (2016/2017). *FairPlay: Fraud and Malware Detection in Google Play* / *Search Rank Fraud and Malware Detection in Google Play* (TKDE).
- Hu, N., Pavlou, P. A., Zhang, J. (2009). *Overcoming the J-shaped distribution of product reviews.* CACM 52(10); (2017) *On Self-Selection Biases in Online Product Reviews.* MIS Quarterly 41(2).
- Northcutt, C., Jiang, L., Chuang, I. (2021). *Confident Learning: Estimating Uncertainty in Dataset Labels.* JAIR 70. (`cleanlab`)
