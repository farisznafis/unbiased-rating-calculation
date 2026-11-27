# Polish Brief — `unbiased-rating-calculation` v2

> Put this file at the repo root, then tell Claude Code:
> "Read POLISH_BRIEF.md and start with Phase 0. Stop at the end of each phase for my review."

## 1. Context

This repo is my undergraduate thesis (already defended and graduated). The goal now is **not** to
re-submit it, but to turn it into a **methodologically sound portfolio project** that keeps the
same theme: *star ratings on app stores do not always reflect what users actually wrote, so the
average app rating can be misleading.*

The original work has conceptual and implementation problems (Section 2). v2 fixes them, keeps the
original as a clearly labelled legacy version, and documents what changed and why. The
"before → after" story is part of the portfolio value, so it must be honest.

Owner: Faris Zaidan Nafis (github: farisznafis). Code and docs in English.

## 2. Audit of the original thesis (what is wrong)

Verified by reading the notebooks and their saved outputs.

| # | Problem | Where | Why it matters |
|---|---|---|---|
| A1 | **Circular label.** A review is called "unbiased" when the user's star agrees with `nlptown/bert-base-multilingual-uncased-sentiment`. The LSTM is then trained on that filtered data (BiLSTM notebook even uses BERT's output `Y_score` as the label). | `ds_type3*.ipynb`, `sentiment-bilstm-test.ipynb` | The LSTM can only learn to imitate BERT, so it is bounded by BERT (~55% agreement). Nothing shows that disagreeing with BERT means "biased". |
| A2 | **Selection bias in evaluation.** Disagreeing ("biased") reviews are removed before train/test split. | same | The model never sees the cases it is supposed to detect; reported accuracy is on easy data only. |
| A3 | **Index-misalignment bug in VADER pipeline.** After `shuffle`, text is read with `df.iloc[i]` (position) but polarity is written with `df.at[i, 'polarity']` (label). | `sentiment-vader-test.ipynb` cell 11 | Polarity is attached to the wrong rows (e.g. "Its amazing … ❤️" stored as −0.35 although computed 0.8977). The 10,552 "biased" reviews removed are effectively random. Also `range(2, …)` skips 2 rows. |
| A4 | **Vocabulary of 64 words.** `Tokenizer(num_words=64)` + `embedding_dim=4`. | all LSTM/CNN notebooks | Almost all words are dropped; main reason accuracy plateaus at 37–53%. |
| A5 | **Untrained RoBERTa.** `roberta-base` used with a randomly initialised classification head, outputs 0-indexed vs labels 1–5. | `sentiment-roberta-test.ipynb` | 5.7% accuracy is meaningless; cannot be used as a comparison. |
| A6 | Gaussian Naive Bayes on padded integer token IDs. | several | Not a meaningful feature space (11–23% accuracy). |
| A7 | Preprocessing removes negation and emoji: NLTK stopwords include `don, doesn, won, isn…`; regex `[^a-zA-Z]` removes emoji. | all | Strong sentiment signals lost. |
| A8 | Rating 3 lumped into "positive". | `ds_type3*` | Neutral class is ambiguous; needs explicit handling. |
| A9 | `nrows=20001` read **before** shuffling. | `ds_type3*` | Subsample is not random. |
| A10 | No deduplication before split in some pipelines ("good app", "nice" appear many times). | BiLSTM, CNN | Train/test leakage. |
| A11 | Checkpoint selection and reported metric both use validation set; test set barely used. Only accuracy reported. | all | Optimistic, and accuracy is wrong metric for ordinal, imbalanced 1–5 labels. |
| A12 | Repo hygiene: ~140 MB of notebook outputs in LFS (VADER notebook 105 MB from printing every row), pickles, `.DS_Store`, hard-coded Windows/Mac paths, 2-line README. | repo | Not reproducible, not reviewable. |

## 3. New problem definition

"Bias" in the original work mixed three different phenomena. v2 separates them:

1. **Rating–text inconsistency (MAIN FOCUS).** The text clearly expresses one opinion but the star
   says another (misclick, forgot to update the rating, sarcasm, rating the developer reply, etc.).
   Literature: Aralikatte et al. 2017 found ~20% inconsistent ratings in 8,600 manually checked
   Android reviews. Detectable from text.
2. **Manipulation / coordinated reviews (buzzer, review bombing, fake reviews) — SECONDARY, exploratory.**
   Text and star are usually *consistent* (negative text + 1★), so text models cannot catch it.
   Needs behavioural/temporal signals (bursts, near-duplicate text). Literature: Jindal & Liu 2008
   (opinion spam), FairPlay (Rahman et al.) for Google Play bursts/co-review. We only **flag
   suspicious periods**; we never claim a review is fake.
3. **Self-selection bias (J-shaped distribution) — CONTEXT ONLY, not corrected.**
   Hu, Pavlou & Zhang: the mean rating is a biased estimator of quality. Used to motivate reporting
   distributions/medians, not only the mean.

**Research questions for v2**
- RQ1: How well can a text model estimate the star rating a review "should" have (ordinal metrics)?
- RQ2: How accurately can we detect rating–text inconsistency, measured against a human-labelled gold set?
- RQ3: How much do app-level ratings and rankings change after down-weighting inconsistent reviews?
- RQ4 (exploratory): Are there time windows with suspicious bursts of near-duplicate negative reviews, and do they coincide with app version releases?

**Explicit non-goals:** proving any review is fake; identifying individual users; correcting
self-selection bias; multilingual support (English only in v2).

## 4. Data

Already in repo (keep raw files untouched, read-only):
- `ds1/Playstore_Google_Apps_User_Reviews.csv` — columns: `reviewId, userName, userImage, content, score, thumbsUpCount, reviewCreatedVersion, at, replyContent, repliedAt, sortOrder, appId`
- `ds1/app_details.csv` — Google Play app metadata incl. official `score`, `ratings`, `histogram`, `version`, `released`, `updated`, `appId`
- `ds2/Reviews.csv` (+ `ds2/Apps.csv`) — same review schema, column `app_Id` instead of `appId`
- `ds3/sentiment-analysis-dataset-google-play-app-reviews.csv` — same review schema
- `App_Reviews.csv` — the old merged file (content+score only). **Do not use in v2**; rebuild from raw with metadata kept.

**Important to verify first (Phase 1):** the class distribution in the scraped data looks roughly
balanced per star (e.g. 3★ = 6,502, others ~3.2–3.5k in the first 20k rows), which suggests the
scraper sampled per star (`google-play-scraper` `filter_score_with`, see `sortOrder`). If confirmed,
**the per-app mean of this sample is NOT the real app rating.** App-level analysis must then
reweight reviews per star using the official `histogram` from `app_details.csv`. Document the finding.

### Storage policy (no Git LFS on `portfolio`)

| What | Where | Notes |
|---|---|---|
| Raw datasets (ds1/ds2/ds3) | **Kaggle Datasets** (primary; attaches directly to Kaggle notebooks). Optional mirror on Hugging Face Datasets. | Upload only ds1 (my own scrape) with a data card + license note. For ds2/ds3, if they come from public Kaggle datasets, **link and credit the original source instead of re-uploading** — Claude Code: identify the source and ask me to confirm. |
| Fine-tuned model weights | **Hugging Face Hub** model repo | Loaded by the Streamlit demo / HF Space via `from_pretrained`. Include a model card. |
| Interim data (clean parquet, OOF scores) | Not stored; `.gitignore` + regenerate by script | If expensive (transformer OOF), publish as a new version of the Kaggle/HF dataset. |
| Gold set, result tables, figures, small configs | Plain git | These are the evidence; keep them in the repo. |
| Notebooks | Plain git, outputs stripped | |

- `scripts/00_download_data.py` downloads raw data via Kaggle API (`KAGGLE_USERNAME`/`KAGGLE_KEY` from env, never committed) or `huggingface_hub`, into `data/raw/`.
- `configs/data.yaml` stores dataset slugs/versions and SHA-256 checksums; the download script verifies them.

## 5. Target repo structure

```
.
├── README.md                  # portfolio-grade, see Phase 8
├── POLISH_BRIEF.md            # this file
├── CHANGELOG_FROM_THESIS.md   # before → after, maps to audit table
├── pyproject.toml / requirements.txt (pinned)
├── configs/                   # yaml: paths, seeds, model params
├── data/
│   ├── raw/                   # downloaded by scripts/00_download_data.py (gitignored)
│   ├── interim/               # cleaned parquet (gitignored)
│   └── gold/                  # human-annotated gold set (committed, small)
├── src/urc/                   # package "urc" = unbiased rating calculation
│   ├── data.py  preprocess.py  split.py
│   ├── baselines.py  train_transformer.py  oof.py
│   ├── inconsistency.py  bursts.py  app_rating.py
│   └── metrics.py  viz.py
├── scripts/                   # thin CLI entry points, one per phase
├── notebooks/                 # short, output-light analysis notebooks only
├── annotation/                # guideline.md, sampling script, tiny labeling app
├── reports/figures/  reports/results.md
├── app/                       # Streamlit demo
├── tests/
└── legacy/                    # original thesis notebooks, outputs stripped, untouched logic
```

## 6. Phases and tasks

Work on the orphan branch `portfolio` (see Phase 0). Commit at the end of each task. **Stop at the end of each phase** and
summarise results for review.

### Phase 0 — Repo hygiene and preservation
Branch strategy: **same repo, new orphan branch `portfolio`**. `main` stays exactly as the thesis
was submitted. Do not rewrite or delete anything on `main`.

- [ ] Tag the current `main` as `thesis-original` (ask me before pushing the tag).
- [ ] Create the branch with no shared history: `git checkout --orphan portfolio`, then `git rm -rf --cached .` and clean the working tree, so none of the old large blobs or LFS pointers are in this branch.
- [ ] `.gitattributes` on `portfolio` must **not** contain any LFS rule. No file over ~5 MB is committed on this branch (add a pre-commit `check-added-large-files --maxkb=5000`).
- [ ] Bring the original notebooks into `legacy/` **with outputs stripped** (`nbstripout`), copied from `main` via `git show main:<file>` after `git lfs pull` locally. Logic unchanged. Do not copy CSVs, pickles, models, or `.DS_Store`.
- [ ] `legacy/README.md`: one paragraph per notebook saying what it did, which audit items (A1–A12) apply, and a link to the full original at tag `thesis-original`.
- [ ] Add `.gitignore` (data/raw, data/interim, models, *.pickle, .DS_Store, .ipynb_checkpoints, .env).
- [ ] Set up `pyproject.toml`, pinned deps, `ruff`, `pytest`, `pre-commit` (nbstripout + ruff + large-file check).
- [ ] After my review: push `portfolio`, and I will set it as the **default branch** on GitHub myself.
- [ ] README must give the fast clone command: `git clone --single-branch -b portfolio https://github.com/farisznafis/unbiased-rating-calculation.git` (a plain clone also downloads `main`'s ~130 MB history).
- Acceptance: fresh single-branch clone is small; `pip install -e .` + `pytest` works; `scripts/00_download_data.py` fetches data (Phase 1).

### Phase 1 — Data pipeline
- [ ] `data.py`: load ds1/ds2/ds3, harmonise columns (`app_Id`→`appId`), keep metadata, add `source` column.
- [ ] Clean: drop null/empty text, normalise whitespace, **keep** emoji and negations, keep original text column.
- [ ] Language filter to English (e.g. `fasttext lid.176` or `langdetect`); report how many dropped.
- [ ] Deduplicate exact (normalised text + score + appId) and report counts; flag (not drop) very short generic texts ("good", "nice").
- [ ] Verify the sampling hypothesis in Section 4 (per-star counts per app vs `histogram`). Write findings to `reports/results.md`.
- [ ] Split: train/val/test **stratified by score, deduplicated by normalised text across splits**, fixed seed. Also create an **app-held-out** test split (a set of apps never seen in training) for a generalisation check.
- [ ] Unit tests for loaders, dedup, and the split (no text overlap across splits).
- Acceptance: `scripts/01_build_dataset.py` produces `data/interim/*.parquet` + a data card (`reports/data_card.md`) with counts at each step.

### Phase 2 — Honest baselines (RQ1)
- [ ] Majority-class and "predict mean" baselines.
- [ ] **VADER fixed** (bug A3 corrected), compound mapped to 1–5 with thresholds tuned on val only.
- [ ] `nlptown/bert-base-multilingual-uncased-sentiment` zero-shot (already outputs 1–5).
- [ ] TF-IDF (word 1–2 grams + char 3–5 grams) + Logistic Regression; also ordinal variant (e.g. `mord` or regression + rounding).
- [ ] `metrics.py`: accuracy, macro-F1, **MAE**, **Quadratic Weighted Kappa**, Spearman; plus binary (1–2 vs 4–5, 3 excluded) F1. Bootstrap 95% CIs on test.
- Acceptance: `reports/results.md` table "RQ1 baselines" on test and app-held-out test.

### Phase 3 — Main text model (RQ1)
- [ ] Fine-tune a small transformer (`distilroberta-base` or `microsoft/deberta-v3-small`) for 5-class rating, max_len 128–256, early stopping on val QWK. Must run on **Kaggle GPU (T4/P100)**: provide a `kaggle/` notebook or script that installs the package and runs training; keep runtime < 2–3 h.
- [ ] Optional: CORAL/CORN ordinal head vs plain softmax; report both if time allows.
- [ ] Save model to Hugging Face Hub (private or public) rather than committing weights.
- Acceptance: results added to the RQ1 table; confusion matrix figure; error analysis of 30 worst cases.

### Phase 4 — Inconsistency detection without circularity (RQ2)
- [ ] `oof.py`: K-fold (K=5) **out-of-fold** predicted probabilities over the full cleaned set, so every review is scored by a model that never trained on it. Use TF-IDF+LR for full OOF (cheap); use the transformer OOF on a subset if compute allows.
- [ ] `inconsistency.py`, two scores per review:
  - `gap = |E[rating | text] − star|` from OOF probabilities (ordinal-aware);
  - `cleanlab.filter.find_label_issues` / `get_label_quality_scores` (confident learning).
- [ ] Define the flag rule using thresholds chosen on the **gold dev split only** (Phase 5).
- [ ] Also run a zero-shot LLM judge as an extra comparison system (optional, small sample, cost-capped). Never use it as ground truth.
- Acceptance: each review in `data/interim` has `p_rating_1..5`, `expected_rating`, `gap`, `label_quality`.

### Phase 5 — Human gold set (makes RQ2 valid)
- [ ] `annotation/guideline.md`: definition of *consistent / inconsistent / unclear*, with ~10 worked examples each (sarcasm, mixed reviews, feature requests with 5★, "update broke it" with old 5★, rating the developer, non-English, spam/irrelevant).
- [ ] Sampling script: ~500 reviews, stratified across score × gap bins (so both flagged and unflagged are represented), plus a purely random slice to estimate prevalence. Export CSV with hidden model scores.
- [ ] Minimal labeling tool (Streamlit page or Label Studio config). Two annotators (me + one other person) label independently a shared 150-review overlap; report **Cohen's κ**; resolve disagreements; I label the rest.
- [ ] Split gold into `dev` (threshold tuning) and `test` (final report). **Claude Code must not create gold labels itself** — leave the label columns empty and wait for me.
- Acceptance: `data/gold/gold_v1.csv` committed with annotator columns, κ reported; precision/recall/F1/PR-AUC of each detector on gold test; estimated prevalence of inconsistency in the random slice (compare with the ~20% in Aralikatte et al.).

### Phase 6 — Suspicious burst exploration (RQ4, exploratory)
- [ ] `bursts.py`: per app, daily counts of 1–2★ reviews; rolling z-score / Poisson anomaly; mark windows above threshold.
- [ ] Within each window: near-duplicate rate (MinHash or TF-IDF cosine > 0.9), share of very short texts, mean thumbsUp, and whether the window starts within N days of a new `reviewCreatedVersion` (genuine update backlash vs unexplained).
- [ ] Rank windows by a transparent suspicion score; I will manually inspect the top 20 and write notes.
- [ ] Language in all outputs: "suspicious", "anomalous" — never "fake" or "buzzer".
- Acceptance: figure per app (timeline with flagged windows and version markers) + table of top windows + manual notes in `reports/results.md`.

### Phase 7 — Corrected app rating (RQ3)
- [ ] `app_rating.py`: per app compute raw mean (reweighted by official `histogram` if Phase 1 confirmed per-star sampling), median, distribution, and **adjusted mean** where each review weight = `1 − p_inconsistent` (and optionally down-weight reviews inside suspicious windows — report with and without).
- [ ] Bayesian shrinkage for apps with few reviews.
- [ ] Report rank changes (Kendall τ between raw and adjusted rankings) and 5 case-study apps with example reviews that drove the change.
- [ ] Sensitivity analysis: how results change with the flag threshold.
- Acceptance: RQ3 section in results with figure (raw vs adjusted, with CIs) and case studies.

### Phase 8 — Portfolio packaging
- [ ] `README.md`: one-line pitch; problem; the three kinds of "bias" and what this project does/does not do; pipeline diagram (mermaid); results tables (RQ1–RQ4); limitations; how to reproduce; link to demo and to the original thesis tag.
- [ ] `CHANGELOG_FROM_THESIS.md`: maps every audit item A1–A12 to the fix.
- [ ] Streamlit demo in `app/`: paste a review + star → predicted rating distribution, consistency score, explanation (top tokens via LR coefficients or attention-free method like SHAP on the LR model); second tab: pick an app → raw vs adjusted rating + burst timeline. Deploy to Hugging Face Spaces.
- [ ] Short write-up (`reports/writeup.md`, ~1,500 words) suitable for a blog/portfolio page; EN first, optional JA summary.
- Acceptance: a stranger can understand the project from the README in 2 minutes and reproduce Phase 1–4 with documented commands.

## 7. Working rules for Claude Code
- Never modify files in `data/raw/` or the logic in `legacy/`.
- Never fabricate numbers. Every number in docs must come from a script output saved under `reports/`.
- Fix random seeds; log configs with each result.
- Thresholds and hyperparameters are tuned on val / gold-dev only. The test sets are evaluated once per final model.
- Ask before deleting files, rewriting git history, pushing, or spending money (paid APIs).
- Prefer simple, readable code over clever code; type hints; docstrings on public functions.
- Large compute (transformer training, full OOF with transformers) goes to Kaggle; locally only run on small samples for smoke tests.
- When something needs my judgement (gold labels, burst inspection, case-study selection), stop and leave a clear TODO.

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
