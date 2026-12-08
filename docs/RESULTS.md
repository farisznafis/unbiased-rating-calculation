# What the original thesis reported

These are the numbers from the thesis, copied as printed, with the data split behind each one.
**Every test number below was measured on BERT-filtered data.** Only reviews whose star matched the
star predicted by `nlptown/bert-base-multilingual-uncased-sentiment` were kept. The numbers measure
agreement with BERT, not detection of mismatched ratings (see [A1](../KNOWN_ISSUES.md#a1--circular-label)
and [A2](../KNOWN_ISSUES.md#a2--disagreeing-reviews-are-removed-before-the-split)).

**None of the thesis numbers can be reproduced from this repo.** No committed notebook uses
`num_words` other than 64, and no committed notebook has the thesis's 9,923 / 1,241 / 1,240 split
(see [T1](../KNOWN_ISSUES.md#t1--the-thesis-pipeline-and-its-results-are-not-in-the-repo)).

Source of the thesis: Nafis, F. Z. (2025), *Klasifikasi Rating Aplikasi Berdasarkan Ulasan Teks
dengan Anotasi BERT dan Hibridisasi dari RNN dengan Bidirectional LSTM*, Universitas Gadjah Mada.
Page numbers are the printed ones. "Computed" marks arithmetic done here from the thesis's own
figures; the arithmetic is shown.

## Data split (thesis §4.3, Table 4.2, p. 46)

| Split | Rows |
|---|---|
| Training | 9,923 |
| Validation | 1,241 |
| Testing | 1,240 |
| Total after BERT filter | 12,404 |

Class mix of the test split (computed from the row sums of Fig. 6.12; Fig. 6.13 has the same sums):
1★ 275 · 2★ 31 · 3★ 48 · 4★ 104 · 5★ 782. Total 1,240.

## Table 6.2: preprocessing combinations (thesis p. 88)

All rows use `num_words = 64` (§6.3.3, p. 88).

| Setting (as printed) | Split | n | Accuracy | Macro-F1 | Loss | Source | Reproducible from repo? |
|---|---|---|---|---|---|---|---|
| Anotasi dan Stemming | test (accuracy = Fig. 6.12, 958 / 1,240) | 1,240 | 77.26% | 39.17% | 0.6727 | Table 6.2 | no (T1) |
| Anotasi dan Tanpa Stemming | not stated | 1,240 (if same split) | 75.97% | 40.06% | 0.6875 | Table 6.2 | no (T1) |
| Tanpa Anotasi dan Stemming | not stated | not stated (≈2,000 if 80/10/10 of the 20,000 rows, §6.3.2.4 p. 86) | 62.55% | 28.11% | 1.0435 | Table 6.2 | no (T1) |
| Tanpa Anotasi dan Tanpa Stemming | not stated | not stated (≈2,000, as above) | 63.15% | 26.79% | 1.0297 | Table 6.2 | no (T1) |

"Tanpa Anotasi" rows are trained and tested on unfiltered reviews, so they are not tested on the
same data as the "Anotasi" rows ([T4](../KNOWN_ISSUES.md#t4--filtered-and-unfiltered-results-are-compared-as-if-comparable)).
The thesis labels the F1 column "F1-Score". The computation below shows it is macro-F1.

## Table 6.3: vocabulary size `num_words` (thesis p. 89)

Setting for all rows: BERT annotation + stemming, RNN-BiLSTM.

| `num_words` | Split | n | Accuracy | Macro-F1 | Source | Reproducible from repo? |
|---|---|---|---|---|---|---|
| 64 | test (= Fig. 6.12) | 1,240 | 77.26% | 39.17% | Table 6.3; Fig. 6.12 | no (T1) |
| 1000 | test (= Fig. 6.13) | 1,240 | 80.97% | 53.45% | Table 6.3; Fig. 6.13 | no (T1) |
| 5000 | not stated (same table as test rows) | 1,240 (if same split) | 81.45% | 48.23% | Table 6.3 | no (T1) |
| 10000 | not stated (same table as test rows) | 1,240 (if same split) | 76.53% | 49.64% | Table 6.3 | no (T1) |

The thesis picks `num_words = 1000` from this table because it has the highest F1 (§6.3.3, p. 89).
The rows are test-set numbers, so the test set was used to choose the model
([T2](../KNOWN_ISSUES.md#t2--the-vocabulary-size-was-chosen-on-the-test-set)).

## Table 6.4: comparison with the reference paper (thesis p. 93)

| Method | `num_words` | Split | n | Accuracy | Macro-F1 | Source | Reproducible from repo? |
|---|---|---|---|---|---|---|---|
| RNN-LSTM (Islam et al., 2023) | 64 | their own split (DS-3), different data | not given in the thesis | 71% | 38.9% | Islam et al. (2023), quoted in Table 6.4 | no (external) |
| RNN-BiLSTM (thesis) | 64 | test | 1,240 | 77.26% | 39.17% | Table 6.4 | no (T1) |
| RNN-BiLSTM (thesis) | 1000 | test | 1,240 | 80.97% | 53.45% | Table 6.4 | no (T1) |

The F1 gap at 64 words is 39.17 − 38.9 = 0.27 points, from one run on different data
([T3](../KNOWN_ISSUES.md#t3--the-comparison-with-the-reference-paper-is-not-like-for-like)).

## Majority-class baseline (computed)

Always predicting 5★ on the test split:

- Accuracy = 782 / 1,240 = **63.06%**.
- F1 for 5★: precision 782 / 1,240 = 0.6306, recall 1. F1 = 2 × 0.6306 × 1 / (0.6306 + 1) = 0.7735.
  The other classes score 0. Macro-F1 = 0.7735 / 5 = **15.47%**.

So the 64-word model is 77.26 − 63.06 = 14.20 points above a model that reads nothing, and the
1000-word model is 17.91 points above it
([T7](../KNOWN_ISSUES.md#t7--class-imbalance-hides-behind-accuracy)).

## Per-class results (computed from Figs. 6.12 and 6.13)

Confusion matrices as printed (rows = user's star, columns = predicted star):

```
num_words = 64 (Fig. 6.12)          num_words = 1000 (Fig. 6.13)
      1    2    3    4    5               1    2    3    4    5
1   209    0    1    0   65         1   218   32   12    3   10
2    21    0    1    0    9         2    12    9    6    1    3
3    19    0    4    6   19         3     8    6   17   13    4
4     3    0   11   16   74         4     2    3   10   36   53
5    39    0    3   11  729         5    21    4   12   21  724
```

Precision = TP / column sum, recall = TP / row sum, F1 = 2PR / (P + R).

| Class | Support | 64: precision | 64: recall | 64: F1 | 1000: precision | 1000: recall | 1000: F1 |
|---|---|---|---|---|---|---|---|
| 1★ | 275 | 209/291 = 71.82% | 209/275 = 76.00% | 73.85% | 218/261 = 83.52% | 218/275 = 79.27% | 81.34% |
| 2★ | 31 | 0/0 (never predicted) | 0/31 = 0.00% | 0.00% | 9/54 = 16.67% | 9/31 = 29.03% | 21.18% |
| 3★ | 48 | 4/20 = 20.00% | 4/48 = 8.33% | 11.76% | 17/57 = 29.82% | 17/48 = 35.42% | 32.38% |
| 4★ | 104 | 16/33 = 48.48% | 16/104 = 15.38% | 23.36% | 36/74 = 48.65% | 36/104 = 34.62% | 40.45% |
| 5★ | 782 | 729/896 = 81.36% | 729/782 = 93.22% | 86.89% | 724/794 = 91.18% | 724/782 = 92.58% | 91.88% |
| **Macro** | 1,240 | 44.33% | 38.59% | **39.17%** | 53.97% | 54.18% | **53.45%** |
| Weighted | 1,240 | | | 73.59% | | | 81.16% |
| Accuracy | 1,240 | | | 958/1,240 = **77.26%** | | | 1,004/1,240 = **80.97%** |

Macro-F1 from the matrices equals the thesis's "F1-Score" to two decimals (39.17%, 53.45%).
2★ precision with zero predictions is undefined and is counted as 0, as scikit-learn does by
default.

## Not results

The repo's notebooks also print numbers that are not in the thesis: a VADER-filtered LSTM, Gaussian
Naive Bayes on token IDs (11–23%), and an untrained `roberta-base` (5.7%). They come from broken or
abandoned pipelines ([A3](../KNOWN_ISSUES.md#a3--vader-pipeline-writes-polarity-to-the-wrong-rows),
[A5](../KNOWN_ISSUES.md#a5--roberta-with-an-untrained-head),
[A6](../KNOWN_ISSUES.md#a6--gaussian-naive-bayes-on-padded-token-ids)) and are not results.

## Figures

The figures behind these numbers are in [`figures/`](figures/README.md): training curves for the final
model (Fig. 6.11) and both confusion matrices (Figs. 6.12, 6.13).
