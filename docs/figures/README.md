# Figures from the original thesis

None of these figures exists as a saved output in the notebooks on the `main` branch. The runs
that produced them are not in the repo (see [T1](../../KNOWN_ISSUES.md#t1--the-thesis-pipeline-and-its-results-are-not-in-the-repo)).
So each file was extracted from the thesis PDF as the embedded image, byte for byte. None is a
screenshot, and none was edited.

Source: Nafis, F. Z. (2025). *Klasifikasi Rating Aplikasi Berdasarkan Ulasan Teks dengan Anotasi
BERT dan Hibridisasi dari RNN dengan Bidirectional LSTM*. Undergraduate thesis, Universitas Gadjah
Mada. The PDF is not in this repo. Page numbers are the printed ones.

| File | Thesis figure | What it shows |
|---|---|---|
| [`fig-6-11_training-curves_num-words-1000.png`](fig-6-11_training-curves_num-words-1000.png) | Fig. 6.11, §6.3.3, p. 90 | Training and validation accuracy and loss over 15 epochs for the final model (`num_words = 1000`). Discussed in [T5](../../KNOWN_ISSUES.md#t5--the-curves-show-overfitting-the-text-says-there-is-none). |
| [`fig-6-12_confusion-matrix_num-words-64.png`](fig-6-12_confusion-matrix_num-words-64.png) | Fig. 6.12, §6.4.1, p. 91 | Confusion matrix on the 1,240-review test split, `num_words = 64`. Diagonal 958, so accuracy is 958 / 1,240 = 77.26%. |
| [`fig-6-13_confusion-matrix_num-words-1000.png`](fig-6-13_confusion-matrix_num-words-1000.png) | Fig. 6.13, §6.4.2, p. 92 | Confusion matrix on the same test split, `num_words = 1000`. Diagonal 1,004, so accuracy is 1,004 / 1,240 = 80.97%. |

Rows are the user's star ("True") and columns are the model's prediction. The test split contains
only reviews where the user's star equals BERT's, so these matrices measure agreement with BERT
(see [A1](../../KNOWN_ISSUES.md#a1--circular-label) and [A2](../../KNOWN_ISSUES.md#a2--disagreeing-reviews-are-removed-before-the-split)).
Per-class numbers computed from the matrices are in [`../RESULTS.md`](../RESULTS.md).
