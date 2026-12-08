# Unbiased Rating Calculation (v2)

App-store star ratings do not always match what users actually wrote, so an app's average rating
can be misleading. This project estimates the rating a review's *text* implies, detects
rating–text inconsistency against a human-labelled gold set, and recomputes app-level ratings.

> **Status: work in progress.** v2 is a methodological rework of my undergraduate thesis. See
> [`docs/ROADMAP.md`](docs/ROADMAP.md) for the problem definition, the research questions and the plan.
> The original thesis is preserved unchanged on the
> [`main`](https://github.com/farisznafis/unbiased-rating-calculation/tree/main) branch,
> and its notebooks (outputs stripped) are in [`legacy/`](legacy/).
> What is wrong with the original, with code and thesis citations: [`KNOWN_ISSUES.md`](KNOWN_ISSUES.md).
> What it reported, with the split behind every number: [`docs/RESULTS.md`](docs/RESULTS.md).

## Get the code

Clone only this branch. A plain clone also downloads the original thesis history (~130 MB of
notebooks, pickles and model checkpoints):

```bash
git clone --single-branch -b portfolio https://github.com/farisznafis/unbiased-rating-calculation.git
cd unbiased-rating-calculation
```

## Set up

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"            # or: pip install -r requirements-dev.txt && pip install -e .
pre-commit install
pytest
```

`requirements*.txt` pin exact versions (some of them need Python ≥ 3.12). `pyproject.toml` declares
loose ranges, so `pip install -e .` also works on Kaggle's image.

## Data

Raw data is **not** stored in git. It will be fetched into `data/raw/` by
`scripts/00_download_data.py` (Phase 1). See *Storage policy* in the brief.

## Repository layout

| Path | Contents |
|---|---|
| `src/urc/` | Python package (pipeline code, added phase by phase) |
| `tests/` | Unit tests |
| `legacy/` | Original thesis notebooks, outputs stripped, logic untouched |
| `KNOWN_ISSUES.md` | Issues in the original thesis (A1–A12, T1–T9) |
| `docs/` | v2 plan (`ROADMAP.md`), thesis results as reported (`RESULTS.md`) and their figures (`figures/`) |
| `data/` | `raw/` and `interim/` are gitignored; `gold/` (human labels) is committed |

## License

MIT, see [LICENSE](LICENSE).
