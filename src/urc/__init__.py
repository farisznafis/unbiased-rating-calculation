"""urc: unbiased rating calculation.

Tools for estimating the star rating a review's text implies, detecting rating-text
inconsistency, and recomputing app-level ratings (portfolio v2 of the original thesis).
"""

from pathlib import Path

__version__ = "0.1.0"

#: Repository root when the package is installed in editable mode from a clone.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
