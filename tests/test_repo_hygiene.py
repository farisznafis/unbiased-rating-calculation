"""Phase 0 guards: the package imports, and the branch stays free of LFS and large files."""

import shutil
import subprocess

import pytest

import urc

MAX_BYTES = 5_000 * 1024  # mirrors check-added-large-files --maxkb=5000


def test_package_imports() -> None:
    assert urc.__version__
    assert (urc.PROJECT_ROOT / "pyproject.toml").exists()


def test_gitattributes_has_no_lfs_rule() -> None:
    text = (urc.PROJECT_ROOT / ".gitattributes").read_text(encoding="utf-8")
    rules = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    assert not any("filter=lfs" in ln for ln in rules)


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_no_tracked_file_over_size_limit() -> None:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=urc.PROJECT_ROOT,
        capture_output=True,
        check=True,
    ).stdout
    files = [f for f in out.decode("utf-8").split("\0") if f]
    too_big = [
        f
        for f in files
        if (urc.PROJECT_ROOT / f).is_file() and (urc.PROJECT_ROOT / f).stat().st_size > MAX_BYTES
    ]
    assert not too_big, f"Tracked files over 5 MB: {too_big}"
