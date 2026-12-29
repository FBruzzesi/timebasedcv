from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "bump-version.py"
PYPROJECT = '[project]\nname = "demo"\nversion = "0.1.0"\nrequires-python = ">=3.10"\n'


def git(cwd: Path, *args: str) -> str:
    """Run a git command in `cwd` and return its stdout."""
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()  # noqa: S603, S607


def bump(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the release script in `cwd`."""
    return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=cwd, check=False, capture_output=True, text=True)  # noqa: S603


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Clone of a bare `origin` remote having `main`, with `main` checked out."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "test")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "test@example.com")

    git(tmp_path, "init", "--bare", "-b", "main", "origin.git")
    git(tmp_path, "init", "-b", "main", "repo")
    repo = tmp_path / "repo"
    (repo / "pyproject.toml").write_text(PYPROJECT)
    (repo / ".gitignore").write_text("*.lock\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "init")
    git(repo, "remote", "add", "origin", "../origin.git")
    git(repo, "push", "origin", "main")
    return repo


def test_bump_version_releases_origin_main_only(repo: Path) -> None:
    """The release has only the version bump on top of `origin/main`, and no local commits or tags."""
    main = git(repo, "rev-parse", "origin/main")
    git(repo, "commit", "--allow-empty", "-m", "unpushed")
    unpushed = git(repo, "rev-parse", "main")
    git(repo, "tag", "-a", "local-only", "-m", "local-only")

    result = bump(repo, "minor")

    assert result.returncode == 0, result.stderr
    assert git(repo, "rev-parse", "main") == unpushed
    origin = repo.parent / "origin.git"
    assert git(origin, "tag") == "v0.2.0"
    released = git(origin, "rev-parse", "v0.2.0^{commit}")
    assert git(origin, "rev-parse", "bump-version", "v0.2.0^{commit}^") == f"{released}\n{main}"
    assert 'version = "0.2.0"' in git(origin, "show", "v0.2.0:pyproject.toml")
    assert git(origin, "diff", "--name-only", main, released) == "pyproject.toml"


def test_bump_version_dry_run_changes_nothing(repo: Path) -> None:
    """A dry run shows the next version and changes no ref or file."""
    before = git(repo, "for-each-ref")

    result = bump(repo, "patch", "--dry-run")

    assert result.returncode == 0, result.stderr
    assert "Would release v0.1.1" in result.stdout
    assert git(repo, "for-each-ref") == before
    assert not git(repo, "status", "--porcelain")


def test_bump_version_refuses_uncommitted_changes(repo: Path) -> None:
    """The script stops before it changes anything if a tracked file has changes."""
    (repo / "pyproject.toml").write_text(f"{PYPROJECT}# wip\n")

    result = bump(repo, "patch")

    assert result.returncode == 1
    assert "Commit or stash" in result.stderr
    assert (repo / "pyproject.toml").read_text().endswith("# wip\n")


def test_bump_version_rejected_branch_does_not_publish_the_tag(repo: Path) -> None:
    """The tag, which starts the publish workflow, is not pushed if the branch is rejected."""
    git(repo, "commit", "--allow-empty", "-m", "diverged")
    git(repo, "push", "origin", "HEAD:bump-version")

    result = bump(repo, "patch")

    assert result.returncode == 1
    assert not git(repo.parent / "origin.git", "tag")
