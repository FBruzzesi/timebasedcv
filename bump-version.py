"""Bump the version, tag it, and push the release.

Pushing the tag triggers the PyPI publish workflow: use `--dry-run` to preview the commands first.

    python bump-version.py {patch,minor,major} [--dry-run]

Adjusted from narwhals.

https://github.com/narwhals-dev/narwhals/blob/25701453aaa0556adc491e428f6d5724a1eac177/utils/bump_version.py

License: MIT
Copyright (c) 2024 Marco Gorelli
"""

# ruff: noqa: S603, T201
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys

REMOTE = "origin"
RELEASE_BRANCH = "bump-version"


def run(*args: str, dry_run: bool = False) -> str:
    """Print and run a command, return its stdout and raise if it fails. Only print it if `dry_run`."""
    print(f"{'[dry-run] ' if dry_run else ''}$ {shlex.join(args)}", flush=True)
    if dry_run:
        return ""
    return subprocess.run(args, check=True, text=True, stdout=subprocess.PIPE).stdout.strip()


def release(how: str, *, dry_run: bool) -> None:
    """Release `<REMOTE>/main` with its version bumped by `how`."""
    # Uncommitted changes to tracked files would be carried over to the release commit.
    if changes := run("git", "status", "--porcelain", "--untracked-files=no"):
        msg = f"Commit or stash your changes first:\n{changes}"
        raise RuntimeError(msg)

    run("git", "fetch", REMOTE, "--tags", "--prune", dry_run=dry_run)
    run("git", "checkout", "--no-track", "-B", RELEASE_BRANCH, f"{REMOTE}/main", dry_run=dry_run)

    # A dry run previews the bump of the version currently checked out.
    preview = ["--dry-run"] if dry_run else []
    version = run("uv", "version", "--bump", how, "--short", "--no-sync", *preview)
    if not version:
        msg = "`uv version --bump` returned an empty version."
        raise RuntimeError(msg)
    tag = f"v{version}"

    run("git", "add", "pyproject.toml", dry_run=dry_run)
    run("git", "commit", "-m", f"release: Bump version to {version}", dry_run=dry_run)
    run("git", "tag", "-a", tag, "-m", tag, dry_run=dry_run)
    # Atomic: the tag must not be published if the branch is rejected.
    run(
        "git",
        "push",
        "--atomic",
        REMOTE,
        f"HEAD:refs/heads/{RELEASE_BRANCH}",
        f"refs/tags/{tag}",
        dry_run=dry_run,
    )
    print(f"{'[dry-run] Would release' if dry_run else 'Released'} {tag}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Bump the version, tag it, and push the release.")
    parser.add_argument("how", choices=("patch", "minor", "major"))
    parser.add_argument("--dry-run", action="store_true", help="print the commands without changing anything")
    arguments = parser.parse_args()
    try:
        release(arguments.how, dry_run=arguments.dry_run)
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        sys.exit(f"error: {exc}")
