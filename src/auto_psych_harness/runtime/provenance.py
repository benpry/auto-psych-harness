"""Code provenance: identify the exact harness code version running an experiment.

Returns the git HEAD SHA when running from a git checkout, appending
``-dirty-<12-hex-hash>`` when tracked files differ from HEAD or untracked
files are present (hashing both the diff and untracked file contents so two
different dirty states do not collide). Outside a git repository (or when
``git`` is unavailable), falls back to ``pkg-<installed-version>``.
"""

from __future__ import annotations

import hashlib
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import auto_psych_harness


def _package_fallback() -> str:
    try:
        return f"pkg-{version('auto-psych-harness')}"
    except PackageNotFoundError:
        return "pkg-unknown"


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            timeout=10,
        )
    except (FileNotFoundError, OSError, subprocess.SubprocessError):
        return None


def code_commit(root: Path | None = None) -> str:
    """Return the git commit (with ``-dirty-<hash>`` if modified) or package version."""
    cwd = Path(root).resolve() if root is not None else Path(auto_psych_harness.__file__).resolve().parent
    head = _git(cwd, "rev-parse", "HEAD")
    if head is None or head.returncode != 0:
        return _package_fallback()
    sha = head.stdout.decode("utf-8", errors="replace").strip()
    if not sha:
        return _package_fallback()
    top = _git(cwd, "rev-parse", "--show-toplevel")
    repo_root = Path(top.stdout.decode("utf-8", errors="replace").strip()) if top and top.returncode == 0 else cwd

    status = _git(repo_root, "status", "--porcelain", "-z", "--untracked-files=all")
    if status is None or status.returncode != 0 or not status.stdout:
        return sha

    hasher = hashlib.sha256()
    hasher.update(status.stdout)
    diff = _git(repo_root, "diff", "HEAD")
    if diff is not None and diff.returncode == 0:
        hasher.update(b"\x00DIFF\x00")
        hasher.update(diff.stdout)
    untracked = _git(repo_root, "ls-files", "--others", "--exclude-standard", "-z")
    if untracked is not None and untracked.returncode == 0:
        for rel in sorted(p for p in untracked.stdout.split(b"\x00") if p):
            path = repo_root / rel.decode("utf-8", errors="surrogateescape")
            hasher.update(b"\x00UNTRACKED\x00" + rel + b"\x00")
            try:
                if path.is_file() and not path.is_symlink():
                    hasher.update(path.read_bytes())
                elif path.is_symlink():
                    hasher.update(str(path.readlink()).encode("utf-8", errors="surrogateescape"))
            except OSError:
                pass
    return f"{sha}-dirty-{hasher.hexdigest()[:12]}"
