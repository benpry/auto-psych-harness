"""Tests for code provenance (git commit + dirty fingerprint, package fallback)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from auto_psych_harness.runtime.provenance import code_commit

pytestmark = pytest.mark.slow  # runs git in subprocesses


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _init_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")
    (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
    _git(repo, "add", "a.py")
    _git(repo, "commit", "-m", "init")
    sha = _git(repo, "rev-parse", "HEAD")
    return repo, sha


def test_clean_git_repo_returns_exact_head_sha(tmp_path):
    repo, sha = _init_repo(tmp_path)
    assert code_commit(repo) == sha


def test_dirty_git_repo_appends_deterministic_dirty_hash(tmp_path):
    repo, sha = _init_repo(tmp_path)
    (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
    first = code_commit(repo)
    assert first.startswith(f"{sha}-dirty-")
    assert len(first.split("-dirty-")[1]) == 12
    assert code_commit(repo) == first  # deterministic for the same dirty state

    # A different edit changes the dirty hash.
    (repo / "a.py").write_text("x = 3\n", encoding="utf-8")
    second = code_commit(repo)
    assert second.startswith(f"{sha}-dirty-")
    assert second != first


def test_untracked_file_marks_repo_dirty(tmp_path):
    repo, sha = _init_repo(tmp_path)
    (repo / "extra.py").write_text("y = 1\n", encoding="utf-8")
    dirty = code_commit(repo)
    assert dirty.startswith(f"{sha}-dirty-")
    # Changing the untracked file's content changes the fingerprint too.
    (repo / "extra.py").write_text("y = 2\n", encoding="utf-8")
    assert code_commit(repo) != dirty


def test_outside_git_repo_falls_back_to_package_version(tmp_path):
    plain = tmp_path / "not_a_repo"
    plain.mkdir()
    assert code_commit(plain) == "pkg-0.1.0"


def test_default_root_returns_current_repo_commit():
    commit = code_commit()
    assert len(commit) >= 40 or commit.startswith("pkg-")
