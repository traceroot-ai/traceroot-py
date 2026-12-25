"""Git metadata fallback for gitfiles and linked worktrees."""

import pytest

from traceroot.git_context import git_context_from_files


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("ref_kind", ["loose", "packed", "detached"])
@pytest.mark.parametrize("oid_length", [40, 64])
def test_linked_worktree(tmp_path, absolute, ref_kind, oid_length):
    checkout = tmp_path / "linked checkout"
    common = tmp_path / "main" / ".git"
    metadata = common / "worktrees" / "linked"
    pointer = str(metadata) if absolute else "../main/.git/worktrees/linked"
    _write(checkout / ".git", f"gitdir: {pointer}\n")
    _write(metadata / "commondir", "../..\n")
    _write(common / "config", '[remote "origin"]\n\turl = git@github.com:acme/web.git\n')
    oid = "a" * oid_length
    if ref_kind == "detached":
        _write(metadata / "HEAD", oid + "\n")
    else:
        _write(metadata / "HEAD", "ref: refs/heads/linked\n")
        other = "b" * oid_length
        _write(common / "packed-refs", f"{other} refs/heads/main\n{oid} refs/heads/linked\n")
        if ref_kind == "loose":
            _write(common / "packed-refs", f"{other} refs/heads/linked\n")
            _write(common / "refs" / "heads" / "linked", oid + "\n")
    assert git_context_from_files(str(checkout)) == {"git_repo": "acme/web", "git_ref": oid}


def test_gitfile_without_commondir(tmp_path):
    checkout = tmp_path / "submodule"
    metadata = tmp_path / "metadata"
    _write(checkout / ".git", "gitdir: ../metadata\n")
    _write(metadata / "config", '[remote "origin"]\n\turl = https://github.com/acme/sub.git\n')
    _write(metadata / "HEAD", "c" * 40 + "\n")
    assert git_context_from_files(str(checkout)) == {"git_repo": "acme/sub", "git_ref": "c" * 40}


@pytest.mark.parametrize(
    "pointer",
    ["not a gitfile\n", "gitdir: \n", "gitdir: ../missing\n", "gitdir: invalid\x00path\n"],
)
def test_invalid_gitfile(tmp_path, pointer):
    _write(tmp_path / ".git", pointer)
    assert git_context_from_files(str(tmp_path)) == {"git_repo": None, "git_ref": None}


@pytest.mark.parametrize("common", ["missing", "invalid\x00path"])
def test_unreadable_commondir_preserves_detached_head(tmp_path, common):
    metadata = tmp_path / ".git"
    _write(metadata / "commondir", common + "\n")
    _write(metadata / "HEAD", "d" * 40 + "\n")
    assert git_context_from_files(str(tmp_path)) == {"git_repo": None, "git_ref": "d" * 40}


def test_invalid_symbolic_ref_preserves_repository(tmp_path):
    metadata = tmp_path / ".git"
    _write(metadata / "config", '[remote "origin"]\n\turl = https://github.com/acme/web.git\n')
    _write(metadata / "HEAD", "ref: refs/heads/inv\x00alid\n")
    assert git_context_from_files(str(tmp_path)) == {"git_repo": "acme/web", "git_ref": None}
