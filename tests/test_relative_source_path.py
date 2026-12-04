"""Regression tests for source path resolution."""

import traceroot.git_context as git_context


def test_relative_path_prefers_git_root(tmp_path, monkeypatch):
    root = tmp_path / "project"
    cwd = root / "src"
    cwd.mkdir(parents=True)
    monkeypatch.chdir(cwd)
    monkeypatch.setattr(git_context, "_get_git_root", lambda: str(root))
    assert git_context._relative_path(str(cwd / "main.py")) == str(
        cwd.relative_to(root) / "main.py"
    )


def test_relative_path_rejects_sibling_prefix(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.chdir(root)
    monkeypatch.setattr(git_context, "_get_git_root", lambda: str(root))
    sibling = str(tmp_path / "project-backup" / "main.py")
    assert git_context._relative_path(sibling) == sibling


def test_relative_path_falls_back_to_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(git_context, "_get_git_root", lambda: None)
    assert git_context._relative_path(str(tmp_path / "main.py")) == "main.py"


def test_relative_path_preserves_relative_input(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(git_context, "_get_git_root", lambda: str(tmp_path))
    assert git_context._relative_path("main.py") == "main.py"


def test_relative_path_does_not_read_cwd_when_git_root_matches(tmp_path, monkeypatch):
    monkeypatch.setattr(git_context, "_get_git_root", lambda: str(tmp_path))

    def unavailable_cwd():
        raise FileNotFoundError("working directory no longer exists")

    with monkeypatch.context() as patch:
        patch.setattr(git_context.os, "getcwd", unavailable_cwd)
        result = git_context._relative_path(str(tmp_path / "main.py"))
    assert result == "main.py"


def test_relative_path_preserves_absolute_when_cwd_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(git_context, "_get_git_root", lambda: None)

    def unavailable_cwd():
        raise FileNotFoundError("working directory no longer exists")

    filepath = str(tmp_path / "main.py")
    with monkeypatch.context() as patch:
        patch.setattr(git_context.os, "getcwd", unavailable_cwd)
        result = git_context._relative_path(filepath)
    assert result == filepath


def test_relative_path_outside_git_root_when_cwd_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(git_context, "_get_git_root", lambda: str(tmp_path / "project"))

    def unavailable_cwd():
        raise PermissionError("working directory is inaccessible")

    filepath = str(tmp_path / "external" / "main.py")
    with monkeypatch.context() as patch:
        patch.setattr(git_context.os, "getcwd", unavailable_cwd)
        result = git_context._relative_path(filepath)
    assert result == filepath
