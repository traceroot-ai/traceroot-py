"""Tests for CI/platform git-context harvesting."""

import logging
import ntpath
import types

import traceroot.client as client_mod
import traceroot.git_context as git_context_mod
from traceroot.git_context import git_context_from_files, harvest_ci_git_context


def test_github_actions():
    r = harvest_ci_git_context({"GITHUB_REPOSITORY": "acme/web", "GITHUB_SHA": "a" * 40})
    assert r == {"git_repo": "acme/web", "git_ref": "a" * 40}


def test_empty_env():
    assert harvest_ci_git_context({}) == {"git_repo": None, "git_ref": None}


def test_empty_string_github_treated_as_absent():
    r = harvest_ci_git_context({"GITHUB_REPOSITORY": ""})
    assert r["git_repo"] is None


# ---------------------------------------------------------------------------
# git_context_from_files tests
# ---------------------------------------------------------------------------
def _write(p, content):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def test_files_detached_head_and_git_at_url(tmp_path):
    git_dir = tmp_path / ".git"
    _write(git_dir / "config", '[remote "origin"]\n\turl = git@github.com:acme/web.git\n')
    _write(git_dir / "HEAD", "f" * 40 + "\n")
    r = git_context_from_files(str(tmp_path))
    assert r["git_repo"] == "acme/web"
    assert r["git_ref"] == "f" * 40


def test_files_ref_based_head(tmp_path):
    git_dir = tmp_path / ".git"
    _write(git_dir / "HEAD", "ref: refs/heads/main\n")
    _write(git_dir / "refs" / "heads" / "main", "1" * 40 + "\n")
    r = git_context_from_files(str(tmp_path))
    assert r["git_ref"] == "1" * 40


def test_files_packed_refs(tmp_path):
    # HEAD points at a branch whose loose ref file is absent (gc'd / fresh clone);
    # the SHA lives in packed-refs.
    git_dir = tmp_path / ".git"
    _write(git_dir / "HEAD", "ref: refs/heads/main\n")
    _write(
        git_dir / "packed-refs",
        "# pack-refs with: peeled fully-peeled sorted\n" + "2" * 40 + " refs/heads/main\n",
    )
    r = git_context_from_files(str(tmp_path))
    assert r["git_ref"] == "2" * 40


def test_files_https_url(tmp_path):
    git_dir = tmp_path / ".git"
    _write(git_dir / "config", '[remote "origin"]\n\turl = https://github.com/acme/web.git\n')
    r = git_context_from_files(str(tmp_path))
    assert r["git_repo"] == "acme/web"


def test_files_prefers_url_over_pushurl(tmp_path):
    git_dir = tmp_path / ".git"
    _write(
        git_dir / "config",
        '[remote "origin"]\n\tpushurl = git@github.com:acme/push-mirror.git\n\turl = git@github.com:acme/web.git\n',
    )
    r = git_context_from_files(str(tmp_path))
    assert r["git_repo"] == "acme/web"


def test_files_missing_git_dir(tmp_path):
    r = git_context_from_files(str(tmp_path))
    assert r == {"git_repo": None, "git_ref": None}


def test_client_warns_when_git_unresolved(monkeypatch, caplog):
    for v in (
        "TRACEROOT_GIT_REPO",
        "TRACEROOT_GIT_REF",
        "GITHUB_REPOSITORY",
        "GITHUB_SHA",
    ):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(
        client_mod, "auto_detect_git_context", lambda: {"git_repo": None, "git_ref": None}
    )
    monkeypatch.setattr(
        client_mod, "harvest_ci_git_context", lambda: {"git_repo": None, "git_ref": None}
    )
    monkeypatch.setattr(
        client_mod, "git_context_from_files", lambda: {"git_repo": None, "git_ref": None}
    )
    # Disable OTel initialization to avoid corrupting the shared global TracerProvider
    monkeypatch.setattr(client_mod.TracerootClient, "_initialize", lambda self: None)
    with caplog.at_level(logging.WARNING):
        client_mod.TracerootClient(api_key="test", git_repo=None, git_ref=None)
    assert any("git context incomplete" in r.message for r in caplog.records)
    # The docs link in the warning must point at the live docs host.
    assert any(
        "https://traceroot.ai/docs/tracing/git-context" in r.getMessage() for r in caplog.records
    )


def test_client_treats_empty_git_env_as_unset(monkeypatch, caplog):
    # Empty TRACEROOT_GIT_* must behave like unset: fall through and warn,
    # never store "" as a resolved value.
    monkeypatch.setenv("TRACEROOT_GIT_REPO", "")
    monkeypatch.setenv("TRACEROOT_GIT_REF", "")
    for v in ("GITHUB_REPOSITORY", "GITHUB_SHA"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setattr(
        client_mod, "auto_detect_git_context", lambda: {"git_repo": None, "git_ref": None}
    )
    monkeypatch.setattr(
        client_mod, "harvest_ci_git_context", lambda: {"git_repo": None, "git_ref": None}
    )
    monkeypatch.setattr(
        client_mod, "git_context_from_files", lambda: {"git_repo": None, "git_ref": None}
    )
    monkeypatch.setattr(client_mod.TracerootClient, "_initialize", lambda self: None)
    with caplog.at_level(logging.WARNING):
        c = client_mod.TracerootClient(api_key="test", git_repo=None, git_ref=None)
    assert c.git_repo is None and c.git_ref is None
    assert any("git context incomplete" in r.message for r in caplog.records)


def _windows_os(cwd):
    """An ``os`` stand-in with Windows path rules, so these tests run on any platform."""
    return types.SimpleNamespace(path=ntpath, sep="\\", getcwd=lambda: cwd)


def test_source_path_matches_forward_slash_git_root_on_windows(monkeypatch):
    # git prints C:/repo on Windows; code frames carry C:\repo\...
    monkeypatch.setattr(git_context_mod, "os", _windows_os(r"C:\repo\src"))
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: "C:/repo")
    assert git_context_mod._relative_path(r"C:\repo\src\agent.py") == "src/agent.py"


def test_source_path_ignores_drive_letter_case_on_windows(monkeypatch):
    monkeypatch.setattr(git_context_mod, "os", _windows_os(r"D:\other"))
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: "C:/repo")
    assert git_context_mod._relative_path(r"c:\repo\pkg\tool.py") == "pkg/tool.py"


def test_source_path_cwd_fallback_uses_forward_slashes_on_windows(monkeypatch):
    monkeypatch.setattr(git_context_mod, "os", _windows_os(r"C:\app"))
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: None)
    assert git_context_mod._relative_path(r"C:\app\src\agent.py") == "src/agent.py"


def test_source_path_outside_git_root_and_cwd_is_unchanged_on_windows(monkeypatch):
    monkeypatch.setattr(git_context_mod, "os", _windows_os(r"D:\app"))
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: "C:/repo")
    assert git_context_mod._relative_path(r"E:\lib\x.py") == r"E:\lib\x.py"


def test_source_path_under_git_root_on_this_platform(tmp_path, monkeypatch):
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: str(tmp_path))
    nested = tmp_path / "src" / "agent.py"
    assert git_context_mod._relative_path(str(nested)) == "src/agent.py"


def test_source_path_falls_back_to_cwd_when_git_root_misses_on_windows(monkeypatch):
    monkeypatch.setattr(git_context_mod, "os", _windows_os(r"C:\app"))
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: "C:/repo")
    assert git_context_mod._relative_path(r"C:\app\src\agent.py") == "src/agent.py"


def test_source_path_sibling_of_git_root_is_not_inside_it_on_windows(monkeypatch):
    monkeypatch.setattr(git_context_mod, "os", _windows_os(r"D:\app"))
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: "C:/repo")
    assert git_context_mod._relative_path(r"C:\repo-other\x.py") == r"C:\repo-other\x.py"


def test_source_path_sibling_of_git_root_is_not_inside_it(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.chdir(root)  # cwd is the root too, so neither base may claim the sibling
    sibling = str(tmp_path / "repo-other" / "x.py")
    monkeypatch.setattr(git_context_mod, "_get_git_root", lambda: str(root))
    assert git_context_mod._relative_path(sibling) == sibling
