import pytest

from traceroot import git_context


def _repo_for(tmp_path, url):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text(f'[remote "origin"]\n\turl = {url}\n')
    return git_context.git_context_from_files(str(tmp_path)).get("git_repo")


@pytest.mark.parametrize(
    "url",
    [
        "https://x-access-token:secret@github.com/owner/repo.git",
        "https://user@github.com/owner/repo",
        "https://github.com/owner/repo.git/",
    ],
)
def test_reads_owner_repo(tmp_path, url):
    assert _repo_for(tmp_path, url) == "owner/repo"


def test_ignores_github_in_another_hosts_path(tmp_path):
    assert _repo_for(tmp_path, "https://example.com/@github.com/owner/repo") is None
