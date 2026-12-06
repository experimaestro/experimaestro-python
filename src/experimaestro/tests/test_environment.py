"""Tests for environment capture utilities"""

import json
import subprocess
from importlib.metadata import PathDistribution

import pytest

from experimaestro import DirtyGitAction, DirtyGitError, experiment
from experimaestro.utils import environment
from experimaestro.utils.git import get_git_info
from experimaestro.utils.environment import (
    get_environment_info,
    get_editable_packages_git_info,
    get_current_environment,
    load_environment_info,
    ExperimentEnvironment,
)

# Mark all tests in this module as workspace tests
pytestmark = [pytest.mark.workspace]


class TestGetGitInfo:
    """Tests for get_git_info function"""

    def test_returns_dict_in_git_repo(self, tmp_path):
        """Test that get_git_info returns a dict when in a git repo"""
        # Use the current working directory which should be a git repo
        git_info = get_git_info()

        assert git_info is not None
        assert isinstance(git_info, dict)
        assert "commit" in git_info
        assert "commit_short" in git_info
        assert "branch" in git_info
        assert "dirty" in git_info
        assert "message" in git_info
        assert "author" in git_info
        assert "date" in git_info

    def test_commit_format(self):
        """Test that commit hashes have correct format"""
        git_info = get_git_info()
        if git_info is None:
            pytest.skip("Not in a git repository")

        # Full commit should be 40 hex characters
        assert len(git_info["commit"]) == 40
        assert all(c in "0123456789abcdef" for c in git_info["commit"])

        # Short commit should be 7-12 characters (git uses more if needed for uniqueness)
        assert 7 <= len(git_info["commit_short"]) <= 12

    def test_returns_none_for_non_git_dir(self, tmp_path):
        """Test that get_git_info returns None for non-git directories"""
        git_info = get_git_info(tmp_path)
        assert git_info is None

    def test_dirty_flag(self):
        """Test that dirty flag is a boolean"""
        git_info = get_git_info()
        if git_info is None:
            pytest.skip("Not in a git repository")

        assert isinstance(git_info["dirty"], bool)


class TestGetEnvironmentInfo:
    """Tests for get_environment_info function"""

    def test_returns_dict_with_required_keys(self):
        """Test that get_environment_info returns dict with required keys"""
        env_info = get_environment_info()

        assert isinstance(env_info, dict)
        assert "python_version" in env_info
        assert "packages" in env_info
        assert "editable_packages" in env_info

    def test_python_version_format(self):
        """Test that python_version has correct format"""
        env_info = get_environment_info()
        version = env_info["python_version"]

        # Should be in format X.Y.Z
        parts = version.split(".")
        assert len(parts) == 3
        assert all(part.isdigit() for part in parts)

    def test_packages_is_dict(self):
        """Test that packages is a dict of name -> version"""
        env_info = get_environment_info()
        packages = env_info["packages"]

        assert isinstance(packages, dict)
        assert len(packages) > 0  # Should have at least some packages

        # Check that all values are strings (versions)
        for name, version in packages.items():
            assert isinstance(name, str)
            assert isinstance(version, str)

    def test_experimaestro_is_editable(self):
        """Test that experimaestro itself is detected as editable"""
        env_info = get_environment_info()
        editable = env_info["editable_packages"]

        # When running tests, experimaestro should be installed in editable mode
        assert "experimaestro" in editable
        assert "version" in editable["experimaestro"]
        assert "path" in editable["experimaestro"]
        assert "git" in editable["experimaestro"]

    def test_editable_package_has_git_info(self):
        """Test that editable packages include git info"""
        env_info = get_environment_info()
        editable = env_info["editable_packages"]

        # experimaestro should have git info since it's in a git repo
        if "experimaestro" in editable:
            git_info = editable["experimaestro"]["git"]
            if git_info is not None:  # May be None if not in git repo
                assert "commit" in git_info
                assert "dirty" in git_info


class TestGetEditablePackagesGitInfo:
    """Tests for get_editable_packages_git_info function"""

    def test_returns_dict(self):
        """Test that function returns a dict"""
        result = get_editable_packages_git_info()
        assert isinstance(result, dict)

    def test_contains_experimaestro(self):
        """Test that experimaestro is in the result"""
        result = get_editable_packages_git_info()
        assert "experimaestro" in result


class TestSaveAndLoadEnvironmentInfo:
    """Tests for get_current_environment and load_environment_info functions"""

    def test_save_creates_file(self, tmp_path):
        """Test that get_current_environment + save creates a JSON file"""
        path = tmp_path / "environment.json"

        env = get_current_environment()
        env.save(path)

        assert path.exists()
        assert isinstance(env, ExperimentEnvironment)

    def test_save_writes_valid_json(self, tmp_path):
        """Test that saved file contains valid JSON"""
        path = tmp_path / "environment.json"

        env = get_current_environment()
        env.save(path)

        content = json.loads(path.read_text())
        assert "python_version" in content
        assert "packages" in content
        assert "editable_packages" in content

    def test_load_reads_saved_data(self, tmp_path):
        """Test that load_environment_info reads back saved data"""
        path = tmp_path / "environment.json"

        saved = get_current_environment()
        saved.save(path)
        loaded = load_environment_info(path)

        assert loaded.python_version == saved.python_version
        assert loaded.packages == saved.packages
        assert loaded.editable_packages == saved.editable_packages

    def test_load_returns_none_for_missing_file(self, tmp_path):
        """Test that load returns None for non-existent file"""
        path = tmp_path / "nonexistent.json"

        result = load_environment_info(path)

        assert result is None

    def test_load_returns_empty_for_invalid_json(self, tmp_path):
        """Test that load returns empty ExperimentEnvironment for invalid JSON"""
        path = tmp_path / "invalid.json"
        path.write_text("not valid json{")

        result = load_environment_info(path)

        # Returns empty ExperimentEnvironment (graceful degradation)
        assert result is not None
        assert result.python_version is None
        assert result.packages == {}
        assert result.editable_packages == {}


class TestExperimentEnvironmentSaving:
    """Integration tests for environment saving in experiments"""

    def test_experiment_saves_environment_info(self, xpmdirectory):
        """Test that experiment saves environment.json on start"""
        from experimaestro import experiment

        # Just enter the experiment context, no need to run any tasks
        with experiment(xpmdirectory, "test-env-save") as xp:
            pass  # environment.json should be saved on __enter__

        env_path = xp.workdir / "environment.json"
        assert env_path.exists()

        env_info = json.loads(env_path.read_text())
        assert "python_version" in env_info
        assert "packages" in env_info
        assert "editable_packages" in env_info


def _git(path, *args):
    subprocess.run(
        ["git", "-c", "user.name=A", "-c", "user.email=a@example.org", *args],
        cwd=path,
        check=True,
        capture_output=True,
    )


@pytest.fixture
def repository(tmp_path):
    """A git repository without uncommitted changes"""
    path = tmp_path / "my library"
    path.mkdir()
    _git(path, "init")
    _git(path, "commit", "--allow-empty", "-m", "first")
    return path


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Simulates the installed packages, given their `direct_url.json`"""

    def install(**direct_urls):
        dists = []
        for name, direct_url in direct_urls.items():
            info = tmp_path / "site-packages" / f"{name}-1.0.dist-info"
            info.mkdir(parents=True)
            (info / "METADATA").write_text(f"Name: {name}\nVersion: 1.0\n")
            if direct_url is not None:
                (info / "direct_url.json").write_text(json.dumps(direct_url))
            dists.append(PathDistribution(info))
        monkeypatch.setattr(environment, "distributions", lambda: dists)

    return install


def _editable(path):
    return {"url": path.as_uri(), "dir_info": {"editable": True}}


@pytest.mark.parametrize(
    "url,saved",
    [
        ("https://example.org/lib.git", "https://example.org/lib.git"),
        ("https://user:token@example.org/lib.git", "https://example.org/lib.git"),
        ("ssh://git@example.org/lib.git", "ssh://git@example.org/lib.git"),
    ],
)
def test_git_packages(installed, url, saved):
    """The commit of a pinned package is saved, but no credentials"""
    vcs_info = {"vcs": "git", "commit_id": "0" * 40, "requested_revision": "main"}
    installed(released=None, pinned={"url": url, "vcs_info": vcs_info})

    env = environment.get_current_environment()
    assert env.packages == {"released": "1.0", "pinned": "1.0"}
    assert env.editable_packages == {}
    assert env.git_packages == {
        "pinned": {
            "version": "1.0",
            "url": saved,
            "commit": "0" * 40,
            "requested_revision": "main",
        }
    }
    assert ExperimentEnvironment.from_dict(env.to_dict()) == env


def test_editable_package_path(installed, repository):
    """The path of an editable package may hold escaped characters"""
    installed(lib=_editable(repository))
    info = get_editable_packages_git_info()["lib"]
    assert info["path"] == str(repository)
    assert info["git"]["dirty"] is False


class TestDirtyGit:
    """The dirty git check of the project and of the editable packages"""

    def run(self, xpmdirectory, action, *project_paths):
        with experiment(
            xpmdirectory, "dirty", dirty_git=action, project_paths=list(project_paths)
        ):
            pass

    def test_clean(self, xpmdirectory, installed, repository):
        installed(lib=_editable(repository))
        self.run(xpmdirectory, DirtyGitAction.ERROR)

    def test_error(self, xpmdirectory, installed, repository):
        installed(lib=_editable(repository))
        (repository / "new.py").touch()
        with pytest.raises(DirtyGitError, match="editable package lib"):
            self.run(xpmdirectory, DirtyGitAction.ERROR)

    @pytest.mark.parametrize("action", [DirtyGitAction.WARN, DirtyGitAction.IGNORE])
    def test_no_error(self, xpmdirectory, installed, repository, action):
        installed(lib=_editable(repository))
        (repository / "new.py").touch()
        self.run(xpmdirectory, action)

    def test_project_once(self, xpmdirectory, installed, repository):
        """The project is an editable package: only one message"""
        package = repository / "package"
        package.mkdir()
        (package / "new.py").touch()
        installed(project=_editable(repository))
        with pytest.raises(DirtyGitError) as e:
            self.run(xpmdirectory, DirtyGitAction.ERROR, package)
        assert str(e.value).startswith("Project repository")
        assert "\n" not in str(e.value)
