"""Tests of the scripts in this folder. Run them with `uv run pytest ci`."""

import io
import shutil
import subprocess
import tarfile
import tomllib
import zipfile

import check_release
import pytest
import stamp_version

BY_HAND, PUSH = "workflow_dispatch", "push"
TAGS = [
    "manylinux2014_x86_64.manylinux_2_17_x86_64",
    "manylinux2014_aarch64.manylinux_2_17_aarch64",
    "macosx_10_12_x86_64",
    "macosx_11_0_arm64",
    "win_amd64",
]


def git(folder, *arguments):
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *arguments], cwd=folder, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    """A clone with two commits on main, and one more on the branch it is on."""
    origin, clone = tmp_path / "origin", tmp_path / "clone"
    origin.mkdir()
    git(origin, "init", "-b", "main")
    (origin / "Cargo.toml").write_text('[workspace.package]\nversion = "1.2.3"\n')
    git(origin, "add", ".")
    git(origin, "commit", "-m", "one")
    git(origin, "commit", "--allow-empty", "-m", "two")
    git(tmp_path, "clone", str(origin), str(clone))
    git(clone, "switch", "-c", "other")
    git(clone, "commit", "--allow-empty", "-m", "three")
    return clone


# ---- Which branches and tags may be published ----


def test_by_hand_only_on_main(repo):
    assert check_release.check_ref(BY_HAND, "refs/heads/main", repo) is None
    for ref in ["refs/heads/dev", "refs/heads/mainly", "refs/tags/v1.2.3", "refs/tags/main"]:
        assert "start this on main" in check_release.check_ref(BY_HAND, ref, repo)


@pytest.mark.parametrize("commit", ["origin/main", "origin/main~1"])
def test_a_tag_on_main(repo, commit):
    git(repo, "checkout", commit)
    assert check_release.check_ref(PUSH, "refs/tags/v1.2.3", repo) is None


def test_a_tag_that_is_not_on_main(repo):
    assert "not on main" in check_release.check_ref(PUSH, "refs/tags/v1.2.3", repo)


@pytest.mark.parametrize("tag", ["v1.2.4", "v1.2", "v1.2.3.dev1", "v1.2.3-dev.1", "v"])
def test_a_tag_with_another_version(repo, tag):
    git(repo, "checkout", "origin/main")
    assert "needs refs/tags/v1.2.3" in check_release.check_ref(PUSH, f"refs/tags/{tag}", repo)


@pytest.mark.parametrize(
    "event, ref",
    [(PUSH, "refs/heads/main"), (PUSH, "refs/tags/1.2.3"), ("pull_request", "refs/tags/v1.2.3")],
)
def test_nothing_else_is_published(repo, event, ref):
    git(repo, "checkout", "origin/main")
    assert "nothing is published" in check_release.check_ref(event, ref, repo)


def test_without_main_it_stops(repo):
    git(repo, "remote", "remove", "origin")
    with pytest.raises(SystemExit, match="can't compare"):
        check_release.check_ref(PUSH, "refs/tags/v1.2.3", repo)


# ---- Which packages may be published ----


def metadata(version):
    return f"Metadata-Version: 2.4\nName: jef-flint\nVersion: {version}\n\nText\n".encode()


def make_wheel(folder, tag, version="1.2.3", inside=None):
    path = folder / f"jef_flint-{version}-cp311-abi3-{tag}.whl"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr(f"jef_flint-{version}.dist-info/METADATA", metadata(inside or version))
    return path


def make_source(folder, version="1.2.3"):
    path = folder / f"jef_flint-{version}.tar.gz"
    with tarfile.open(path, "w:gz") as source:
        info = tarfile.TarInfo(f"jef_flint-{version}/PKG-INFO")
        info.size = len(metadata(version))
        source.addfile(info, io.BytesIO(metadata(version)))
    return path


@pytest.fixture
def packages(tmp_path):
    for tag in TAGS:
        make_wheel(tmp_path, tag)
    make_source(tmp_path)
    return tmp_path


def test_all_packages(packages):
    assert check_release.check_packages(packages, "1.2.3") == []


def test_every_package_is_needed(packages):
    for path in list(packages.iterdir()):
        data = path.read_bytes()
        path.unlink()
        assert len(check_release.check_packages(packages, "1.2.3")) == 1, path.name
        path.write_bytes(data)


def test_a_wheel_with_another_version(packages):
    make_wheel(packages, TAGS[0]).unlink()
    make_wheel(packages, TAGS[0], "1.2.4")
    problems = check_release.check_packages(packages, "1.2.3")
    assert len(problems) == 2 and "unexpected file" in problems[1]


def test_a_wheel_with_another_version_inside(packages):
    make_wheel(packages, TAGS[0], inside="1.2.4")
    (problem,) = check_release.check_packages(packages, "1.2.3")
    assert "metadata says" in problem


def test_a_file_too_many(packages):
    make_wheel(packages, "linux_x86_64")
    (problem,) = check_release.check_packages(packages, "1.2.3")
    assert "unexpected file" in problem


def test_no_packages(tmp_path):
    assert len(check_release.check_packages(tmp_path, "1.2.3")) == 6


# ---- Versions of trial builds ----


def test_stamping(tmp_path):
    old = check_release.cargo_version()
    for name in ["Cargo.toml", "Cargo.lock"]:
        shutil.copy(stamp_version.ROOT / name, tmp_path)
    before = (tmp_path / "Cargo.lock").read_text(encoding="utf-8").splitlines()

    assert stamp_version.stamp(tmp_path, 57) == f"{old}-dev.57"
    assert check_release.cargo_version(tmp_path) == f"{old}-dev.57"
    assert check_release.python_version(f"{old}-dev.57") == f"{old}.dev57"
    after = (tmp_path / "Cargo.lock").read_text(encoding="utf-8")
    ours = [p for p in tomllib.loads(after)["package"] if p["name"].startswith("jef-flint")]
    assert [p["version"] for p in ours] == [f"{old}-dev.57"] * 2
    assert sum(a != b for a, b in zip(before, after.splitlines(), strict=True)) == 2

    with pytest.raises(SystemExit, match="can't get a dev number"):
        stamp_version.stamp(tmp_path, 58)
