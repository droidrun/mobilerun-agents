import importlib.util
import subprocess
import sys
import tarfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[3]


def test_wheel_scope(tmp_path):
    script = ROOT / "scripts/prepare_split_env.py"
    assert script.exists()
    spec = importlib.util.spec_from_file_location("split_harness", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    wheel = tmp_path / "test.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr("mobilerun/__init__.py", "")
    with pytest.raises(ValueError):
        mod.validate_wheel(wheel)
    with ZipFile(wheel, "w") as archive:
        archive.writestr("mobilerun_agents/assets/prompt.md", "prompt")
        archive.writestr("mobilerun_agents-0.1.0.dist-info/METADATA", "")
    assert "mobilerun_agents/assets/prompt.md" in mod.validate_wheel(wheel)


def test_wheel_rejects_traversal_and_other_prefix(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "split_harness", ROOT / "scripts/prepare_split_env.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in (
        "mobilerun_agents/../../escape.py",
        "mobilerun/other.py",
        "mobilerun_agents-extra/evil.dist-info/METADATA",
    ):
        wheel = tmp_path / "test.whl"
        with ZipFile(wheel, "w") as archive:
            archive.writestr(name, "")
        with pytest.raises(ValueError):
            mod.validate_wheel(wheel)


def test_actual_wheel_and_sdist_resources(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "split_harness", ROOT / "scripts/prepare_split_env.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    direct = tmp_path / "direct"
    rebuilt = tmp_path / "rebuilt"
    build = [sys.executable, "-m", "hatchling", "build"]
    subprocess.run([*build, "-d", str(direct)], cwd=ROOT, check=True)
    source = tmp_path / "source"
    with tarfile.open(next(direct.glob("*.tar.gz"))) as archive:
        source_files = {name.split("/", 1)[-1] for name in archive.getnames()}
        assert {"CHANGELOG.md", "CONTRIBUTING.md"} <= source_files
        archive.extractall(source, filter="data")
    [sdist] = source.iterdir()
    subprocess.run([*build, "-t", "wheel", "-d", str(rebuilt)], cwd=sdist, check=True)
    package = ROOT / "src/mobilerun_agents"
    expected = {
        path.relative_to(ROOT / "src").as_posix()
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path != package / "README.md"
    }
    for directory in (direct, rebuilt):
        wheel = next(directory.glob("*.whl"))
        names = set(mod.validate_wheel(wheel))
        assert all(
            not PurePosixPath(name).is_absolute()
            and ".." not in PurePosixPath(name).parts
            and "\\" not in name
            for name in names
        )
        packaged = {name for name in names if name.startswith("mobilerun_agents/")}
        assert {name.split("/")[1] for name in packaged} == {
            "agent",
            "cli",
            "clients",
            "config",
            "errors",
            "models",
            "storage",
            "utils",
            "assets",
            "__init__.py",
            "py.typed",
        }
        assert packaged == expected
        assert "mobilerun/__init__.py" not in names
        with ZipFile(wheel) as archive:
            for name in expected:
                assert archive.read(name) == (ROOT / "src" / name).read_bytes()
