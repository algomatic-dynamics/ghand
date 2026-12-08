import os
import shutil
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("uv") is None, reason="release tooling requires uv")
def test_bump_version_from_partially_updated_workspace(tmp_path: Path) -> None:
    script = tmp_path / "scripts/bump_version.py"
    sdk = tmp_path / "src/ghand/__init__.py"
    citation = tmp_path / "CITATION.cff"
    for target in (script, sdk, citation):
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / target.relative_to(tmp_path), target)

    root = tmp_path / "pyproject.toml"
    root.write_text(
        '[project]\nname = "ghand"\nversion = "1.0.1"\nrequires-python = ">=3.11"\n'
        '[tool.uv.workspace]\nmembers = ["packages/*"]\n'
    )
    plugin = tmp_path / "packages/lerobot-robot-ghand/pyproject.toml"
    plugin.parent.mkdir(parents=True)
    plugin.write_text('[project]\nname = "lerobot_robot_ghand"\nversion = "1.0.0"\n')
    changelog = tmp_path / "CHANGELOG.md"
    changelog.write_text("## [Unreleased]\n\n- Release notes\n\n## [1.0.0] - 2025-01-01\n")
    env = dict(os.environ, UV_OFFLINE="1", UV_CACHE_DIR=str(tmp_path / "uv-cache"))
    subprocess.run(["uv", "lock"], check=True, cwd=tmp_path, env=env)

    def bump(version: str) -> subprocess.CompletedProcess:
        return subprocess.run([sys.executable, str(script), version], cwd=tmp_path, env=env)

    bump("1.0.1").check_returncode()
    for manifest in (root, plugin):
        assert tomllib.loads(manifest.read_text())["project"]["version"] == "1.0.1"
    lock = tmp_path / "uv.lock"
    assert {pkg["version"] for pkg in tomllib.loads(lock.read_text())["package"]} == {"1.0.1"}
    assert '__version__ = "1.0.1"' in sdk.read_text()
    today = date.today().isoformat()
    assert f'version: 1.0.1\ndate-released: "{today}"' in citation.read_text()
    assert f"## [Unreleased]\n\n## [1.0.1] - {today}\n\n- Release notes" in changelog.read_text()

    snapshot = {path: path.read_bytes() for path in (root, plugin, lock, sdk, citation, changelog)}
    bump("1.0.1").check_returncode()
    assert bump("1.0.0").returncode != 0
    assert all(path.read_bytes() == data for path, data in snapshot.items())
