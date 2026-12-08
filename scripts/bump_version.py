# /// script
# requires-python = ">=3.11"
# dependencies = ["packaging"]
# ///
"""Prepare both ghand packages for a release."""

import argparse
import re
import shutil
import subprocess
import tomllib
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = (Path("pyproject.toml"), Path("packages/lerobot-robot-ghand/pyproject.toml"))


def replace_line(text: str, pattern: str, replacement: str) -> str:
    updated, count = re.subn(pattern, replacement, text, flags=re.MULTILINE)
    if count != 1:
        raise ValueError(f"Expected one line matching {pattern!r}, found {count}")
    return updated


def bump_version(version: Version) -> None:
    changelog = Path("CHANGELOG.md")
    notes = (ROOT / changelog).read_text(encoding="utf-8")
    heading = rf"^## \[{re.escape(str(version))}\] - (\d{{4}}-\d{{2}}-\d{{2}})$"
    existing = re.search(heading, notes, flags=re.MULTILINE)
    if existing:
        released = existing[1]
    else:
        released = date.today().isoformat()
        notes = replace_line(
            notes, r"^## \[Unreleased\]$", f"## [Unreleased]\n\n## [{version}] - {released}"
        )

    sdk = Path("src/ghand/__init__.py")
    citation = Path("CITATION.cff")
    cff = replace_line(
        (ROOT / citation).read_text(encoding="utf-8"), r"^version: .+$", f"version: {version}"
    )
    updates = {
        changelog: notes,
        citation: replace_line(cff, r"^date-released: .+$", f'date-released: "{released}"'),
        sdk: replace_line(
            (ROOT / sdk).read_text(encoding="utf-8"),
            r'^__version__ = ".+"$',
            f'__version__ = "{version}"',
        ),
    }

    # Resolve the lockfile before changing the checkout, even for a partially prepared release.
    with TemporaryDirectory() as directory:
        staging = Path(directory)
        lock = Path("uv.lock")
        for path in (*MANIFESTS, lock):
            (staging / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, staging / path)
        for path in MANIFESTS:
            project = tomllib.loads((staging / path).read_text(encoding="utf-8"))["project"]
            if version < Version(project["version"]):
                raise ValueError(f"{project['name']} is already at {project['version']}")
            subprocess.run(
                ["uv", "version", "--package", project["name"], "--frozen", str(version)],
                cwd=staging,
                check=True,
            )
        subprocess.run(["uv", "lock"], cwd=staging, check=True)
        for path in (*MANIFESTS, lock):
            updates[path] = (staging / path).read_text(encoding="utf-8")

    for path, content in updates.items():
        target = ROOT / path
        if target.read_text(encoding="utf-8") != content:
            target.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="target release version, e.g. 0.1.1")
    args = parser.parse_args()
    try:
        bump_version(Version(args.version))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
