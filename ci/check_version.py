#!/usr/bin/env python3
"""Verify ComfyUI-OrbitX2V version, Comfy Registry 3-part SemVer, and orbit-x2v floor consistency."""

from __future__ import annotations

import argparse
import os
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _extract_orbit_constraint(lines: list[str]) -> str:
    for line in lines:
        s = line.strip().strip('"').strip("'").rstrip(",")
        if s.startswith("orbit-x2v"):
            return s
    raise AssertionError("Could not find orbit-x2v dependency constraint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="", help="Optional git tag name (e.g. v0.5.5)")
    args = parser.parse_args()

    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(pyproject["project"]["version"])
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise AssertionError(
            f"Comfy Registry requires strict 3-part SemVer X.Y.Z, got {version!r}"
        )

    deps = [str(d) for d in pyproject["project"]["dependencies"]]
    py_orbit = _extract_orbit_constraint(deps)
    req_lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    req_orbit = _extract_orbit_constraint(req_lines)
    if py_orbit != req_orbit:
        raise AssertionError(
            f"orbit-x2v constraint mismatch: pyproject.toml={py_orbit!r} vs requirements.txt={req_orbit!r}"
        )

    changelog = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    if f"v{version}" not in changelog:
        raise AssertionError(f"CHANGELOG.md missing heading/mention for v{version}")

    if args.tag:
        norm_tag = args.tag.strip()
        if not norm_tag.startswith("v"):
            raise AssertionError(f"Release tag {norm_tag!r} must start with 'v'")
        if norm_tag[1:] != version:
            raise AssertionError(f"Tag {norm_tag!r} does not match pyproject.toml version {version!r}")

    floor = req_orbit.split(">=", 1)[1].strip() if ">=" in req_orbit else ""
    gh_out = os.environ.get("GITHUB_OUTPUT", "").strip()
    if gh_out:
        out_file = Path(gh_out)
        if out_file.parent.exists():
            with out_file.open("a", encoding="utf-8") as fh:
                fh.write(f"version={version}\n")
                fh.write(f"engine_floor={floor}\n")

    print(f"NODE_VERSION_CHECK_OK: version={version} orbit_constraint={py_orbit}")


if __name__ == "__main__":
    main()
