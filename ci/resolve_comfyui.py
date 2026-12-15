#!/usr/bin/env python3
"""Resolve ComfyUI tag/branch channels into immutable commit SHAs."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path

REFS_FILE = Path(__file__).resolve().parent / "comfyui-refs.json"


def _github_get_json(url: str) -> dict:
    headers = {
        "User-Agent": "ComfyUI-OrbitX2V-CI",
        "Accept": "application/vnd.github+json",
    }
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.load(resp)


def _resolve_tag_sha(repo: str, tag: str) -> str:
    ref = _github_get_json(f"https://api.github.com/repos/{repo}/git/ref/tags/{tag}")["object"]
    if ref.get("type") == "tag":
        ref = _github_get_json(ref["url"])["object"]
    return str(ref["sha"])


def resolve_channel(channel: str) -> tuple[str, str]:
    cfg = json.loads(REFS_FILE.read_text(encoding="utf-8"))
    repo = cfg["repository"]
    baselines = cfg["baselines"]
    if channel == "baseline":
        channel = cfg["primary_baseline"]
    if channel in baselines:
        return channel, str(baselines[channel])
    if channel == "latest":
        rel = _github_get_json(f"https://api.github.com/repos/{repo}/releases/latest")
        tag = str(rel["tag_name"])
        return tag, _resolve_tag_sha(repo, tag)
    if channel == "master":
        branch = _github_get_json(f"https://api.github.com/repos/{repo}/branches/master")
        return "master", str(branch["commit"]["sha"])
    raise ValueError(f"Unsupported channel: {channel!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--channel", required=True)
    args = parser.parse_args()

    tag_label, sha = resolve_channel(args.channel)
    gh_out = os.environ.get("GITHUB_OUTPUT")
    if gh_out:
        with open(gh_out, "a", encoding="utf-8") as fh:
            fh.write(f"channel={args.channel}\n")
            fh.write(f"tag={tag_label}\n")
            fh.write(f"sha={sha}\n")
    print(json.dumps({"channel": args.channel, "tag": tag_label, "sha": sha}))


if __name__ == "__main__":
    main()
