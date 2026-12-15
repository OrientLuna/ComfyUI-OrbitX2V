#!/usr/bin/env python3
"""Load ComfyUI-OrbitX2V via real upstream ComfyUI loader in CPU mode and emit structured JSON report."""

from __future__ import annotations

import argparse
import asyncio
import importlib.metadata
import inspect
import json
import os
import platform
import sys
from pathlib import Path

REQUIRED_NODES = (
    "OrbitX2VLingBotLoader",
    "OrbitX2VLingBotSampler",
    "OrbitX2VLoadH3UNET",
    "OrbitX2VLoadDiT",
    "OrbitX2VLoadTextEncoder",
    "OrbitX2VApplySVDQuantLoRA",
    "OrbitX2VLoRALoader",
    "OrbitX2VApplyPiH3Adapter",
    "OrbitX2VApplyFastH3Preset",
    "OrbitX2VMagi2Planner",
    "OrbitX2VHardwareProbe",
)


def _pkg_ver(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfyui-dir", required=True)
    parser.add_argument("--node-dir", required=True)
    parser.add_argument("--report-out", required=True)
    parser.add_argument("--channel", default="unknown")
    parser.add_argument("--tag", default="")
    parser.add_argument("--sha", default="")
    parser.add_argument("--require-cpu-torch", action="store_true")
    args = parser.parse_args()

    comfy_dir = Path(args.comfyui_dir).resolve()
    node_dir = Path(args.node_dir).resolve()
    report_path = Path(args.report_out)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "channel": args.channel,
        "tag": args.tag,
        "sha": args.sha,
        "os": platform.system(),
        "runner_os": os.environ.get("RUNNER_OS", platform.system()),
        "python": platform.python_version(),
        "versions": {
            "orbit_x2v": _pkg_ver("orbit-x2v"),
            "torch": _pkg_ver("torch"),
            "comfy_aimdo": _pkg_ver("comfy-aimdo"),
            "comfy_kitchen": _pkg_ver("comfy-kitchen"),
            "comfyui": None,
        },
        "verified_nodes": [],
        "status": "failed",
        "error_type": None,
        "error": None,
    }

    try:
        import torch

        if args.require_cpu_torch and getattr(torch.version, "cuda", None) is not None:
            raise AssertionError(f"Expected CPU-only PyTorch, got cuda={torch.version.cuda!r}")

        sys.path.insert(0, str(comfy_dir))
        os.chdir(comfy_dir)

        from comfy.cli_args import args as comfy_args

        comfy_args.cpu = True

        try:
            import comfyui_version

            report["versions"]["comfyui"] = getattr(comfyui_version, "__version__", None)
        except Exception:
            pass

        import nodes as comfy_nodes

        nodes_file = Path(comfy_nodes.__file__).resolve()
        if not nodes_file.is_relative_to(comfy_dir):
            raise AssertionError(f"Imported wrong nodes module: {nodes_file} (expected under {comfy_dir})")

        res = comfy_nodes.load_custom_node(str(node_dir), module_parent="custom_nodes")
        if inspect.isawaitable(res):
            loaded = asyncio.run(res)
        else:
            loaded = res
        if loaded is not True:
            raise AssertionError(f"nodes.load_custom_node returned {loaded!r}")

        mappings = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
        display_mappings = getattr(comfy_nodes, "NODE_DISPLAY_NAME_MAPPINGS", {})
        missing = [n for n in REQUIRED_NODES if n not in mappings]
        if missing:
            raise AssertionError(f"Missing expected nodes in NODE_CLASS_MAPPINGS: {missing}")

        for name in REQUIRED_NODES:
            cls = mappings[name]
            inputs = cls.INPUT_TYPES()
            if not isinstance(inputs, dict) or "required" not in inputs:
                raise AssertionError(f"{name}.INPUT_TYPES() returned invalid schema: {type(inputs)}")
            ret_types = getattr(cls, "RETURN_TYPES", None)
            if not isinstance(ret_types, tuple):
                raise AssertionError(f"{name}.RETURN_TYPES must be a tuple, got {ret_types!r}")
            fn_name = getattr(cls, "FUNCTION", None)
            if not fn_name or not callable(getattr(cls, fn_name, None)):
                raise AssertionError(f"{name}.FUNCTION={fn_name!r} is not callable on class")
            if not getattr(cls, "CATEGORY", None):
                raise AssertionError(f"{name}.CATEGORY is empty")
            if name not in display_mappings:
                raise AssertionError(f"{name} missing from NODE_DISPLAY_NAME_MAPPINGS")
            report["verified_nodes"].append(name)

        report["status"] = "passed"
        print(
            f"VERIFY_REAL_COMFYUI_OK: channel={args.channel} comfyui={report['versions']['comfyui']} "
            f"nodes={len(report['verified_nodes'])}"
        )
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["error_type"] = type(exc).__name__
        report["error"] = str(exc)
        print(f"VERIFY_REAL_COMFYUI_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    finally:
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
