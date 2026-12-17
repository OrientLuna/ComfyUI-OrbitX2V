"""Pytest configuration for CPU-only ComfyUI test environments."""

from __future__ import annotations

import torch

if not torch.cuda.is_available():
    try:
        import comfy.cli_args as cli_args

        cli_args.args.cpu = True
    except ImportError:
        pass
