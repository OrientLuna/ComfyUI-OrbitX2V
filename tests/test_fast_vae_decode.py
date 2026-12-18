"""CPU contract tests for OrbitX2VFastVAEDecode ComfyUI node wrapper."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import torch


def _load_nodes():
    plugin_root = Path(__file__).resolve().parent.parent
    orbit_root = plugin_root.parent / "orbit-x2v"
    for p in (str(orbit_root), str(plugin_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("orbit_fast_vae_test_nodes", str(plugin_root / "nodes.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_fast_vae_node_registered_and_executes_with_telemetry() -> None:
    nodes_mod = _load_nodes()
    assert "OrbitX2VFastVAEDecode" in nodes_mod.NODE_CLASS_MAPPINGS
    assert "OrbitX2VFastVAEDecode" in nodes_mod.NODE_DISPLAY_NAME_MAPPINGS

    class _VideoVAE:
        pass

    class _Patcher:
        current_device = "cpu"

        def get_free_memory(self, _d):
            return int(15.48 * (1024**3))

        def model_size(self):
            return int(1.4 * (1024**3))

    class _Vae:
        first_stage_model = _VideoVAE()
        handles_tiling = False
        latent_dim = 3
        latent_channels = 128
        device = "cuda:0"
        output_device = torch.device("cpu")
        vae_dtype = torch.bfloat16
        patcher = _Patcher()

        def spacial_compression_decode(self):
            return 32

        def temporal_compression_decode(self):
            return 8

        def memory_used_decode(self, shape, _dtype):
            return int(1200 * shape[2] * shape[3] * shape[4] * (8 * 8 * 8) * 2)

        def decode(self, samples):
            raise AssertionError("Should skip 20GiB whole-clip decode on 15.48GiB budget")

        def decode_tiled(self, samples, **_kw):
            return torch.zeros((1, 97, 896, 1536, 3), dtype=torch.float32)

    node = nodes_mod.OrbitX2VFastVAEDecode()
    imgs, info_s = node.decode({"samples": torch.zeros((1, 128, 13, 28, 48))}, _Vae(), strategy="auto")
    info = json.loads(info_s)
    assert tuple(imgs.shape) == (97, 896, 1536, 3)
    assert info["capability"]["family_kind"] == "video_3d_tileable"
    assert info["selected"]["mode"] == "tiled"
    assert info["selected"]["tile_px"] == 1536
    assert info["oom_retries"] == 0


def test_fast_vae_node_oom_backoff_succeeds_on_smaller_tile() -> None:
    nodes_mod = _load_nodes()

    class _VideoVAE:
        pass

    class _Patcher:
        current_device = "cpu"

        def get_free_memory(self, _d):
            return int(12.0 * (1024**3))

        def model_size(self):
            return int(1.4 * (1024**3))

    attempts: list[tuple[int, int]] = []

    class _Vae:
        first_stage_model = _VideoVAE()
        handles_tiling = False
        latent_dim = 3
        latent_channels = 128
        device = "cuda:0"
        output_device = torch.device("cpu")
        vae_dtype = torch.bfloat16
        patcher = _Patcher()

        def spacial_compression_decode(self):
            return 32

        def temporal_compression_decode(self):
            return 8

        def memory_used_decode(self, shape, _dtype):
            return int(1200 * shape[2] * shape[3] * shape[4] * (8 * 8 * 8) * 2)

        def decode(self, samples):
            raise RuntimeError("CUDA out of memory")

        def decode_tiled(self, samples, tile_x=512, temporal_size=32, **_kw):
            attempts.append((int(tile_x), int(temporal_size)))
            if len(attempts) == 1:
                raise RuntimeError("CUDA out of memory")
            return torch.zeros((1, 65, 896, 1536, 3), dtype=torch.float32)

    node = nodes_mod.OrbitX2VFastVAEDecode()
    imgs, info_s = node.decode({"samples": torch.zeros((1, 128, 9, 28, 48))}, _Vae(), strategy="auto", max_retries=3)
    info = json.loads(info_s)
    assert len(attempts) == 2
    assert attempts[1][0] <= attempts[0][0]
    assert info["oom_retries"] == 1
    assert tuple(imgs.shape) == (65, 896, 1536, 3)
