"""v0.6.0 Phase 2 ComfyUI ownership_mode routing, single-load bypass, and min-engine-floor tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import types

import pytest
import torch

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _resolve_local_comfyui_root() -> Path | None:
    env_root = os.environ.get("COMFYUI_ROOT", "").strip()
    candidates = [Path(env_root)] if env_root else []
    candidates.append(PLUGIN_ROOT.parent / "ComfyUI")
    for cand in candidates:
        if (cand / "comfy" / "model_patcher.py").is_file() and (cand / "comfy" / "model_management.py").is_file():
            return cand.resolve()
    return None


def test_dit_loader_input_types_expose_ownership_mode() -> None:
    """Verify OrbitX2VLoadH3UNET and OrbitX2VLoadDiT expose optional ownership_mode defaulting to auto."""
    import nodes as orbit_nodes

    for cls in (orbit_nodes.OrbitX2VLoadH3UNET, orbit_nodes.OrbitX2VLoadDiT):
        schema = cls.INPUT_TYPES()
        opt = schema["optional"]
        assert "ownership_mode" in opt
        choices, meta = opt["ownership_mode"]
        assert list(choices) == ["auto", "native", "streamed"]
        assert meta["default"] == "auto"


def test_direct_nodes_file_import_without_plugin_root_on_syspath(tmp_path: Path) -> None:
    """Verify loading nodes.py via spec_from_file_location succeeds even without PLUGIN_ROOT on sys.path."""
    probe = f"""
import importlib.util
import sys
from pathlib import Path

plugin_resolved = Path({str(PLUGIN_ROOT)!r}).resolve()
sys.path[:] = [p for p in sys.path if p not in ("", ".") and Path(p).resolve() != plugin_resolved]
spec = importlib.util.spec_from_file_location("isolated_orbit_nodes", str(plugin_resolved / "nodes.py"))
mod = importlib.util.module_from_spec(spec)
sys.modules["isolated_orbit_nodes"] = mod
spec.loader.exec_module(mod)
assert hasattr(mod, "OrbitX2VLoadDiT")
expected_ol = (plugin_resolved / "orbit_lifecycle.py").resolve()
assert Path(mod._ol_mod.__file__).resolve() == expected_ol
assert mod._ol_mod.__name__.startswith("_orbitx2v_lifecycle_local_")
"""
    proc = subprocess.run([sys.executable, "-c", probe], cwd=str(tmp_path), capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDERR:\n{proc.stderr}"


def test_min_engine_floor_fallbacks_when_phase2_symbols_absent(monkeypatch) -> None:
    """Verify orbit_lifecycle Phase 2 helpers degrade gracefully when orbit-x2v lacks new symbols (0.5.4.1 floor)."""
    import orbit_lifecycle as ol
    try:
        import orbit_x2v.dense.residency as res_mod
    except ImportError:
        res_mod = None  # type: ignore[assignment]
    try:
        import orbit_x2v.dense.stage_admission as sa_mod
    except ImportError:
        sa_mod = None  # type: ignore[assignment]

    if res_mod is not None:
        monkeypatch.delattr(res_mod, "decide_comfy_ownership", raising=False)
        monkeypatch.delattr(res_mod, "header_requires_static_patcher", raising=False)
    if sa_mod is not None:
        monkeypatch.delattr(sa_mod, "plan_memory_budget", raising=False)

    dec = ol.decide_comfy_ownership_safe(
        "auto",
        is_quantized=True,
        will_stream_by_budget=True,
        aimdo_active=True,
        aimdo_verified=False,
    )
    assert dec.resolved_mode == "streamed"
    assert dec.attach_streamer is True
    assert dec.delegate_aimdo is False

    assert ol.header_requires_static_patcher_safe({"formats": ["w3a8_int8"]}) is True
    assert ol.header_requires_static_patcher_safe({"formats": ["fp8_e4m3fn"]}) is False

    plan = ol.plan_memory_budget_safe(
        fixed_bytes=256 * 1024 * 1024,
        block_bytes=[256 * 1024 * 1024] * 10,
        vram_available_bytes=2 * 1024**3,
        host_available_bytes=16 * 1024**3,
        activation_reserve_bytes=512 * 1024 * 1024,
    )
    assert 0 <= plan.recommended_keep_gpu_blocks < 10
    assert plan.allow_pinned_staging is True

    p_exhausted = ol.plan_memory_budget_safe(
        fixed_bytes=0,
        block_bytes=[1024**3],
        vram_available_bytes=0,
        host_available_bytes=16 * 1024**3,
        activation_reserve_bytes=512 * 1024**2,
        vram_cap_bytes=10 * 1024**3,
    )
    assert p_exhausted.vram_budget_bytes == 0
    assert p_exhausted.recommended_keep_gpu_blocks == 0


@pytest.mark.requires_orbit_v057
@pytest.mark.requires_orbit_v060
def test_real_comfyui_load_dit_ownership_routing_and_single_load_bypass(tmp_path: Path) -> None:
    """Run _load_dit_model_common against real ComfyUI ModelPatcher for auto/native/streamed and header bypass."""
    comfy_root = _resolve_local_comfyui_root()
    if comfy_root is None:
        pytest.skip("Local ComfyUI repository not available")

    from safetensors.torch import save_file

    quant_ckpt = tmp_path / "mini_svdq.safetensors"
    save_file(
        {
            "blocks.0.attn.qkv_proj.weight_codebook": torch.zeros(16, dtype=torch.float16),
            "blocks.0.attn.qkv_proj.weight_s_rel": torch.ones(4, dtype=torch.float16),
        },
        str(quant_ckpt),
    )
    fp8_ckpt = tmp_path / "mini_fp8_scaled.safetensors"
    save_file(
        {
            "blocks.0.attn.qkv_proj.weight": torch.zeros(8, 8, dtype=torch.float8_e4m3fn),
            "blocks.0.attn.qkv_proj.weight_scale": torch.ones(1, dtype=torch.float32),
        },
        str(fp8_ckpt),
    )

    probe = f"""
import json
import sys
import types
from pathlib import Path
import torch

sys.path.insert(0, {str(comfy_root)!r})
sys.path.insert(0, {str(PLUGIN_ROOT)!r})

if not torch.cuda.is_available():
    import comfy.cli_args as cli_args
    cli_args.args.cpu = True

import comfy.model_management as mm
from comfy.model_patcher import ModelPatcher
import nodes as orbit_nodes
import orbit_x2v.dense.loader as dense_loader
import orbit_x2v.dense.runner as dense_runner
import orbit_x2v.uma as orbit_uma
from orbit_x2v.uma import UMARuntimePolicy

class _TinyBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(32, 32)
    def forward(self, x):
        return self.proj(x)

class _TinyDM(torch.nn.Module):
    def __init__(self, quantized=False):
        super().__init__()
        self.head = torch.nn.Linear(32, 32)
        self.blocks = torch.nn.ModuleList([_TinyBlock() for _ in range(4)])
        self._orbit_quantized = quantized
    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)

class _FakeModelWrap(torch.nn.Module):
    def __init__(self, dm):
        super().__init__()
        self.diffusion_model = dm
        self.model_config = None

# Stub folder_paths cleanly
fp_mod = types.ModuleType("folder_paths")
ckpt_map = {{
    "mini_svdq.safetensors": {str(quant_ckpt)!r},
    "mini_fp8_scaled.safetensors": {str(fp8_ckpt)!r},
}}
fp_mod.get_full_path_or_raise = lambda folder, name: ckpt_map[name]
fp_mod.get_filename_list = lambda folder: list(ckpt_map.keys())
sys.modules["folder_paths"] = fp_mod

# Simulate discrete 10 GiB GPU + active aimdo on ModelPatcher where needed
orbit_uma.resolve_runtime_policy = lambda *a, **kw: UMARuntimePolicy(
    paradigm="discrete_offload",
    is_unified_memory=False,
    offload=True,
    keep_gpu_blocks=-1,
    enable_expert_swap=True,
    enable_draft_offload=True,
    pin_memory=True,
    sequence_chunked_mlp=True,
    tiled_vae=True,
    memory_pool_headroom_gib=0.0,
    reason="test_discrete",
)
orbit_nodes._detect_comfy_aimdo_active = lambda mp=None: bool(getattr(mp, "_fake_aimdo", False))

calls = []
def _fake_load_pruned(unet_path, model_options=None, disable_dynamic=False, parallel_workers=8):
    is_q = "svdq" in str(unet_path)
    calls.append({{"path": Path(unet_path).name, "disable_dynamic": bool(disable_dynamic)}})
    dm = _TinyDM(quantized=is_q)
    mp = ModelPatcher(_FakeModelWrap(dm), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    mp._fake_aimdo = (not is_q) and (not disable_dynamic)
    return mp

dense_loader.load_pruned_diffusion_model = _fake_load_pruned
orbit_nodes._model_has_quantized_or_svdquant_layers = lambda dm: bool(getattr(dm, "_orbit_quantized", False))
# Force streaming budget when comparing quantized auto vs streamed vs native
dense_runner.resolve_keep_gpu_blocks = lambda *a, **kw: 1

# Case 1: auto + SVDQ safetensors header -> MUST call load_pruned_diffusion_model ONCE with disable_dynamic=True!
calls.clear()
mp1, info1 = orbit_nodes._load_dit_model_common("mini_svdq.safetensors", ownership_mode="auto", expect_h3=False)
assert len(calls) == 1 and calls[0]["disable_dynamic"] is True, calls
assert info1["will_stream"] is True
assert info1["memory"]["ownership_requested"] == "auto"
assert info1["memory"]["ownership_resolved"] == "streamed"
assert hasattr(mp1, "_orbit_streamer_state")

# Case 2: explicit native -> MUST pass disable_dynamic=False, keep native partially_unload, NO streamer attached
calls.clear()
mp2, info2 = orbit_nodes._load_dit_model_common("mini_fp8_scaled.safetensors", ownership_mode="native", expect_h3=False)
assert len(calls) == 1 and calls[0]["disable_dynamic"] is False, calls
assert info2["will_stream"] is False
assert info2["memory"]["ownership_requested"] == "native"
assert info2["memory"]["ownership_resolved"] == "native"
assert info2["memory"]["residency_owner"] == "comfy_aimdo"
assert info2["memory"]["delegate_aimdo"] is True
assert info2["memory"]["will_stream"] is False
assert info2["memory"]["orbit_streamer_host_peak_mib"] == 0.0
assert info2["memory"]["estimated_host_peak_mib"] is None
assert "budget_recommendation" in info2["memory"]
assert not hasattr(mp2, "_orbit_streamer_state")
assert mp2._orbit_nonstreamed_hook_wrapped is True

# Case 3: explicit streamed on FP8 -> MUST pass disable_dynamic=True and attach streamer
calls.clear()
mp3, info3 = orbit_nodes._load_dit_model_common("mini_fp8_scaled.safetensors", ownership_mode="streamed", expect_h3=False)
assert len(calls) == 1 and calls[0]["disable_dynamic"] is True, calls
assert info3["will_stream"] is True
assert info3["memory"]["ownership_requested"] == "streamed"
assert info3["memory"]["ownership_resolved"] == "streamed"
assert hasattr(mp3, "_orbit_streamer_state")

# Case 4: auto + standard FP8 header + active aimdo -> delegates natively in single load
calls.clear()
mp4, info4 = orbit_nodes._load_dit_model_common("mini_fp8_scaled.safetensors", ownership_mode="auto", expect_h3=False)
assert len(calls) == 1 and calls[0]["disable_dynamic"] is False, calls
assert info4["will_stream"] is False
assert info4["memory"]["ownership_resolved"] == "native"
assert info4["memory"]["delegate_aimdo"] is True
assert not hasattr(mp4, "_orbit_streamer_state")

print(json.dumps({{"ok": True}}))
"""
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert '"ok": true' in proc.stdout
