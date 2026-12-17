"""v0.6.0 Phase 1 ComfyUI lifecycle contract tests and real-ComfyUI dual-clone eviction verification."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

PLUGIN_ROOT = Path(__file__).resolve().parent.parent


def _resolve_local_comfyui_root() -> Path | None:
    env_root = os.environ.get("COMFYUI_ROOT", "").strip()
    candidates = [Path(env_root)] if env_root else []
    candidates.append(PLUGIN_ROOT.parent / "ComfyUI")
    for cand in candidates:
        if (cand / "comfy" / "model_patcher.py").is_file() and (cand / "comfy" / "model_management.py").is_file():
            return cand.resolve()
    return None


def test_orbit_lifecycle_helpers_and_guards(monkeypatch) -> None:
    """Verify 2/3-tuple cached_patcher_init parsing, ownership mode, reentrancy guard, and partial-unload honesty."""
    import orbit_lifecycle as ol

    fn = lambda *a: a
    assert ol.parse_cached_patcher_init((fn, (1, 2))) == (fn, (1, 2), None)
    assert ol.parse_cached_patcher_init((fn, ("x",), 1)) == (fn, ("x",), 1)
    assert ol.is_valid_cached_patcher_init((fn, (1,), 0)) is True
    assert ol.is_valid_cached_patcher_init((fn, (1,), True)) is False
    assert ol.is_valid_cached_patcher_init(("not_callable", ())) is False

    with pytest.raises(ValueError):
        ol.parse_cached_patcher_init((fn, (1,), True))

    loader_3tuple = (lambda path: ("clip_stub", f"mp:{path}"), ("/a.safetensors",), 1)
    assert ol.rehydrate_from_cached_patcher_init(loader_3tuple) == "mp:/a.safetensors"

    bad_idx = (lambda: ("only_one",), (), 2)
    with pytest.raises(RuntimeError, match="out of range"):
        ol.rehydrate_from_cached_patcher_init(bad_idx)

    assert ol.resolve_comfy_ownership_mode() == "auto"
    monkeypatch.setenv("ORBIT_COMFY_OWNERSHIP_MODE", "NATIVE")
    assert ol.resolve_comfy_ownership_mode() == "native"
    assert ol.resolve_comfy_ownership_mode("streamed") == "streamed"
    with pytest.raises(ValueError):
        ol.resolve_comfy_ownership_mode("invalid_mode")

    assert ol.in_unload_callback() is False
    with ol.unload_reentrancy_guard():
        assert ol.in_unload_callback() is True
        with ol.unload_reentrancy_guard():
            assert ol.in_unload_callback() is True
        assert ol.in_unload_callback() is True
    assert ol.in_unload_callback() is False

    # Honest full-model eviction granularity: partially_unload returns 0 so ComfyUI falls through to detach().
    assert ol.streamed_partially_unload(object(), {"streamed_vram_bytes": 4096}, memory_to_free=1024) == 0


@pytest.mark.requires_orbit_v057
def test_real_comfyui_dual_clone_evict_rehydrate_and_patch_isolation() -> None:
    """Experiment 1: Real ComfyUI ModelPatcher + model_management eviction & rehydration across two patched clones."""
    comfy_root = _resolve_local_comfyui_root()
    if comfy_root is None:
        pytest.skip("Real local ComfyUI checkout not present")

    script = """
import os
import sys
import torch
import torch.nn as nn

comfy_root = sys.argv[1]
plugin_root = sys.argv[2]
sys.path.insert(0, comfy_root)
sys.path.insert(0, plugin_root)

import comfy.cli_args as cli_args
cli_args.args.cpu = True
import comfy.model_management as mm
from comfy.model_patcher import ModelPatcher

import importlib.util
spec = importlib.util.spec_from_file_location("comfy_orbit_real_nodes", os.path.join(plugin_root, "nodes.py"))
nodes_mod = importlib.util.module_from_spec(spec)
sys.modules["comfy_orbit_real_nodes"] = nodes_mod
spec.loader.exec_module(nodes_mod)
import orbit_x2v.dense.streaming as dense_streaming

class _TinyDM(nn.Module):
    def __init__(self, fill_val: float = 1.0):
        super().__init__()
        b0 = nn.Linear(4, 4, bias=False)
        b1 = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            b0.weight.fill_(fill_val)
            b1.weight.fill_(fill_val)
        self.blocks = nn.ModuleList([b0, b1])

    def forward(self, x):
        return self.blocks[1](self.blocks[0](x))

class _WrapperModel(nn.Module):
    def __init__(self, fill_val: float = 1.0):
        super().__init__()
        self.diffusion_model = _TinyDM(fill_val)
        self.device = torch.device("cpu")
        self.load_device = torch.device("cpu")
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.current_weight_patches_uuid = None

    def model_size(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())

os.environ["ORBIT_EVICT_ON_UNLOAD"] = "1"
# Always evict on tight RAM regardless of host RAM size in CPU probe
orig_should_evict = dense_streaming.should_evict_weights_on_unload
dense_streaming.should_evict_weights_on_unload = lambda _dm: (True, {"host_avail_bytes": 1024**3})

class _DummyStreamer:
    is_cuda = True
    def __init__(self, dm, keep_gpu_blocks=1, device=None, auto_rebind=True):
        self.dm = dm
        self.device = torch.device("cpu")
        dm._orbit_block_streamer = self
    def close(self):
        if getattr(self.dm, "_orbit_block_streamer", None) is self:
            delattr(self.dm, "_orbit_block_streamer")
    def refresh_offloaded_blocks(self):
        pass
    def restore_host_refs(self):
        pass
    def cloning(self):
        from contextlib import nullcontext
        return nullcontext()

dense_streaming.FixedSlotBlockStreamer = _DummyStreamer

reinit_calls = []
fail_next_rehydrate = [False]

def _build_mp_a(tag: int):
    reinit_calls.append(tag)
    if fail_next_rehydrate[0]:
        fail_next_rehydrate[0] = False
        raise RuntimeError("injected rehydrate disk error")
    m = _WrapperModel(1.0)
    mp = ModelPatcher(m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
    mp.cached_patcher_init = (_build_mp_a_3tuple, (tag + 1,), 1)
    nodes_mod._attach_h3_block_streamer(mp, m.diffusion_model, keep_gpu_blocks=1)
    return ("unused_te", mp)

def _build_mp_a_3tuple(tag: int):
    return _build_mp_a(tag)

_, mp_a1 = _build_mp_a(1)
# Rebind cached_patcher_init to 3-tuple explicitly
mp_a1.cached_patcher_init = (_build_mp_a_3tuple, (2,), 1)
mp_a2 = mp_a1.clone()

delta = torch.full((4, 4), 1.0, dtype=torch.float32)
mp_a1.add_patches({"diffusion_model.blocks.0.weight": (delta,)}, strength_patch=0.5)
mp_a2.add_patches({"diffusion_model.blocks.0.weight": (delta,)}, strength_patch=2.0)

orig_dm = mp_a1.model.diffusion_model
x = torch.ones(1, 4, dtype=torch.float32)

# 1. Load clone A1 through real ComfyUI load_models_gpu
mm.load_models_gpu([mp_a1])
out_a1_pre = mp_a1.model.diffusion_model(x)
# block0 weight = 1 + 0.5 = 1.5 -> [6,6,6,6]; block1 weight = 1.0 -> [24,24,24,24]
assert torch.allclose(out_a1_pre, torch.full((1, 4), 24.0)), f"Expected 24.0, got {out_a1_pre}"

# Verify partially_unload returns 0 honestly so ComfyUI falls through to detach()
assert mp_a1.partially_unload(torch.device("cpu"), memory_to_free=100) == 0

# Track recursive free_memory calls during unload callbacks
free_calls_in_unload = []
orig_free = mm.free_memory
def _tracked_free(*a, **kw):
    if nodes_mod.in_unload_callback():
        free_calls_in_unload.append(True)
    return orig_free(*a, **kw)
mm.free_memory = _tracked_free

# 2. Force ComfyUI unload of Model A into meta eviction
unloaded = mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert len(unloaded) == 1
assert free_calls_in_unload == []
assert mp_a1._orbit_streamer_state.get("weights_evicted") is True
assert all(p.device.type == "meta" for p in orig_dm.parameters())

# 3. Inject one rehydrate failure on A2, verify retryable state, then succeed on next load!
fail_next_rehydrate[0] = True
try:
    mm.load_models_gpu([mp_a2])
    raise AssertionError("Expected injected rehydrate error")
except RuntimeError as exc:
    assert "injected rehydrate disk error" in str(exc)
assert mp_a2._orbit_streamer_state.get("weights_evicted") is True
res = mp_a2._orbit_streamer_state.get("residency")
if res is not None:
    assert res.begin_rehydrate() is True

mm.load_models_gpu([mp_a2])
new_dm = mp_a2.model.diffusion_model
assert new_dm is not orig_dm
assert mp_a1.model.diffusion_model is new_dm
# block0 weight = 1 + 2.0 = 3.0 -> [12,12,12,12]; block1 weight = 1.0 -> [48,48,48,48]
out_a2 = new_dm(x)
assert torch.allclose(out_a2, torch.full((1, 4), 48.0)), f"Expected 48.0, got {out_a2}"

# 4. Reload clone A1: must switch to patch strength 0.5 cleanly on shared rehydrated model!
mm.load_models_gpu([mp_a1])
out_a1_post = mp_a1.model.diffusion_model(x)
assert torch.allclose(out_a1_post, torch.full((1, 4), 24.0)), f"Expected 24.0 after switching back to A1, got {out_a1_post}"

mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
print("REAL_COMFYUI_DUAL_CLONE_CONTRACT_PASS")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(comfy_root), str(PLUGIN_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "REAL_COMFYUI_DUAL_CLONE_CONTRACT_PASS" in proc.stdout
