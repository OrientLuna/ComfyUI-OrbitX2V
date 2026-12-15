"""CPU contracts for the plugin, also run against the published engine floor."""
import gc
import importlib.util
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

spec = importlib.util.spec_from_file_location("orbit_lifecycle_nodes", Path(__file__).parents[1] / "nodes.py")
nodes = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = nodes
spec.loader.exec_module(nodes)


class Patcher:
    def __init__(self, model=None):
        self.model = model or torch.nn.Module()
        if model is None:
            dm = self.model.diffusion_model = torch.nn.Module()
            dm.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(4)])
        self.load_device = torch.device("cpu")
        self.patches_uuid = "same"
        self.patches = {}

    def clone(self):
        return Patcher(self.model)

    def model_size(self):
        return 96

    def detach(self, unpatch_all=True):
        if unpatch_all:
            self.unpatch_model()

    def unpatch_model(self, *args, **kwargs):
        pass

    def partially_load(self, device_to):
        return 0


def test_idle_sibling_does_not_pin_streamer_and_partial_load_resyncs(monkeypatch):
    mp = Patcher()
    dm = mp.model.diffusion_model
    nodes._attach_h3_block_streamer(mp, dm, keep_gpu_blocks=1)
    sibling = mp.clone()
    idle = mp.clone()
    mp.load()
    sibling.object_patches = {"sample": "sibling"}
    sibling._orbit_svdquant_loras = ()
    sync = Mock(return_value=(0, None))
    monkeypatch.setattr(nodes, "_sync_svdquant_loras_to_dm", sync)
    sibling.partially_load(mp.load_device)
    assert dm._orbit_streamer_state["active_owner_ref"]() is sibling
    assert sibling.model.sample == "sibling" and sync.call_count == 1
    mp.detach()
    assert dm._orbit_streamer_state["streamer"] is not None
    sync.reset_mock()
    sibling_ref = weakref.ref(sibling)
    del sibling
    gc.collect()
    assert sibling_ref() is None
    assert idle._orbit_streamer_state["streamer"] is None
    assert idle.model.model_loaded_weight_memory == 0


def test_close_failure_preserves_owner_and_allows_retry():
    mp = Patcher()
    dm = mp.model.diffusion_model
    nodes._attach_h3_block_streamer(mp, dm, keep_gpu_blocks=1)
    mp.load()
    state = mp._orbit_streamer_state
    streamer = state["streamer"]
    close = streamer.close
    streamer.close = Mock(side_effect=RuntimeError("copy pending"))
    with pytest.raises(RuntimeError, match="copy pending"):
        mp.detach()
    assert state["streamer"] is streamer and mp.model.model_loaded_weight_memory > 0
    streamer.close = close
    mp.detach()
    assert state["streamer"] is None and mp.model.model_loaded_weight_memory == 0


def test_no_dynamic_takeover_or_orphan_adoption():
    mp = Patcher()
    dm = mp.model.diffusion_model
    mp.is_dynamic = lambda: True
    mp.patches = {"diffusion_model.blocks.0.weight": []}
    assert nodes._sync_native_comfy_patches_via_bypass(mp, dm) == (set(), list(mp.patches), False)
    with pytest.raises(RuntimeError, match="static ModelPatcher"):
        nodes._attach_h3_block_streamer(mp, dm, keep_gpu_blocks=1)
    mp.is_dynamic = lambda: False
    dm._orbit_block_streamer = owner = object()
    with pytest.raises(RuntimeError, match="another caller"):
        nodes._attach_h3_block_streamer(mp, dm, keep_gpu_blocks=1)
    assert dm._orbit_block_streamer is owner


@pytest.mark.parametrize("full", [True, False])
def test_clip_offload_uses_one_owner_and_preserves_registry(monkeypatch, full):
    mp = Patcher()
    mp.unpatch_model = Mock()
    pending = object()
    registry = []
    lm = NS(model=mp)

    def unload():
        registry.insert(0, pending)
        return full

    lm.model_unload = Mock(side_effect=unload)
    registry.append(lm)
    mm = NS(current_loaded_models=registry, soft_empty_cache=Mock())
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    clip = NS(patcher=mp, encode_from_tokens=Mock(side_effect=ValueError("encode")))
    with pytest.raises(ValueError, match="encode"):
        nodes._AutoUnloadClipProxy(clip).encode_from_tokens([])
    lm.model_unload.assert_called_once()
    mp.unpatch_model.assert_not_called()
    assert registry == ([pending] if full else [pending, lm])


def test_admission_deduplicates_siblings_and_honors_zero(monkeypatch):
    mp = Patcher()
    dev = torch.device("cpu")
    other = Patcher()
    def loaded(p, size):
        return NS(model=p, device=dev, model_loaded_memory=lambda: size, model_memory=lambda: 999)
    keep = [loaded(mp, 16), loaded(mp.clone(), 16)]
    mm = NS(current_loaded_models=keep + [loaded(other, 0)], get_total_memory=lambda _: 1000)
    monkeypatch.setitem(sys.modules, "comfy", NS(model_management=mm))
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    plan = nodes._admit_stage2_vram(mp, dev, resident_bytes=32)
    assert not plan.needs_eviction
    assert plan.estimated_need_bytes - plan.headroom_bytes == 16 + 256 * 1024**2


def test_rebalance_keeps_one_state_for_all_siblings(monkeypatch):
    from orbit_x2v.dense import runner

    mp = Patcher()
    dm = mp.model.diffusion_model
    mp._orbit_auto_budget = dict(vram_gb=16, auto_keep=True, offload=True, keep_gpu_blocks=3)
    nodes._attach_h3_block_streamer(mp, dm, keep_gpu_blocks=3)
    sibling = mp.clone()
    mp.load()
    state = mp._orbit_streamer_state
    monkeypatch.setattr(runner, "resolve_keep_gpu_blocks", lambda *a, **kw: 1)
    assert nodes._rebalance_model_for_extra_vram(mp, 2, use_cuda_checkpoint=False) == 1
    assert sibling._orbit_streamer_state is state is dm._orbit_streamer_state
    assert state["streamer"] is None and sibling._orbit_auto_budget["keep_gpu_blocks"] == 1
    sibling.load()
    assert state["streamer"].keep == 1 and sibling.model_size() == mp.model_size()
    sibling.detach()


def test_clip_does_not_unpatch_a_loaded_sibling(monkeypatch):
    mp = Patcher()
    mp.unpatch_model = Mock()
    sibling = NS(model=mp.clone(), model_unload=Mock())
    mm = NS(current_loaded_models=[sibling])
    monkeypatch.setitem(sys.modules, "comfy.model_management", mm)
    nodes._offload_comfy_clip_vram(NS(patcher=mp))
    sibling.model_unload.assert_not_called()
    mp.unpatch_model.assert_not_called()


def test_dynamic_runtime_lora_uses_independent_static_clone(monkeypatch):
    original, static = Patcher(), Patcher()
    original.is_dynamic = lambda: True
    original.clone = Mock(return_value=static)
    monkeypatch.setattr(nodes, "_sync_svdquant_loras_to_dm", Mock(return_value=(0, None)))
    result, *_ = nodes._apply_orbit_runtime_lora_to_model(
        original, "adapter", {}, strength_model=1, clear_existing=False,
    )
    original.clone.assert_called_once_with(disable_dynamic=True)
    assert result is static and not hasattr(original, "_orbit_svdquant_loras")
    original.clone.return_value = Patcher(original.model)
    with pytest.raises(RuntimeError, match="independent"):
        nodes._apply_orbit_runtime_lora_to_model(original, "adapter", {}, strength_model=1, clear_existing=False)


def test_restore_failure_resets_hook_guard_without_repacking():
    mp = Patcher()
    mp.patch_hooks = Mock()
    nodes._attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    state = mp._orbit_streamer_state
    streamer = state["streamer"] = Mock()
    streamer.restore_host_refs.side_effect = RuntimeError("restore failed")
    with pytest.raises(RuntimeError, match="restore failed"):
        mp.patch_hooks(object())
    assert not state["in_hook_sync"]
    streamer.refresh_offloaded_blocks.assert_not_called()
    state["streamer"] = None
