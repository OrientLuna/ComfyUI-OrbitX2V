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
    loader_neg_idx = (lambda path: ("clip_stub", f"mp_neg:{path}"), ("/b.safetensors",), -1)
    assert ol.rehydrate_from_cached_patcher_init(loader_neg_idx) == "mp_neg:/b.safetensors"

    bad_idx = (lambda: ("only_one",), (), 2)
    with pytest.raises(RuntimeError, match="out of range"):
        ol.rehydrate_from_cached_patcher_init(bad_idx)
    bad_neg_idx = (lambda: ("only_one",), (), -2)
    with pytest.raises(RuntimeError, match="out of range"):
        ol.rehydrate_from_cached_patcher_init(bad_neg_idx)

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


def test_package_import_as_comfyui_custom_node() -> None:
    """Verify ComfyUI package-style loading via __init__.py succeeds without plugin root on sys.path."""
    probe = f"""
import importlib.util
import sys
from pathlib import Path

plugin_root = Path({str(PLUGIN_ROOT)!r}).resolve()
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != plugin_root]
spec = importlib.util.spec_from_file_location(
    "ComfyUI_OrbitX2V_pkg_probe",
    plugin_root / "__init__.py",
    submodule_search_locations=[str(plugin_root)],
)
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
assert "OrbitX2VLoadDiT" in mod.NODE_CLASS_MAPPINGS
print("PACKAGE_IMPORT_OK")
"""
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "PACKAGE_IMPORT_OK" in proc.stdout


@pytest.mark.requires_orbit_v057
@pytest.mark.requires_orbit_v060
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

# 1. Load both clones, simulate active hook_backup on A1, and verify sibling detach(False) stays inside unload guard
from comfy.patcher_extension import CallbacksMP
mm.load_models_gpu([mp_a1])
mp_a1_sib = mp_a1.clone()
mp_a1_sib.load(torch.device("cpu"))
res0 = mp_a1._orbit_streamer_state.get("residency")
assert res0 is not None
prev_active_owner = mp_a1._orbit_streamer_state["active_owner_ref"]()
assert prev_active_owner is mp_a1_sib
with res0.lease():
    try:
        mp_a1.detach(unpatch_all=True)
        raise AssertionError("Expected ResidencyBusyError on multi-owner detach(True) under lease")
    except nodes_mod.ResidencyBusyError:
        pass
    refs_now = [r() for r in mp_a1._orbit_streamer_state.get("loaded_owner_refs", ()) if r() is not None]
    assert mp_a1 in refs_now and mp_a1_sib in refs_now
    assert mp_a1._orbit_streamer_state["active_owner_ref"]() is prev_active_owner

# 1a-barrier. Multi-owner detach(True) holds begin_evict across _release_loaded_owner so concurrent lease() cannot race
import threading
entered_evict = threading.Event()
allow_finish = threading.Event()
lease_entered = threading.Event()
orig_begin_evict = res0.begin_evict
def _barrier_begin_evict():
    ok = orig_begin_evict()
    if ok:
        entered_evict.set()
        assert allow_finish.wait(timeout=2.0)
    return ok
res0.begin_evict = _barrier_begin_evict
detach_errors = []
lease_errors = []
def _run_sib_detach():
    try:
        mp_a1_sib.detach(unpatch_all=True)
    except BaseException as exc:
        detach_errors.append(exc)
def _run_concurrent_lease():
    try:
        with res0.lease():
            lease_entered.set()
    except BaseException as exc:
        lease_errors.append(exc)
th_detach = threading.Thread(target=_run_sib_detach, daemon=True)
th_lease = threading.Thread(target=_run_concurrent_lease, daemon=True)
th_detach.start()
assert entered_evict.wait(timeout=1.0)
th_lease.start()
assert lease_entered.wait(timeout=0.05) is False
allow_finish.set()
th_detach.join(timeout=2.0)
th_lease.join(timeout=2.0)
res0.begin_evict = orig_begin_evict
assert not detach_errors, f"Unexpected detach thread errors: {detach_errors}"
assert not lease_errors, f"Unexpected lease thread errors: {lease_errors}"
assert lease_entered.wait(timeout=1.0) is True
refs_after_sib = [r() for r in mp_a1._orbit_streamer_state.get("loaded_owner_refs", ()) if r() is not None]
assert mp_a1 in refs_after_sib and mp_a1_sib not in refs_after_sib
assert res0.phase == "resident_streamed"
del mp_a1_sib
mp_a2.load(torch.device("cpu"))
detach_guard_states = []
mp_a2.add_callback(CallbacksMP.ON_DETACH, lambda *_a, **_kw: detach_guard_states.append(nodes_mod.in_unload_callback()))
mp_a2.detach(unpatch_all=False)
assert detach_guard_states == [True], f"Expected detach(False) inside unload guard, got {detach_guard_states}"
mm.load_models_gpu([mp_a1])

mp_a1.hook_backup["diffusion_model.blocks.0.weight"] = (
    torch.full((4, 4), 1.0, dtype=torch.float32),
    torch.device("cpu"),
)
def _test_unpatch_hooks(*_a, **_kw):
    bk = mp_a1.hook_backup.pop("diffusion_model.blocks.0.weight", None)
    if bk is not None:
        # Mimics ComfyUI copy_to_param onto full-shape weights; fails if already shrunk to 0-element meta.
        assert mp_a1.model.diffusion_model.blocks[0].weight.shape == bk[0].shape
mp_a1.unpatch_hooks = _test_unpatch_hooks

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

# 1b. Active residency.lease() blocks detach loudly and LoadedModel guard prevents free_memory zombie entries
mp_idle_before = ModelPatcher(_WrapperModel(1.0), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mp_idle_after = ModelPatcher(_WrapperModel(1.0), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mm.load_models_gpu([mp_idle_before, mp_a1, mp_idle_after])
assert len(mm.current_loaded_models) == 3
mp_a1.hook_backup["diffusion_model.blocks.0.weight"] = (
    torch.full((4, 4), 1.0, dtype=torch.float32),
    torch.device("cpu"),
)
mp_a1.unpatch_hooks = _test_unpatch_hooks

with res0.lease():
    try:
        mp_a1.detach(unpatch_all=True)
        raise AssertionError("Expected ResidencyBusyError on direct detach(True) under lease")
    except nodes_mod.ResidencyBusyError:
        pass
    unloaded_busy = mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
    assert len(unloaded_busy) == 2
    assert len(mm.current_loaded_models) == 1
    assert mm.current_loaded_models[0].model is mp_a1
    assert mm.current_loaded_models[0].real_model() is mp_a1.model
    mm.cleanup_models_gc()
    mm.cleanup_models()
    assert len(mm.current_loaded_models) == 1
    assert res0.evict_deferred is True
    assert mp_a1._orbit_streamer_state.get("streamer") is not None
    assert "diffusion_model.blocks.0.weight" in mp_a1.hook_backup
    assert any(r() is mp_a1 for r in mp_a1._orbit_streamer_state.get("loaded_owner_refs", ()))

del mp_idle_before, mp_idle_after

# 1c. Hook unpatch failure prunes earlier unloaded candidates cleanly without zombies and preserves busy owner
mp_idle_err_1 = ModelPatcher(_WrapperModel(1.0), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mp_idle_err_2 = ModelPatcher(_WrapperModel(1.0), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mm.load_models_gpu([mp_idle_err_1, mp_a1, mp_idle_err_2])
assert len(mm.current_loaded_models) == 3
mp_a1.hook_backup["diffusion_model.blocks.0.weight"] = (
    torch.full((4, 4), 1.0, dtype=torch.float32),
    torch.device("cpu"),
)
mp_a1.hook_backup["diffusion_model.blocks.1.weight"] = (
    torch.full((4, 4), 1.0, dtype=torch.float32),
    torch.device("cpu"),
)
def _failing_unpatch_hooks(*_a, **_kw):
    mp_a1.hook_backup.pop("diffusion_model.blocks.1.weight", None)
    raise RuntimeError("injected hook failure")
mp_a1.unpatch_hooks = _failing_unpatch_hooks
try:
    try:
        mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
        raise AssertionError("Expected injected hook failure")
    except RuntimeError as exc:
        assert "injected hook failure" in str(exc)
    assert all(lm.real_model is not None for lm in mm.current_loaded_models)
    mm.cleanup_models_gc()
    mm.cleanup_models()
    assert any(lm.model is mp_a1 for lm in mm.current_loaded_models)
    assert any(r() is mp_a1 for r in mp_a1._orbit_streamer_state.get("loaded_owner_refs", ()))
    assert mp_a1._orbit_streamer_state["active_owner_ref"]() is mp_a1
    assert mp_a1._orbit_streamer_state.get("streamer") is not None
    assert mp_a1._orbit_streamer_state.get("offload_failed") is True
    assert res0.phase == "offload_failed"
    try:
        with res0.lease():
            raise AssertionError("Expected offload_failed lease rejection after partial hook failure")
    except RuntimeError as exc:
        assert "offload_failed" in str(exc)
finally:
    mp_a1.unpatch_hooks = _test_unpatch_hooks
mm.free_memory(
    1 << 40,
    torch.device("cpu"),
    keep_loaded=[lm for lm in mm.current_loaded_models if lm.model is mp_a1],
)
assert len(mm.current_loaded_models) == 1 and mm.current_loaded_models[0].model is mp_a1
del mp_idle_err_1, mp_idle_err_2

# 2. Force ComfyUI unload of Model A into meta eviction (with expired patched_owner_ref fallback, hook called once)
import gc
import weakref
class _DeadOwner:
    pass
_dead_owner = _DeadOwner()
mp_a1._orbit_streamer_state["patched_owner_ref"] = weakref.ref(_dead_owner)
del _dead_owner
gc.collect()
assert mp_a1._orbit_streamer_state["patched_owner_ref"]() is None
mp_a1._orbit_streamer_state["patched_uuid"] = "stale-uuid"
hook_calls = [0]
def _once_unpatch_hooks(*a, **kw):
    hook_calls[0] += 1
    if hook_calls[0] > 1:
        raise RuntimeError("duplicate unpatch_hooks call")
    return _test_unpatch_hooks(*a, **kw)
mp_a1.unpatch_hooks = _once_unpatch_hooks
try:
    unloaded = mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
    assert hook_calls == [1], f"Expected single unpatch_hooks call, got {hook_calls}"
    assert mp_a1._orbit_streamer_state.get("patched_uuid") is None
    assert len(unloaded) == 1
    assert mm.current_loaded_models == []
    assert mp_a1.unpatch_hooks is _once_unpatch_hooks
finally:
    mp_a1.unpatch_hooks = _test_unpatch_hooks
assert free_calls_in_unload == []
assert not mp_a1.hook_backup
assert mp_a1._orbit_streamer_state.get("weights_evicted") is True
assert all(p.device.type == "meta" for p in orig_dm.parameters())

# 3. Verify concurrent rehydrate exclusion + injected rehydrate failure retryability
rehyd_calls_before = len(reinit_calls)
tok_winner = res0.begin_rehydrate()
assert tok_winner is not None
try:
    mp_a2.load(torch.device("cpu"))
    raise AssertionError("Expected concurrent rehydration rejection")
except RuntimeError as exc:
    assert "rejected" in str(exc).lower()
assert len(reinit_calls) == rehyd_calls_before  # losing caller did NOT execute factory
assert res0._rehydrating is True
res0.fail_rehydrate(token=tok_winner)

fail_next_rehydrate[0] = True
try:
    mm.load_models_gpu([mp_a2])
    raise AssertionError("Expected injected rehydrate error")
except RuntimeError as exc:
    assert "injected rehydrate disk error" in str(exc)
assert mp_a2._orbit_streamer_state.get("weights_evicted") is True
res = mp_a2._orbit_streamer_state.get("residency")
if res is not None:
    assert res.needs_rehydrate() is True

orig_a2_init = mp_a2.cached_patcher_init
try:
    def _kb_interrupt_init(*_a):
        raise KeyboardInterrupt("simulated interrupt")
    mp_a2.cached_patcher_init = (_kb_interrupt_init, ())
    try:
        mm.load_models_gpu([mp_a2])
        raise AssertionError("Expected KeyboardInterrupt during rehydration")
    except KeyboardInterrupt as exc:
        assert "simulated interrupt" in str(exc)
    assert res0._rehydrating is False
    assert res0.phase == "evicted_meta"
    assert mp_a2._orbit_streamer_state.get("weights_evicted") is True

    class _BadModelHolder:
        @property
        def model(self):
            raise RuntimeError("bad model attr")
    def _bad_attr_init(*_a):
        return _BadModelHolder()
    mp_a2.cached_patcher_init = (_bad_attr_init, ())
    try:
        mm.load_models_gpu([mp_a2])
        raise AssertionError("Expected RuntimeError reading model attribute")
    except RuntimeError as exc:
        assert "bad model attr" in str(exc)
    assert res0._rehydrating is False
    assert res0.phase == "evicted_meta"
    assert mp_a2._orbit_streamer_state.get("weights_evicted") is True
finally:
    mp_a2.cached_patcher_init = orig_a2_init

# Failing owner.model setter during rollback must still restore siblings and release rehydrate token.
class _BadSetterOwner:
    def __init__(self, cur_model):
        self._cur_model = cur_model
    @property
    def model(self):
        return self._cur_model
    @model.setter
    def model(self, _val):
        raise RuntimeError("model setter broken")

pre_bad_dm = mp_a1.model.diffusion_model
bad_setter_owner = _BadSetterOwner(mp_a1.model)
orig_owner_refs = list(mp_a2._orbit_streamer_state["owner_refs"])
mp_a2._orbit_streamer_state["owner_refs"].append(weakref.ref(bad_setter_owner))
try:
    try:
        mm.load_models_gpu([mp_a2])
        raise AssertionError("Expected RuntimeError from _BadSetterOwner.model setter")
    except RuntimeError as exc:
        assert "model setter broken" in str(exc)
    assert res0._rehydrating is False
    assert res0.phase == "evicted_meta"
    assert mp_a1.model.diffusion_model is pre_bad_dm
    assert mp_a2._orbit_streamer_state.get("weights_evicted") is True
finally:
    mp_a2._orbit_streamer_state["owner_refs"] = orig_owner_refs
    del bad_setter_owner

# KeyboardInterrupt on begin_rehydrate return event (before caller assigns rehydrate_token) must still roll back.
fired_begin_ret = [False]
def _trace_comfy_begin_ret(frame, event, arg):
    if frame.f_code.co_name == "begin_rehydrate" and event == "return" and not fired_begin_ret[0]:
        fired_begin_ret[0] = True
        raise KeyboardInterrupt("trace return event after begin_rehydrate")
    return _trace_comfy_begin_ret
sys.settrace(_trace_comfy_begin_ret)
try:
    try:
        mm.load_models_gpu([mp_a2])
        raise AssertionError("Expected KeyboardInterrupt on begin_rehydrate return event")
    except KeyboardInterrupt as exc:
        assert "trace return event after begin_rehydrate" in str(exc)
finally:
    sys.settrace(None)
assert fired_begin_ret == [True]
assert res0._rehydrating is False
assert res0.phase == "evicted_meta"
assert mp_a2._orbit_streamer_state.get("weights_evicted") is True

orig_commit_rehydrate = res0.commit_rehydrate
def _commit_then_interrupt(*a, **kw):
    orig_commit_rehydrate(*a, **kw)
    raise KeyboardInterrupt("interrupt right after commit")
res0.commit_rehydrate = _commit_then_interrupt
try:
    try:
        mm.load_models_gpu([mp_a2])
        raise AssertionError("Expected KeyboardInterrupt right after commit_rehydrate")
    except KeyboardInterrupt as exc:
        assert "interrupt right after commit" in str(exc)
    assert res0.phase == "unloaded"
    assert res0._rehydrating is False
    assert mp_a2._orbit_streamer_state.get("weights_evicted") is False
    assert mp_a2.model.diffusion_model is res0.current_dm()
    assert mp_a1.model.diffusion_model is res0.current_dm()
finally:
    res0.commit_rehydrate = orig_commit_rehydrate

mm.load_models_gpu([mp_a2])
new_dm = mp_a2.model.diffusion_model
assert new_dm is not orig_dm
assert mp_a1.model.diffusion_model is new_dm
assert dense_streaming.model_lifecycle_lock(new_dm) is dense_streaming.model_lifecycle_lock(orig_dm)
mp_a3 = mp_a2.clone()
assert mp_a3.model.diffusion_model is new_dm
assert mp_a3._orbit_streamer_state.get("lifecycle_gate") is mp_a1._orbit_streamer_state.get("lifecycle_gate")
# block0 weight = 1 + 2.0 = 3.0 -> [12,12,12,12]; block1 weight = 1.0 -> [48,48,48,48]
out_a2 = new_dm(x)
assert torch.allclose(out_a2, torch.full((1, 4), 48.0)), f"Expected 48.0, got {out_a2}"

# 4. Reload clone A1: must switch to patch strength 0.5 cleanly on shared rehydrated model!
mm.load_models_gpu([mp_a1])
out_a1_post = mp_a1.model.diffusion_model(x)
assert torch.allclose(out_a1_post, torch.full((1, 4), 24.0)), f"Expected 24.0 after switching back to A1, got {out_a1_post}"

mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []

# 5. Isolated healthy model + idle candidate under KeyboardInterrupt inside partial hook unpatching
_, mp_kb = _build_mp_a(10)
mp_idle_kb = ModelPatcher(_WrapperModel(1.0), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mm.load_models_gpu([mp_idle_kb, mp_kb])
assert len(mm.current_loaded_models) == 2
res_kb = mp_kb._orbit_streamer_state["residency"]
assert res_kb.phase == "resident_streamed"
assert mp_kb._orbit_streamer_state.get("offload_failed") is False
idle_detached = []
orig_idle_detach = mp_idle_kb.detach
def _tracked_idle_detach(*a, **kw):
    idle_detached.append(True)
    return orig_idle_detach(*a, **kw)
mp_idle_kb.detach = _tracked_idle_detach
keep_ref_for_sort = [mp_kb, mp_kb, mp_kb]
mp_kb.hook_backup["diffusion_model.blocks.0.weight"] = (torch.full((4, 4), 1.0, dtype=torch.float32), torch.device("cpu"))
mp_kb.hook_backup["diffusion_model.blocks.1.weight"] = (torch.full((4, 4), 1.0, dtype=torch.float32), torch.device("cpu"))
def _healthy_kb_hook(*_a, **_kw):
    mp_kb.hook_backup.pop("diffusion_model.blocks.1.weight", None)
    raise KeyboardInterrupt("healthy hook kb interrupt")
orig_kb_unpatch = mp_kb.unpatch_hooks
mp_kb.unpatch_hooks = _healthy_kb_hook
try:
    try:
        mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
        raise AssertionError("Expected KeyboardInterrupt during healthy hook unpatching")
    except KeyboardInterrupt as exc:
        assert "healthy hook kb interrupt" in str(exc)
    assert idle_detached == [True], f"Expected idle candidate to unload before interrupted model, got {idle_detached}"
    assert all(lm.real_model is not None for lm in mm.current_loaded_models)
    mm.cleanup_models_gc()
    mm.cleanup_models()
    assert [lm.model for lm in mm.current_loaded_models] == [mp_kb]
    assert mp_kb._orbit_streamer_state.get("offload_failed") is True
    assert res_kb.phase == "offload_failed"
    assert any(r() is mp_kb for r in mp_kb._orbit_streamer_state.get("loaded_owner_refs", ()))
    try:
        with res_kb.lease():
            raise AssertionError("Expected offload_failed lease rejection on interrupted healthy model")
    except RuntimeError as exc:
        assert "offload_failed" in str(exc)
finally:
    mp_kb.unpatch_hooks = orig_kb_unpatch
    del keep_ref_for_sort
mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []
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


@pytest.mark.requires_orbit_v057
@pytest.mark.requires_orbit_v060
def test_partial_meta_eviction_reports_residual_base_bytes() -> None:
    """Verify mid-eviction _sync_base_tensors failure keeps evicted_meta and reports non-zero residual bytes."""
    import importlib.util
    import types
    import torch
    from orbit_x2v.dense.loader import SVDQuantBypassLinear
    import orbit_x2v.dense.streaming as dense_streaming

    spec = importlib.util.spec_from_file_location("comfy_orbit_partial_nodes", PLUGIN_ROOT / "nodes.py")
    assert spec and spec.loader
    nodes_mod = importlib.util.module_from_spec(spec)
    sys.modules["comfy_orbit_partial_nodes"] = nodes_mod
    spec.loader.exec_module(nodes_mod)

    dm = torch.nn.Module()
    b0 = SVDQuantBypassLinear(torch.nn.Linear(4, 4, bias=False))
    def _boom() -> None:
        raise RuntimeError("injected base sync failure")
    b0._sync_base_tensors = _boom  # type: ignore[method-assign]
    dm.blocks = torch.nn.ModuleList([b0, torch.nn.Linear(4, 4, bias=False)])

    from orbit_x2v.dense.residency import ModelResidencyHandle
    residency = ModelResidencyHandle(dm, ownership_mode="streamed")
    residency.commit_load("resident_streamed", vram_bytes=1024, host_bytes=1024)

    import weakref
    class _DummyStreamer:
        is_cuda = True
        def close(self) -> None:
            pass

    state = {
        "streamer": _DummyStreamer(),
        "dm_ref": weakref.ref(dm),
        "model_ref": None,
        "residency": residency,
        "owner_refs": [lambda: types.SimpleNamespace(cached_patcher_init=(lambda: None, ()))],
        "evict_on_unload": True,
        "streamed_vram_bytes": 1024,
        "full_model_size": 1024,
    }
    nodes_mod._release_streamer_state(state)
    assert state["weights_evicted"] is True
    assert residency.needs_rehydrate() is True
    assert residency.reported_host_bytes >= 4 * 4 * 4
    tok_p = residency.begin_rehydrate()
    assert tok_p is not None
    residency.fail_rehydrate(token=tok_p)
    assert residency.phase == "evicted_meta"
    assert residency.reported_host_bytes >= 4 * 4 * 4

    # If measure_module_device_bytes also raises during partial meta eviction, fall back to evicted_meta cleanly.
    residency2 = ModelResidencyHandle(dm, ownership_mode="streamed")
    residency2.commit_load("resident_streamed", vram_bytes=1024, host_bytes=1024)
    state2 = {
        "streamer": _DummyStreamer(),
        "dm_ref": weakref.ref(dm),
        "model_ref": None,
        "residency": residency2,
        "owner_refs": [lambda: types.SimpleNamespace(cached_patcher_init=(lambda: None, ()))],
        "evict_on_unload": True,
        "streamed_vram_bytes": 1024,
        "full_model_size": 1024,
    }
    orig_measure = dense_streaming.measure_module_device_bytes
    def _measure_boom(_mod):
        raise RuntimeError("measure boom")
    dense_streaming.measure_module_device_bytes = _measure_boom  # type: ignore[assignment]
    try:
        nodes_mod._release_streamer_state(state2)
    finally:
        dense_streaming.measure_module_device_bytes = orig_measure  # type: ignore[assignment]
    assert state2["weights_evicted"] is True
    assert residency2.phase == "evicted_meta"
    assert residency2.reported_vram_bytes == 1024
    assert residency2.reported_host_bytes == 1024
    tok_p2 = residency2.begin_rehydrate()
    assert tok_p2 is not None
    residency2.fail_rehydrate(token=tok_p2)

    # Partial meta eviction with residual CUDA bytes leaves weights_evicted=True & offload_failed=True;
    # retry when eviction heuristic flips False must STILL keep weights_evicted=True and reach evicted_meta.
    residency3 = ModelResidencyHandle(dm, ownership_mode="streamed")
    residency3.commit_load("resident_streamed", vram_bytes=1024, host_bytes=1024)
    state3 = {
        "streamer": _DummyStreamer(),
        "dm_ref": weakref.ref(dm),
        "model_ref": None,
        "residency": residency3,
        "owner_refs": [lambda: types.SimpleNamespace(cached_patcher_init=(lambda: None, ()))],
        "evict_on_unload": True,
        "streamed_vram_bytes": 1024,
        "full_model_size": 1024,
    }
    def _residual_cuda(_mod):
        return {"cuda": 64, "cpu": 64}
    dense_streaming.measure_module_device_bytes = _residual_cuda  # type: ignore[assignment]
    try:
        moved3 = nodes_mod._release_streamer_state(state3)
    finally:
        dense_streaming.measure_module_device_bytes = orig_measure  # type: ignore[assignment]
    assert moved3 is False
    assert state3["weights_evicted"] is True
    assert state3["offload_failed"] is True
    assert residency3.phase == "evicted_meta"
    assert residency3.reported_vram_bytes == 64

    orig_should_evict = dense_streaming.should_evict_weights_on_unload
    state3["evict_on_unload"] = None
    dense_streaming.should_evict_weights_on_unload = lambda _dm: (False, {"reason": "ram_recovered"})  # type: ignore[assignment]
    try:
        moved3_retry = nodes_mod._release_streamer_state(state3)
    finally:
        dense_streaming.should_evict_weights_on_unload = orig_should_evict  # type: ignore[assignment]
    assert moved3_retry is True
    assert state3["weights_evicted"] is True
    assert state3["offload_failed"] is False
    assert residency3.phase == "evicted_meta"
    tok_p3 = residency3.begin_rehydrate()
    assert tok_p3 is not None
    residency3.fail_rehydrate(token=tok_p3)

    # KeyboardInterrupt inside evict_module_weights_to_meta sets offload_failed=True so retry finishes clearing CUDA weights.
    dm4 = torch.nn.Module()
    dm4.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4, bias=False)])
    residency4 = ModelResidencyHandle(dm4, ownership_mode="streamed")
    residency4.commit_load("resident_streamed", vram_bytes=1024, host_bytes=1024)
    state4 = {
        "streamer": _DummyStreamer(),
        "dm_ref": weakref.ref(dm4),
        "model_ref": None,
        "residency": residency4,
        "owner_refs": [lambda: types.SimpleNamespace(cached_patcher_init=(lambda: None, ()))],
        "evict_on_unload": True,
        "streamed_vram_bytes": 1024,
        "full_model_size": 1024,
    }
    orig_evict = dense_streaming.evict_module_weights_to_meta
    def _kb_evict(_mod):
        raise KeyboardInterrupt("evict interrupted")
    dense_streaming.evict_module_weights_to_meta = _kb_evict  # type: ignore[assignment]
    try:
        try:
            nodes_mod._release_streamer_state(state4)
            raise AssertionError("Expected KeyboardInterrupt during meta eviction")
        except KeyboardInterrupt as exc:
            assert "evict interrupted" in str(exc)
    finally:
        dense_streaming.evict_module_weights_to_meta = orig_evict  # type: ignore[assignment]
    assert state4["streamer"] is None
    assert state4["weights_evicted"] is True
    assert state4["offload_failed"] is True
    assert residency4.phase == "evicted_meta"

    evict_calls = [0]
    def _counted_evict(mod):
        evict_calls[0] += 1
        return orig_evict(mod)
    dense_streaming.evict_module_weights_to_meta = _counted_evict  # type: ignore[assignment]
    try:
        moved4_retry = nodes_mod._release_streamer_state(state4)
    finally:
        dense_streaming.evict_module_weights_to_meta = orig_evict  # type: ignore[assignment]
    assert moved4_retry is True
    assert evict_calls == [1], f"Expected retry to run evict_module_weights_to_meta once, got {evict_calls}"
    assert state4["offload_failed"] is False
    assert residency4.phase == "evicted_meta"
    assert dm4.blocks[0].weight.device.type == "meta"


@pytest.mark.requires_orbit_v057
@pytest.mark.requires_orbit_v060
def test_cpu_offload_holds_evicting_across_backup_restore() -> None:
    """Verify lease() cannot enter during CPU offload until _restore_owner_backups and detach complete."""
    comfy_root = _resolve_local_comfyui_root()
    if comfy_root is None:
        pytest.skip("Real local ComfyUI checkout not present")

    script = """
import os
import sys
import threading
import types
from contextlib import nullcontext
import torch
import torch.nn as nn

comfy_root = sys.argv[1]
plugin_root = sys.argv[2]
sys.path.insert(0, comfy_root)
sys.path.insert(0, plugin_root)

import comfy.cli_args as cli_args
cli_args.args.cpu = True
from comfy.model_patcher import ModelPatcher

import importlib.util
spec = importlib.util.spec_from_file_location("comfy_orbit_cpu_offload_nodes", os.path.join(plugin_root, "nodes.py"))
nodes_mod = importlib.util.module_from_spec(spec)
sys.modules["comfy_orbit_cpu_offload_nodes"] = nodes_mod
spec.loader.exec_module(nodes_mod)
import orbit_x2v.dense.streaming as dense_streaming

class _TinyDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4, bias=False)])
    def forward(self, x):
        return self.blocks[0](x)

class _WrapperModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = _TinyDM()
        self.device = torch.device("cpu")
        self.load_device = torch.device("cpu")
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.current_weight_patches_uuid = None
    def model_size(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())

os.environ["ORBIT_EVICT_ON_UNLOAD"] = "0"
dense_streaming.should_evict_weights_on_unload = lambda _dm: (False, {"host_avail_bytes": 1 << 40})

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
        return nullcontext()

dense_streaming.FixedSlotBlockStreamer = _DummyStreamer

m = _WrapperModel()
mp = ModelPatcher(m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
nodes_mod._attach_h3_block_streamer(mp, m.diffusion_model, keep_gpu_blocks=1)
mp.cached_patcher_init = None
mp.load(torch.device("cpu"))
res = mp._orbit_streamer_state["residency"]
assert res.phase == "resident_streamed"

mp.backup = {"diffusion_model.blocks.0.weight": types.SimpleNamespace(weight=torch.zeros(4, 4), inplace_update=True)}
entered_restore = threading.Event()
allow_restore = threading.Event()
lease_entered = threading.Event()
restored_flag = [False]
observed_restored = [None]
detach_errors = []
lease_errors = []

def _barrier_restore_backups():
    entered_restore.set()
    assert allow_restore.wait(timeout=2.0)
    restored_flag[0] = True
    mp.backup.clear()

mp.restore_loaded_backups = _barrier_restore_backups

def _run_detach():
    try:
        mp.detach(unpatch_all=True)
    except BaseException as exc:
        detach_errors.append(exc)

def _run_lease():
    try:
        with res.lease():
            observed_restored[0] = restored_flag[0]
            lease_entered.set()
    except BaseException as exc:
        lease_errors.append(exc)

th_detach = threading.Thread(target=_run_detach, daemon=True)
th_lease = threading.Thread(target=_run_lease, daemon=True)
th_detach.start()
assert entered_restore.wait(timeout=1.0)
th_lease.start()
assert lease_entered.wait(timeout=0.05) is False
allow_restore.set()
th_detach.join(timeout=2.0)
th_lease.join(timeout=2.0)
assert not detach_errors, f"Unexpected detach errors: {detach_errors}"
assert not lease_errors, f"Unexpected lease errors: {lease_errors}"
assert lease_entered.wait(timeout=1.0) is True
assert observed_restored == [True]
assert res.phase == "unloaded"
print("CPU_OFFLOAD_HOLDS_EVICTING_PASS")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(comfy_root), str(PLUGIN_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "CPU_OFFLOAD_HOLDS_EVICTING_PASS" in proc.stdout


@pytest.mark.requires_orbit_v057
@pytest.mark.requires_orbit_v060
def test_failed_cpu_offload_and_backup_restore_error_retry() -> None:
    """Verify R7 P1: CPU move failure and post-move backup restore failure preserve ComfyUI/Orbit sync and support retry."""
    comfy_root = _resolve_local_comfyui_root()
    if comfy_root is None:
        pytest.skip("Real local ComfyUI checkout not present")

    script = """
import os
import sys
import threading
import types
from contextlib import nullcontext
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
spec = importlib.util.spec_from_file_location("comfy_orbit_offload_retry_nodes", os.path.join(plugin_root, "nodes.py"))
nodes_mod = importlib.util.module_from_spec(spec)
sys.modules["comfy_orbit_offload_retry_nodes"] = nodes_mod
spec.loader.exec_module(nodes_mod)
import orbit_x2v.dense.streaming as dense_streaming

class _TinyDM(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(4, 4, bias=False)])
    def forward(self, x):
        return self.blocks[0](x)

class _WrapperModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffusion_model = _TinyDM()
        self.device = torch.device("cpu")
        self.load_device = torch.device("cpu")
        self.model_loaded_weight_memory = 0
        self.model_offload_buffer_memory = 0
        self.current_weight_patches_uuid = None
    def model_size(self):
        return sum(p.numel() * p.element_size() for p in self.parameters())

os.environ["ORBIT_EVICT_ON_UNLOAD"] = "0"
dense_streaming.should_evict_weights_on_unload = lambda _dm: (False, {"host_avail_bytes": 1 << 40})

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
        return nullcontext()

dense_streaming.FixedSlotBlockStreamer = _DummyStreamer

m = _WrapperModel()
mp = ModelPatcher(m, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
nodes_mod._attach_h3_block_streamer(mp, m.diffusion_model, keep_gpu_blocks=1)
mp.cached_patcher_init = None
mp_idle = ModelPatcher(_WrapperModel(), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mm.load_models_gpu([mp_idle, mp])
assert len(mm.current_loaded_models) == 2

state = mp._orbit_streamer_state
res = state["residency"]
assert res.phase == "resident_streamed"

# Scenario A: CPU _move_module_to_device failure during multi-model free_memory() + clean retry
orig_move = dense_streaming._move_module_to_device
def _boom_move(_mod, _dev):
    raise RuntimeError("injected cpu move error")
dense_streaming._move_module_to_device = _boom_move
try:
    unloaded = mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
finally:
    dense_streaming._move_module_to_device = orig_move

assert len(unloaded) == 1 and unloaded[0].model is mp_idle
assert len(mm.current_loaded_models) == 1
assert mm.current_loaded_models[0].model is mp
assert mm.current_loaded_models[0].real_model() is mp.model
mm.cleanup_models_gc()
mm.cleanup_models()
assert len(mm.current_loaded_models) == 1
assert any(r() is mp for r in state.get("loaded_owner_refs", ()))
assert state["active_owner_ref"]() is mp
assert state["offload_failed"] is True
assert res.phase == "offload_failed"
try:
    with res.lease():
        raise AssertionError("Expected lease() rejection during offload_failed")
except RuntimeError as exc:
    assert "offload_failed" in str(exc)

unloaded_retry = mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert len(unloaded_retry) == 1 and unloaded_retry[0].model is mp
assert mm.current_loaded_models == []
assert [r() for r in state.get("loaded_owner_refs", ()) if r() is not None] == []
assert state["offload_failed"] is False
assert res.phase == "unloaded"
with res.lease():
    pass
del mp_idle

# Scenario B: CPU move succeeds, then backup restore fails while lease() thread waits -> offload_failed + retry
mp_idle_2 = ModelPatcher(_WrapperModel(), load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
mm.load_models_gpu([mp_idle_2, mp])
assert len(mm.current_loaded_models) == 2
assert res.phase == "resident_streamed"

mp.backup = {"diffusion_model.blocks.0.weight": types.SimpleNamespace(weight=torch.zeros(4, 4), inplace_update=True)}
entered_restore = threading.Event()
allow_fail = threading.Event()
lease_done = threading.Event()
free_errors = []
lease_errors = []

def _fail_restore_backups():
    entered_restore.set()
    assert allow_fail.wait(timeout=2.0)
    raise RuntimeError("injected backup restore error")

mp.restore_loaded_backups = _fail_restore_backups

def _run_free():
    try:
        mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
    except BaseException as exc:
        free_errors.append(exc)

def _run_wait_lease():
    try:
        with res.lease():
            pass
    except BaseException as exc:
        lease_errors.append(exc)
    finally:
        lease_done.set()

th_free = threading.Thread(target=_run_free, daemon=True)
th_lease = threading.Thread(target=_run_wait_lease, daemon=True)
th_free.start()
assert entered_restore.wait(timeout=1.0)
th_lease.start()
assert lease_done.wait(timeout=0.05) is False
allow_fail.set()
th_free.join(timeout=2.0)
th_lease.join(timeout=2.0)

assert len(free_errors) == 1 and "injected backup restore error" in str(free_errors[0])
assert lease_done.is_set()
assert len(lease_errors) == 1 and "offload_failed" in str(lease_errors[0])
assert all(lm.real_model is not None for lm in mm.current_loaded_models)
mm.cleanup_models_gc()
mm.cleanup_models()
assert any(lm.model is mp for lm in mm.current_loaded_models)
assert any(r() is mp for r in state.get("loaded_owner_refs", ()))
assert state["active_owner_ref"]() is mp
assert state["offload_failed"] is True
assert res.phase == "offload_failed"

def _ok_restore_backups():
    mp.backup.clear()

mp.restore_loaded_backups = _ok_restore_backups
mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []
assert [r() for r in state.get("loaded_owner_refs", ()) if r() is not None] == []
assert state["offload_failed"] is False
assert res.phase == "unloaded"
with res.lease():
    pass

# Scenario C (R8 P1 #1): Repeated detach(True) when release_entered=False fails in _restore_owner_backups
assert state["streamer"] is None
mp.backup = {"diffusion_model.blocks.0.weight": types.SimpleNamespace(weight=torch.zeros(4, 4), inplace_update=True)}
entered_repeat = threading.Event()
allow_repeat_fail = threading.Event()
lease_repeat_done = threading.Event()
repeat_detach_errors = []
repeat_lease_errors = []

def _fail_repeat_restore():
    entered_repeat.set()
    assert allow_repeat_fail.wait(timeout=2.0)
    raise RuntimeError("repeat detach restore error")

mp.restore_loaded_backups = _fail_repeat_restore

def _run_repeat_detach():
    try:
        mp.detach(unpatch_all=True)
    except BaseException as exc:
        repeat_detach_errors.append(exc)

def _run_repeat_lease():
    try:
        with res.lease():
            pass
    except BaseException as exc:
        repeat_lease_errors.append(exc)
    finally:
        lease_repeat_done.set()

th_rep_detach = threading.Thread(target=_run_repeat_detach, daemon=True)
th_rep_lease = threading.Thread(target=_run_repeat_lease, daemon=True)
th_rep_detach.start()
assert entered_repeat.wait(timeout=1.0)
th_rep_lease.start()
assert lease_repeat_done.wait(timeout=0.05) is False
allow_repeat_fail.set()
th_rep_detach.join(timeout=2.0)
th_rep_lease.join(timeout=2.0)

assert len(repeat_detach_errors) == 1 and "repeat detach restore error" in str(repeat_detach_errors[0])
assert lease_repeat_done.is_set()
assert len(repeat_lease_errors) == 1 and "offload_failed" in str(repeat_lease_errors[0])
assert state["offload_failed"] is True
assert res.phase == "offload_failed"
assert any(r() is mp for r in state.get("loaded_owner_refs", ()))

mp.restore_loaded_backups = _ok_restore_backups
mp.detach(unpatch_all=True)
assert state["offload_failed"] is False
assert res.phase == "unloaded"
assert [r() for r in state.get("loaded_owner_refs", ()) if r() is not None] == []
with res.lease():
    pass

# Scenario D (R8 P1 #2): Exception after streamer=None and before CPU move marks offload_failed=True for retry
mm.load_models_gpu([mp])
assert state["streamer"] is not None
assert res.phase == "resident_streamed"

orig_should_evict = dense_streaming.should_evict_weights_on_unload
orig_evict_flag = state.get("evict_on_unload")
def _boom_should_evict(_dm):
    raise RuntimeError("injected eviction check error")
dense_streaming.should_evict_weights_on_unload = _boom_should_evict
mp.cached_patcher_init = (lambda: None, ())
state["evict_on_unload"] = None
try:
    try:
        mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
        raise AssertionError("Expected injected eviction check error")
    except RuntimeError as exc:
        assert "injected eviction check error" in str(exc)
finally:
    dense_streaming.should_evict_weights_on_unload = orig_should_evict
    mp.cached_patcher_init = None
    state["evict_on_unload"] = orig_evict_flag

assert state["streamer"] is None
assert state["offload_failed"] is True
assert res.phase == "offload_failed"
assert len(mm.current_loaded_models) == 1 and mm.current_loaded_models[0].model is mp
assert any(r() is mp for r in state.get("loaded_owner_refs", ()))

move_calls = [0]
orig_move_d = dense_streaming._move_module_to_device
def _counted_move(mod, dev):
    move_calls[0] += 1
    return orig_move_d(mod, dev)
dense_streaming._move_module_to_device = _counted_move
try:
    mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
finally:
    dense_streaming._move_module_to_device = orig_move_d

assert move_calls == [1], f"Expected retry to run CPU move once, got {move_calls}"
assert mm.current_loaded_models == []
assert state["offload_failed"] is False
assert res.phase == "unloaded"
with res.lease():
    pass

# Scenario E (R12 P1 #1 via mm.free_memory): KeyboardInterrupt inside evict_module_weights_to_meta keeps owner & retry
mp.cached_patcher_init = (lambda: None, ())
state["evict_on_unload"] = True
mm.load_models_gpu([mp])
assert len(mm.current_loaded_models) == 1
orig_evict_e = dense_streaming.evict_module_weights_to_meta
def _boom_evict_kb(_mod):
    raise KeyboardInterrupt("evict kb")
dense_streaming.evict_module_weights_to_meta = _boom_evict_kb
try:
    try:
        mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
        raise AssertionError("Expected KeyboardInterrupt during meta eviction")
    except KeyboardInterrupt as exc:
        assert "evict kb" in str(exc)
finally:
    dense_streaming.evict_module_weights_to_meta = orig_evict_e
assert len(mm.current_loaded_models) == 1 and mm.current_loaded_models[0].model is mp
assert any(r() is mp for r in state.get("loaded_owner_refs", ()))
assert state["offload_failed"] is True
assert state["weights_evicted"] is True
mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []
assert state["offload_failed"] is False
assert res.phase == "evicted_meta"

# Scenario F (R12 P1 #2 via mm.free_memory): KeyboardInterrupt inside _restore_owner_backups preserves memory accounting
m_f = _WrapperModel()
mp_f = ModelPatcher(m_f, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
nodes_mod._attach_h3_block_streamer(mp_f, m_f.diffusion_model, keep_gpu_blocks=1)
mp_f.cached_patcher_init = None
state_f = mp_f._orbit_streamer_state
state_f["evict_on_unload"] = False
res_f = state_f["residency"]
mm.load_models_gpu([mp_f])
prev_loaded_mem = mp_f.model.model_loaded_weight_memory
assert prev_loaded_mem > 0
mp_f.backup = {"diffusion_model.blocks.0.weight": types.SimpleNamespace(weight=torch.zeros(4, 4), inplace_update=True)}
def _restore_kb():
    raise KeyboardInterrupt("restore kb")
mp_f.restore_loaded_backups = _restore_kb
try:
    mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
    raise AssertionError("Expected KeyboardInterrupt during _restore_owner_backups")
except KeyboardInterrupt as exc:
    assert "restore kb" in str(exc)
assert mp_f.model.model_loaded_weight_memory == prev_loaded_mem
assert len(mm.current_loaded_models) == 1 and mm.current_loaded_models[0].model is mp_f
assert any(r() is mp_f for r in state_f.get("loaded_owner_refs", ()))
assert state_f["offload_failed"] is True
assert res_f.phase == "offload_failed"
mp_f.restore_loaded_backups = lambda: mp_f.backup.clear()
mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []

# Scenario G (R13 P1): KeyboardInterrupt while zeroing model_loaded_weight_memory keeps offload_failed=True for retry
arm_zero_kb = [False]
class _InterruptOnZeroMemModel(_WrapperModel):
    def __init__(self):
        self._mem_val = 0
        super().__init__()
    @property
    def model_loaded_weight_memory(self):
        return self._mem_val
    @model_loaded_weight_memory.setter
    def model_loaded_weight_memory(self, val):
        if val == 0 and arm_zero_kb[0]:
            arm_zero_kb[0] = False
            raise KeyboardInterrupt("zero mem interrupted")
        self._mem_val = val

m_g = _InterruptOnZeroMemModel()
mp_g = ModelPatcher(m_g, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))
nodes_mod._attach_h3_block_streamer(mp_g, m_g.diffusion_model, keep_gpu_blocks=1)
mp_g.cached_patcher_init = None
state_g = mp_g._orbit_streamer_state
state_g["evict_on_unload"] = False
res_g = state_g["residency"]
mm.load_models_gpu([mp_g])
prev_mem_g = mp_g.model.model_loaded_weight_memory
assert prev_mem_g > 0
arm_zero_kb[0] = True
try:
    mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
    raise AssertionError("Expected KeyboardInterrupt zeroing model_loaded_weight_memory")
except KeyboardInterrupt as exc:
    assert "zero mem interrupted" in str(exc)
assert mp_g.model.model_loaded_weight_memory == prev_mem_g
assert len(mm.current_loaded_models) == 1 and mm.current_loaded_models[0].model is mp_g
assert any(r() is mp_g for r in state_g.get("loaded_owner_refs", ()))
assert state_g["offload_failed"] is True
assert res_g.phase == "offload_failed"

mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []
assert state_g["offload_failed"] is False
assert res_g.phase == "unloaded"
with res_g.lease():
    pass

# Scenario H (R18 P1 #1): KeyboardInterrupt on begin_evict() return event inside mm.free_memory() cancels cleanly
mm.load_models_gpu([mp_g])
assert len(mm.current_loaded_models) == 1
assert res_g.phase == "resident_streamed"
assert state_g["offload_failed"] is False
fired_beg_ev_ret = [False]
def _trace_beg_ev_ret(frame, event, arg):
    if frame.f_code.co_name == "begin_evict" and event == "return" and not fired_beg_ev_ret[0]:
        fired_beg_ev_ret[0] = True
        raise KeyboardInterrupt("trace return after begin_evict")
    return _trace_beg_ev_ret
sys.settrace(_trace_beg_ev_ret)
try:
    try:
        mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
        raise AssertionError("Expected KeyboardInterrupt on begin_evict return event")
    except KeyboardInterrupt as exc:
        assert "trace return after begin_evict" in str(exc)
finally:
    sys.settrace(None)
assert fired_beg_ev_ret == [True]
assert res_g._evicting is False
assert res_g.phase == "resident_streamed"
assert state_g["offload_failed"] is False
with res_g.lease():
    pass
mm.free_memory(1 << 40, torch.device("cpu"), keep_loaded=[])
assert mm.current_loaded_models == []
assert res_g.phase == "unloaded"
print("FAILED_OFFLOAD_AND_RESTORE_RETRY_PASS")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script, str(comfy_root), str(PLUGIN_ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "FAILED_OFFLOAD_AND_RESTORE_RETRY_PASS" in proc.stdout
