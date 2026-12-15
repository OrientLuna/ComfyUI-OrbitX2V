"""Contract tests for DynamicVRAM detection, SVDQuantBypassLinear VBAR state, and ComfyUI ops."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("ComfyUI_OrbitX2V_contract_nodes", PLUGIN_ROOT / "nodes.py")
assert _SPEC is not None and _SPEC.loader is not None
nodes_mod = importlib.util.module_from_spec(_SPEC)
sys.modules["ComfyUI_OrbitX2V_contract_nodes"] = nodes_mod
_SPEC.loader.exec_module(nodes_mod)

from orbit_x2v.dense.loader import SVDQuantBypassLinear  # noqa: E402


def test_dynamic_vram_detection_matrix(monkeypatch):
    monkeypatch.delitem(sys.modules, "comfy.memory_management", raising=False)
    monkeypatch.delitem(sys.modules, "comfy_aimdo.control", raising=False)
    monkeypatch.delitem(sys.modules, "comfy.model_management", raising=False)

    assert nodes_mod._detect_comfy_aimdo_active() is False

    # comfy_aimdo.control loaded with lib=None must not enable DynamicVRAM.
    monkeypatch.setitem(sys.modules, "comfy_aimdo.control", types.SimpleNamespace(lib=None))
    assert nodes_mod._detect_comfy_aimdo_active() is False

    # Legacy fallback when comfy.memory_management is absent and control.lib is initialized.
    monkeypatch.setitem(sys.modules, "comfy_aimdo.control", types.SimpleNamespace(lib=object()))
    assert nodes_mod._detect_comfy_aimdo_active() is True

    # comfy.memory_management.aimdo_enabled=False overrides control.lib presence.
    mem_mod = types.SimpleNamespace(aimdo_enabled=False)
    monkeypatch.setitem(sys.modules, "comfy.memory_management", mem_mod)
    assert nodes_mod._detect_comfy_aimdo_active() is False

    mem_mod.aimdo_enabled = True
    assert nodes_mod._detect_comfy_aimdo_active() is True

    # Per-model patcher.is_dynamic() overrides global aimdo_enabled in both directions.
    assert nodes_mod._detect_comfy_aimdo_active(types.SimpleNamespace(is_dynamic=lambda: False)) is False
    mem_mod.aimdo_enabled = False
    assert nodes_mod._detect_comfy_aimdo_active(types.SimpleNamespace(is_dynamic=lambda: True)) is True


def test_svdquant_vbar_attribute_lifecycle_and_lora_math():
    torch.manual_seed(7)
    base = nn.Linear(8, 6, bias=False)
    base._v = slot = object()
    wrapped = SVDQuantBypassLinear(base)

    assert wrapped._v is slot
    assert not hasattr(wrapped, "_prefetch")

    # Setting on base after wrapping is immediately visible on wrapper, and vice versa.
    base._v_signature = sig = object()
    assert wrapped._v_signature is sig
    wrapped._prefetch = pf = object()
    assert base._prefetch is pf
    del base._prefetch
    assert not hasattr(wrapped, "_prefetch")

    # Exact LoRA numeric match (accounting for bfloat16 bypass storage) + clean unload restoration.
    x = torch.randn(3, 8)
    a = torch.randn(2, 8, dtype=torch.bfloat16)
    b = torch.randn(6, 2, dtype=torch.bfloat16)
    with torch.no_grad():
        ref_base = F.linear(x, base.weight)
        ref_lora = ref_base + 0.75 * F.linear(F.linear(x.to(torch.bfloat16), a), b).to(torch.float32)
        wrapped.add_lora_adapter(a, b, strength=0.75)
        out_lora = wrapped(x)
        assert torch.allclose(out_lora, ref_lora, atol=5e-2, rtol=2e-2)
        wrapped.clear_lora_adapters()
        out_restored = wrapped(x)
        assert torch.allclose(out_restored, ref_base, atol=1e-5, rtol=1e-5)


def test_comfy_ops_cast_bias_weight_and_controlled_vbar(monkeypatch):
    ops = pytest.importorskip("comfy.ops")
    if not hasattr(ops, "cast_bias_weight"):
        pytest.skip("ComfyUI predates cast_bias_weight")

    base = ops.manual_cast.Linear(4, 4, bias=False)
    wrapped = SVDQuantBypassLinear(base)

    # 1. Real CPU cast_bias_weight path
    w, b = ops.cast_bias_weight(wrapped, torch.zeros(1, 4))
    assert w.shape == (4, 4) and b is None

    # 2. Controlled VBAR branch when device != weight.device
    if not hasattr(ops, "cast_modules_with_vbar") or not hasattr(ops, "resolve_cast_module_with_vbar"):
        pytest.skip("ComfyUI predates VBAR helpers")

    import comfy.model_management as mm

    base._v = object()
    base._v_signature = 1
    base._v_weight = torch.eye(4)
    base._v_bias = None

    calls = {"cast": 0, "resolve": 0, "clear": 0, "cleanup": 0}
    base.weight_lowvram_function = types.SimpleNamespace(
        clear_prepared=lambda: calls.__setitem__("clear", calls["clear"] + 1)
    )

    def fake_cast(modules, dtype, device, off_dtype, non_blocking, return_faulted=False):
        calls["cast"] += 1
        for m in modules:
            m._prefetch = {"signature": None}
        return ([], True) if return_faulted else None

    def fake_resolve(m, dtype, device, off_dtype, compute_dtype, want_requant):
        calls["resolve"] += 1
        return m._v_weight, m._v_bias

    orig_cleanup = mm.cleanup_cast_module

    def spy_cleanup(m):
        calls["cleanup"] += 1
        return orig_cleanup(m)

    monkeypatch.setattr(ops, "cast_modules_with_vbar", fake_cast)
    monkeypatch.setattr(ops, "resolve_cast_module_with_vbar", fake_resolve)
    monkeypatch.setattr(mm, "sync_stream", lambda dev, st: None)
    monkeypatch.setattr(mm, "cleanup_cast_module", spy_cleanup)
    monkeypatch.setattr(mm, "is_device_cpu", lambda dev: False)

    fake_input = types.SimpleNamespace(device=torch.device("meta"), dtype=torch.float32)
    out_w, out_b, offload_state = ops.cast_bias_weight(wrapped, fake_input, offloadable=True)
    assert torch.equal(out_w, base._v_weight) and out_b is None
    assert len(offload_state) == 3
    assert calls == {"cast": 1, "resolve": 1, "clear": 1, "cleanup": 0}
    assert not hasattr(base, "_prefetch") and not hasattr(wrapped, "_prefetch")

    # 3. Exception during resolve cleans up temporary _prefetch via cleanup_cast_module
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ops, "resolve_cast_module_with_vbar", boom)
    with pytest.raises(RuntimeError, match="boom"):
        ops.cast_bias_weight(wrapped, fake_input)
    assert calls["cleanup"] == 1
    assert not hasattr(base, "_prefetch") and not hasattr(wrapped, "_prefetch")
