"""Unit tests for v0.9 sparse attention exposure in ComfyUI-OrbitX2V."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

PLUGIN_DIR = Path(__file__).resolve().parent.parent
COMFY_DIR = PLUGIN_DIR.parent / "ComfyUI"


def _load_nodes_module():
    for p in (str(PLUGIN_DIR), str(COMFY_DIR)):
        if p not in sys.path and Path(p).is_dir():
            sys.path.insert(0, p)
    name = "orbitx2v_nodes_v09_sparse_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / "nodes.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_resolve_fast_attention_config_modes():
    mod = _load_nodes_module()
    assert mod._resolve_fast_attention_config("none", False) is None
    assert mod._resolve_fast_attention_config("none", True) == {"backend": "sage_fp8"}
    assert mod._resolve_fast_attention_config("sol_attn", False) == {
        "backend": "sol_attn",
        "sol_tau": 1.0,
        "dense_blocks": (0, 1),
        "key_order_from": None,
    }
    assert mod._resolve_fast_attention_config("sol_attn_fast", True) == {
        "backend": "sol_attn",
        "sol_tau": 1.5,
        "dense_blocks": (0, 1),
        "key_order_from": None,
    }
    assert mod._resolve_fast_attention_config("sla", False) == {
        "backend": "sla",
        "sla_topk_ratio": 0.25,
        "dense_blocks": (0, 1),
        "key_order_from": None,
    }
    with pytest.raises(ValueError, match="Unsupported sparse_attention"):
        mod._resolve_fast_attention_config("vsa2", False)
    with pytest.raises(ValueError, match="Unsupported sparse_attention"):
        mod._resolve_fast_attention_config("bogus", False)


def test_load_dit_input_types_keeps_backward_compat():
    mod = _load_nodes_module()
    opt = mod.OrbitX2VLoadDiT.INPUT_TYPES()["optional"]
    assert "sage_fp8_attention" in opt
    assert opt["sage_fp8_attention"][1]["default"] is False
    assert "sparse_attention" in opt
    choices, meta = opt["sparse_attention"]
    assert choices == ["none", "sol_attn", "sol_attn_fast", "sla"]
    assert meta["default"] == "none"

    fasth3_req = mod.OrbitX2VApplyFastH3Preset.INPUT_TYPES()["required"]
    assert fasth3_req["attention_backend"][0] == ["auto", "dense", "vsa", "vsa2"]
    assert fasth3_req["attention_backend"][1]["default"] == "auto"


def test_apply_h3_exec_opts_installs_sparse_attention(monkeypatch):
    mod = _load_nodes_module()
    calls: list[dict] = []

    class _FakeHandle:
        static_fallback = "none"

    def _fake_install(patcher, **kwargs):
        calls.append({"patcher": patcher, **kwargs})
        return _FakeHandle()

    import orbit_x2v.dense.fast_attention as fa_mod

    monkeypatch.setattr(fa_mod, "install_dense_fast_attention", _fake_install)
    patcher = types.SimpleNamespace(model_options={})
    mod._apply_h3_exec_options(
        patcher,
        {
            "mlp_chunk_size": 0,
            "fast_attn_cfg": {"backend": "sol_attn", "sol_tau": 1.0, "dense_blocks": (0, 1), "key_order_from": None},
        },
    )
    assert len(calls) == 1
    assert calls[0]["backend"] == "sol_attn"
    assert calls[0]["sol_tau"] == 1.0
    assert calls[0]["key_order_from"] is None
    assert hasattr(patcher, "_orbit_sage_handle")


def test_apply_fasth3_preset_accepts_vsa2(monkeypatch):
    mod = _load_nodes_module()
    import orbit_x2v.kernels_vsa as kvsa

    class _FakeDM:
        _orbit_ckpt_path = "fasth3_omni.safetensors"
        _orbit_ckpt_metadata = {}

        def state_dict(self):
            return {"blocks.0.attn.to_gate_compress.weight": None}

    class _FakeSampling:
        def sigma(self, ts):
            return ts

    class _FakeModel:
        def __init__(self):
            self.model = types.SimpleNamespace(diffusion_model=_FakeDM())

        def get_model_object(self, name):
            assert name == "model_sampling"
            return _FakeSampling()

    node = mod.OrbitX2VApplyFastH3Preset()

    monkeypatch.setattr(kvsa, "is_vsa2_attn_available", lambda: True)
    _, _, _, guidance, info_raw = node.apply_fasth3(_FakeModel(), variant="omni_8step", attention_backend="vsa2")
    info = json.loads(info_raw)
    assert guidance == 1.0
    assert info["attention_backend"] == "vsa2"
    assert info["has_vsa_gates"] is True
    assert any("experimental" in w for w in info["warnings"])

    monkeypatch.setattr(kvsa, "is_vsa2_attn_available", lambda: False)
    _, _, _, guidance_fb, info_fb_raw = node.apply_fasth3(_FakeModel(), variant="omni_8step", attention_backend="vsa2")
    info_fb = json.loads(info_fb_raw)
    assert guidance_fb == 1.0
    assert info_fb["attention_backend"] == "dense"
    assert info_fb["has_vsa_gates"] is True
    assert any("unavailable" in w for w in info_fb["warnings"])
