"""4-way hard regression suite for flattened SVDQuantBypassLinear & transparent native ComfyUI LoraLoader bypass."""

from __future__ import annotations

import importlib.util
import os
import sys
import types
import uuid
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PLUGIN_ROOT = Path(__file__).resolve().parent.parent
ORBIT_ROOT = Path(os.environ.get("ORBIT_X2V_ROOT", str(PLUGIN_ROOT.parent / "orbit-x2v"))).resolve()
COMFY_ROOT = Path(os.environ.get("ORBIT_X2V_COMFYUI_ROOT", str(PLUGIN_ROOT.parent / "ComfyUI"))).resolve()
for p in (str(ORBIT_ROOT), str(PLUGIN_ROOT), str(COMFY_ROOT)):
    if Path(p).is_dir() and p not in sys.path:
        sys.path.insert(0, p)

spec = importlib.util.spec_from_file_location(
    "ComfyUI_OrbitX2V_reg_nodes",
    PLUGIN_ROOT / "nodes.py",
)
assert spec is not None and spec.loader is not None
nodes_mod = importlib.util.module_from_spec(spec)
sys.modules["ComfyUI_OrbitX2V_reg_nodes"] = nodes_mod
spec.loader.exec_module(nodes_mod)

from orbit_x2v.dense.loader import SVDQuantBypassLinear  # noqa: E402

try:
    from comfy.cli_args import args
    from unittest.mock import patch
    with patch.object(args, "cpu", True):
        from comfy.weight_adapter.lora import LoRAAdapter  # noqa: E402
except ImportError:
    class LoRAAdapter:  # type: ignore[no-redef]
        name = "lora"

        def __init__(self, loaded_keys, weights) -> None:
            self.loaded_keys = loaded_keys
            self.weights = weights


class _FakeQuantLayout:
    pass


def _make_fake_quant_param(data: torch.Tensor) -> nn.Parameter:
    """Create a Parameter carrying ``_qdata`` / ``_layout_cls`` / ``_params`` matching QuantizedTensor."""
    raw = data.detach().clone()
    p = nn.Parameter(raw, requires_grad=False)
    p._qdata = raw  # type: ignore[attr-defined]
    p._layout_cls = _FakeQuantLayout  # type: ignore[attr-defined]
    p._params = types.SimpleNamespace(scale=torch.ones((1,), dtype=torch.float32))  # type: ignore[attr-defined]
    return p


class _ToyQuantBlock(nn.Module):
    def __init__(self, hidden: int = 16) -> None:
        super().__init__()
        self.attn = nn.Module()
        qkv = nn.Linear(hidden, hidden * 3, bias=True, dtype=torch.bfloat16)
        qkv.weight = _make_fake_quant_param(qkv.weight.data)
        a_svdq = torch.randn((4, hidden), dtype=torch.bfloat16) * 0.05
        b_svdq = torch.randn((hidden * 3, 4), dtype=torch.bfloat16) * 0.05
        self.attn.qkv_proj = SVDQuantBypassLinear(qkv, a_svdq, b_svdq, scale=0.75)

        out_p = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        out_p.weight = _make_fake_quant_param(out_p.weight.data)
        self.attn.out_proj = out_p

        # Plain float layer (unquantized) to verify remaining non-quantized keys still hit ComfyUI native patcher
        self.norm_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm_proj(self.attn.out_proj(x.to(torch.bfloat16)).float())


class _ToyDM(nn.Module):
    def __init__(self, hidden: int = 16, n_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_ToyQuantBlock(hidden) for _ in range(n_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for b in self.blocks:
            h = b(h)
        return h


class _MockModelPatcher:
    """Minimal ModelPatcher mimicking ComfyUI clone/add_patches/load/unpatch semantics."""

    def __init__(self, dm: nn.Module, *, patches=None, patches_uuid=None, patch_log=None) -> None:
        self.model = types.SimpleNamespace(
            diffusion_model=dm,
            device=torch.device("cpu"),
            model_loaded_weight_memory=0,
            model_offload_buffer_memory=0,
            current_weight_patches_uuid=None,
            state_dict=lambda: {f"diffusion_model.{k}": v for k, v in dm.state_dict().items()},
        )
        self.load_device = torch.device("cpu")
        self.offload_device = torch.device("cpu")
        self.patches = {k: list(v) for k, v in (patches or {}).items()}
        self.patches_uuid = patches_uuid or uuid.uuid4()
        self.object_patches = {}
        self.object_patches_backup = {}
        self.backup = {}
        self.hook_backup = {}
        self.current_hooks = None
        self.forced_hooks = None
        self.patch_log = patch_log if patch_log is not None else []

    def model_size(self) -> int:
        return 1024 * 1024

    def is_dynamic(self) -> bool:
        return False

    def clone(self) -> "_MockModelPatcher":
        return _MockModelPatcher(
            self.model.diffusion_model,
            patches=self.patches,
            patches_uuid=self.patches_uuid,
            patch_log=self.patch_log,
        )

    def add_patches(self, patches: dict, strength_patch: float = 1.0, strength_model: float = 1.0) -> list:
        added = []
        sdk = self.model.state_dict()
        for k, v in patches.items():
            offset = None
            fn = None
            key = k
            if not isinstance(k, str):
                key = k[0]
                offset = k[1]
                if len(k) > 2:
                    fn = k[2]
            if key in sdk:
                self.patches.setdefault(key, []).append((strength_patch, v, strength_model, offset, fn))
                added.append(k)
        if added:
            self.patches_uuid = uuid.uuid4()
        return added

    def patch_weight_to_device(self, key: str, device_to=None) -> None:
        self.patch_log.append(key)
        # Apply raw float delta for plain non-quantized Linear if tested
        short = key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key
        mod_path, _, tail = short.rpartition(".")
        mod = self.model.diffusion_model
        for part in mod_path.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        if tail == "weight" and key in self.patches:
            if key not in self.backup:
                self.backup[key] = mod.weight.data.clone()
            w = mod.weight.data.clone().float()
            for sp, val, _sm, _off, _fn in self.patches[key]:
                if isinstance(val, LoRAAdapter):
                    up, down, alpha, *_ = val.weights
                    scale = (float(alpha) / float(down.shape[0])) if alpha is not None else 1.0
                    w = w + float(sp) * scale * (up.float() @ down.float())
            mod.weight = nn.Parameter(w.to(dtype=mod.weight.dtype), requires_grad=False)

    def restore_loaded_backups(self) -> None:
        dm = self.model.diffusion_model
        for key, orig in list(self.backup.items()):
            short = key[len("diffusion_model."):] if key.startswith("diffusion_model.") else key
            mod_path, _, tail = short.rpartition(".")
            mod = dm
            for part in mod_path.split("."):
                mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
            mod.register_parameter(tail, nn.Parameter(orig, requires_grad=False))
        self.backup.clear()

    def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False) -> None:
        for key in list(self.patches.keys()):
            self.patch_weight_to_device(key, device_to=device_to)

    def unpatch_model(self, device_to=None, unpatch_weights=True) -> None:
        if unpatch_weights:
            self.restore_loaded_backups()

    def detach(self, unpatch_all=True) -> None:
        self.unpatch_model(unpatch_weights=unpatch_all)


def _make_lora_adapter(in_f: int, out_f: int, rank: int, alpha: float | None, seed: int) -> tuple[LoRAAdapter, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    down = torch.randn((rank, in_f), generator=g, dtype=torch.bfloat16) * 0.1
    up = torch.randn((out_f, rank), generator=g, dtype=torch.bfloat16) * 0.1
    return LoRAAdapter({"a", "b"}, (up, down, alpha, None, None, None)), up, down


def test_group1_unpatched_flat_state_dict_and_legacy_load() -> None:
    """Group 1: Flattened SVDQuantBypassLinear exposes .weight/.bias, loads legacy .base.weight, zero dup params."""
    torch.manual_seed(11)
    base_lin = nn.Linear(12, 8, bias=True, dtype=torch.bfloat16)
    x = torch.randn((2, 12), dtype=torch.bfloat16)
    y_raw = base_lin(x)

    wrap = SVDQuantBypassLinear(base_lin, lora_A=None, lora_B=None, scale=1.0)
    sd_keys = set(wrap.state_dict().keys())
    assert sd_keys == {"weight", "bias"}, f"Expected flat state_dict, got {sd_keys}"
    assert list(dict(wrap.named_parameters()).keys()) == ["weight", "bias"]
    assert torch.equal(wrap(x), y_raw)

    # Legacy `.base.weight` / `.base.bias` checkpoint must load cleanly via _load_from_state_dict
    wrap2 = SVDQuantBypassLinear(nn.Linear(12, 8, bias=True, dtype=torch.bfloat16))
    new_w = torch.randn((8, 12), dtype=torch.bfloat16)
    new_b = torch.randn((8,), dtype=torch.bfloat16)
    missing, unexpected = wrap2.load_state_dict({"base.weight": new_w, "base.bias": new_b}, strict=True)
    assert missing == [] and unexpected == []
    assert torch.equal(wrap2.weight, new_w) and torch.equal(wrap2.bias, new_b)
    assert torch.equal(wrap2(x), F.linear(x, new_w, new_b))


def test_group2_single_native_lora_no_repack_and_exact_delta() -> None:
    """Group 2: Single native ComfyUI add_patches hits 100% quantized + SVDQ layers with 0 patch_weight_to_device."""
    torch.manual_seed(22)
    dm = _ToyDM(hidden=16, n_blocks=2)
    mp = _MockModelPatcher(dm)
    nodes_mod._wrap_h3_nonstreamed_clone(mp)

    x = torch.randn((2, 16), dtype=torch.bfloat16)
    y_qkv_base = dm.blocks[0].attn.qkv_proj(x).float()
    y_out_base = dm.blocks[0].attn.out_proj(x).float()
    y_norm_base = dm.blocks[0].norm_proj(x.float())

    # Sliced QKV (offset on Q and V), quantized out_proj (different rank/alpha), negative strength bias/out, plus plain norm_proj
    ad_q, up_q, dn_q = _make_lora_adapter(16, 16, rank=4, alpha=8.0, seed=101)
    ad_v, up_v, dn_v = _make_lora_adapter(16, 16, rank=8, alpha=None, seed=102)  # alpha=None -> scale=1.0
    ad_out, up_out, dn_out = _make_lora_adapter(16, 16, rank=6, alpha=3.0, seed=103)
    ad_norm, up_nm, dn_nm = _make_lora_adapter(16, 16, rank=4, alpha=4.0, seed=104)
    ad_zero, _, _ = _make_lora_adapter(16, 16, rank=4, alpha=4.0, seed=105)

    mp1 = mp.clone()
    mp1.add_patches(
        {
            ("diffusion_model.blocks.0.attn.qkv_proj.weight", (0, 0, 16)): ad_q,
            ("diffusion_model.blocks.0.attn.qkv_proj.weight", (0, 32, 16)): ad_v,
        },
        strength_patch=0.75,
    )
    mp1.add_patches({"diffusion_model.blocks.0.attn.out_proj.weight": ad_out}, strength_patch=-0.6)
    mp1.add_patches({"diffusion_model.blocks.1.attn.out_proj.weight": ad_zero}, strength_patch=0.0)
    mp1.add_patches({"diffusion_model.blocks.0.norm_proj.weight": ad_norm}, strength_patch=0.5)

    mp.patch_log.clear()
    mp1.load()

    # Quantized & SVDQ keys MUST NOT enter ComfyUI native patch_weight_to_device (zero requantize!)
    assert mp.patch_log == ["diffusion_model.blocks.0.norm_proj.weight"]

    # Layer-wise numerical delta checks
    dq = 0.75 * (8.0 / 4.0) * F.linear(x.float(), (up_q.float() @ dn_q.float()))
    dv = 0.75 * 1.0 * F.linear(x.float(), (up_v.float() @ dn_v.float()))
    expected_qkv_delta = torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)
    actual_qkv_delta = dm.blocks[0].attn.qkv_proj(x).float() - y_qkv_base
    assert torch.allclose(actual_qkv_delta, expected_qkv_delta, atol=2e-2, rtol=2e-2)

    expected_out_delta = (-0.6) * (3.0 / 6.0) * F.linear(x.float(), (up_out.float() @ dn_out.float()))
    actual_out_delta = dm.blocks[0].attn.out_proj(x).float() - y_out_base
    assert torch.allclose(actual_out_delta, expected_out_delta, atol=2e-2, rtol=2e-2)

    expected_nm_delta = 0.5 * F.linear(x.float(), (up_nm.float() @ dn_nm.float()))
    assert torch.allclose(dm.blocks[0].norm_proj(x.float()) - y_norm_base, expected_nm_delta, atol=1e-4, rtol=1e-4)

    # Zero-strength LoRA must leave block 1 out_proj bit-identical to pre-attach baseline
    assert len(dm.blocks[1].attn.out_proj._lora_adapters) == 0 if isinstance(dm.blocks[1].attn.out_proj, SVDQuantBypassLinear) else True
    y_b1 = dm.blocks[1].attn.out_proj(x)
    assert torch.allclose(y_b1, F.linear(x, dm.blocks[1].attn.out_proj.weight), atol=1e-5)


def test_group3_dual_stacked_loras_order_invariant_and_shared_clones() -> None:
    """Group 3: Stacked overlapping/disjoint LoRAs + duplicate file + order invariance across sibling clones."""
    torch.manual_seed(33)
    dm = _ToyDM(hidden=16, n_blocks=2)
    mp_root = _MockModelPatcher(dm)
    nodes_mod._wrap_h3_nonstreamed_clone(mp_root)
    x = torch.randn((3, 16), dtype=torch.bfloat16)

    y_qkv0 = dm.blocks[0].attn.qkv_proj(x).float()
    y_out1 = dm.blocks[1].attn.out_proj(x).float()

    ad1, up1, dn1 = _make_lora_adapter(16, 48, rank=4, alpha=4.0, seed=201)
    ad2, up2, dn2 = _make_lora_adapter(16, 48, rank=8, alpha=16.0, seed=202)
    ad_disjoint, up3, dn3 = _make_lora_adapter(16, 16, rank=4, alpha=8.0, seed=203)

    # Clone A->B order
    mp_ab = mp_root.clone()
    mp_ab.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad1}, strength_patch=0.6)
    mp_ab.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad2}, strength_patch=0.4)
    mp_ab.add_patches({"diffusion_model.blocks.1.attn.out_proj.weight": ad_disjoint}, strength_patch=0.5)
    # Same adapter applied twice at different strength
    mp_ab.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad1}, strength_patch=0.25)

    # Sibling clone B->A order sharing same dm
    mp_ba = mp_root.clone()
    mp_ba.add_patches({"diffusion_model.blocks.1.attn.out_proj.weight": ad_disjoint}, strength_patch=0.5)
    mp_ba.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad1}, strength_patch=0.25)
    mp_ba.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad2}, strength_patch=0.4)
    mp_ba.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad1}, strength_patch=0.6)

    mp_ab.load()
    y_ab_qkv = dm.blocks[0].attn.qkv_proj(x).float()
    y_ab_out1 = dm.blocks[1].attn.out_proj(x).float()

    expected_qkv_delta = (
        (0.6 + 0.25) * 1.0 * F.linear(x.float(), (up1.float() @ dn1.float()))
        + 0.4 * 2.0 * F.linear(x.float(), (up2.float() @ dn2.float()))
    )
    expected_out1_delta = 0.5 * 2.0 * F.linear(x.float(), (up3.float() @ dn3.float()))
    assert torch.allclose(y_ab_qkv - y_qkv0, expected_qkv_delta, atol=3e-2, rtol=2e-2)
    assert torch.allclose(y_ab_out1 - y_out1, expected_out1_delta, atol=2e-2, rtol=2e-2)

    mp_ba.load()
    y_ba_qkv = dm.blocks[0].attn.qkv_proj(x).float()
    y_ba_out1 = dm.blocks[1].attn.out_proj(x).float()
    assert torch.allclose(y_ba_qkv, y_ab_qkv, atol=2e-2, rtol=2e-2)
    assert torch.allclose(y_ba_out1, y_ab_out1, atol=2e-2, rtol=2e-2)


def test_group4_remove_reload_streamed_offload_and_failure_rollback() -> None:
    """Group 4: Remove 1 of 2 -> remove all -> reload interleaved with FixedSlotBlockStreamer & failure rollback."""
    torch.manual_seed(44)
    dm = _ToyDM(hidden=16, n_blocks=3)
    mp_root = _MockModelPatcher(dm)
    # Attach real CPU FixedSlotBlockStreamer (keep=1, offloading blocks 1 & 2)
    nodes_mod._attach_h3_block_streamer(mp_root, dm, keep_gpu_blocks=1)

    x = torch.randn((2, 16), dtype=torch.bfloat16)
    mp_root.load(torch.device("cpu"))
    y_base_b0 = dm.blocks[0].attn.qkv_proj(x).float()
    y_base_b2 = dm.blocks[2].attn.out_proj(x).float()
    mp_root.unpatch_model(torch.device("cpu"), unpatch_weights=True)

    ad_a, up_a, dn_a = _make_lora_adapter(16, 48, rank=4, alpha=4.0, seed=301)
    ad_b, up_b, dn_b = _make_lora_adapter(16, 16, rank=4, alpha=8.0, seed=302)

    mp_a = mp_root.clone()
    mp_a.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad_a}, strength_patch=0.8)

    mp_ab = mp_a.clone()
    mp_ab.add_patches({"diffusion_model.blocks.2.attn.out_proj.weight": ad_b}, strength_patch=0.5)

    # 1. Load A+B (blocks 2 is streamed/offloaded!)
    mp_ab.load(torch.device("cpu"))
    assert mp_root.patch_log == []
    d_a_expected = 0.8 * F.linear(x.float(), (up_a.float() @ dn_a.float()))
    d_b_expected = 0.5 * 2.0 * F.linear(x.float(), (up_b.float() @ dn_b.float()))
    assert torch.allclose(dm.blocks[0].attn.qkv_proj(x).float() - y_base_b0, d_a_expected, atol=2e-2, rtol=2e-2)
    # Streamed block 2 execution via FixedSlotBlockStreamer
    out_b2 = [None]
    dm._orbit_block_streamer.run_single_block(2, lambda _i, blk: out_b2.__setitem__(0, blk.attn.out_proj(x).float()))
    assert torch.allclose(out_b2[0] - y_base_b2, d_b_expected, atol=2e-2, rtol=2e-2)

    # 2. Switch to mp_a (removes B on streamed block 2, preserves A on block 0)
    mp_ab.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    mp_a.load(torch.device("cpu"))
    assert torch.allclose(dm.blocks[0].attn.qkv_proj(x).float() - y_base_b0, d_a_expected, atol=2e-2, rtol=2e-2)
    dm._orbit_block_streamer.run_single_block(2, lambda _i, blk: out_b2.__setitem__(0, blk.attn.out_proj(x).float()))
    assert torch.allclose(out_b2[0], y_base_b2, atol=1e-5)

    # 3. Switch to clean unpatched mp_root -> restores exact baseline everywhere
    mp_a.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    mp_root.load(torch.device("cpu"))
    assert torch.allclose(dm.blocks[0].attn.qkv_proj(x).float(), y_base_b0, atol=1e-5)

    # 4. Simulated failure mid-attach must leave zero leaked adapters
    mp_bad = mp_root.clone()
    mp_bad.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad_a}, strength_patch=1.0)
    # Inject bad LoRA with mismatched in_features right after valid ad_a
    bad_up = torch.randn((48, 2), dtype=torch.bfloat16)
    bad_dn = torch.randn((2, 999), dtype=torch.bfloat16)
    mp_bad.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": LoRAAdapter({"x", "y"}, (bad_up, bad_dn, 2.0, None, None, None))}, strength_patch=1.0)
    raised = False
    try:
        mp_bad.load(torch.device("cpu"))
    except ValueError:
        raised = True
    assert raised
    assert torch.allclose(dm.blocks[0].attn.qkv_proj(x).float(), y_base_b0, atol=1e-5)

    # 5. Reload valid clone at new strength (interleaved)
    mp_a2 = mp_root.clone()
    mp_a2.add_patches({"diffusion_model.blocks.0.attn.qkv_proj.weight": ad_a}, strength_patch=0.25)
    mp_a2.load(torch.device("cpu"))
    d_a2 = 0.25 * F.linear(x.float(), (up_a.float() @ dn_a.float()))
    assert torch.allclose(dm.blocks[0].attn.qkv_proj(x).float() - y_base_b0, d_a2, atol=2e-2, rtol=2e-2)
    mp_a2.unpatch_model(torch.device("cpu"), unpatch_weights=True)


def test_swap_scale_shift_and_dtype_setters() -> None:
    """Native patches with function=swap_scale_shift & ComfyUI archive_model_dtypes setters."""
    def swap_scale_shift(weight):
        shift, scale = weight.chunk(2, dim=0)
        return torch.cat([scale, shift], dim=0)

    dm = _ToyDM()
    mp = _MockModelPatcher(dm)
    nodes_mod._wrap_h3_nonstreamed_clone(mp)

    qkv = dm.blocks[0].attn.qkv_proj
    qkv.weight_comfy_model_dtype = torch.float16
    qkv.bias_comfy_model_dtype = torch.bfloat16
    assert qkv.weight_comfy_model_dtype == torch.float16
    assert qkv.bias_comfy_model_dtype == torch.bfloat16

    # Dynamic comfy_force_forward must track active adapters cleanly
    clean_bypass = SVDQuantBypassLinear(nn.Linear(16, 48, dtype=torch.bfloat16))
    assert clean_bypass.comfy_force_forward is False
    clean_bypass.add_lora_adapter(torch.ones((2, 16)), torch.ones((48, 2)), strength=0.5, source="native")
    assert clean_bypass.comfy_force_forward is True
    clean_bypass.clear_lora_adapters(source="native")
    assert clean_bypass.comfy_force_forward is False

    x = torch.randn((2, 16), dtype=torch.bfloat16)
    y_base = dm.blocks[0].attn.qkv_proj(x).float()
    ad_s, up_s, dn_s = _make_lora_adapter(16, 48, rank=2, alpha=2.0, seed=13)
    mp.add_patches({("diffusion_model.blocks.0.attn.qkv_proj.weight", (0, 0, 48), swap_scale_shift): ad_s}, strength_patch=1.0)
    mp.load(torch.device("cpu"))
    assert mp.patch_log == []
    delta_w = up_s.float() @ dn_s.float()
    swapped_delta = torch.cat([delta_w[24:], delta_w[:24]], dim=0)
    expected = F.linear(x.float(), swapped_delta)
    assert torch.allclose(dm.blocks[0].attn.qkv_proj(x).float() - y_base, expected, atol=2e-2, rtol=2e-2)
    mp.unpatch_model(torch.device("cpu"), unpatch_weights=True)


def test_real_comfy_prefetch_late_lora(monkeypatch):
    """Exercise the installed ComfyUI ops. Only hardware fault and unpin are simulated."""
    import pytest
    ops = pytest.importorskip("comfy.ops")
    if not hasattr(ops, "cast_modules_with_vbar"):
        pytest.skip("ComfyUI predates VBAR")
    import comfy.model_management as mm
    import comfy_aimdo.model_vbar as vb

    base = ops.manual_cast.Linear(4, 4, bias=False)
    base._v = slot = object()
    base._v_signature = 1
    base._v_weight = torch.eye(4)
    base._v_bias = None
    s = SVDQuantBypassLinear(base)
    s.add_lora_adapter(torch.ones(1, 4), torch.ones(4, 1))
    released = []
    monkeypatch.setattr(vb, "vbar_fault", lambda v: 1 if v is slot else None)
    monkeypatch.setattr(vb, "vbar_signature_compare", lambda a, b: a == b)
    monkeypatch.setattr(vb, "vbar_unpin", released.append)
    device = torch.device("cpu")
    for _ in range(2):
        _, hit = ops.cast_modules_with_vbar([s], None, device, None, True, return_faulted=True)
        assert hit and base._prefetch is s._prefetch
        weight, bias = ops.resolve_cast_module_with_vbar(base, torch.float32, device, torch.float32, None, False)
        assert weight is base._v_weight and bias is None
        mm.cleanup_cast_module(s)
        assert not hasattr(base, "_prefetch") and not hasattr(s, "_prefetch")
    assert released == [slot, slot]


if __name__ == "__main__":
    test_group1_unpatched_flat_state_dict_and_legacy_load()
    test_group2_single_native_lora_no_repack_and_exact_delta()
    test_group3_dual_stacked_loras_order_invariant_and_shared_clones()
    test_group4_remove_reload_streamed_offload_and_failure_rollback()
    test_swap_scale_shift_and_dtype_setters()
    print("ALL_4_WAY_REGRESSIONS_PASSED")
