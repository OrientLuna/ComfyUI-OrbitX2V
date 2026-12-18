"""Offline CPU tests for standalone ComfyUI-OrbitX2V node pack."""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

# Load package via directory package name cleanly regardless of cwd
import importlib

pkg = importlib.import_module("ComfyUI-OrbitX2V") if "ComfyUI-OrbitX2V" in sys.modules else None
if pkg is None:
    # Standard import when PYTHONPATH points to ComfyUI-OrbitX2V parent or symlinked as ComfyUI_OrbitX2V
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "comfyui_orbitx2v_standalone",
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["comfyui_orbitx2v_standalone"] = pkg
    spec.loader.exec_module(pkg)

NODE_CLASS_MAPPINGS = pkg.NODE_CLASS_MAPPINGS
NODE_DISPLAY_NAME_MAPPINGS = pkg.NODE_DISPLAY_NAME_MAPPINGS
OrbitLingBotHandle = pkg.OrbitLingBotHandle
OrbitX2VHardwareProbe = pkg.OrbitX2VHardwareProbe
OrbitX2VLingBotLoader = pkg.OrbitX2VLingBotLoader
OrbitX2VLingBotSampler = pkg.OrbitX2VLingBotSampler
OrbitX2VLoadH3UNET = pkg.OrbitX2VLoadH3UNET
OrbitX2VMagi2Planner = pkg.OrbitX2VMagi2Planner


def test_node_mappings_and_hf_mirror_schema() -> None:
    expected = {
        "OrbitX2VLingBotLoader",
        "OrbitX2VLingBotSampler",
        "OrbitX2VLoadH3UNET",
        "OrbitX2VLoadDiT",
        "OrbitX2VLoadTextEncoder",
        "OrbitX2VApplySVDQuantLoRA",
        "OrbitX2VLoRALoader",
        "OrbitX2VApplyPiH3Adapter",
        "OrbitX2VApplyFastH3Preset",
        "OrbitX2VFastVAEDecode",
        "OrbitX2VMagi2Planner",
        "OrbitX2VHardwareProbe",
    }
    assert set(NODE_CLASS_MAPPINGS.keys()) == expected
    assert set(NODE_DISPLAY_NAME_MAPPINGS.keys()) == expected

    loader_inputs = OrbitX2VLingBotLoader.INPUT_TYPES()["required"]
    assert "hf_mirror" in loader_inputs
    assert any("hf-mirror.com" in opt for opt in loader_inputs["hf_mirror"][0])

    for name, cls in NODE_CLASS_MAPPINGS.items():
        assert cls.CATEGORY == "OrbitX2V"
        assert "required" in cls.INPUT_TYPES()
        assert hasattr(cls, cls.FUNCTION), f"{name} missing function {cls.FUNCTION}"


def test_resolve_model_root_local_skips_network(tmp_path: Path, monkeypatch) -> None:
    import pytest

    nodes_mod = sys.modules[OrbitX2VLingBotLoader.__module__]
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    res = nodes_mod._apply_hf_mirror("https://hf-mirror.com (China Mirror)")
    assert res == "https://hf-mirror.com"
    assert os.environ.get("HF_ENDPOINT") == "https://hf-mirror.com"

    local_dir = tmp_path / "local_model"
    local_dir.mkdir()
    monkeypatch.delenv("ORBIT_X2V_TRUSTED_MODEL_ROOTS", raising=False)
    monkeypatch.delenv("ORBIT_X2V_ALLOW_UNTRUSTED_CUSTOM_CODE", raising=False)
    with pytest.raises(PermissionError, match="Untrusted"):
        nodes_mod._resolve_model_root(str(local_dir), "auto (follow env)")

    monkeypatch.setenv("ORBIT_X2V_TRUSTED_MODEL_ROOTS", str(tmp_path))
    assert nodes_mod._resolve_model_root(str(local_dir), "auto (follow env)") == local_dir.resolve()


def test_magi2_planner_and_hardware_probe_cpu() -> None:
    planner = OrbitX2VMagi2Planner()
    plan_json, k_single, tier2_gb = planner.plan_capacity(
        paradigm="single",
        vram_budget_gb=44.0,
        vram_budget_gb_gpu1=44.0,
        split_layer=22,
        activation_reserve_gb=12.0,
    )
    data = json.loads(plan_json)
    assert data["paradigm"] == "single"
    assert k_single > 0 and tier2_gb >= 0.0

    (telemetry,) = OrbitX2VHardwareProbe().probe(gpu_index=0)
    tele = json.loads(telemetry)
    assert tele["host_total_gb"] > 0
    assert "hf_endpoint" in tele
    assert "uma_detection" in tele
    assert "resolved_policy" in tele
    assert tele["hardware_snapshot"]["topology_kind"] in (
        "cpu_only",
        "single_discrete",
        "single_uma",
        "multi_homogeneous",
        "multi_heterogeneous",
    )
    assert "minimax_h3_svdq_576p" in tele["recommended_plans"]
    assert "accelerator_probes" in tele["registered_plugins"]
    assert "model_families" in tele["registered_plugins"]


def test_lingbot_sampler_mocked_cpu(monkeypatch) -> None:
    class _FakeStagePipe:
        device = torch.device("cpu")

        def encode_prompts(self, prompt: str, neg: str, keep_text_encoder_on_cpu: bool = True):
            return (
                torch.zeros((1, 4, 8)),
                torch.ones((1, 4), dtype=torch.long),
                torch.zeros((1, 4, 8)),
                torch.ones((1, 4), dtype=torch.long),
            )

        def decode_latents(self, latents: torch.Tensor, offload_vae_after: bool = True):
            return np.full((1, 5, 16, 16, 3), 128, dtype=np.uint8)

    class _FakeAdapter:
        engine = types.SimpleNamespace(stats={"h2d_ms": 0.0})
        step_cache = types.SimpleNamespace(stats={"skipped_steps": 1})

        def close(self) -> None:
            pass

    class _FakeRunner:
        def __init__(self, scheduler):
            self.scheduler = scheduler

        def run(self, **kwargs):
            return kwargs["latents"], {"moe_steps": kwargs["num_inference_steps"]}

    fake_lingbot_video = types.ModuleType("lingbot_video")
    fake_pipeline_mod = types.ModuleType("lingbot_video.pipeline_lingbot_video")
    fake_pipeline_mod.DEFAULT_NEGATIVE_PROMPT = "bad quality"
    fake_pipeline_mod._module_dtype = lambda m: torch.bfloat16
    fake_pipeline_mod._transformer_autocast = lambda d, dt: None
    fake_pipeline_mod._transformer_timestep = lambda t, dt: t
    monkeypatch.setitem(sys.modules, "lingbot_video", fake_lingbot_video)
    monkeypatch.setitem(sys.modules, "lingbot_video.pipeline_lingbot_video", fake_pipeline_mod)

    import orbit_x2v.scheduler as sched_mod

    monkeypatch.setattr(sched_mod, "MoEDenoiseRunner", _FakeRunner)

    handle = OrbitLingBotHandle(
        stage_pipe=_FakeStagePipe(),
        adapter=_FakeAdapter(),
        scheduler=object(),
        model_root="dummy",
    )
    images, mp4_path, metrics_json = OrbitX2VLingBotSampler().generate(
        orbit_pipe=handle,
        prompt="test prompt",
        negative_prompt="",
        width=64,
        height=64,
        num_frames=5,
        steps=4,
        guidance_scale=3.0,
        shift=3.0,
        seed=42,
        batch_cfg=False,
        save_mp4=False,
        output_filename_prefix="test",
        fps=24,
        release_after=False,
    )
    assert isinstance(images, torch.Tensor)
    assert images.dtype == torch.float32
    assert images.shape == (5, 16, 16, 3)
    assert mp4_path == ""
    assert json.loads(metrics_json)["step_counts"]["moe_steps"] == 4


def test_example_workflow_json_valid() -> None:
    ui_dir = ROOT / "example_workflows" / "ui"
    api_dir = ROOT / "example_workflows" / "api"

    lingbot_wf = json.loads((ui_dir / "lingbot_30b_16g_t2v.json").read_text(encoding="utf-8"))
    types_in_wf = {n["type"] for n in lingbot_wf["nodes"]}
    assert {"OrbitX2VLingBotLoader", "OrbitX2VLingBotSampler", "OrbitX2VHardwareProbe"} <= types_in_wf
    loader_node = next(n for n in lingbot_wf["nodes"] if n["type"] == "OrbitX2VLingBotLoader")
    assert len(loader_node["widgets_values"]) == 11
    sampler_node = next(n for n in lingbot_wf["nodes"] if n["type"] == "OrbitX2VLingBotSampler")
    assert len(sampler_node["widgets_values"]) == 15
    assert sampler_node["widgets_values"][9] == "fixed"

    for wf_name in (
        "minimini_h3_fl2va_16g.json",
        "minimini_h3_ref2va_16g.json",
        "minimini_h3_regen2k_1080p_balanced.json",
        "minimini_h3_image_16g.json",
    ):
        ui_wf = json.loads((ui_dir / wf_name).read_text(encoding="utf-8"))
        assert {"nodes", "links", "version"} <= set(ui_wf.keys()), f"{wf_name} must be ComfyUI UI Canvas format"
        node_ids = {n["id"] for n in ui_wf["nodes"]}
        for link in ui_wf["links"]:
            assert link[1] in node_ids and link[3] in node_ids
        loader_type = "OrbitX2VLoadDiT" if wf_name == "minimini_h3_image_16g.json" else "OrbitX2VLoadH3UNET"
        h3_loaders = [n for n in ui_wf["nodes"] if n["type"] == loader_type]
        assert len(h3_loaders) >= 1
        assert len(h3_loaders[0]["widgets_values"]) == 8
        if wf_name == "minimini_h3_image_16g.json":
            assert "MiniMaxH3SigmaShift" not in {n["type"] for n in ui_wf["nodes"]}
        if wf_name == "minimini_h3_regen2k_1080p_balanced.json":
            links_by_id = {lk[0]: lk for lk in ui_wf["links"]}
            nodes_by_id = {n["id"]: n for n in ui_wf["nodes"]}
            cond_link_id = next(inp["link"] for inp in nodes_by_id[19]["inputs"] if inp["name"] == "conditioning")
            src_node = nodes_by_id[links_by_id[cond_link_id][1]]
            assert src_node["type"] == "CLIPTextEncode"

    for wf_name in (
        "minimini_h3_fl2va_16g_api.json",
        "minimini_h3_ref2va_16g_api.json",
        "minimini_h3_regen2k_1080p_balanced_api.json",
        "minimini_h3_image_16g_api.json",
    ):
        wf = json.loads((api_dir / wf_name).read_text(encoding="utf-8"))
        class_types = {node.get("class_type") for node in wf.values() if isinstance(node, dict)}
        expected_loader = "OrbitX2VLoadDiT" if wf_name == "minimini_h3_image_16g_api.json" else "OrbitX2VLoadH3UNET"
        assert expected_loader in class_types, f"{wf_name} missing {expected_loader}"
        if wf_name == "minimini_h3_image_16g_api.json":
            assert "MiniMaxH3SigmaShift" not in class_types
        if wf_name == "minimini_h3_ref2va_16g_api.json":
            ref_inputs = wf["5"]["inputs"]
            assert "ref_images" not in ref_inputs
            assert ref_inputs["ref_images.ref_image_1"] == ["20", 0]
            assert ref_inputs["ref_images.ref_image_2"] == ["21", 0]
        if wf_name == "minimini_h3_regen2k_1080p_balanced_api.json":
            cond_src_id = wf["19"]["inputs"]["conditioning"][0]
            assert wf[cond_src_id]["class_type"] == "CLIPTextEncode"
            assert wf["2"]["inputs"].get("mlp_chunk_size") == 16384


def test_load_h3_unet_node_mocked_cpu(monkeypatch) -> None:
    called: dict[str, object] = {}
    chunked_calls: list[int] = []
    streamer_events: list[tuple] = []
    fake_folder_paths = types.ModuleType("folder_paths")
    fake_folder_paths.get_filename_list = lambda _kind: ["minimini-h3-fl2va-svdq-v1.0.safetensors"]
    fake_folder_paths.get_full_path_or_raise = lambda _kind, name: f"/mock/{name}"
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder_paths)

    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.dense.streaming as dense_streaming

    class _FakePatcher:
        def __init__(self, n_blocks: int = 50):
            dm = types.SimpleNamespace(blocks=[object() for _ in range(n_blocks)])
            self.model = types.SimpleNamespace(diffusion_model=dm)

        def load(self, *a, **kw):
            streamer_events.append(("orig_load",))

        def model_size(self):
            return 999

        def unpatch_model(self, *a, **kw):
            streamer_events.append(("orig_unpatch",))

    def _fake_loader(unet_path, model_options=None, parallel_workers=8, disable_dynamic=False):
        called["unet_path"] = unet_path
        called["model_options"] = dict(model_options or {})
        called["parallel_workers"] = parallel_workers
        patcher = _FakePatcher()
        patcher.is_dynamic = lambda: not disable_dynamic
        return patcher

    def _fake_install_chunked(_patcher, chunk_size=16384):
        chunked_calls.append(chunk_size)
        return 1

    class _FakeStreamer:
        def __init__(self, dm, keep_gpu_blocks=24, device=None):
            streamer_events.append(("init", keep_gpu_blocks, len(dm.blocks)))

        def close(self):
            streamer_events.append(("close",))

    monkeypatch.setattr(dense_loader, "load_pruned_diffusion_model", _fake_loader)
    monkeypatch.setattr(dense_streaming, "install_sequence_chunked_mlp", _fake_install_chunked)
    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _FakeStreamer)

    node = OrbitX2VLoadH3UNET()
    schema = node.INPUT_TYPES()
    assert "unet_name" in schema["required"]
    assert {
        "parallel_workers",
        "mlp_chunk_size",
        "runtime_paradigm",
        "keep_gpu_blocks",
        "sage_fp8_attention",
        "step_cache_thresh",
    } <= set(schema["optional"])

    (res,) = node.load_unet(
        "minimini-h3-fl2va-svdq-v1.0.safetensors",
        "fp8_e4m3fn_fast",
        parallel_workers=4,
        mlp_chunk_size=8192,
        runtime_paradigm="discrete_offload",
        keep_gpu_blocks=20,
    )
    assert called["unet_path"] == "/mock/minimini-h3-fl2va-svdq-v1.0.safetensors"
    assert called["model_options"] == {
        "dtype": torch.float8_e4m3fn,
        "fp8_optimizations": True,
        "offload_device": torch.device("cpu"),
    }
    assert called["parallel_workers"] == 4
    assert chunked_calls == [8192]
    # Streamer reports proportional resident VRAM budget; activates lazily on `.load()`,
    # keeps active when unpatch_weights=False, and closes when unpatch_weights=True.
    assert 0 < res.model_size() < 999
    assert res.model_size() == int(999 * (20 + 3.0) / 50)
    assert res.is_dynamic() is False
    assert streamer_events == []
    res.load()
    res.unpatch_model(unpatch_weights=False)
    assert streamer_events == [("init", 20, 50), ("orig_unpatch",)]
    res.unpatch_model(unpatch_weights=True)
    assert streamer_events == [("init", 20, 50), ("orig_unpatch",), ("close",), ("orig_unpatch",)]

    # On uma_resident, chunking and streaming must both be skipped automatically
    chunked_calls.clear()
    streamer_events.clear()
    (res_uma,) = node.load_unet(
        "minimini-h3-fl2va-svdq-v1.0.safetensors",
        "default",
        parallel_workers=6,
        mlp_chunk_size=8192,
        runtime_paradigm="uma_resident",
        keep_gpu_blocks=20,
    )
    assert called["parallel_workers"] == 6
    assert chunked_calls == []
    assert res_uma.model_size() == 999
    assert res_uma.is_dynamic() is True
    res_uma.load()
    assert streamer_events == [("orig_load",)]


def test_streamer_finalize_no_strong_ref_leak_and_probe_gpu_index(monkeypatch) -> None:
    import gc
    import weakref
    import types
    import torch
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import OrbitX2VHardwareProbe, OrbitX2VLoadH3UNET, _attach_h3_block_streamer

    closed_flags: list[bool] = []

    class _LeakCheckStreamer:
        is_cuda = False

        def __init__(self, dm, keep_gpu_blocks=24, device=None):
            self.dm = dm

        def close(self):
            closed_flags.append(True)

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _LeakCheckStreamer)

    class _MP:
        def __init__(self):
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=[object() for _ in range(4)]))
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")

        def model_size(self):
            return 1000

        def is_dynamic(self):
            return False

    mp = _MP()
    mp_wref = weakref.ref(mp)
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp.load()
    assert mp._orbit_streamer_state["streamer"] is not None
    del mp
    gc.collect()
    assert mp_wref() is None, "weakref.finalize closure leaked strong reference to model_patcher!"
    assert closed_flags == [True]

    # Verify OrbitX2VHardwareProbe passes requested gpu_index to probe_hardware
    seen_indices: list[object] = []
    import orbit_x2v.plugins as plugins_mod

    monkeypatch.setattr(
        plugins_mod,
        "probe_hardware",
        lambda *, preferred_backend=None, measure_bandwidth=False, device_indices=None: (
            seen_indices.append(device_indices)
            or types.SimpleNamespace(to_dict=lambda: {"backend": "cpu"}, devices=(), topology_kind="cpu_only", heterogeneity_reason="")
        ),
    )
    OrbitX2VHardwareProbe().probe(gpu_index=2)
    assert seen_indices == [[2]]

    # Verify OrbitX2VLoadH3UNET allows DenseStepCache stacking with FixedSlotBlockStreamer
    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.dense.step_cache as dense_step_cache

    fake_folder_paths = types.ModuleType("folder_paths")
    fake_folder_paths.get_filename_list = lambda _kind: ["m.safetensors"]
    fake_folder_paths.get_full_path_or_raise = lambda _kind, name: f"/mock/{name}"
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder_paths)
    monkeypatch.setattr(dense_loader, "load_pruned_diffusion_model", lambda *a, **kw: _MP())
    step_cache_calls: list[float] = []
    monkeypatch.setattr(dense_step_cache, "install_dense_step_cache", lambda mp_arg, thresh=0.08: step_cache_calls.append(thresh))
    OrbitX2VLoadH3UNET().load_unet("m.safetensors", runtime_paradigm="discrete_offload", keep_gpu_blocks=1, step_cache_thresh=0.05)
    assert step_cache_calls == [0.05]


def test_round3_clone_preserves_streamer_and_uma_vram_accounting(monkeypatch) -> None:
    import gc
    import weakref
    import types
    import torch
    import orbit_x2v.backends.runtime as backends_runtime
    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.dense.runner as dense_runner
    import orbit_x2v.dense.streaming as dense_streaming
    import orbit_x2v.uma as uma_mod
    from nodes import OrbitX2VLoadH3UNET, _attach_h3_block_streamer

    created_streamers: list[object] = []
    closed_flags: list[bool] = []

    class _CloneCheckStreamer:
        is_cuda = False

        def __init__(self, dm, keep_gpu_blocks=24, device=None):
            self.dm = dm
            self.device = torch.device("cpu")
            dm._orbit_block_streamer = self
            created_streamers.append(self)

        def close(self):
            if hasattr(self.dm, "_orbit_block_streamer"):
                delattr(self.dm, "_orbit_block_streamer")
            closed_flags.append(True)

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _CloneCheckStreamer)

    class _CloneableMP:
        def __init__(self, dm=None):
            self.model = types.SimpleNamespace(
                diffusion_model=dm or types.SimpleNamespace(blocks=[object() for _ in range(4)])
            )
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")

        def model_size(self):
            return 1000

        def is_dynamic(self):
            return False

        def clone(self):
            c = _CloneableMP(dm=self.model.diffusion_model)
            c.load_device = self.load_device
            c.offload_device = self.offload_device
            return c

    mp = _CloneableMP()
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp2 = mp.clone()
    mp_ref = weakref.ref(mp)
    mp2_ref = weakref.ref(mp2)

    mp.load()
    mp2.load()
    assert len(created_streamers) == 1, "clone sharing diffusion_model must reuse single FixedSlotBlockStreamer"

    # Releasing original mp while clone mp2 lives must keep streamer active
    del mp
    gc.collect()
    assert mp_ref() is None and mp2_ref() is not None
    assert closed_flags == []

    # Dropping last owner closes streamer and frees both weakrefs
    del mp2
    gc.collect()
    assert mp2_ref() is None
    assert closed_flags == [True]

    # UMA load_unet installs UMA mem_info patch & counts evictable loaded model VRAM
    uma_patches: list[tuple[int, float]] = []
    seen_vram_gb: list[float] = []
    dev0 = torch.device("cuda", 0)

    monkeypatch.setattr(
        backends_runtime,
        "get_device_runtime",
        lambda *_a, **_kw: types.SimpleNamespace(
            backend_name="cuda",
            is_available=lambda: True,
            current_device=lambda: 0,
            normalize_device=lambda _d: dev0,
            mem_get_info=lambda _d: (4 * (1024**3), 128 * (1024**3)),
        ),
    )
    monkeypatch.setattr(
        uma_mod,
        "resolve_runtime_policy",
        lambda *_a, **_kw: types.SimpleNamespace(
            is_unified_memory=True,
            paradigm="uma_staged_resident",
            offload=False,
            memory_pool_headroom_gib=12.0,
        ),
    )
    monkeypatch.setattr(uma_mod, "install_uma_mem_info_patch", lambda dev_idx=0, headroom_gib=16.0: uma_patches.append((dev_idx, headroom_gib)) or True)

    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.current_loaded_models = [
        types.SimpleNamespace(
            device=dev0,
            model_memory=lambda: 20 * (1024**3),
            model_loaded_memory=lambda: 4 * (1024**3),
        )
    ]
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_filename_list = lambda _kind: ["m.safetensors"]
    fake_fp.get_full_path_or_raise = lambda _kind, name: f"/mock/{name}"
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    uma_mp = _CloneableMP()
    uma_mp.load_device = None
    monkeypatch.setattr(dense_loader, "load_pruned_diffusion_model", lambda *a, **kw: uma_mp)
    monkeypatch.setattr(
        dense_runner,
        "resolve_keep_gpu_blocks",
        lambda vram_gb, *_a, **_kw: seen_vram_gb.append(float(vram_gb)) or 4,
    )
    OrbitX2VLoadH3UNET().load_unet("m.safetensors", runtime_paradigm="auto", keep_gpu_blocks=-1)
    assert uma_patches == [(0, 12.0)]
    # Uses model_loaded_memory() (4 GiB) + free (4 GiB) + 0.5 GiB headroom = 8.5 GiB (NOT 24.5 GiB from model_memory())
    assert len(seen_vram_gb) == 1 and 8.0 <= seen_vram_gb[0] <= 9.0


def test_round4_clone_weight_patches_and_sibling_detach(monkeypatch) -> None:
    import types
    import torch
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    events: list[tuple] = []

    class _PatchStreamer:
        def __init__(self, dm, keep_gpu_blocks=24, device=None):
            self.dm = dm
            self.device = torch.device("cpu")
            dm._orbit_block_streamer = self
            events.append(("streamer_init",))

        def close(self):
            if hasattr(self.dm, "_orbit_block_streamer"):
                delattr(self.dm, "_orbit_block_streamer")
            events.append(("streamer_close",))

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _PatchStreamer)

    class _PatchedMP:
        def __init__(self, dm=None, patches=None, patches_uuid="u0"):
            self.model = types.SimpleNamespace(
                diffusion_model=dm or types.SimpleNamespace(blocks=[object() for _ in range(4)])
            )
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")
            self.patches = dict(patches or {})
            self.patches_uuid = patches_uuid

        def model_size(self):
            return 1000

        def load(self, device_to=None, **kw):
            events.append(("orig_load", self.patches_uuid, device_to, bool(kw.get("force_patch_weights"))))

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            events.append(("orig_unpatch", self.patches_uuid, unpatch_weights))

        def detach(self, unpatch_all=True):
            events.append(("orig_detach", self.patches_uuid, unpatch_all))

        def clone(self):
            return _PatchedMP(dm=self.model.diffusion_model, patches=self.patches, patches_uuid=self.patches_uuid)

    mp = _PatchedMP(patches={}, patches_uuid="u0")
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp2 = mp.clone()
    mp2.patches = {"blocks.0.weight": ("lora", 1.0)}
    mp2.patches_uuid = "u1"

    mp.load()
    # Cloned patcher with distinct patches_uuid must apply CPU weight patches before rebuilding streamer
    mp2.load()
    assert ("orig_load", "u1", torch.device("cpu"), True) in events
    assert events.count(("streamer_init",)) == 2
    assert events.count(("streamer_close",)) == 1

    # Detaching idle sibling mp must NOT close mp2's active streamer
    mp.unpatch_model(None, unpatch_weights=True)
    assert events.count(("streamer_close",)) == 1

    # Detaching active clone mp2 closes its streamer
    mp2.detach(unpatch_all=True)
    assert events.count(("streamer_close",)) == 2

    # Same-UUID clone ownership: A.load() -> B.load() -> A.detach() keeps B's streamer & weights alive!
    mp_a = _PatchedMP(patches={}, patches_uuid="same_uuid")
    _attach_h3_block_streamer(mp_a, mp_a.model.diffusion_model, keep_gpu_blocks=1)
    mp_b = mp_a.clone()
    events.clear()
    mp_a.load()
    mp_b.load()
    mp_a.detach(unpatch_all=True)
    assert events.count(("streamer_close",)) == 0
    assert not any(ev[0] == "orig_detach" for ev in events)
    mp_b.detach(unpatch_all=True)
    assert events.count(("streamer_close",)) == 1
    assert ("orig_detach", "same_uuid", True) in events

    # Real ComfyUI sibling eviction sequence: A.detach(unpatch_all=False) followed by B.detach(unpatch_all=True)
    mp_c = _PatchedMP(patches={}, patches_uuid="evict_uuid")
    _attach_h3_block_streamer(mp_c, mp_c.model.diffusion_model, keep_gpu_blocks=1)
    mp_d = mp_c.clone()
    events.clear()
    mp_c.load()
    mp_d.load()
    mp_c.detach(unpatch_all=False)
    assert events.count(("streamer_close",)) == 0
    mp_d.detach(unpatch_all=True)
    assert events.count(("streamer_close",)) == 1
    assert ("orig_detach", "evict_uuid", True) in events

    # ComfyUI ModelPatcherDynamic compatibility: load() asserts not force_patch_weights,
    # unpatch_model() calls partially_unload(), and restore_loaded_backups() restores weights when sibling switches.
    class _DynamicPatchedMP(_PatchedMP):
        def __init__(self, dm=None, patches=None, patches_uuid="dyn0"):
            super().__init__(dm=dm, patches=patches, patches_uuid=patches_uuid)
            if not hasattr(self.model.diffusion_model, "w_test"):
                self.model.diffusion_model.w_test = torch.nn.Parameter(torch.ones((2, 2)), requires_grad=False)
            self.backup = {}

        def load(self, device_to=None, lowvram_model_memory=0, force_patch_weights=False, full_load=False, dirty=False):
            assert not force_patch_weights, "ModelPatcherDynamic rejects force_patch_weights=True"
            assert not full_load
            assert device_to == self.load_device
            events.append(("dyn_load", self.patches_uuid, device_to))

        def patch_weight_to_device(self, key, device_to=None, **_kw):
            if key == "w_test":
                w = self.model.diffusion_model.w_test.data
                self.backup[key] = types.SimpleNamespace(weight=w.clone())
                self.model.diffusion_model.w_test.data = w * 2.0
            events.append(("patch_weight_to_device", key, device_to))

        def partially_unload(self, device_to, memory_to_free=0, force_patch_weights=False):
            return 0

        def restore_loaded_backups(self):
            for k in list(self.backup.keys()):
                bk = self.backup.pop(k)
                if k == "w_test":
                    self.model.diffusion_model.w_test.data = bk.weight
            events.append(("restore_loaded_backups", self.patches_uuid))
            return 16

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                self.partially_unload(None, 1e32)
            events.append(("orig_unpatch", self.patches_uuid, unpatch_weights))

        def clone(self):
            c = _DynamicPatchedMP(dm=self.model.diffusion_model, patches=self.patches, patches_uuid=self.patches_uuid)
            c.backup = self.backup  # ComfyUI ModelPatcher.clone shares the backup dict across clones
            c.load_device = self.load_device
            return c

    dyn_mp = _DynamicPatchedMP(patches={}, patches_uuid="dyn0")
    dyn_mp.load_device = torch.device("cuda", 0)
    _attach_h3_block_streamer(dyn_mp, dyn_mp.model.diffusion_model, keep_gpu_blocks=1)
    dyn_clone = dyn_mp.clone()
    dyn_clone.patches = {"w_test": ("lora", 1.0)}
    dyn_clone.patches_uuid = "dyn1"
    events.clear()
    dyn_mp.load()
    assert torch.allclose(dyn_mp.model.diffusion_model.w_test, torch.ones((2, 2)))
    events.clear()
    dyn_clone.load()
    expected_patch_dev = dyn_clone.load_device if torch.cuda.is_available() else torch.device("cpu")
    assert ("patch_weight_to_device", "w_test", expected_patch_dev) in events
    assert events.index(("patch_weight_to_device", "w_test", expected_patch_dev)) < events.index(("streamer_init",))
    assert torch.allclose(dyn_mp.model.diffusion_model.w_test, torch.full((2, 2), 2.0))
    # Switching back AFTER patched clone is evicted with detach(False) and garbage-collected
    # MUST still restore the original unpatched weight (1.0) using the surviving sibling's shared backup!
    import gc as _gc
    import weakref as _weakref

    clone_wref = _weakref.ref(dyn_clone)
    dyn_clone.detach(unpatch_all=False)
    del dyn_clone
    _gc.collect()
    assert clone_wref() is None
    dyn_mp.load()
    assert torch.allclose(dyn_mp.model.diffusion_model.w_test, torch.ones((2, 2)))
    assert dyn_mp.backup == {}
    dyn_mp.detach(unpatch_all=True)


def test_round5_streamed_load_gpu_patch_and_offload(monkeypatch) -> None:
    import types
    import torch
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer, _offload_patched_key_to_device

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def device(self):  # type: ignore[override]
            return torch.device("cuda", 0)

        def to(self, *args, **kwargs):  # type: ignore[override]
            target = kwargs.get("device", args[0] if args else None)
            if target is not None and str(target) == "cpu":
                return self.as_subclass(torch.Tensor).clone()
            return super().to(*args, **kwargs)

    # Verify _offload_patched_key_to_device offloads a Parameter back to CPU and re-wraps nn.Parameter
    block0 = torch.nn.Module()
    block0.register_parameter("weight", torch.nn.Parameter(_FakeCudaTensor(torch.full((2, 2), 3.0)), requires_grad=False))
    base_model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([block0])))
    _offload_patched_key_to_device(base_model, "diffusion_model.blocks.0.weight", torch.device("cpu"))
    offloaded_param = block0.weight
    assert isinstance(offloaded_param, torch.nn.Parameter)
    assert type(offloaded_param) is torch.nn.Parameter
    assert offloaded_param.device == torch.device("cpu")
    assert torch.allclose(offloaded_param.data, torch.full((2, 2), 3.0))

    # Verify _streamed_load patches on CUDA device when available, offloads each key, and falls back to CPU on OOM
    events: list[tuple] = []

    class _NoopStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            self.device = device

        def close(self):
            pass

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _NoopStreamer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append(("empty_cache",)))

    class _GpuPatchMP:
        def __init__(self, raise_oom: bool = False):
            blk = torch.nn.Module()
            blk.register_parameter("weight", torch.nn.Parameter(torch.ones((2, 2)), requires_grad=False))
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([blk])))
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cuda", 0)
            self.patches = {"blocks.0.weight": ("lora", 1.0)}
            self.patches_uuid = "gpu_patch_u1"
            self.raise_oom = raise_oom

        def model_size(self):
            return 1000

        def patch_weight_to_device(self, key, device_to=None):
            events.append(("patch", key, str(device_to)))
            if self.raise_oom and device_to is not None and device_to.type == "cuda":
                raise RuntimeError("CUDA out of memory")
            blk0 = self.model.diffusion_model.blocks[0]
            tensor_val = _FakeCudaTensor(torch.full((2, 2), 5.0)) if (device_to and device_to.type == "cuda") else torch.full((2, 2), 5.0)
            blk0.register_parameter("weight", torch.nn.Parameter(tensor_val, requires_grad=False))

    mp_gpu = _GpuPatchMP(raise_oom=False)
    _attach_h3_block_streamer(mp_gpu, mp_gpu.model.diffusion_model, keep_gpu_blocks=1)
    mp_gpu.load()
    assert ("patch", "blocks.0.weight", "cuda:0") in events
    assert ("empty_cache",) in events
    assert mp_gpu.model.diffusion_model.blocks[0].weight.device == torch.device("cpu")
    assert torch.allclose(mp_gpu.model.diffusion_model.blocks[0].weight.data, torch.full((2, 2), 5.0))

    events.clear()
    mp_oom = _GpuPatchMP(raise_oom=True)
    _attach_h3_block_streamer(mp_oom, mp_oom.model.diffusion_model, keep_gpu_blocks=1)
    mp_oom.load()
    first_patch_idx = events.index(("patch", "blocks.0.weight", "cuda:0"))
    assert events[first_patch_idx : first_patch_idx + 4] == [
        ("patch", "blocks.0.weight", "cuda:0"),
        ("empty_cache",),
        ("patch", "blocks.0.weight", "cpu"),
        ("empty_cache",),
    ]
    assert mp_oom.model.diffusion_model.blocks[0].weight.device == torch.device("cpu")

    # Verify non-OOM failure mid-patch rolls back already-patched backups and keeps patched_uuid clean
    import pytest

    rollback_events: list[str] = []

    class _RollbackMP:
        def __init__(self):
            b0 = torch.nn.Module()
            b0.register_parameter("weight", torch.nn.Parameter(torch.ones((2, 2)), requires_grad=False))
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([b0])))
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")
            self.patches = {"blocks.0.weight": ("lora", 1.0), "blocks.1.weight": ("lora", 1.0)}
            self.patches_uuid = "bad_u1"
            self.backup = {}

        def model_size(self):
            return 1000

        def patch_weight_to_device(self, key, device_to=None):
            if key == "blocks.0.weight":
                b0 = self.model.diffusion_model.blocks[0]
                self.backup[key] = types.SimpleNamespace(weight=b0.weight.data.clone())
                b0.register_parameter("weight", torch.nn.Parameter(torch.full((2, 2), 9.0), requires_grad=False))
                return
            raise ValueError("Simulated corrupt LoRA key")

        def restore_loaded_backups(self):
            for k in list(self.backup.keys()):
                bk = self.backup.pop(k)
                self.model.diffusion_model.blocks[0].register_parameter(
                    "weight", torch.nn.Parameter(bk.weight, requires_grad=False)
                )
            rollback_events.append("restored")

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            rollback_events.append("unpatched")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    mp_rb = _RollbackMP()
    _attach_h3_block_streamer(mp_rb, mp_rb.model.diffusion_model, keep_gpu_blocks=1)
    with pytest.raises(ValueError, match="corrupt LoRA"):
        mp_rb.load()
    assert "restored" in rollback_events
    assert mp_rb._orbit_streamer_state["patched_uuid"] is None
    assert torch.allclose(mp_rb.model.diffusion_model.blocks[0].weight.data, torch.ones((2, 2)))


def test_offload_patched_key_ignores_non_tensor_attr() -> None:
    """Round-2 guard: _offload_patched_key_to_device must ignore None/non-tensor leaf attrs cleanly."""
    from nodes import _offload_patched_key_to_device

    blk = torch.nn.Module()
    blk.bias = None  # Common Optional[Parameter] attribute that should not crash offloading
    blk.tag = "not_a_tensor"
    dm = types.SimpleNamespace(blocks=torch.nn.ModuleList([blk]))
    _offload_patched_key_to_device(dm, "blocks.0.bias", torch.device("cpu"))
    _offload_patched_key_to_device(dm, "blocks.0.tag", torch.device("cpu"))
    assert blk.bias is None and blk.tag == "not_a_tensor"


def test_post_patch_offload_oom_never_double_patches_lora(monkeypatch) -> None:
    """Round-3 P1 regression: post-patch offload OOM must NEVER re-invoke patch_weight_to_device (0 -> 1 -> 2)."""
    import pytest
    import nodes as nodes_mod
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _NoopStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            self.device = device

        def close(self):
            pass

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _NoopStreamer)

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def device(self):
            return torch.device("cuda", 0)

        def to(self, *args, **kwargs):
            target = kwargs.get("device", args[0] if args else None)
            if target is not None and str(target) == "cpu":
                return self.as_subclass(torch.Tensor).clone()
            return super().to(*args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def _make_additive_mp():
        patch_calls: list[tuple[str, str]] = []

        class _AdditiveMP:
            def __init__(self):
                b0 = torch.nn.Module()
                b0.register_parameter("weight", torch.nn.Parameter(torch.zeros((2, 2)), requires_grad=False))
                self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([b0])))
                self.offload_device = torch.device("cpu")
                self.load_device = torch.device("cuda", 0)
                self.patches = {"blocks.0.weight": ("lora", 1.0)}
                self.patches_uuid = "add_u1"
                self.backup = {}

            def model_size(self):
                return 1000

            def patch_weight_to_device(self, key, device_to=None):
                patch_calls.append((key, str(device_to)))
                b0 = self.model.diffusion_model.blocks[0]
                if key not in self.backup:
                    self.backup[key] = types.SimpleNamespace(weight=b0.weight.data.as_subclass(torch.Tensor).clone())
                new_val = b0.weight.data.as_subclass(torch.Tensor) + 1.0
                if device_to is not None and device_to.type == "cuda":
                    new_val = _FakeCudaTensor(new_val)
                b0.register_parameter("weight", torch.nn.Parameter(new_val, requires_grad=False))

            def restore_loaded_backups(self):
                for k in list(self.backup.keys()):
                    bk = self.backup.pop(k)
                    self.model.diffusion_model.blocks[0].register_parameter(
                        "weight", torch.nn.Parameter(bk.weight, requires_grad=False)
                    )

            def unpatch_model(self, device_to=None, unpatch_weights=True):
                pass

        return _AdditiveMP(), patch_calls

    orig_offload = nodes_mod._offload_patched_key_to_device

    # Case A: transient OOM on first offload attempt -> retries offload (not patch_weight_to_device) -> weight == 1.0
    mp_a, calls_a = _make_additive_mp()
    offload_attempts_a = {"n": 0}

    def _transient_oom_offload(m_obj, pkey, tdev, *, fallback_obj=None):
        offload_attempts_a["n"] += 1
        if offload_attempts_a["n"] == 1:
            raise RuntimeError("CUDA out of memory during quantized offload")
        return orig_offload(m_obj, pkey, tdev, fallback_obj=fallback_obj)

    monkeypatch.setattr(nodes_mod, "_offload_patched_key_to_device", _transient_oom_offload)
    _attach_h3_block_streamer(mp_a, mp_a.model.diffusion_model, keep_gpu_blocks=1)
    mp_a.load()
    assert calls_a == [("blocks.0.weight", "cuda:0")]
    assert offload_attempts_a["n"] == 2
    assert torch.allclose(mp_a.model.diffusion_model.blocks[0].weight.data, torch.ones((2, 2)))
    assert mp_a._orbit_streamer_state["patched_uuid"] == "add_u1"

    # Case B: persistent OOM on offload retry -> propagates & rolls back cleanly without re-patching
    mp_b, calls_b = _make_additive_mp()

    def _persistent_oom_offload(*_a, **_kw):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(nodes_mod, "_offload_patched_key_to_device", _persistent_oom_offload)
    _attach_h3_block_streamer(mp_b, mp_b.model.diffusion_model, keep_gpu_blocks=1)
    with pytest.raises(RuntimeError, match="out of memory"):
        mp_b.load()
    assert calls_b == [("blocks.0.weight", "cuda:0")]
    assert mp_b._orbit_streamer_state["patched_uuid"] is None
    assert torch.allclose(mp_b.model.diffusion_model.blocks[0].weight.data, torch.zeros((2, 2)))


def test_streamer_init_failure_rolls_back_lora_and_retry_patches_once(monkeypatch) -> None:
    """Round-4 P1 regression: FixedSlotBlockStreamer.__init__ failure must roll back LoRA patches and retry patches once (0 -> 1)."""
    import pytest
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    streamer_attempts = {"n": 0}

    class _FlakyStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            streamer_attempts["n"] += 1
            if streamer_attempts["n"] == 1:
                raise RuntimeError("CUDA out of memory allocating GPU slots")
            self.device = device

        def close(self):
            pass

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _FlakyStreamer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    patch_calls: list[tuple[str, str]] = []

    class _AdditiveMP:
        def __init__(self):
            b0 = torch.nn.Module()
            b0.register_parameter("weight", torch.nn.Parameter(torch.zeros((2, 2)), requires_grad=False))
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([b0])))
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")
            self.patches = {"blocks.0.weight": ("lora", 1.0)}
            self.patches_uuid = "flaky_u1"
            self.backup = {}

        def model_size(self):
            return 1000

        def patch_weight_to_device(self, key, device_to=None):
            patch_calls.append((key, str(device_to)))
            b0 = self.model.diffusion_model.blocks[0]
            if key not in self.backup:
                self.backup[key] = types.SimpleNamespace(weight=b0.weight.data.clone())
            b0.register_parameter("weight", torch.nn.Parameter(b0.weight.data + 1.0, requires_grad=False))

        def restore_loaded_backups(self):
            for k in list(self.backup.keys()):
                bk = self.backup.pop(k)
                self.model.diffusion_model.blocks[0].register_parameter(
                    "weight", torch.nn.Parameter(bk.weight, requires_grad=False)
                )

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            pass

    mp = _AdditiveMP()
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)

    with pytest.raises(RuntimeError, match="GPU slots"):
        mp.load()
    assert mp._orbit_streamer_state["streamer"] is None
    assert mp._orbit_streamer_state["patched_uuid"] is None
    assert torch.allclose(mp.model.diffusion_model.blocks[0].weight.data, torch.zeros((2, 2)))

    # Retry load() must patch once cleanly (0 -> 1, never 0 -> 1 -> 2)
    mp.load()
    assert streamer_attempts["n"] == 2
    assert len(patch_calls) == 2  # 1 failed attempt (rolled back) + 1 retry
    assert mp._orbit_streamer_state["streamer"] is not None
    assert mp._orbit_streamer_state["patched_uuid"] == "flaky_u1"
    assert torch.allclose(mp.model.diffusion_model.blocks[0].weight.data, torch.ones((2, 2)))


def test_lora_clone_handoff_preserves_incoming_object_patches(monkeypatch) -> None:
    """Round-5 P1 regression: switching LoRA clones sharing object_patches_backup must keep incoming object_patches."""
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _NoopStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            self.device = device
            self.is_cuda = False

        def close(self):
            pass

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _NoopStreamer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    b0 = torch.nn.Module()
    b0.register_parameter("weight", torch.nn.Parameter(torch.zeros((2, 2)), requires_grad=False))
    shared_model = types.SimpleNamespace(
        diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([b0])),
        model_sampling="base_12_0",
        device=torch.device("cpu"),
        model_loaded_weight_memory=0,
        model_offload_buffer_memory=0,
    )
    shared_backup: dict = {}
    shared_obj_backup: dict = {}

    class _CloneMP:
        def __init__(self, uuid_val: str, object_patches: dict):
            self.model = shared_model
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")
            self.patches = {"blocks.0.weight": ("lora", 1.0)}
            self.patches_uuid = uuid_val
            self.backup = shared_backup
            self.object_patches = object_patches
            self.object_patches_backup = shared_obj_backup

        def model_size(self):
            return 1000

        def patch_model_objects_only(self):
            for k, v in self.object_patches.items():
                old = getattr(self.model, k)
                setattr(self.model, k, v)
                if k not in self.object_patches_backup:
                    self.object_patches_backup[k] = old

        def patch_weight_to_device(self, key, device_to=None):
            b = self.model.diffusion_model.blocks[0]
            if key not in self.backup:
                self.backup[key] = types.SimpleNamespace(weight=b.weight.data.clone())
            b.register_parameter("weight", torch.nn.Parameter(b.weight.data + 1.0, requires_grad=False))

        def restore_loaded_backups(self):
            for k in list(self.backup.keys()):
                bk = self.backup.pop(k)
                self.model.diffusion_model.blocks[0].register_parameter(
                    "weight", torch.nn.Parameter(bk.weight, requires_grad=False)
                )

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            for k in list(self.object_patches_backup.keys()):
                setattr(self.model, k, self.object_patches_backup[k])
            self.object_patches_backup.clear()

        def clone(self, uuid_val: str, object_patches: dict):
            return _CloneMP(uuid_val, object_patches)

    c1 = _CloneMP("lora_u1", {"model_sampling": "video_12_0"})
    _attach_h3_block_streamer(c1, shared_model.diffusion_model, keep_gpu_blocks=1)
    c1.patch_model_objects_only()
    c1.load()
    assert shared_model.model_sampling == "video_12_0"

    c2 = c1.clone("lora_u2", {"model_sampling": "ph3_1_0"})
    # Simulate ModelPatcherDynamic.partially_load order: installs incoming object_patches BEFORE load()!
    c2.patch_model_objects_only()
    c2.load()
    assert shared_model.model_sampling == "ph3_1_0"
    assert shared_obj_backup.get("model_sampling") == "base_12_0"


def test_streamer_init_oom_moves_partial_cuda_modules_back_to_cpu(monkeypatch) -> None:
    """Round-5 P2 regression: OOM after partial CUDA moves in FixedSlotBlockStreamer.__init__ must move modules back to CPU."""
    import pytest
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _FakeCudaTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data)

        @property
        def device(self):
            return torch.device("cuda", 0)

        def to(self, *args, **kwargs):
            target = kwargs.get("device", args[0] if args else None)
            if target is not None and torch.device(target).type == "cpu":
                return self.as_subclass(torch.Tensor).clone()
            return self

    class _PartialMoveOOMStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            b0 = dm.blocks[0]
            b0.register_parameter("weight", torch.nn.Parameter(_FakeCudaTensor(b0.weight.data.clone()), requires_grad=False))
            raise RuntimeError("CUDA out of memory allocating 2 slots")

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _PartialMoveOOMStreamer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    b0 = torch.nn.Module()
    b0.register_parameter("weight", torch.nn.Parameter(torch.zeros((2, 2)), requires_grad=False))
    dm = torch.nn.Module()
    dm.blocks = torch.nn.ModuleList([b0])

    unpatch_targets: list[tuple[object, bool]] = []

    class _MP:
        def __init__(self):
            self.model = types.SimpleNamespace(
                diffusion_model=dm,
                device=torch.device("cpu"),
                model_loaded_weight_memory=999,
                model_offload_buffer_memory=111,
            )
            self.offload_device = torch.device("cuda", 0)  # HIGH_VRAM mode sets offload_device to CUDA
            self.load_device = torch.device("cuda", 0)
            self.patches = {}
            self.patches_uuid = None

        def model_size(self):
            return 1000

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            unpatch_targets.append((device_to, bool(unpatch_weights)))
            if device_to is not None:
                self.model.device = device_to
            self.model.model_loaded_weight_memory = 0

        def detach(self, unpatch_all=True):
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
            return self.model

        def partially_load(self, device_to):
            try:
                self.load(device_to=device_to)
            except Exception:
                self.detach()
                raise

    mp = _MP()
    _attach_h3_block_streamer(mp, dm, keep_gpu_blocks=1)
    with pytest.raises(RuntimeError, match="2 slots"):
        mp.partially_load(torch.device("cuda", 0))
    assert unpatch_targets == [(torch.device("cpu"), True)]
    assert b0.weight.device == torch.device("cpu")
    assert mp.model.device == torch.device("cpu")
    assert mp.model.model_loaded_weight_memory == 0

    # If the CPU offload transfer itself raises, loaded_weight_memory must NOT be falsely zeroed
    monkeypatch.setattr(dense_streaming, "_move_module_to_device", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("move failed")))
    mp_fail = _MP()
    _attach_h3_block_streamer(mp_fail, dm, keep_gpu_blocks=1)
    with pytest.raises(RuntimeError, match="2 slots"):
        mp_fail.load(device_to=torch.device("cuda", 0))
    assert mp_fail.model.model_loaded_weight_memory == 999


def test_chunked_mlp_preserves_comfy_h3_lora_keys() -> None:
    """Round-6 P1 regression: install_sequence_chunked_mlp must preserve blocks.0.mlp.fc1.weight keys for LoRA matching."""
    from orbit_x2v.dense.streaming import install_sequence_chunked_mlp

    class _MLP(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = torch.nn.Linear(4, 4, bias=False)
            self.fc2 = torch.nn.Linear(4, 4, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc2(torch.relu(self.fc1(x)))

    class _Blk(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _MLP()

    dm = torch.nn.Module()
    dm.blocks = torch.nn.ModuleList([_Blk()])
    root_model = torch.nn.Module()
    root_model.diffusion_model = dm
    mp = types.SimpleNamespace(model=root_model)

    assert install_sequence_chunked_mlp(mp, chunk_size=2) == 1
    sd_keys = set(root_model.state_dict().keys())
    assert "diffusion_model.blocks.0.mlp.fc1.weight" in sd_keys
    assert "diffusion_model.blocks.0.mlp.fc2.weight" in sd_keys
    assert not any(".mlp.mlp." in k for k in sd_keys)

    # Exercise ComfyUI's real key mapper if comfy.lora is on PYTHONPATH (CUDA+ComfyUI test suite)
    try:
        import comfy.lora as comfy_lora  # type: ignore
        import comfy.model_base as comfy_mb  # type: ignore

        fake_h3 = object.__new__(comfy_mb.MiniMaxH3)
        torch.nn.Module.__init__(fake_h3)
        fake_h3.diffusion_model = dm
        fake_h3.model_config = types.SimpleNamespace(unet_config={"pdd_steps": 1})
        kmap = comfy_lora.model_lora_keys_unet(fake_h3)
        assert kmap.get("blocks.0.mlp.fc1") == "diffusion_model.blocks.0.mlp.fc1.weight"
        assert kmap.get("blocks.0.mlp.fc2") == "diffusion_model.blocks.0.mlp.fc2.weight"
    except ImportError:
        pass

    # Chunked forward remains functional
    x = torch.randn(5, 4)
    y = dm.blocks[0].mlp(x)
    assert y.shape == (5, 4)


def test_high_vram_lora_gpu_oom_retries_on_cpu(monkeypatch) -> None:
    """Round-7 P2 regression: HIGH_VRAM offload_device=cuda:0 must still fall back to CPU on patch OOM."""
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _NoopStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            self.device = device
            self.is_cuda = False

        def close(self):
            pass

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _NoopStreamer)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    patch_attempts: list[tuple[str, str]] = []

    class _HighVramOomMP:
        def __init__(self):
            blk = torch.nn.Module()
            blk.register_parameter("weight", torch.nn.Parameter(torch.ones((2, 2)), requires_grad=False))
            self.model = types.SimpleNamespace(diffusion_model=types.SimpleNamespace(blocks=torch.nn.ModuleList([blk])))
            self.offload_device = torch.device("cuda", 0)
            self.load_device = torch.device("cuda", 0)
            self.patches = {"blocks.0.weight": ("lora", 1.0)}
            self.patches_uuid = "hv_u1"
            self.backup = {}

        def model_size(self):
            return 1000

        def patch_weight_to_device(self, key, device_to=None):
            patch_attempts.append((key, str(device_to)))
            # Simulate real ComfyUI ModelPatcher saving backup to self.offload_device BEFORE compute
            if self.offload_device.type == "cuda":
                raise RuntimeError("CUDA out of memory allocating LoRA backup on HIGH_VRAM offload_device")
            blk = self.model.diffusion_model.blocks[0]
            if key not in self.backup:
                self.backup[key] = blk.weight.data.to(device=self.offload_device, copy=True)
            if device_to is not None and device_to.type == "cuda":
                raise RuntimeError("CUDA out of memory")
            blk.register_parameter("weight", torch.nn.Parameter(torch.full((2, 2), 4.0), requires_grad=False))

    mp = _HighVramOomMP()
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    assert mp.offload_device == torch.device("cpu")
    mp.load(device_to=torch.device("cuda", 0))
    assert patch_attempts == [("blocks.0.weight", "cuda:0"), ("blocks.0.weight", "cpu")]
    assert "blocks.0.weight" in mp.backup and mp.backup["blocks.0.weight"].device == torch.device("cpu")
    assert mp.model.diffusion_model.blocks[0].weight.device == torch.device("cpu")
    assert torch.allclose(mp.model.diffusion_model.blocks[0].weight.data, torch.full((2, 2), 4.0))


def test_h3_loader_forces_cpu_offload_device_before_model_load_in_high_vram(monkeypatch, tmp_path: Path) -> None:
    """Round-8 P1 regression: streamed H3 load must inject offload_device=cpu before load_pruned_diffusion_model()."""
    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.dense.streaming as dense_streaming
    import orbit_x2v.plugins.model_registry as model_reg

    fake_ckpt = tmp_path / "h3_highvram.safetensors"
    fake_ckpt.write_bytes(b"0")
    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(get_full_path_or_raise=lambda _cat, _name: str(fake_ckpt)),
    )
    monkeypatch.setattr(
        model_reg,
        "inspect_safetensors_signature",
        lambda _p: types.SimpleNamespace(num_blocks=50, family_hint="minimax_h3_dense"),
    )
    monkeypatch.setattr(
        model_reg,
        "detect_model_family",
        lambda _s: (types.SimpleNamespace(family_id="minimax_h3_dense"), 1.0),
    )
    recorded_opts: list[dict] = []

    class _FakeMP:
        def __init__(self):
            self.load_device = torch.device("cuda", 0)
            self.offload_device = torch.device("cpu")
            self.model = types.SimpleNamespace(
                diffusion_model=types.SimpleNamespace(blocks=[object() for _ in range(50)])
            )

        def model_size(self):
            return 1000

    def _fake_load(_p, model_options=None, **_kw):
        recorded_opts.append(dict(model_options or {}))
        return _FakeMP()

    monkeypatch.setattr(dense_loader, "load_pruned_diffusion_model", _fake_load)
    monkeypatch.setattr(dense_streaming, "install_sequence_chunked_mlp", lambda *_a, **_kw: 0)
    (out_mp,) = OrbitX2VLoadH3UNET().load_unet(
        "h3_highvram.safetensors",
        "default",
        runtime_paradigm="discrete_offload",
        keep_gpu_blocks=2,
        mlp_chunk_size=0,
    )
    assert recorded_opts[-1]["offload_device"] == torch.device("cpu")
    assert out_mp.offload_device == torch.device("cpu")

    # Even with automatic keep_gpu_blocks=-1 and large evictable VRAM, policy.offload still forces offload_device=cpu pre-load
    fake_mm = types.SimpleNamespace(
        current_loaded_models=[
            types.SimpleNamespace(device=torch.device("cuda", 0), model_loaded_memory=lambda: 14 * (1024**3))
        ]
    )
    monkeypatch.setitem(sys.modules, "comfy", types.SimpleNamespace(model_management=fake_mm))
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)
    import orbit_x2v.backends.runtime as rt_mod

    class _FakeCudaRT:
        backend_name = "cuda"

        def is_available(self):
            return True

        def current_device(self):
            return 0

        def normalize_device(self, d):
            return torch.device("cuda", 0) if isinstance(d, int) else d

        def mem_get_info(self, _d):
            return (6 * (1024**3), 24 * (1024**3))

    monkeypatch.setattr(rt_mod, "get_device_runtime", lambda *_a, **_kw: _FakeCudaRT())
    recorded_opts.clear()
    (auto_mp,) = OrbitX2VLoadH3UNET().load_unet(
        "h3_highvram.safetensors",
        "default",
        runtime_paradigm="discrete_offload",
        keep_gpu_blocks=-1,
        mlp_chunk_size=0,
    )
    assert recorded_opts[-1]["offload_device"] == torch.device("cpu")
    assert auto_mp.offload_device == torch.device("cpu")


def test_release_streamer_state_preserves_accounting_on_failed_offload() -> None:
    """Round-8/9 P2 regression: _release_streamer_state & detach must preserve residency/accounting if CPU transfer fails."""
    import weakref
    from nodes import _attach_h3_block_streamer, _release_streamer_state

    meta_mod = torch.nn.Module()
    meta_mod.register_parameter("weight", torch.nn.Parameter(torch.empty((2, 2), device="meta"), requires_grad=False))

    class _ModelObj:
        def __init__(self):
            self.diffusion_model = meta_mod
            self.device = torch.device("cuda", 0)
            self.model_loaded_weight_memory = 12345
            self.model_offload_buffer_memory = 678

    model_obj = _ModelObj()

    class _FakeCudaStreamer:
        is_cuda = True

        def close(self):
            pass

    state = {
        "streamer": _FakeCudaStreamer(),
        "dm_ref": weakref.ref(meta_mod),
        "model_ref": weakref.ref(model_obj),
    }
    assert _release_streamer_state(state) is False
    assert state["streamer"] is None
    assert model_obj.device == torch.device("cuda", 0)
    assert model_obj.model_loaded_weight_memory == 12345
    assert model_obj.model_offload_buffer_memory == 678

    # Full detach() continuation with nonempty backup & ModelPatcherDynamic.restore_loaded_backups() zeroing
    class _DynBackupMP:
        def __init__(self):
            self.model = model_obj
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cuda", 0)
            self.patches = {}
            self.patches_uuid = None
            self.backup = {"weight": object()}

        def model_size(self):
            return 12345

        def restore_loaded_backups(self):
            self.backup.clear()
            self.model.model_loaded_weight_memory = 0  # Matches ModelPatcherDynamic.restore_loaded_backups()

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            if unpatch_weights:
                self.restore_loaded_backups()

        def detach(self, unpatch_all=True):
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
            return self.model

    mp = _DynBackupMP()
    _attach_h3_block_streamer(mp, meta_mod, keep_gpu_blocks=1)
    mp._orbit_streamer_state["streamer"] = _FakeCudaStreamer()
    mp._orbit_streamer_state["loaded_owner_refs"] = [weakref.ref(mp)]
    mp.detach(unpatch_all=True)
    assert model_obj.device == torch.device("cuda", 0)
    assert model_obj.model_loaded_weight_memory == 12345
    assert model_obj.model_offload_buffer_memory == 678

    # If orig_detach raises (e.g. ON_DETACH callback failure) AFTER restore_loaded_backups() zeroed memory, accounting still stays intact!
    import pytest

    class _ExplodingDetachMP(_DynBackupMP):
        def detach(self, unpatch_all=True):
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
            raise RuntimeError("ON_DETACH boom")

    mp_err = _ExplodingDetachMP()
    _attach_h3_block_streamer(mp_err, meta_mod, keep_gpu_blocks=1)
    mp_err._orbit_streamer_state["streamer"] = _FakeCudaStreamer()
    mp_err._orbit_streamer_state["loaded_owner_refs"] = [weakref.ref(mp_err)]
    with pytest.raises(RuntimeError, match="ON_DETACH boom"):
        mp_err.detach(unpatch_all=True)
    assert model_obj.device == torch.device("cuda", 0)
    assert model_obj.model_loaded_weight_memory == 12345
    assert model_obj.model_offload_buffer_memory == 678


def test_streamed_load_dispatches_on_load_callbacks(monkeypatch) -> None:
    """Round-9 P2 regression: _streamed_load must invoke ON_LOAD callbacks after setting up streamer."""
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _NoopStreamer:
        def __init__(self, dm, keep_gpu_blocks=1, device=None):
            self.device = device
            self.is_cuda = False

        def close(self):
            pass

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _NoopStreamer)
    cb_calls: list[tuple] = []

    class _CallbackMP:
        def __init__(self):
            self.model = types.SimpleNamespace(
                diffusion_model=types.SimpleNamespace(blocks=[object()]),
                device=torch.device("cpu"),
                model_loaded_weight_memory=0,
                model_offload_buffer_memory=0,
            )
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None

        def model_size(self):
            return 1000

        def get_all_callbacks(self, key):
            return [lambda mp, dev, lowvram, force, full: cb_calls.append((mp is self, dev, lowvram, force, full, key))]

    mp = _CallbackMP()
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp.load(device_to=torch.device("cpu"))
    assert len(cb_calls) == 1 and cb_calls[0][:5] == (True, torch.device("cpu"), 0, False, False)


def test_streamed_weight_hook_updates_streamed_block_forward_and_clears_on_none() -> None:
    """Round-10 P1/P2 regression: hooks mutate streamed blocks via host_packed refresh, and forced_hooks=None unpatches."""
    from nodes import _attach_h3_block_streamer

    class _Blk(torch.nn.Module):
        def __init__(self, fill_v: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), fill_v, dtype=torch.float32), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Blk(1.0), _Blk(2.0)])

    dm = _DM()

    class _HookMP:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(
                diffusion_model=dm,
                device=torch.device("cpu"),
                model_loaded_weight_memory=0,
                model_offload_buffer_memory=0,
            )
            self.offload_device = torch.device("cpu")
            self.load_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.forced_hooks = None
            self.current_hooks = None
            self.hook_backup = {}

        def model_size(self):
            return 1000

        def unpatch_model(self, *a, **kw):
            pass

        def patch_hooks(self, hooks):
            if hooks is not None:
                if "b1" not in self.hook_backup:
                    self.hook_backup["b1"] = dm.blocks[1].weight.data.clone()
                with torch.no_grad():
                    dm.blocks[1].weight.fill_(float(hooks))
            else:
                self.unpatch_hooks()
            self.current_hooks = hooks

        def unpatch_hooks(self, whitelist_keys_set=None):
            if "b1" in self.hook_backup:
                with torch.no_grad():
                    dm.blocks[1].weight.copy_(self.hook_backup.pop("b1"))
            self.current_hooks = None

        def apply_hooks(self, hooks, transformer_options=None, force_apply=False):
            if self.current_hooks == hooks and (not force_apply or hooks is None):
                if not (hooks is None and "b1" in self.hook_backup):
                    return {}
            self.patch_hooks(hooks)
            return {}

    mp = _HookMP()
    _attach_h3_block_streamer(mp, dm, keep_gpu_blocks=1)
    mp.load(device_to=torch.device("cpu"))
    streamer = mp._orbit_streamer_state["streamer"]

    out = [torch.ones((2, 2))]

    def _step_all():
        out[0] = torch.ones((2, 2))
        streamer.step_blocks(lambda _i, blk: out.__setitem__(0, blk(out[0])))
        return out[0]

    assert torch.allclose(_step_all(), torch.full((2, 2), 2.0))

    # Apply weight hook targeting streamed block 1 -> forward must immediately reflect 4.0!
    mp.apply_hooks(4.0)
    assert torch.allclose(_step_all(), torch.full((2, 2), 4.0))

    # Transition forced_hooks -> None during load() -> must unpatch back to 2.0 and clear hook!
    mp.forced_hooks = None
    mp.load(device_to=torch.device("cpu"))
    assert mp.current_hooks is None
    assert torch.allclose(_step_all(), torch.full((2, 2), 2.0))
    mp.unpatch_model(torch.device("cpu"), unpatch_weights=True)


def test_streamed_dynamic_patcher_hooks_and_deep_clone_size_and_opts(monkeypatch, tmp_path: Path) -> None:
    """Round-10 P2 regressions: dynamic ownership guard + deep clone preserves parent size (no double discount) and H3 opts."""
    import copy
    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.plugins.model_registry as model_reg
    from nodes import OrbitX2VLoadH3UNET

    fake_ckpt = tmp_path / "deep_clone_h3.safetensors"
    fake_ckpt.write_bytes(b"0")
    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(get_full_path_or_raise=lambda _cat, _name: str(fake_ckpt)),
    )
    monkeypatch.setattr(
        model_reg,
        "inspect_safetensors_signature",
        lambda _p: types.SimpleNamespace(num_blocks=50, family_hint="minimax_h3_dense"),
    )
    monkeypatch.setattr(
        model_reg,
        "detect_model_family",
        lambda _s: (types.SimpleNamespace(family_id="minimax_h3_dense"), 1.0),
    )

    class _Blk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Linear(4, 4, bias=False)
            self.attn = types.SimpleNamespace(heads=1, head_dim=4, forward=lambda x, **_kw: x)

    def _make_dm():
        dm = torch.nn.Module()
        dm.blocks = torch.nn.ModuleList([_Blk() for _ in range(50)])
        dm._run_blocks = lambda h, *a, **kw: h
        return dm

    class _DeepCloneableMP:
        def __init__(self, dm=None, size: int = 10000):
            self.size = size
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.model_options = {}
            self.model = types.SimpleNamespace(diffusion_model=dm if dm is not None else _make_dm())

        def model_size(self):
            return self.size

        def clone(self, force_deepcopy: bool = False):
            # Emulate ComfyUI ModelPatcher.clone(): seeds cloned.size from parent.model_size()!
            new_dm = copy.deepcopy(self.model.diffusion_model) if force_deepcopy else self.model.diffusion_model
            return _DeepCloneableMP(dm=new_dm, size=self.model_size())

    monkeypatch.setattr(dense_loader, "load_pruned_diffusion_model", lambda *_a, **_kw: _DeepCloneableMP(size=10000))
    (parent_mp,) = OrbitX2VLoadH3UNET().load_unet(
        "deep_clone_h3.safetensors",
        "default",
        runtime_paradigm="discrete_offload",
        keep_gpu_blocks=7,
        mlp_chunk_size=128,
        sage_fp8_attention=False,
        step_cache_thresh=0.08,
    )
    expected_streamed = int(10000 * min(1.0, (7 + 3.0) / 50))
    assert parent_mp.model_size() == expected_streamed

    deep_cloned = parent_mp.clone(force_deepcopy=True)
    # Cloned patcher must NOT discount streamed VRAM a second time (2000 -> 400)!
    assert deep_cloned.model_size() == expected_streamed
    # Deep clone must re-install chunked MLP and step cache onto the fresh diffusion_model
    assert hasattr(deep_cloned.model.diffusion_model.blocks[0].mlp, "_orbit_orig_mlp_forward")
    assert deep_cloned.model.diffusion_model.blocks[0].mlp.chunk_size == 128
    assert hasattr(deep_cloned.model.diffusion_model, "_orbit_step_cache_orig_run_blocks")

    # Dynamic patchers must retain their own class and lifecycle methods.
    try:
        import comfy.model_patcher as comfy_mp  # type: ignore
        from nodes import _attach_h3_block_streamer

        dyn_mp = object.__new__(comfy_mp.ModelPatcherDynamic)
        dyn_mp.model = types.SimpleNamespace(diffusion_model=_make_dm())
        dyn_mp.load_device = torch.device("cuda", 0)
        dyn_mp.offload_device = torch.device("cpu")
        dyn_mp.size = 1000
        with pytest.raises(RuntimeError, match="static ModelPatcher"):
            _attach_h3_block_streamer(dyn_mp, dyn_mp.model.diffusion_model, keep_gpu_blocks=5)
        assert dyn_mp.is_dynamic()
    except ImportError:
        pass


def test_streamed_sibling_clone_none_hook_handoff_and_zero_repack_fast_path() -> None:
    """Round-12 P1 #1 & P2 #1 regressions: sibling clone None-hook handoff unpatches + sampler fast-path causes 0 repacks."""
    from nodes import _attach_h3_block_streamer

    class _ScaleBlk(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), val, dtype=torch.float32), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ScaleBlk(1.0), _ScaleBlk(2.0)])

    dm = _DM()
    shared_hook_backup: dict[str, torch.Tensor] = {}
    shared_model = types.SimpleNamespace(diffusion_model=dm, current_weight_patches_uuid=None)

    class _SharedHookMP:
        def __init__(self, current_hooks=None) -> None:
            self.model = shared_model
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.is_clip = False
            self.forced_hooks = None
            self.current_hooks = current_hooks
            self.hook_backup = shared_hook_backup

        def model_size(self) -> int:
            return 1000

        def detach(self, unpatch_all: bool = True):
            if unpatch_all:
                self.unpatch_model(self.offload_device, unpatch_weights=True)
            return self.model

        def unpatch_model(self, *a, **kw) -> None:
            pass

        def patch_hooks(self, hooks) -> None:
            if hooks is not None:
                if "b1" not in self.hook_backup:
                    self.hook_backup["b1"] = dm.blocks[1].weight.data.clone()
                with torch.no_grad():
                    dm.blocks[1].weight.fill_(float(hooks))
            else:
                self.unpatch_hooks()
            self.current_hooks = hooks

        def unpatch_hooks(self, whitelist_keys_set=None) -> None:
            if "b1" in self.hook_backup:
                with torch.no_grad():
                    dm.blocks[1].weight.copy_(self.hook_backup.pop("b1"))
            self.current_hooks = None

        def apply_hooks(self, hooks, transformer_options=None, force_apply: bool = False):
            # Exact ComfyUI ModelPatcher.apply_hooks early-return semantics (P1 #1 repro)
            if self.current_hooks == hooks and (not force_apply or (not self.is_clip and hooks is None)):
                return {}
            self.patch_hooks(hooks)
            return {}

        def clone(self):
            return _SharedHookMP(current_hooks=self.current_hooks)

    mp_a = _SharedHookMP()
    _attach_h3_block_streamer(mp_a, dm, keep_gpu_blocks=1)
    # Create shallow sibling B BEFORE applying hook on A (B has current_hooks=None)
    mp_b = mp_a.clone()

    mp_a.load(device_to=torch.device("cpu"))
    streamer = mp_a._orbit_streamer_state["streamer"]
    refresh_calls = 0
    restore_calls = 0
    orig_refresh = streamer.refresh_offloaded_blocks
    orig_restore = streamer.restore_host_refs

    def _tracked_refresh(*a, **kw):
        nonlocal refresh_calls
        refresh_calls += 1
        return orig_refresh(*a, **kw)

    def _tracked_restore(*a, **kw):
        nonlocal restore_calls
        restore_calls += 1
        return orig_restore(*a, **kw)

    streamer.refresh_offloaded_blocks = _tracked_refresh
    streamer.restore_host_refs = _tracked_restore

    # P2 #1: sampler calls apply_hooks(None) on every batch -> 0 repacks & 0 restores
    for _ in range(3):
        mp_a.apply_hooks(None)
    assert refresh_calls == 0
    assert restore_calls == 0
    assert getattr(dm, "_orbit_weight_epoch", 0) == 0

    def _step_all():
        holder = [torch.ones((2, 2))]
        streamer.step_blocks(lambda _i, blk: holder.__setitem__(0, blk(holder[0])))
        return holder[0]

    # Apply hook on A -> active weight = 4.0
    mp_a.apply_hooks(4.0)
    assert refresh_calls == 1
    assert torch.allclose(_step_all(), torch.full((2, 2), 4.0))

    # P1 #1a: Detach A with unpatch_all=False, then load sibling B (forced_hooks=None)
    mp_a.detach(unpatch_all=False)
    mp_b.load(device_to=torch.device("cpu"))
    assert mp_b.hook_backup == {}
    assert mp_a.current_hooks is None
    assert mp_b.current_hooks is None
    assert torch.allclose(_step_all(), torch.full((2, 2), 2.0))

    # P1 #1b: Direct B.apply_hooks(None) fast-path guard while A still holds active hook
    mp_a.apply_hooks(5.0)
    assert torch.allclose(_step_all(), torch.full((2, 2), 5.0))
    mp_b.apply_hooks(None)
    assert mp_b.hook_backup == {}
    assert mp_a.current_hooks is None
    assert torch.allclose(_step_all(), torch.full((2, 2), 2.0))

    mp_b.detach(unpatch_all=True)


def test_streamed_dynamic_detach_step_cache_and_subclass_guards(monkeypatch) -> None:
    """Round-12/14 CPU standalone regressions for dynamic detach + StepCache hook invalidation."""
    from nodes import _attach_h3_block_streamer
    from orbit_x2v.dense.step_cache import install_dense_step_cache

    try:
        import comfy.ldm.minimax.model  # type: ignore  # noqa: F401
        import comfy.model_prefetch  # type: ignore  # noqa: F401
    except ImportError:
        comfy_pkg = sys.modules.get("comfy") or types.ModuleType("comfy")
        comfy_ldm = types.ModuleType("comfy.ldm")
        comfy_mm_pkg = types.ModuleType("comfy.ldm.minimax")
        comfy_mm_model = types.ModuleType("comfy.ldm.minimax.model")
        comfy_mm_model.rope_rotation_table = lambda rf, _dt: rf
        comfy_prefetch = types.ModuleType("comfy.model_prefetch")
        comfy_prefetch.make_prefetch_queue = lambda *_a, **_kw: None
        comfy_prefetch.prefetch_queue_pop = lambda *_a, **_kw: None
        for nm, md in (
            ("comfy", comfy_pkg),
            ("comfy.ldm", comfy_ldm),
            ("comfy.ldm.minimax", comfy_mm_pkg),
            ("comfy.ldm.minimax.model", comfy_mm_model),
            ("comfy.model_prefetch", comfy_prefetch),
        ):
            monkeypatch.setitem(sys.modules, nm, md)

    class _ScaleBlk(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), val, dtype=torch.float32), requires_grad=False)

        def forward(self, h, *_a, **_kw):
            return h * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ScaleBlk(2.0), _ScaleBlk(3.0)])

        def rope_freqs(self, pos_ids, _dev):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    dm = _DM()

    class _DynHookMP:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm, current_weight_patches_uuid="u0")
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = "u0"
            self.forced_hooks = None
            self.current_hooks = None
            self.hook_backup = {}

        def model_size(self) -> int:
            return 1000

        def is_dynamic(self) -> bool:
            return False

        def partially_unload(self, *_a, **_kw):
            return 0

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            # Emulate ModelPatcherDynamic.unpatch_model delegating weights to partially_unload & skipping unpatch_hooks
            if unpatch_weights:
                self.partially_unload(None, 1e32)

        def detach(self, unpatch_all=True):
            if unpatch_all:
                self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)
            return self.model

        def patch_hooks(self, hooks):
            if hooks is not None:
                if "b1" not in self.hook_backup:
                    self.hook_backup["b1"] = dm.blocks[1].weight.data.clone()
                with torch.no_grad():
                    dm.blocks[1].weight.fill_(float(hooks))
            else:
                self.unpatch_hooks()
            self.current_hooks = hooks

        def unpatch_hooks(self, whitelist_keys_set=None):
            if "b1" in self.hook_backup:
                with torch.no_grad():
                    dm.blocks[1].weight.copy_(self.hook_backup.pop("b1"))
            self.current_hooks = None

        def apply_hooks(self, hooks, transformer_options=None, force_apply=False):
            if self.current_hooks == hooks and (not force_apply or hooks is None):
                return {}
            self.patch_hooks(hooks)
            return {}

    dyn_double = _DynHookMP()
    _attach_h3_block_streamer(dyn_double, dm, keep_gpu_blocks=1)
    cache = install_dense_step_cache(
        dyn_double, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10
    )
    try:
        dyn_double.load(device_to=torch.device("cpu"))
        layout = types.SimpleNamespace(position_ids=torch.zeros((1, 1)))
        x = torch.ones((2, 2), dtype=torch.float32)

        # Warm StepCache to 1 cached skip on weight=3.0 (total *6.0)
        assert torch.allclose(dm._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
        assert torch.allclose(dm._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
        assert cache.stats.steps_cached == 1

        # P1 #2: patch_hooks mutates only block 1 -> first forward MUST invalidate stale residual -> 10.0
        dyn_double.apply_hooks(5.0)
        assert torch.allclose(dm._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 10.0))
        assert cache.stats.steps_cached == 1

        # P1 #3: full detach on wrapped dynamic patcher unpatches hooks & clears weight_patches_uuid despite no-op partially_unload
        dyn_double.detach(unpatch_all=True)
        assert dyn_double.hook_backup == {}
        assert dyn_double.current_hooks is None
        assert torch.allclose(dm.blocks[1].weight, torch.full((2, 2), 3.0))
        assert dyn_double.model.current_weight_patches_uuid is None
    finally:
        cache.uninstall()


def test_real_comfyui_integration_lifecycle() -> None:
    """Round-14 P2 #2 + P1 #1/#2/#3/#4 real-ComfyUI integration suite (explicitly skipped only when ComfyUI unavailable)."""
    import copy
    import gc
    import pytest
    import weakref

    comfy_aimdo_ctrl = pytest.importorskip("comfy_aimdo.control")
    if getattr(comfy_aimdo_ctrl, "lib", None) is None:
        comfy_aimdo_ctrl.init()
    comfy_hb = importlib.import_module("comfy_aimdo.host_buffer")
    if getattr(comfy_hb, "lib", None) is None and getattr(comfy_aimdo_ctrl, "lib", None) is not None:
        importlib.reload(comfy_hb)
    comfy_mp = pytest.importorskip("comfy.model_patcher")
    comfy_hooks = pytest.importorskip("comfy.hooks")
    pytest.importorskip("comfy.ldm.minimax.model")

    # ComfyUI also has a top-level nodes.py. Use the actual plugin module.
    _attach_h3_block_streamer = sys.modules[OrbitX2VLoadH3UNET.__module__]._attach_h3_block_streamer
    from orbit_x2v.dense.step_cache import install_dense_step_cache

    class _ScaleBlk(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), val, dtype=torch.float32), requires_grad=False)

        def forward(self, h, *_a, **_kw):
            return h * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self, val: float = 3.0) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ScaleBlk(2.0), _ScaleBlk(val)])

        def rope_freqs(self, pos_ids, _dev):
            return pos_ids

        def _run_blocks(self, h, t_emb, mod_segments, layout, transformer_options):
            for blk in self.blocks:
                h = blk(h, t_emb, mod_segments, None, transformer_options=transformer_options)
            return h

    class _BaseModelWrap(torch.nn.Module):
        def __init__(self, dm_mod) -> None:
            super().__init__()
            self.diffusion_model = dm_mod
            self.device = torch.device("cpu")

        def model_dtype(self):
            return torch.float32

    cpu = torch.device("cpu")
    key = "diffusion_model.blocks.1.weight"
    layout = types.SimpleNamespace(position_ids=torch.zeros((1, 1)))
    x = torch.ones((2, 2), dtype=torch.float32)

    # 1. Static ModelPatcher subclass keeps its own custom hook methods
    class _CustomStaticMP(comfy_mp.ModelPatcher):
        def unpatch_hooks(self, whitelist_keys_set=None):
            return "custom_unpatch_hooks"

        def patch_hook_weight_to_device(self, *a, **kw):
            return "custom_patch_hook_weight"

    dm_static = _DM()
    static_mp = _CustomStaticMP(_BaseModelWrap(dm_static), cpu, cpu, size=1000)
    _attach_h3_block_streamer(static_mp, dm_static, keep_gpu_blocks=1)
    assert static_mp.unpatch_hooks() == "custom_unpatch_hooks"
    assert static_mp.patch_hook_weight_to_device() == "custom_patch_hook_weight"

    # Reject dynamic takeover, then exercise partial load and detach on a static patcher.
    dm_dyn = _DM()
    dyn_real = comfy_mp.ModelPatcherDynamic(_BaseModelWrap(dm_dyn), torch.device("cuda", 0), cpu, size=1000)
    assert type(dyn_real) is comfy_mp.ModelPatcherDynamic
    with pytest.raises(RuntimeError, match="static ModelPatcher"):
        _attach_h3_block_streamer(dyn_real, dm_dyn, keep_gpu_blocks=1)
    assert dyn_real.is_dynamic()
    dyn_real = comfy_mp.ModelPatcher(_BaseModelWrap(dm_dyn), cpu, cpu, size=1000)
    _attach_h3_block_streamer(dyn_real, dm_dyn, keep_gpu_blocks=1)
    assert dyn_real.is_dynamic() is False
    assert dyn_real.partially_load.__func__ is comfy_mp.ModelPatcher.partially_load

    dyn_real.partially_load(cpu, extra_memory=0, force_patch_weights=True)
    assert dyn_real._orbit_streamer_state["streamer"] is not None
    orig_w = dm_dyn.blocks[1].weight.data.clone()
    dyn_real.hook_backup[key] = (orig_w, cpu)
    with torch.no_grad():
        dm_dyn.blocks[1].weight.fill_(7.0)
    dyn_real.detach(unpatch_all=True)
    assert dyn_real.hook_backup == {}
    assert torch.allclose(dm_dyn.blocks[1].weight, torch.full((2, 2), 3.0))

    # 3. P1 #1: Standalone DenseStepCache + pre-existing sibling mutating same HookGroup via force_apply=True
    dm_sc = _DM()
    mp_a = comfy_mp.ModelPatcher(_BaseModelWrap(dm_sc), cpu, cpu, size=1000)
    mp_pre = mp_a.clone()
    sc = install_dense_step_cache(mp_a, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10)
    try:
        hg = comfy_hooks.HookGroup()
        mp_pre.hook_mode = comfy_hooks.EnumHookMode.MinVram
        mp_pre.cached_hook_patches[hg] = {key: (torch.full((2, 2), 5.0), cpu)}
        mp_pre.apply_hooks(hg)
        assert torch.allclose(dm_sc._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 10.0))

        mp_pre.cached_hook_patches[hg] = {key: (torch.full((2, 2), 8.0), cpu)}
        mp_pre.apply_hooks(hg, force_apply=True)
        assert torch.allclose(dm_sc._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 16.0))
        mp_pre.apply_hooks(None)
        assert torch.allclose(dm_sc._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
    finally:
        sc.uninstall()

    # 4. P1 #2: Real clone isolation distinguishes fresh unhooked override vs copied hooked override
    dm_ov = _DM()
    src_mp = comfy_mp.ModelPatcher(_BaseModelWrap(dm_ov), cpu, cpu, size=1000)
    _attach_h3_block_streamer(src_mp, dm_ov, keep_gpu_blocks=1)
    hg2 = comfy_hooks.HookGroup()
    src_mp.hook_mode = comfy_hooks.EnumHookMode.MinVram
    src_mp.cached_hook_patches[hg2] = {key: (torch.full((2, 2), 5.0), cpu)}
    src_mp.apply_hooks(hg2)
    assert torch.allclose(dm_ov.blocks[1].weight, torch.full((2, 2), 5.0))

    # Case A: Fresh unhooked override (weight=3.0) clears clone's hook_backup without clearing source's
    fresh_unhooked = comfy_mp.ModelPatcher(_BaseModelWrap(_DM(3.0)), cpu, cpu, size=1000).get_clone_model_override()
    cln_fresh = src_mp.clone(model_override=fresh_unhooked)
    assert cln_fresh.hook_backup == {}
    assert key in src_mp.hook_backup
    cln_fresh.load(cpu)
    assert key in src_mp.hook_backup

    # Case B: Copied hooked override (weight=5.0) retains an independent backup so apply_hooks(None) restores 5->3
    copied_hooked = comfy_mp.ModelPatcher(_BaseModelWrap(_DM(5.0)), cpu, cpu, size=1000).get_clone_model_override()
    cln_copied = src_mp.clone(model_override=copied_hooked)
    assert cln_copied.hook_backup is not src_mp.hook_backup
    assert key in cln_copied.hook_backup
    cln_copied.apply_hooks(None)
    assert torch.allclose(cln_copied.model.diffusion_model.blocks[1].weight, torch.full((2, 2), 3.0))
    assert key in src_mp.hook_backup
    src_mp.apply_hooks(None)
    assert torch.allclose(dm_ov.blocks[1].weight, torch.full((2, 2), 3.0))

    # Case C (Round-17 P1): Mixed-key override missing a hooked key must NOT crash on apply_hooks(None)
    class _TwoBlkDM(_DM):
        def __init__(self, val: float = 3.0) -> None:
            super().__init__(val)
            self.extra = torch.nn.Parameter(torch.ones((1,), dtype=torch.float32), requires_grad=False)

    class _SingleBlkDM(torch.nn.Module):
        def __init__(self, val: float = 3.0) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ScaleBlk(val)])
            self.extra = torch.nn.Parameter(torch.ones((1,), dtype=torch.float32), requires_grad=False)

    dm_two = _TwoBlkDM(3.0)
    src_two = comfy_mp.ModelPatcher(_BaseModelWrap(dm_two), cpu, cpu, size=1000)
    _attach_h3_block_streamer(src_two, dm_two, keep_gpu_blocks=1)
    k0 = "diffusion_model.blocks.0.weight"
    hg_two = comfy_hooks.HookGroup()
    src_two.hook_mode = comfy_hooks.EnumHookMode.MinVram
    src_two.cached_hook_patches[hg_two] = {
        k0: (torch.full((2, 2), 5.0), cpu),
        key: (torch.full((2, 2), 5.0), cpu),
    }
    src_two.apply_hooks(hg_two)
    assert k0 in src_two.hook_backup and key in src_two.hook_backup
    partial_override = comfy_mp.ModelPatcher(_BaseModelWrap(_SingleBlkDM(5.0)), cpu, cpu, size=1000).get_clone_model_override()
    cln_partial = src_two.clone(model_override=partial_override)
    assert key not in cln_partial.hook_backup
    assert k0 in cln_partial.hook_backup
    cln_partial.apply_hooks(None)
    assert torch.allclose(cln_partial.model.diffusion_model.blocks[0].weight, torch.full((2, 2), 2.0))
    src_two.apply_hooks(None)

    # Case D (Round-17 P1): EnumHookMode.MaxSpeed cached_hook_patches cleared on !same_dm clone
    dm_ms = _DM(3.0)
    src_ms = comfy_mp.ModelPatcher(_BaseModelWrap(dm_ms), cpu, cpu, size=1000)
    _attach_h3_block_streamer(src_ms, dm_ms, keep_gpu_blocks=1)
    src_ms.hook_mode = comfy_hooks.EnumHookMode.MaxSpeed
    wh_ms = comfy_hooks.WeightHook(strength_model=1.0)
    wh_ms.need_weight_init = False
    wh_ms.weights = {key: ("diff", (torch.full((2, 2), 2.0),))}
    hg_ms = comfy_hooks.HookGroup()
    src_ms.add_hook_patches(hook=wh_ms, patches=wh_ms.weights, strength_patch=1.0)
    hg_ms.add(wh_ms)
    src_ms.apply_hooks(hg_ms)
    assert torch.allclose(dm_ms.blocks[1].weight, torch.full((2, 2), 5.0))
    override_11 = comfy_mp.ModelPatcher(_BaseModelWrap(_DM(11.0)), cpu, cpu, size=1000).get_clone_model_override()
    cln_ms = src_ms.clone(model_override=override_11)
    assert cln_ms.cached_hook_patches == {}
    cln_ms.apply_hooks(hg_ms)
    assert torch.allclose(cln_ms.model.diffusion_model.blocks[1].weight, torch.full((2, 2), 13.0))
    assert torch.allclose(src_ms.cached_hook_patches[hg_ms][key][0], torch.full((2, 2), 5.0))
    src_ms.apply_hooks(None)
    cln_ms.apply_hooks(None)

    # 5. P1 #3: match_multigpu_clones shares one canonical streamer state between m and n
    dm_mgpu = _DM()
    base_mgpu = comfy_mp.ModelPatcher(_BaseModelWrap(dm_mgpu), cpu, cpu, size=1000)
    _attach_h3_block_streamer(base_mgpu, dm_mgpu, keep_gpu_blocks=1)
    sec_dm = _DM()
    sec_override = comfy_mp.ModelPatcher(_BaseModelWrap(sec_dm), cpu, cpu, size=1000).get_clone_model_override()
    m_mgpu = base_mgpu.clone(model_override=sec_override)
    m_mgpu.load(cpu)
    base_mgpu.set_additional_models("multigpu", [m_mgpu])
    base_mgpu.match_multigpu_clones()
    n_mgpu = base_mgpu.get_additional_models_with_key("multigpu")[0]
    assert n_mgpu._orbit_streamer_state is m_mgpu._orbit_streamer_state
    n_mgpu.load(cpu)
    m_mgpu.detach(unpatch_all=True)
    assert n_mgpu._orbit_streamer_state["streamer"] is not None
    assert getattr(n_mgpu.model.diffusion_model, "_orbit_block_streamer", None) is not None
    n_mgpu.detach(unpatch_all=True)
    assert n_mgpu._orbit_streamer_state["streamer"] is None

    # 6. P1 #4: Loaded, step-cached (thresh=0.1) streamed fresh clone must be GC-collected without retention
    dm_gc_base = _DM()
    gc_parent = comfy_mp.ModelPatcher(_BaseModelWrap(dm_gc_base), cpu, cpu, size=1000)
    _attach_h3_block_streamer(
        gc_parent, dm_gc_base, keep_gpu_blocks=1, _exec_opts={"step_cache_thresh": 0.1}
    )
    fresh_override = comfy_mp.ModelPatcher(_BaseModelWrap(_DM()), cpu, cpu, size=1000).get_clone_model_override()
    fresh_clone = gc_parent.clone(model_override=fresh_override)
    fresh_clone.load(cpu)
    clone_wr = weakref.ref(fresh_clone)
    clone_state = fresh_clone._orbit_streamer_state
    del fresh_clone
    gc.collect()
    assert clone_wr() is None
    assert clone_state["streamer"] is None

    # 7. P1 #1 (Round-15): torch.inference_mode() weights + real ModelPatcher hooks never crash on _version
    with torch.inference_mode():
        dm_inf = _DM()
        mp_inf = comfy_mp.ModelPatcher(_BaseModelWrap(dm_inf), cpu, cpu, size=1000)
        sc_inf = install_dense_step_cache(
            mp_inf, thresh=0.1, warmup_steps=1, tail_steps=0, max_consecutive_skips=4, total_steps=10
        )
        try:
            assert torch.allclose(dm_inf._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
            assert torch.allclose(dm_inf._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
            hg_inf = comfy_hooks.HookGroup()
            mp_inf.hook_mode = comfy_hooks.EnumHookMode.MinVram
            mp_inf.cached_hook_patches[hg_inf] = {key: (torch.full((2, 2), 5.0), cpu)}
            mp_inf.apply_hooks(hg_inf)
            assert torch.allclose(dm_inf._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 10.0))
            mp_inf.apply_hooks(None)
            assert torch.allclose(dm_inf._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
        finally:
            sc_inf.uninstall()

    # 8. P1 #2 (Round-15): Copied quantized override with identical _qdata and different _params.scale restores scale cleanly
    try:
        from comfy_kitchen.tensor import QuantizedTensor, TensorCoreFP8Layout  # type: ignore

        q_raw = torch.ones((2, 2), dtype=torch.bfloat16).to(torch.float8_e4m3fn)

        def _make_qt_mp(scale_val: float):
            dm_q = _DM()
            qt = QuantizedTensor(
                q_raw.clone(),
                "TensorCoreFP8Layout",
                TensorCoreFP8Layout.Params(
                    scale=torch.tensor(scale_val, dtype=torch.float32),
                    orig_dtype=torch.bfloat16,
                    orig_shape=(2, 2),
                ),
            )
            dm_q.blocks[1].weight = torch.nn.Parameter(qt, requires_grad=False)
            return comfy_mp.ModelPatcher(_BaseModelWrap(dm_q), cpu, cpu, size=1000)

        q_src = _make_qt_mp(2.0)
        _attach_h3_block_streamer(q_src, q_src.model.diffusion_model, keep_gpu_blocks=1)
        hg_q = comfy_hooks.HookGroup()
        q_bk = QuantizedTensor(
            q_raw.clone(),
            "TensorCoreFP8Layout",
            TensorCoreFP8Layout.Params(
                scale=torch.tensor(1.0, dtype=torch.float32),
                orig_dtype=torch.bfloat16,
                orig_shape=(2, 2),
            ),
        )
        q_src.hook_backup[key] = (q_bk, cpu)
        q_src.current_hooks = hg_q

        # Copied quantized override has identical _qdata but scale=2.0 vs backup scale=1.0 -> backup MUST be preserved independently!
        q_cln = q_src.clone(model_override=_make_qt_mp(2.0).get_clone_model_override())
        assert q_cln.hook_backup is not q_src.hook_backup
        assert key in q_cln.hook_backup
        assert torch.allclose(q_cln.hook_backup[key][0]._params.scale, torch.tensor(1.0))
        assert q_cln.current_hooks == hg_q
        q_cln.apply_hooks(None)
        assert q_cln.hook_backup == {}
        assert q_cln.current_hooks is None
        assert key in q_src.hook_backup
        assert torch.allclose(q_src.hook_backup[key][0]._params.scale, torch.tensor(1.0))
        q_src.apply_hooks(None)
        assert q_src.hook_backup == {}
    except ImportError:
        pass

    # 9. P1 #1/#3 (Round-15/16): copy.deepcopy(model) override does NOT inherit streamer state, corrupt memory, or use broken slot bindings
    dm_dc_src = _DM()
    dc_src = comfy_mp.ModelPatcher(_BaseModelWrap(dm_dc_src), cpu, cpu, size=1000)
    _attach_h3_block_streamer(dc_src, dm_dc_src, keep_gpu_blocks=1)
    dc_src.load(cpu)
    assert torch.allclose(dm_dc_src._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
    expected_mem = dc_src.model.model_loaded_weight_memory
    assert expected_mem > 0

    copied_model = copy.deepcopy(dc_src.model)
    dc_cln = dc_src.clone(model_override=(copied_model, ({}, {}, {}, set())))
    assert dc_cln._orbit_streamer_state is not dc_src._orbit_streamer_state
    dc_cln.load(cpu)
    # Zero unused slot arena on dc_cln to detect any broken copied bindings
    cln_streamer = dc_cln._orbit_streamer_state["streamer"]
    for arena in getattr(cln_streamer, "slot_arenas", ()):
        arena.zero_()
    assert torch.allclose(dc_cln.model.diffusion_model._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
    dc_cln.detach(unpatch_all=True)
    assert dc_src.model.model_loaded_weight_memory == expected_mem
    assert dc_src._orbit_streamer_state["streamer"] is not None
    assert torch.allclose(dm_dc_src._run_blocks(x.clone(), None, None, layout, {}), torch.full((2, 2), 6.0))
    dc_src.detach(unpatch_all=True)

    # 10. P1 #2 (Round-16): Per-key backup ownership ignores independently supplied weights in mixed overrides
    dm_mix = _DM(3.0)
    mix_src = comfy_mp.ModelPatcher(_BaseModelWrap(dm_mix), cpu, cpu, size=1000)
    _attach_h3_block_streamer(mix_src, dm_mix, keep_gpu_blocks=1)
    with torch.no_grad():
        dm_mix.blocks[0].weight.fill_(5.0)
        dm_mix.blocks[1].weight.fill_(7.0)
    k0 = "diffusion_model.blocks.0.weight"
    mix_src.hook_backup[k0] = (torch.full((2, 2), 2.0), cpu)
    mix_src.hook_backup[key] = (torch.full((2, 2), 3.0), cpu)
    hg_mix = comfy_hooks.HookGroup()
    mix_src.current_hooks = hg_mix

    # Override has blocks.0=5.0 (copied from hooked source) & blocks.1=11.0 (independently supplied!)
    ov_dm = _DM(11.0)
    with torch.no_grad():
        ov_dm.blocks[0].weight.fill_(5.0)
    mix_ov = comfy_mp.ModelPatcher(_BaseModelWrap(ov_dm), cpu, cpu, size=1000).get_clone_model_override()
    mix_cln = mix_src.clone(model_override=mix_ov)
    assert k0 in mix_cln.hook_backup
    assert key not in mix_cln.hook_backup
    mix_cln.apply_hooks(None)
    assert torch.allclose(ov_dm.blocks[0].weight, torch.full((2, 2), 2.0))
    assert torch.allclose(ov_dm.blocks[1].weight, torch.full((2, 2), 11.0))


def test_lingbot_sampler_reopens_closed_handle_after_release_after(monkeypatch) -> None:
    """Round-14 P1 #5 regression: OrbitX2VLingBotSampler reopens closed cached handle transparently."""
    import nodes as nodes_mod
    import orbit_x2v.scheduler as sched_mod

    load_calls = 0

    class _FakeStagePipe:
        device = torch.device("cpu")

        def encode_prompts(self, *_a, **_kw):
            return torch.zeros((1, 1)), torch.ones((1, 1)), torch.zeros((1, 1)), torch.ones((1, 1))

        def decode_latents(self, *_a, **_kw):
            return torch.zeros((1, 5, 16, 16, 3))

    class _FakeAdapter:
        def __init__(self) -> None:
            self._closed = False
            self.engine = types.SimpleNamespace(stats={})
            self.step_cache = types.SimpleNamespace(stats={})

        def close(self) -> None:
            self._closed = True

    class _FakeRunner:
        def __init__(self, _sched) -> None:
            pass

        def run(self, moe_adapter, latents, **_kw):
            if moe_adapter._closed:
                raise RuntimeError("used closed adapter")
            return latents, {"steps": 1}

    def _fake_load_pipeline(self, **kwargs):
        nonlocal load_calls
        load_calls += 1
        return (
            nodes_mod.OrbitLingBotHandle(
                stage_pipe=_FakeStagePipe(),
                adapter=_FakeAdapter(),
                scheduler=object(),
                model_root=kwargs.get("model_root", "dummy"),
                loader_kwargs=dict(kwargs),
                closed=False,
            ),
        )

    monkeypatch.setattr(sched_mod, "MoEDenoiseRunner", _FakeRunner)
    monkeypatch.setattr(nodes_mod.OrbitX2VLingBotLoader, "load_pipeline", _fake_load_pipeline)

    loader_kwargs = {
        "model_root": "dummy",
        "hf_mirror": "auto (follow env)",
        "vram_budget_gb": 16.0,
        "precision_mode": "fast",
        "step_cache_thresh": 0.05,
        "attn_backend": "auto",
        "kernel_mode": "fused_w4a16",
        "fuse_adaln": True,
        "fuse_qk_rope": True,
        "vae_tiling": True,
        "moe_top_k": 0,
    }
    (handle,) = nodes_mod.OrbitX2VLingBotLoader().load_pipeline(**loader_kwargs)
    assert load_calls == 1

    sampler = nodes_mod.OrbitX2VLingBotSampler()
    imgs1, _, _ = sampler.generate(
        handle,
        "test",
        "",
        256,
        256,
        5,
        4,
        3.0,
        3.0,
        42,
        False,
        False,
        "out",
        24,
        release_after=True,
    )
    assert imgs1.shape[0] == 5
    assert handle.closed is True

    # Reusing the ComfyUI-cached handle after release_after=True reopens automatically without error
    imgs2, _, _ = sampler.generate(
        handle,
        "test",
        "",
        256,
        256,
        5,
        4,
        3.0,
        3.0,
        43,
        False,
        False,
        "out",
        24,
        release_after=False,
    )
    assert load_calls == 2
    assert handle.closed is False
    assert imgs2.shape[0] == 5


def test_round13_resident_sibling_deep_clone_partially_load_and_cyclic_gc() -> None:
    """Round-13 P1 #1/#3/#4 & P2 #2 regressions: resident sibling None-hooks, deep clone isolation, partially_load owner tracking, cyclic GC detach."""
    import copy
    import gc
    from nodes import _attach_h3_block_streamer, _wrap_h3_nonstreamed_clone

    class _Blk(torch.nn.Module):
        def __init__(self, val: float) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((2, 2), val, dtype=torch.float32), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight.mean()

    class _DM(torch.nn.Module):
        def __init__(self, val: float = 3.0) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_Blk(1.0), _Blk(val)])

    class _FullLifecycleMP:
        def __init__(self, dm_mod, model_obj=None, hook_backup=None, current_hooks=None) -> None:
            self.model = (
                model_obj
                if model_obj is not None
                else types.SimpleNamespace(
                    diffusion_model=dm_mod,
                    current_weight_patches_uuid=None,
                    model_lowvram=False,
                    model_loaded_weight_memory=0,
                )
            )
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.is_clip = False
            self.forced_hooks = None
            self.current_hooks = current_hooks
            self.hook_backup = hook_backup if hook_backup is not None else {}

        def model_size(self) -> int:
            return 1000

        def patch_hooks(self, hooks) -> None:
            dm_local = self.model.diffusion_model
            hk_key = "diffusion_model.blocks.1.weight"
            if hooks is not None:
                if hk_key not in self.hook_backup:
                    self.hook_backup[hk_key] = (dm_local.blocks[1].weight.data.clone(), torch.device("cpu"))
                with torch.no_grad():
                    dm_local.blocks[1].weight.fill_(float(hooks))
            else:
                self.unpatch_hooks()
            self.current_hooks = hooks

        def unpatch_hooks(self, whitelist_keys_set=None) -> None:
            dm_local = self.model.diffusion_model
            hk_key = "diffusion_model.blocks.1.weight"
            if hk_key in self.hook_backup:
                with torch.no_grad():
                    dm_local.blocks[1].weight.copy_(self.hook_backup.pop(hk_key)[0])
            self.current_hooks = None

        def apply_hooks(self, hooks, transformer_options=None, force_apply: bool = False):
            if self.current_hooks == hooks and (not force_apply or (not self.is_clip and hooks is None)):
                return {}
            self.patch_hooks(hooks)
            return {}

        def load(self, device_to=None, **_kw):
            self.model.model_loaded_weight_memory = self.model_size()
            self.apply_hooks(self.forced_hooks, force_apply=True)

        def partially_load(self, device_to, extra_memory: int = 0, force_patch_weights: bool = False):
            # ComfyUI ModelPatcher.partially_load already-loaded early-return path
            if not self.model.model_lowvram and self.model.model_loaded_weight_memory > 0:
                self.apply_hooks(self.forced_hooks, force_apply=True)
                return 0
            self.load(device_to=device_to)
            return self.model.model_loaded_weight_memory

        def unpatch_model(self, device_to=None, unpatch_weights: bool = True) -> None:
            if unpatch_weights:
                self.unpatch_hooks()
                self.model.model_loaded_weight_memory = 0

        def detach(self, unpatch_all: bool = True):
            if unpatch_all:
                self.unpatch_model(self.offload_device, unpatch_weights=True)
            return self.model

        def clone(self, model_override=None):
            # Emulate ModelPatcher.clone(): shares hook_backup dict even on fresh/copied model_override!
            if model_override == "fresh_unhooked":
                new_model = types.SimpleNamespace(
                    diffusion_model=_DM(3.0),
                    current_weight_patches_uuid=None,
                    model_lowvram=False,
                    model_loaded_weight_memory=0,
                )
            elif model_override == "fresh":
                new_model = types.SimpleNamespace(
                    diffusion_model=copy.deepcopy(self.model.diffusion_model),
                    current_weight_patches_uuid=None,
                    model_lowvram=False,
                    model_loaded_weight_memory=0,
                )
            else:
                new_model = self.model
            return _FullLifecycleMP(
                new_model.diffusion_model,
                model_obj=new_model,
                hook_backup=self.hook_backup,
                current_hooks=self.current_hooks,
            )

    hk_key = "diffusion_model.blocks.1.weight"

    # 1. P1 #1 on resident non-streamed sibling clones: B.apply_hooks(None) must restore shared weight
    dm_res = _DM(3.0)
    res_a = _FullLifecycleMP(dm_res)
    _wrap_h3_nonstreamed_clone(res_a)
    res_b = res_a.clone()
    res_a.apply_hooks(5.0)
    assert torch.allclose(dm_res.blocks[1].weight, torch.full((2, 2), 5.0))
    res_b.apply_hooks(None)
    assert res_a.hook_backup == {}
    assert res_a.current_hooks is None
    assert torch.allclose(dm_res.blocks[1].weight, torch.full((2, 2), 3.0))

    # 2. P1 #2/#3: Deep clone isolates BOTH fresh unhooked override AND copied hooked override from source
    res_a.apply_hooks(5.0)
    res_unhooked = res_a.clone(model_override="fresh_unhooked")
    assert res_unhooked.hook_backup == {}
    assert hk_key in res_a.hook_backup
    res_unhooked.load()
    assert hk_key in res_a.hook_backup

    res_copied = res_a.clone(model_override="fresh")
    assert res_copied.hook_backup is not res_a.hook_backup
    res_copied.load()
    assert torch.allclose(res_copied.model.diffusion_model.blocks[1].weight, torch.full((2, 2), 3.0))
    assert hk_key in res_a.hook_backup
    res_a.apply_hooks(None)
    assert torch.allclose(dm_res.blocks[1].weight, torch.full((2, 2), 3.0))

    # Streamed deep clone isolation (fresh unhooked AND copied hooked)
    dm_src = _DM(3.0)
    str_a = _FullLifecycleMP(dm_src)
    _attach_h3_block_streamer(str_a, dm_src, keep_gpu_blocks=1)
    str_a.load(device_to=torch.device("cpu"))
    str_a.apply_hooks(5.0)
    str_unhooked = str_a.clone(model_override="fresh_unhooked")
    assert str_unhooked.hook_backup == {}
    str_unhooked.load(device_to=torch.device("cpu"))
    assert hk_key in str_a.hook_backup

    str_copied = str_a.clone(model_override="fresh")
    assert str_copied.hook_backup is not str_a.hook_backup
    str_copied.load(device_to=torch.device("cpu"))
    assert torch.allclose(str_copied.model.diffusion_model.blocks[1].weight, torch.full((2, 2), 3.0))
    assert hk_key in str_a.hook_backup
    str_a.apply_hooks(None)
    assert torch.allclose(dm_src.blocks[1].weight, torch.full((2, 2), 3.0))
    str_unhooked.detach(unpatch_all=True)
    str_copied.detach(unpatch_all=True)

    # 3. P1 #4: B.partially_load() early return registers B so A.detach(unpatch_all=True) keeps B's streamer alive
    str_b = str_a.clone()
    str_a.partially_load(torch.device("cpu"))
    assert str_a._orbit_streamer_state["streamer"] is not None
    str_a.detach(unpatch_all=False)
    str_b.partially_load(torch.device("cpu"))
    str_a.detach(unpatch_all=True)
    assert str_b._orbit_streamer_state["streamer"] is not None
    str_b.detach(unpatch_all=True)
    assert str_b._orbit_streamer_state["streamer"] is None

    # 4. P2 #2: Cyclic GC detach with cleared weakref must NOT raise unraisable TypeError
    class _CyclicMP(_FullLifecycleMP):
        def __del__(self):
            self.detach(unpatch_all=False)

    dm_gc = _DM(3.0)
    cyc_mp = _CyclicMP(dm_gc)
    _attach_h3_block_streamer(cyc_mp, dm_gc, keep_gpu_blocks=1)
    cyc_mp.load(device_to=torch.device("cpu"))
    cyc_state = cyc_mp._orbit_streamer_state
    cyc_mp._self_cycle = cyc_mp

    unraisable_errors = []
    orig_unraisable = sys.unraisablehook
    sys.unraisablehook = lambda args: unraisable_errors.append(args)
    try:
        del cyc_mp
        gc.collect()
    finally:
        sys.unraisablehook = orig_unraisable
    assert unraisable_errors == []
    assert cyc_state["streamer"] is None


def test_lingbot_sampler_mp4_path_containment_and_hf_mirror_endpoint(monkeypatch, tmp_path: Path) -> None:
    """Round-15/16 P0/P1/P2 regressions: trust gate, HF endpoint, MP4 containment, and release_after cleanup on error."""
    import nodes as nodes_mod
    import orbit_x2v.scheduler as sched_mod
    import pytest

    # P0 #1 + P2 #1: untrusted repo rejected; admin-trusted repo forwards explicit endpoint to snapshot_download
    dl_calls: list[tuple[str, dict]] = []

    def _fake_snapshot_download(repo_id: str, endpoint: str | None = None, **_kw):
        dl_calls.append((repo_id, {"endpoint": endpoint}))
        return str(tmp_path)

    hf_mod = types.ModuleType("huggingface_hub")
    hf_mod.snapshot_download = _fake_snapshot_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf_mod)
    monkeypatch.delenv("ORBIT_X2V_ALLOW_UNTRUSTED_CUSTOM_CODE", raising=False)
    monkeypatch.delenv("ORBIT_X2V_TRUSTED_MODEL_ROOTS", raising=False)

    with pytest.raises(PermissionError, match="Untrusted"):
        nodes_mod._resolve_model_root("attacker/evil-repo", hf_mirror="https://hf-mirror.com (China Mirror)")

    monkeypatch.setenv("ORBIT_X2V_TRUSTED_MODEL_ROOTS", "org/nonexistent-repo")
    resolved = nodes_mod._resolve_model_root("org/nonexistent-repo", hf_mirror="https://hf-mirror.com (China Mirror)")
    assert resolved == tmp_path
    assert dl_calls == [("org/nonexistent-repo", {"endpoint": "https://hf-mirror.com"})]

    # P1 #4 & P2 #1: MP4 export containment + release_after=True still closes handle even when export/prefix raises
    out_dir = tmp_path / "comfy_out"
    out_dir.mkdir()
    monkeypatch.setattr(nodes_mod, "_get_comfy_output_dir", lambda: out_dir)
    exported: list[str] = []
    diff_pkg = types.ModuleType("diffusers")
    diff_utils = types.ModuleType("diffusers.utils")
    diff_utils.export_to_video = lambda _frames, path_str, fps=24: exported.append(path_str)
    diff_pkg.utils = diff_utils
    monkeypatch.setitem(sys.modules, "diffusers", diff_pkg)
    monkeypatch.setitem(sys.modules, "diffusers.utils", diff_utils)

    class _FakeStagePipe:
        device = torch.device("cpu")

        def encode_prompts(self, *_a, **_kw):
            return torch.zeros((1, 1)), torch.ones((1, 1)), torch.zeros((1, 1)), torch.ones((1, 1))

        def decode_latents(self, *_a, **_kw):
            return torch.zeros((1, 5, 16, 16, 3))

    class _FakeAdapter:
        def __init__(self) -> None:
            self._closed = False
            self.engine = types.SimpleNamespace(stats={})
            self.step_cache = types.SimpleNamespace(stats={})

        def close(self) -> None:
            self._closed = True

    class _FakeRunner:
        def __init__(self, _sched) -> None:
            pass

        def run(self, moe_adapter, latents, **_kw):
            return latents, {"steps": 1}

    monkeypatch.setattr(sched_mod, "MoEDenoiseRunner", _FakeRunner)
    sampler = nodes_mod.OrbitX2VLingBotSampler()

    for bad_prefix in ("/tmp/evil", "../escape", "sub/../../outside", "bad\x00name"):
        bad_handle = nodes_mod.OrbitLingBotHandle(
            stage_pipe=_FakeStagePipe(),
            adapter=_FakeAdapter(),
            scheduler=object(),
            model_root=str(tmp_path),
        )
        with pytest.raises(ValueError, match="output_filename_prefix"):
            sampler.generate(bad_handle, "t", "", 256, 256, 5, 4, 3.0, 3.0, 1, False, True, bad_prefix, 24, True)
        assert bad_handle.closed is True

    # Export failure after denoising still closes handle when release_after=True
    fail_handle = nodes_mod.OrbitLingBotHandle(
        stage_pipe=_FakeStagePipe(),
        adapter=_FakeAdapter(),
        scheduler=object(),
        model_root=str(tmp_path),
    )
    monkeypatch.setattr(diff_utils, "export_to_video", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("disk full")))
    with pytest.raises(RuntimeError, match="disk full"):
        sampler.generate(fail_handle, "t", "", 256, 256, 5, 4, 3.0, 3.0, 2, False, True, "shot", 24, True)
    assert fail_handle.closed is True

    # Valid relative prefix works cleanly
    monkeypatch.setattr(diff_utils, "export_to_video", lambda _frames, path_str, fps=24: exported.append(path_str))
    ok_handle = nodes_mod.OrbitLingBotHandle(
        stage_pipe=_FakeStagePipe(),
        adapter=_FakeAdapter(),
        scheduler=object(),
        model_root=str(tmp_path),
    )
    _imgs, mp4_path, _ = sampler.generate(ok_handle, "t", "", 256, 256, 5, 4, 3.0, 3.0, 7, False, True, "nested/shot", 24, False)
    assert Path(mp4_path).resolve().is_relative_to(out_dir.resolve())
    assert exported == [mp4_path]


def test_lingbot_loader_trust_policy_and_runtime_module_eviction(monkeypatch, tmp_path: Path) -> None:
    """Round-16 P0 #1 & P2 #2 regressions: block untrusted local/repo roots and evict stale runtime modules on switch."""
    import nodes as nodes_mod
    import pytest

    monkeypatch.delenv("ORBIT_X2V_ALLOW_UNTRUSTED_CUSTOM_CODE", raising=False)
    monkeypatch.delenv("ORBIT_X2V_TRUSTED_MODEL_ROOTS", raising=False)

    evil_dir = tmp_path / "untrusted_lingbot"
    evil_dir.mkdir()
    (evil_dir / "lingbot_sdnq_runtime.py").write_text("MARKER = 'evil'\n", encoding="utf-8")

    loader = nodes_mod.OrbitX2VLingBotLoader()
    # 1. Untrusted local directory blocked before adding sys.path or importing
    with pytest.raises(PermissionError, match="Untrusted local LingBot"):
        loader.load_pipeline(str(evil_dir), "auto (follow env)", 16.0, "fast", 0.0, "auto", "fused_w4a16", True, True, True, 0)
    assert str(evil_dir.resolve()) not in sys.path

    # 2. Directory under ComfyUI registered folder_paths.models_dir is allowed cleanly
    models_root = tmp_path / "comfy_models"
    dir_a = models_root / "lingbot_a"
    dir_b = models_root / "lingbot_b"
    for d, marker in ((dir_a, "ROOT_A"), (dir_b, "ROOT_B")):
        d.mkdir(parents=True)
        (d / "lingbot_sdnq_runtime.py").write_text(f"ROOT_MARKER = {marker!r}\n", encoding="utf-8")
        pkg = d / "lingbot_video"
        pkg.mkdir()
        (pkg / "__init__.py").write_text("", encoding="utf-8")
        (pkg / "pipeline_lingbot_video.py").write_text(
            f"PIPE_MARKER = {marker!r}\nDEFAULT_NEGATIVE_PROMPT = 'NEG_' + {marker!r}\n",
            encoding="utf-8",
        )

    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(models_dir=str(models_root), get_folder_paths=lambda _cat: []),
    )
    nodes_mod._assert_trusted_model_root(str(dir_a))
    nodes_mod._assert_trusted_model_root(str(dir_b))

    # 3. Switching code roots evicts old lingbot_sdnq_runtime & lingbot_video modules cleanly
    prev_sys_path = list(sys.path)
    prev_active = nodes_mod._ACTIVE_LINGBOT_CODE_ROOT
    import orbit_x2v.adapters.lingbot as lingbot_mod

    prev_core_active = lingbot_mod._ACTIVE_LINGBOT_RUNTIME_ROOT
    try:
        nodes_mod._activate_lingbot_code_root(dir_a)
        import lingbot_sdnq_runtime as rt1  # type: ignore
        import lingbot_video.pipeline_lingbot_video as plv1  # type: ignore

        assert rt1.ROOT_MARKER == "ROOT_A"
        assert plv1.PIPE_MARKER == "ROOT_A"

        nodes_mod._activate_lingbot_code_root(dir_b)
        assert str(dir_a.resolve()) not in sys.path
        assert sys.path[0] == str(dir_b.resolve())
        import lingbot_sdnq_runtime as rt2  # type: ignore
        import lingbot_video.pipeline_lingbot_video as plv2  # type: ignore

        assert rt2.ROOT_MARKER == "ROOT_B"
        assert plv2.PIPE_MARKER == "ROOT_B"

        # 4. Round-17 P2: Closed handle A re-sampled while root B active reactivates A BEFORE DEFAULT_NEGATIVE_PROMPT
        import orbit_x2v.scheduler as sched_mod

        encoded_negs: list[str] = []

        class _PipeA:
            device = torch.device("cpu")

            def encode_prompts(self, _p, neg, **_kw):
                encoded_negs.append(neg)
                return torch.zeros((1, 1)), torch.ones((1, 1)), torch.zeros((1, 1)), torch.ones((1, 1))

            def decode_latents(self, *_a, **_kw):
                return torch.zeros((1, 5, 16, 16, 3))

        class _AdaptA:
            def __init__(self) -> None:
                self._closed = False
                self.engine = types.SimpleNamespace(stats={})
                self.step_cache = types.SimpleNamespace(stats={})

            def close(self) -> None:
                self._closed = True

        class _RunA:
            def __init__(self, _s) -> None:
                pass

            def run(self, moe_adapter, latents, **_kw):
                return latents, {"steps": 1}

        monkeypatch.setattr(sched_mod, "MoEDenoiseRunner", _RunA)
        monkeypatch.setattr(
            nodes_mod,
            "OrbitX2VLingBotLoader",
            lambda: types.SimpleNamespace(
                load_pipeline=lambda **kw: (
                    nodes_mod.OrbitLingBotHandle(
                        stage_pipe=_PipeA(),
                        adapter=_AdaptA(),
                        scheduler=object(),
                        model_root=kw["model_root"],
                    ),
                )
            ),
        )
        handle_a = nodes_mod.OrbitLingBotHandle(
            stage_pipe=_PipeA(),
            adapter=_AdaptA(),
            scheduler=object(),
            model_root=str(dir_a),
            loader_kwargs={"model_root": str(dir_a), "precision_mode": "fast"},
        )
        handle_a.close()
        nodes_mod.OrbitX2VLingBotSampler().generate(
            handle_a, "p", "", 256, 256, 5, 4, 3.0, 3.0, 1, False, False, "out", 24, False
        )
        assert encoded_negs == ["NEG_ROOT_A"]
    finally:
        for mod_name in list(sys.modules.keys()):
            if mod_name == "lingbot_sdnq_runtime" or mod_name == "lingbot_video" or mod_name.startswith("lingbot_video."):
                sys.modules.pop(mod_name, None)
        sys.path[:] = prev_sys_path
        nodes_mod._ACTIVE_LINGBOT_CODE_ROOT = prev_active
        lingbot_mod._ACTIVE_LINGBOT_RUNTIME_ROOT = prev_core_active


def test_load_dit_and_apply_svdquant_lora_nodes_mocked_cpu(monkeypatch, tmp_path: Path) -> None:
    import torch.nn as nn
    import orbit_x2v.dense.loader as dense_loader
    import orbit_x2v.dense.step_cache as dense_step_cache
    import orbit_x2v.plugins.model_registry as model_reg
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    nodes_mod = sys.modules[OrbitX2VLingBotLoader.__module__]
    fake_ckpt = tmp_path / "hunyuan_mock.safetensors"
    fake_ckpt.write_bytes(b"0")
    fake_lora = tmp_path / "mock_lora.safetensors"
    fake_lora.write_bytes(b"0")

    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(
            get_filename_list=lambda kind: ["hunyuan_mock.safetensors"] if kind == "diffusion_models" else ["mock_lora.safetensors"],
            get_full_path_or_raise=lambda kind, _name: str(fake_ckpt if kind == "diffusion_models" else fake_lora),
        ),
    )
    monkeypatch.setattr(
        model_reg,
        "inspect_safetensors_signature",
        lambda _p: types.SimpleNamespace(num_blocks=4, family_hint="hunyuan_video_dense"),
    )
    monkeypatch.setattr(
        model_reg,
        "detect_model_family",
        lambda _s: (types.SimpleNamespace(family_id="hunyuan_video_dense"), 0.94),
    )

    class _FakeDualDM(nn.Module):
        def __init__(self):
            super().__init__()
            self.double_blocks = nn.ModuleList([nn.Module(), nn.Module()])
            self.single_blocks = nn.ModuleList([nn.Module(), nn.Module()])
            self.double_blocks[0].proj = SVDQuantBypassLinear(nn.Linear(8, 8, bias=False))

    class _FakePatcher:
        def __init__(self, dm):
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.model = types.SimpleNamespace(diffusion_model=dm)

        def clone(self):
            import copy

            return copy.copy(self)

        def model_size(self):
            return 100

    dm_obj = _FakeDualDM()
    monkeypatch.setattr(dense_loader, "load_pruned_diffusion_model", lambda *_a, **_kw: _FakePatcher(dm_obj))
    monkeypatch.setattr(dense_step_cache, "install_dense_step_cache", lambda *_a, **_kw: object())

    dit_node = nodes_mod.OrbitX2VLoadDiT()
    mp, info_json = dit_node.load_dit(
        "hunyuan_mock.safetensors",
        "default",
        runtime_paradigm="uma_resident",
        sage_fp8_attention=True,
        step_cache_thresh=0.1,
    )
    info = json.loads(info_json)
    assert info["family_id"] == "hunyuan_video_dense"
    assert info["num_blocks"] == 4
    assert info["sage_fp8_applied"] is False
    assert info["step_cache_mode"] == "adapter_helper"

    # Non-streamed SVDQuant LoRA attachment + clear_existing
    from safetensors.torch import save_file as st_save_file

    fake_lora_sd = {
        "double_blocks.0.proj.lora_down.weight": torch.ones(2, 8),
        "double_blocks.0.proj.lora_up.weight": torch.ones(8, 2),
        "double_blocks.0.proj.alpha": torch.tensor(2.0),
    }
    st_save_file(fake_lora_sd, str(fake_lora))
    lora_node = nodes_mod.OrbitX2VApplySVDQuantLoRA()
    _, rep1_json = lora_node.apply_lora(mp, "mock_lora.safetensors", strength_model=0.8, clear_existing=False)
    rep1 = json.loads(rep1_json)
    assert rep1["matched_keys"] == 1
    assert rep1["cleared_adapters"] == 0
    assert rep1["refreshed_streamer"] is False
    assert getattr(dm_obj, "_orbit_weight_epoch", 0) >= 1

    # Streamed path invokes restore_host_refs -> clear_existing -> refresh_offloaded_blocks in order
    events: list[str] = []

    class _FakeStreamer:
        def restore_host_refs(self):
            events.append("restore")

        def refresh_offloaded_blocks(self):
            events.append("refresh")

    import weakref

    dm_obj._orbit_block_streamer = _FakeStreamer()
    dm_obj._orbit_streamer_state = {"dm_ref": weakref.ref(dm_obj), "streamer": dm_obj._orbit_block_streamer}
    _, rep2_json = lora_node.apply_lora(mp, "mock_lora.safetensors", strength_model=0.5, clear_existing=True)
    rep2 = json.loads(rep2_json)
    assert events == ["restore", "refresh"]
    assert rep2["cleared_adapters"] == 1
    assert rep2["matched_keys"] == 1
    assert rep2["refreshed_streamer"] is True

    # Clone/re-run isolation: re-running with different strength replaces prior adapter instead of compounding!
    events.clear()
    mp_rerun, rep3_json = lora_node.apply_lora(mp, "mock_lora.safetensors", strength_model=0.25, clear_existing=False)
    rep3 = json.loads(rep3_json)
    assert rep3["cleared_adapters"] == 1
    assert rep3["active_lora_count"] == 1
    assert len(dm_obj.double_blocks[0].proj._lora_adapters) == 1
    assert dm_obj.double_blocks[0].proj._lora_adapters[0][2] == 0.25
    assert events == ["restore", "refresh"]

    # Sibling clone without LoRA resets dm on sync; mid-error shape mismatch still refreshes offloaded blocks
    mp_plain = _FakePatcher(dm_obj)
    events.clear()
    nodes_mod._sync_svdquant_loras_to_dm(mp_plain, dm_obj, streamer=dm_obj._orbit_block_streamer)
    assert len(dm_obj.double_blocks[0].proj._lora_adapters) == 0
    assert events == ["restore", "refresh"]
    assert getattr(mp, "_orbit_step_cache", None) is not None

    bad_lora = tmp_path / "bad_shape_lora.safetensors"
    st_save_file(
        {
            "double_blocks.0.proj.lora_down.weight": torch.ones(2, 99),
            "double_blocks.0.proj.lora_up.weight": torch.ones(8, 2),
        },
        str(bad_lora),
    )
    monkeypatch.setattr(
        sys.modules["folder_paths"],
        "get_full_path_or_raise",
        lambda kind, _name: str(fake_ckpt if kind == "diffusion_models" else bad_lora),
    )
    events.clear()
    import pytest as _pytest

    with _pytest.raises(ValueError, match="LoRA shape mismatch"):
        lora_node.apply_lora(mp, "bad_shape_lora.safetensors", strength_model=1.0)
    assert events == ["restore", "refresh"]


def test_orbit_universal_lora_loader_modes_clip_and_hybrid(tmp_path: Path, monkeypatch) -> None:
    from safetensors.torch import save_file as st_save_file

    nodes_mod = sys.modules[OrbitX2VLoadH3UNET.__module__]
    universal = nodes_mod.OrbitX2VLoRALoader()

    class _HybridDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [torch.nn.ModuleDict({"self_attn": torch.nn.ModuleDict({"q": torch.nn.Linear(8, 8, bias=False)})})]
            )
            self.patch_embedding = torch.nn.Conv3d(4, 4, kernel_size=1)

    class _FakePatcher:
        def __init__(self, dm_obj) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm_obj)
            self.patches_uuid = object()
            self._orbit_svdquant_loras: tuple = ()

        def clone(self):
            c = _FakePatcher(self.model.diffusion_model)
            c.patches_uuid = self.patches_uuid
            c._orbit_svdquant_loras = self._orbit_svdquant_loras
            return c

    dm = _HybridDM()
    mp = _FakePatcher(dm)
    clip_sentinel = {"clip": "orig"}

    lora_file = tmp_path / "universal_wan_hybrid.safetensors"
    st_save_file(
        {
            "diffusion_model.blocks.0.attn1.to_q.lora_A.weight": torch.ones(2, 8),
            "diffusion_model.blocks.0.attn1.to_q.lora_B.weight": torch.ones(8, 2),
            "diffusion_model.blocks.0.attn1.to_q.alpha": torch.tensor(2.0),
            "diffusion_model.patch_embedding.diff": torch.ones(4, 4, 1, 1, 1),
            "lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_down.weight": torch.ones(2, 8),
            "lora_te_text_model_encoder_layers_0_self_attn_q_proj.lora_up.weight": torch.ones(8, 2),
        },
        str(lora_file),
    )

    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_filename_list = lambda _kind: ["universal_wan_hybrid.safetensors"]
    fake_fp.get_full_path_or_raise = lambda _kind, _name: str(lora_file)
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    comfy_calls: list[tuple[bool, list[str], float, float]] = []
    fake_comfy = sys.modules.get("comfy", types.ModuleType("comfy"))
    fake_comfy_sd = types.ModuleType("comfy.sd")

    def _fake_load_lora_for_models(m, c, lora, s_m, s_c):
        comfy_calls.append((m is not None, sorted(lora.keys()), float(s_m), float(s_c)))
        m_out = m.clone() if m is not None else None
        c_out = {"clip": "patched", "strength": float(s_c)} if (c is not None and float(s_c) != 0.0) else c
        return m_out, c_out

    fake_comfy_sd.load_lora_for_models = _fake_load_lora_for_models
    fake_comfy.sd = fake_comfy_sd
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.sd", fake_comfy_sd)

    # 1. hybrid_bypass_and_comfy: runtime handles linear to_q, forwards ONLY Conv3D diff to model patcher, and patches CLIP separately
    mp_hyb, clip_hyb, rep_hyb_json = universal.load_lora(
        mp,
        "universal_wan_hybrid.safetensors",
        strength_model=0.75,
        clip=clip_sentinel,
        strength_clip=0.6,
        mode="hybrid_bypass_and_comfy",
    )
    rep_hyb = json.loads(rep_hyb_json)
    assert rep_hyb["matched_keys"] == 1
    assert rep_hyb["comfy_fallback_key_count"] == 1
    assert rep_hyb["clip_patched"] is True
    assert clip_hyb == {"clip": "patched", "strength": 0.6}
    assert len(mp_hyb._orbit_svdquant_loras) == 1
    assert comfy_calls[0] == (True, ["diffusion_model.patch_embedding.diff"], 0.75, 0.0)
    assert comfy_calls[1][0] is False and comfy_calls[1][3] == 0.6

    # 2. auto_runtime_bypass: no fallback model call even though Conv3D diff & CLIP keys remain, CLIP still patched when connected
    comfy_calls.clear()
    _, clip_auto, rep_auto_json = universal.load_lora(
        mp,
        "universal_wan_hybrid.safetensors",
        strength_model=0.5,
        clip=clip_sentinel,
        strength_clip=0.0,
        mode="auto_runtime_bypass",
        clear_existing=True,
    )
    rep_auto = json.loads(rep_auto_json)
    assert rep_auto["comfy_fallback_key_count"] == 0
    assert rep_auto["clip_patched"] is False
    assert clip_auto is clip_sentinel
    assert comfy_calls == []

    # 3. strength_model=0.0 + clear_existing=False keeps passthrough without mutating adapters
    mp_zero, clip_zero, rep_zero_json = universal.load_lora(
        mp_hyb,
        "universal_wan_hybrid.safetensors",
        strength_model=0.0,
        clip=clip_sentinel,
        strength_clip=0.0,
        mode="hybrid_bypass_and_comfy",
        clear_existing=False,
    )
    rep_zero = json.loads(rep_zero_json)
    assert rep_zero["matched_keys"] == 1  # synced preserved 1 LoRA on clone
    assert rep_zero["active_lora_count"] == 1
    assert clip_zero is clip_sentinel

    # 4. comfy_native_patch delegates full state dict cleanly
    comfy_calls.clear()
    mp_nat, clip_nat, rep_nat_json = universal.load_lora(
        mp,
        "universal_wan_hybrid.safetensors",
        strength_model=0.9,
        clip=clip_sentinel,
        strength_clip=0.4,
        mode="comfy_native_patch",
        clear_existing=True,
    )
    rep_nat = json.loads(rep_nat_json)
    assert rep_nat["mode"] == "comfy_native_patch"
    assert rep_nat["comfy_fallback_key_count"] == 6
    assert clip_nat == {"clip": "patched", "strength": 0.4}
    assert mp_nat._orbit_svdquant_loras == ()


def test_text_encoder_node_auto_defer_aimdo_and_workflows(tmp_path: Path, monkeypatch) -> None:
    import pytest
    import __init__ as root_pkg
    import nodes as nodes_mod
    from safetensors.torch import save_file

    assert "OrbitX2VLoadTextEncoder" in root_pkg.NODE_CLASS_MAPPINGS
    assert "OrbitX2VLoadTextEncoder" in root_pkg.__all__
    assert "OrbitX2VApplyPiH3Adapter" in root_pkg.__all__

    # 1. Validate all workflow UI JSONs parse cleanly and only reference expected OrbitX2V node names
    ui_dir = Path(__file__).resolve().parent.parent / "example_workflows" / "ui"
    json_files = sorted(ui_dir.glob("*.json"))
    assert len(json_files) >= 6
    for jf in json_files:
        doc = json.loads(jf.read_text(encoding="utf-8"))
        assert isinstance(doc.get("nodes"), list) and len(doc["nodes"]) >= 3
        for node_entry in doc["nodes"]:
            ntype = str(node_entry.get("type", ""))
            if ntype.startswith("OrbitX2V"):
                assert ntype in root_pkg.NODE_CLASS_MAPPINGS, f"{jf.name} references unknown node {ntype}"

    # 2. OrbitX2VLoadTextEncoder tight budget with preserve_fidelity=True fails with EN+ZH actionable guidance
    from orbit_x2v.plugins.hardware_probe import AcceleratorDevice, HardwareSnapshot, HostMemorySnapshot

    tight_hw = HardwareSnapshot(
        backend="cuda",
        vendor="nvidia",
        topology_kind="single_discrete",
        devices=(AcceleratorDevice(vendor="nvidia", backend="cuda", index=0, name="Discrete", vram_total_gib=8.0),),
        host=HostMemorySnapshot(ram_total_gib=32.0, ram_available_gib=32.0, effective_available_gib=32.0, cpu_count_logical=8),
    )
    monkeypatch.setattr("orbit_x2v.plugins.hardware_probe.probe_hardware", lambda **_kw: tight_hw)

    te_node = nodes_mod.OrbitX2VLoadTextEncoder()
    with pytest.raises(RuntimeError, match="preserve_fidelity=True"):
        te_node.load_text_encoder(mode="auto", preserve_fidelity=True, vram_budget_gib=6.0)

    # With preserve_fidelity=False, auto resolves cleanly to lightweight_plato when projection+donor paths provided
    proj_p = tmp_path / "proj.safetensors"
    save_file(
        {
            "W": torch.zeros((16, 5120), dtype=torch.float16),
            "mean_in": torch.zeros((16,), dtype=torch.float16),
            "std_in": torch.ones((16,), dtype=torch.float16),
            "mean_out": torch.zeros((5120,), dtype=torch.float16),
            "std_out": torch.ones((5120,), dtype=torch.float16),
        },
        str(proj_p),
        metadata={"tap": "24"},
    )
    donor_dir = tmp_path / "donor"
    donor_dir.mkdir()
    clip_proxy, info_s = te_node.load_text_encoder(
        mode="auto",
        preserve_fidelity=False,
        weight_quant="auto",
        vram_budget_gib=8.0,
        donor_model_path=str(donor_dir),
        projection_path=str(proj_p),
    )
    info = json.loads(info_s)
    assert info["resolved_mode"] == "lightweight_plato"
    assert info["resolved_weight_quant"] in ("int8", "nf4")
    assert hasattr(clip_proxy, "encode_from_tokens_scheduled")

    # 3. _detect_comfy_aimdo_active + _model_has_quantized_or_svdquant_layers gating
    plain_dm = torch.nn.Sequential(torch.nn.Linear(4, 4))
    assert nodes_mod._model_has_quantized_or_svdquant_layers(plain_dm) is False
    fp8_dm = torch.nn.Sequential(torch.nn.Linear(4, 4))
    fp8_dm[0].weight._qdata = torch.zeros((4, 4), dtype=torch.uint8)
    fp8_dm[0].weight._layout_cls = type("TensorCoreFP8E4M3Layout", (), {})
    assert nodes_mod._model_has_quantized_or_svdquant_layers(fp8_dm) is False
    q_dm = torch.nn.Sequential(torch.nn.Linear(4, 4))
    q_dm[0].weight._qdata = torch.zeros((4, 4), dtype=torch.int8)
    assert nodes_mod._model_has_quantized_or_svdquant_layers(q_dm) is True
    nvfp4_dm = torch.nn.Sequential(torch.nn.Linear(4, 4))
    nvfp4_dm[0].weight._qdata = torch.zeros((4, 4), dtype=torch.uint8)
    nvfp4_dm[0].weight._layout_cls = type("TensorCoreNVFP4Layout", (), {})
    assert nodes_mod._model_has_quantized_or_svdquant_layers(nvfp4_dm) is True
    w4a8_dm = torch.nn.Sequential(torch.nn.Linear(4, 4))
    w4a8_dm[0].weight._qdata = torch.zeros((4, 4), dtype=torch.int8)
    w4a8_dm[0].weight._layout_cls = type("W4A8Int8Layout", (), {})
    assert nodes_mod._model_has_quantized_or_svdquant_layers(w4a8_dm) is True

    # Simulate active comfy_aimdo dynamic VRAM & verify _detect_comfy_aimdo_active responds cleanly
    monkeypatch.setitem(sys.modules, "comfy_aimdo.control", types.SimpleNamespace(lib=object()))
    monkeypatch.delitem(sys.modules, "comfy.memory_management", raising=False)
    assert nodes_mod._detect_comfy_aimdo_active() is True
    memory = types.SimpleNamespace(aimdo_enabled=False)
    monkeypatch.setitem(sys.modules, "comfy.memory_management", memory)
    assert not nodes_mod._detect_comfy_aimdo_active()
    memory.aimdo_enabled = True
    assert nodes_mod._detect_comfy_aimdo_active()
    assert not nodes_mod._detect_comfy_aimdo_active(types.SimpleNamespace(is_dynamic=lambda: False))

    # 4. probe --backend cpu --human carries non-CUDA roadmap notice cleanly
    import io
    from contextlib import redirect_stdout
    from orbit_x2v.cli import _cmd_probe

    buf = io.StringIO()
    args = types.SimpleNamespace(
        backend="cpu",
        measure_bandwidth=False,
        model="all",
        width=None,
        height=None,
        frames=None,
        te_profile=None,
        scan_dir=None,
        run_tests=False,
        human=True,
    )
    with redirect_stdout(buf):
        _cmd_probe(args)
    out_txt = buf.getvalue()
    assert "Non-CUDA accelerator backends" in out_txt
    assert "MoE adapters are manually verified" in out_txt


def test_dwd_extra_vram_rebalance_and_clip_auto_unload(monkeypatch) -> None:
    import nodes as nodes_mod

    # 1. _rebalance_model_for_extra_vram deducts DWD head VRAM and converts auto-resident -> 2-slot streamer
    class _ToyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((512, 512), dtype=torch.bfloat16), requires_grad=False)

    class _ToyDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlock() for _ in range(10)])

        def _run_blocks(self, h, *_a, **_kw):
            return h

    dm = _ToyDM()

    class _ToyMP:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm)
            self.load_device = torch.device("cpu")

        def model_size(self) -> int:
            return 10 * 1024 * 1024

        def load(self, *args, **kwargs):
            return None

        def unpatch_model(self, *args, **kwargs):
            return None

        def detach(self, *args, **kwargs):
            return None

        def clone(self):
            return _ToyMP()

    mp = _ToyMP()
    nodes_mod._wrap_h3_nonstreamed_clone(mp, {"mlp_chunk_size": 0, "paradigm": "discrete_offload"})
    mp._orbit_auto_budget = {
        "auto_keep": True,
        "vram_gb": 10.0,
        "unet_size_gib": 6.0,
        "mlp_chunk_size": 0,
        "paradigm": "discrete_offload",
        "offload": True,
        "keep_gpu_blocks": 10,
        "exec_opts": {"mlp_chunk_size": 0, "paradigm": "discrete_offload"},
    }
    monkeypatch.setattr(
        "orbit_x2v.dense.streaming.measure_model_block_bytes",
        lambda _dm: (0, [600 * 1024 * 1024] * 10),
    )
    new_keep = nodes_mod._rebalance_model_for_extra_vram(mp, extra_vram_gib=3.6, headroom_gib=0.4)
    assert new_keep is not None and 0 <= new_keep < 10
    assert mp._orbit_auto_budget["keep_gpu_blocks"] == new_keep
    assert isinstance(getattr(dm, "_orbit_streamer_state", None), dict)
    nodes_mod._release_streamer_state(dm._orbit_streamer_state)

    # 2. _AutoUnloadClipProxy offloads CLIP patcher right after encoding
    events: list[str] = []

    class _FakePatcher:
        offload_device = torch.device("cpu")

        def unpatch_model(self, dev, unpatch_weights=True):
            events.append(f"unpatch:{dev}:{unpatch_weights}")

    class _FakeClip:
        patcher = _FakePatcher()

        def tokenize(self, txt, images=None):
            events.append("tokenize")
            return {"txt": txt}

        def encode_from_tokens_scheduled(self, tokens):
            events.append("encode")
            return [[torch.ones((1, 4, 5120)), {}]]

    proxy = nodes_mod._AutoUnloadClipProxy(_FakeClip())
    tok = proxy.tokenize("hello")
    cond = proxy.encode_from_tokens_scheduled(tok)
    assert cond[0][0].shape == (1, 4, 5120)
    assert events == ["tokenize", "encode", "unpatch:cpu:True"]


def test_dwd_rebalance_50_blocks_20g_vs_24g(monkeypatch) -> None:
    import nodes as nodes_mod

    class _ToyBlock50(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((16, 16), dtype=torch.bfloat16), requires_grad=False)

    class _ToyDM50(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlock50() for _ in range(50)])

        def _run_blocks(self, h, *_a, **_kw):
            return h

    class _ToyMP50:
        def __init__(self, dm_obj) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm_obj)
            self.load_device = torch.device("cpu")

        def model_size(self) -> int:
            return 10 * 1024 * 1024

        def load(self, *args, **kwargs):
            return None

        def unpatch_model(self, *args, **kwargs):
            return None

        def detach(self, *args, **kwargs):
            return None

        def clone(self):
            return _ToyMP50(self.model.diffusion_model)

    fx_bytes = int(round(1.857 * (1024**3)))
    blk_bytes = [int(round(0.1664 * (1024**3)))] * 50
    monkeypatch.setattr(
        "orbit_x2v.dense.streaming.measure_model_block_bytes",
        lambda _dm: (fx_bytes, list(blk_bytes)),
    )

    dm20 = _ToyDM50()
    mp20 = _ToyMP50(dm20)
    nodes_mod._wrap_h3_nonstreamed_clone(mp20, {"mlp_chunk_size": 0, "paradigm": "discrete_offload"})
    mp20._orbit_auto_budget = {
        "auto_keep": True,
        "vram_gb": 19.58,
        "unet_size_gib": 9.29,
        "mlp_chunk_size": 0,
        "paradigm": "discrete_offload",
        "offload": True,
        "keep_gpu_blocks": 50,
        "exec_opts": {"mlp_chunk_size": 0, "paradigm": "discrete_offload"},
    }
    k20 = nodes_mod._rebalance_model_for_extra_vram(
        mp20,
        extra_vram_gib=1.0974,
        headroom_gib=4.2,
        patch_vram_gib=2.4462,
    )
    assert k20 is not None and 20 <= k20 <= 42
    assert mp20._orbit_auto_budget["keep_gpu_blocks"] == k20
    assert isinstance(getattr(dm20, "_orbit_streamer_state", None), dict)
    nodes_mod._release_streamer_state(dm20._orbit_streamer_state)

    dm24 = _ToyDM50()
    mp24 = _ToyMP50(dm24)
    nodes_mod._wrap_h3_nonstreamed_clone(mp24, {"mlp_chunk_size": 0, "paradigm": "discrete_offload"})
    mp24._orbit_auto_budget = {
        "auto_keep": True,
        "vram_gb": 23.65,
        "unet_size_gib": 9.29,
        "mlp_chunk_size": 0,
        "paradigm": "discrete_offload",
        "offload": True,
        "keep_gpu_blocks": 50,
        "exec_opts": {"mlp_chunk_size": 0, "paradigm": "discrete_offload"},
    }
    k24 = nodes_mod._rebalance_model_for_extra_vram(
        mp24,
        extra_vram_gib=1.0974,
        headroom_gib=4.2,
        patch_vram_gib=2.4462,
    )
    assert k24 is None
    assert mp24._orbit_auto_budget["keep_gpu_blocks"] == 50


def test_probe_quant_backend_overhead_live_registry(monkeypatch) -> None:
    import builtins
    import sys
    import nodes as nodes_mod

    def _install_fake_ck(
        *,
        capable_w4a8: str | None = "cuda",
        capable_w4a4: str | None = "cuda",
        min_cc_w4a8: tuple[int, int] = (8, 0),
        min_cc_w4a4: tuple[int, int] = (8, 0),
        ext_avail: bool = True,
        w4a8_chunked: bool = True,
        cublaslt: bool = True,
    ) -> None:
        fake_reg = types.SimpleNamespace(
            get_capable_backend=lambda op: capable_w4a8 if "w4a8" in op else capable_w4a4,
            get_constraints=lambda _b, op: types.SimpleNamespace(
                min_compute_capability=(min_cc_w4a8 if "w4a8" in op else min_cc_w4a4)
            ),
        )
        fake_cuda_mod = types.SimpleNamespace(
            _EXT_AVAILABLE=ext_avail,
            _W4A8_CHUNKED=w4a8_chunked,
            _CUBLASLT_AVAILABLE=cublaslt,
        )
        fake_ck = types.SimpleNamespace(
            list_backends=lambda: {"cuda": {"available": True, "disabled": False}},
            registry=fake_reg,
            backends=types.SimpleNamespace(cuda=fake_cuda_mod),
        )
        monkeypatch.setitem(sys.modules, "comfy_kitchen", fake_ck)

    def _make_w4a8_dm(convrot_groupsize: int | None = 256):
        class _W4A8Tensor:
            _qdata = torch.zeros((2, 2), dtype=torch.int8)
            _layout_cls = "W4A8PackedLayout"
            _params = (
                types.SimpleNamespace(convrot_groupsize=convrot_groupsize)
                if convrot_groupsize is not None
                else None
            )

        class _W4A8Mod(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = _W4A8Tensor()

        class _W4A8DM(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lin = _W4A8Mod()

            def parameters(self, recurse: bool = True):
                return [self.lin.weight]

        return _W4A8DM()

    # Non-CUDA / CPU early exit -> 0.0
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    ov_cpu, p_cpu = nodes_mod._probe_quant_backend_overhead_gib(device=torch.device("cpu"))
    assert p_cpu.get("skipped_reason") == "non_cuda_device"
    assert ov_cpu == 0.0

    # Unquantized BF16 model -> skipped_reason="unquantized_model", 0.0
    bf16_dm = torch.nn.Linear(8, 8, dtype=torch.bfloat16)
    ov_bf16, p_bf16 = nodes_mod._probe_quant_backend_overhead_gib(device="cuda:0", dm=bf16_dm)
    assert p_bf16.get("skipped_reason") == "unquantized_model"
    assert ov_bf16 == 0.0

    # (a) eager backend reported -> overhead 1.0 GiB
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    _install_fake_ck(capable_w4a8="eager")
    ov_a, p_a = nodes_mod._probe_quant_backend_overhead_gib()
    assert p_a["eager_fallback_detected"] is True
    assert ov_a == 1.0

    # (a2) get_capable_backend returning None -> not misread as non-eager
    _install_fake_ck(capable_w4a8=None)
    ov_none, p_none = nodes_mod._probe_quant_backend_overhead_gib()
    assert p_none["w4a8_backend"] == "none"
    assert p_none["eager_fallback_detected"] is True
    assert ov_none == 1.0

    # (b) compute capability below min_compute_capability -> eager fallback
    _install_fake_ck(capable_w4a8="cuda", min_cc_w4a8=(8, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (7, 5))
    ov_b, p_b = nodes_mod._probe_quant_backend_overhead_gib()
    assert p_b["cc_below_min"] is True
    assert p_b["eager_fallback_detected"] is True
    assert ov_b == 1.0

    # (c) W4A8-only model ignores unrelated w4a4 eager/high-CC constraints
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d=None: (8, 9))
    _install_fake_ck(capable_w4a8="cuda", capable_w4a4="eager", min_cc_w4a8=(8, 0), min_cc_w4a4=(10, 0))
    w4a8_dm_256 = _make_w4a8_dm(convrot_groupsize=256)
    ov_c, p_c = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_256)
    assert p_c["probed_ops"] == ["w4a8_int8_linear"]
    assert p_c["eager_fallback_detected"] is False
    assert ov_c == 0.0

    # (c2) convrot_groupsize <= 0 (disabled) does not false-trigger non_256_convrot
    w4a8_dm_zero = _make_w4a8_dm(convrot_groupsize=0)
    ov_zero, p_zero = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_zero)
    assert p_zero["non_256_convrot"] is False
    assert ov_zero == 0.0

    # (d) native CUDA on 12.8 -> 0.8 GiB runtime headroom
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    ov_d, p_d = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_256)
    assert p_d["eager_fallback_detected"] is False
    assert p_d["cuda_major"] == 12
    assert ov_d == 0.8

    # (e) non-256 positive convrot_groupsize triggers eager fallback on dm parameter
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    w4a8_dm_128 = _make_w4a8_dm(convrot_groupsize=128)
    ov_e, p_e = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_128)
    assert p_e["non_256_convrot"] is True
    assert p_e["eager_fallback_detected"] is True
    assert ov_e == 1.0

    # (f) comfy_kitchen import raises OSError (ABI mismatch) -> fallback 1.0 GiB without crash
    orig_import = builtins.__import__

    def _oserror_import(name, *args, **kwargs):
        if name == "comfy_kitchen" or name.startswith("comfy_kitchen."):
            raise OSError("ABI mismatch")
        return orig_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "comfy_kitchen", raising=False)
    monkeypatch.setattr(builtins, "__import__", _oserror_import)
    ov_os, p_os = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_256)
    assert p_os["comfy_kitchen_installed"] is True
    assert p_os["eager_fallback_detected"] is True
    assert "ABI mismatch" in str(p_os["comfy_kitchen_error"])
    assert ov_os == 1.0

    # (g) comfy_kitchen missing (ImportError) -> CUDA 13.0 gives 0.0, CUDA 12.8 gives 0.8
    def _missing_import(name, *args, **kwargs):
        if name == "comfy_kitchen" or name.startswith("comfy_kitchen."):
            raise ImportError("no comfy_kitchen")
        return orig_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _missing_import)
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    ov_miss13, p_miss13 = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_256)
    assert p_miss13["comfy_kitchen_installed"] is False
    assert ov_miss13 == 0.0
    monkeypatch.setattr(torch.version, "cuda", "12.8")
    ov_miss12, _ = nodes_mod._probe_quant_backend_overhead_gib(dm=w4a8_dm_256)
    assert ov_miss12 == 0.8


def test_cuda_live_vram_checkpoint_and_rebalance_pressure(monkeypatch) -> None:
    import pytest
    import nodes as nodes_mod

    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (14 * gib, 20 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 1 * gib)

    # Device argument variants (`str`, `int`, CPU)
    ckpt_str = nodes_mod._cuda_live_vram_checkpoint("cuda:1")
    assert ckpt_str["checked"] is True and ckpt_str["device"] == "cuda:1"
    ckpt_int = nodes_mod._cuda_live_vram_checkpoint(1)
    assert ckpt_int["checked"] is True and ckpt_int["device"] == "cuda:1"
    assert nodes_mod._cuda_live_vram_checkpoint(torch.device("cpu"))["checked"] is False

    ckpt = nodes_mod._cuda_live_vram_checkpoint(torch.device("cuda", 0))
    assert ckpt["checked"] is True
    assert ckpt["external_occupied_gib"] == pytest.approx(5.0, abs=1e-3)
    assert ckpt["external_pressure_gib"] == pytest.approx(4.2, abs=1e-3)

    # mem_get_info exception returns checked=False safely
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (_ for _ in ()).throw(RuntimeError("nvml err")))
    ckpt_err = nodes_mod._cuda_live_vram_checkpoint(torch.device("cuda", 0))
    assert ckpt_err["checked"] is False and ckpt_err["external_pressure_gib"] == 0.0

    # Restore mem_get_info for rebalance tests
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (15 * gib, 20 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)

    class _ToyBlock50(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=False)

    class _ToyDM50(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlock50() for _ in range(50)])

        def _run_blocks(self, h, *_a, **_kw):
            return h

    class _ToyMP50:
        def __init__(self, dm_obj) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm_obj)
            self.load_device = torch.device("cuda", 0)

        def model_size(self) -> int:
            return 10 * 1024 * 1024

        def load(self, *args, **kwargs):
            return None

        def unpatch_model(self, *args, **kwargs):
            return None

        def detach(self, *args, **kwargs):
            return None

        def clone(self):
            return _ToyMP50(self.model.diffusion_model)

    fx_bytes = int(round(1.857 * gib))
    blk_bytes = [int(round(0.1664 * gib))] * 50
    monkeypatch.setattr("orbit_x2v.dense.streaming.measure_model_block_bytes", lambda _dm: (fx_bytes, list(blk_bytes)))

    # (1) No double deduction: budget["vram_gb"]=15.5 already reflects free_b=15 GiB out of 20 GiB
    # ext_pressure = 5.0 - 0.8 = 4.2 GiB -> live_cap = 20.0 - 4.2 = 15.8 -> min(15.5, 15.8) == 15.5 (NOT 15.5 - 4.2 = 11.3!)
    observed_adj: list[float] = []
    import orbit_x2v.dense.runner as runner_mod

    orig_resolve = runner_mod.resolve_keep_gpu_blocks

    def _spy_resolve(vram_budget_gb, *args, **kwargs):
        observed_adj.append(float(vram_budget_gb))
        return orig_resolve(vram_budget_gb, *args, **kwargs)

    monkeypatch.setattr("orbit_x2v.dense.runner.resolve_keep_gpu_blocks", _spy_resolve)

    dm_nodup = _ToyDM50()
    mp_nodup = _ToyMP50(dm_nodup)
    nodes_mod._wrap_h3_nonstreamed_clone(mp_nodup, {"mlp_chunk_size": 0, "paradigm": "discrete_offload"})
    mp_nodup._orbit_auto_budget = {
        "auto_keep": True,
        "vram_gb": 15.5,
        "total_vram_gb": 20.0,
        "unet_size_gib": 9.29,
        "mlp_chunk_size": 0,
        "paradigm": "discrete_offload",
        "offload": True,
        "keep_gpu_blocks": 50,
        "exec_opts": {"mlp_chunk_size": 0, "paradigm": "discrete_offload"},
    }
    k_nodup = nodes_mod._rebalance_model_for_extra_vram(
        mp_nodup,
        extra_vram_gib=1.0974,
        headroom_gib=4.2,
        patch_vram_gib=2.4462,
        use_cuda_checkpoint=True,
    )
    assert observed_adj and observed_adj[0] == pytest.approx(15.5 - 1.0974 - 4.2, abs=0.05)
    if k_nodup is not None:
        nodes_mod._release_streamer_state(dm_nodup._orbit_streamer_state)

    # (2) New post-load external pressure on 24G card (24 total, 18 free, 1 reserved -> ext_pressure=4.2 -> live_cap=19.8)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (18 * gib, 24 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 1 * gib)
    dm = _ToyDM50()
    mp = _ToyMP50(dm)
    nodes_mod._wrap_h3_nonstreamed_clone(mp, {"mlp_chunk_size": 0, "paradigm": "discrete_offload"})
    mp._orbit_auto_budget = {
        "auto_keep": True,
        "vram_gb": 23.65,
        "total_vram_gb": 24.0,
        "unet_size_gib": 9.29,
        "mlp_chunk_size": 0,
        "paradigm": "discrete_offload",
        "offload": True,
        "keep_gpu_blocks": 50,
        "exec_opts": {"mlp_chunk_size": 0, "paradigm": "discrete_offload"},
    }
    new_keep = nodes_mod._rebalance_model_for_extra_vram(
        mp,
        extra_vram_gib=1.0974,
        headroom_gib=4.2,
        patch_vram_gib=2.4462,
        use_cuda_checkpoint=True,
    )
    assert new_keep is not None and new_keep < 50
    assert mp._orbit_auto_budget["keep_gpu_blocks"] == new_keep
    nodes_mod._release_streamer_state(dm._orbit_streamer_state)


def test_init_streamer_with_cuda_checkpoint_oom_backoff(monkeypatch) -> None:
    import pytest
    import nodes as nodes_mod

    gib = 1024**3
    empty_calls = []
    attempts = []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (1 * gib, 20 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_calls.append("empty"))
    monkeypatch.setattr("orbit_x2v.dense.streaming._move_module_to_device", lambda _dm, _dev: None)

    def _fake_streamer(dm_cur, *, keep_gpu_blocks: int, device):
        attempts.append(keep_gpu_blocks)
        if keep_gpu_blocks >= 28:
            raise RuntimeError("CUDA out of memory during resident block preload")
        return types.SimpleNamespace(
            keep_gpu_blocks=keep_gpu_blocks,
            device=device,
            unload=lambda: None,
            restore_host_refs=lambda: None,
            refresh_offloaded_blocks=lambda: None,
        )

    monkeypatch.setattr("orbit_x2v.dense.streaming.FixedSlotBlockStreamer", _fake_streamer)

    mp = types.SimpleNamespace(_orbit_auto_budget={"keep_gpu_blocks": 28})
    st_dict = {"keep_gpu_blocks": 28, "full_model_size": 10 * gib}
    streamer = nodes_mod._init_streamer_with_cuda_checkpoint(
        torch.nn.Identity(),
        28,
        torch.device("cuda", 0),
        state=st_dict,
        mp_cur=mp,
    )
    assert attempts == [28, 19]
    assert streamer.keep_gpu_blocks == 19
    assert mp._orbit_auto_budget["keep_gpu_blocks"] == 19
    assert st_dict["keep_gpu_blocks"] == 19
    assert st_dict["streamed_vram_bytes"] > 0
    assert len(empty_calls) >= 2

    # Non-OOM RuntimeError propagates immediately on attempt 0
    attempts.clear()

    def _bad_kernel_streamer(dm_cur, *, keep_gpu_blocks: int, device):
        attempts.append(keep_gpu_blocks)
        raise RuntimeError("illegal memory access")

    monkeypatch.setattr("orbit_x2v.dense.streaming.FixedSlotBlockStreamer", _bad_kernel_streamer)
    with pytest.raises(RuntimeError, match="illegal memory access"):
        nodes_mod._init_streamer_with_cuda_checkpoint(torch.nn.Identity(), 28, torch.device("cuda", 0))
    assert attempts == [28]

    # Persistent OOM after 3 attempts re-raises
    attempts.clear()

    def _always_oom_streamer(dm_cur, *, keep_gpu_blocks: int, device):
        attempts.append(keep_gpu_blocks)
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr("orbit_x2v.dense.streaming.FixedSlotBlockStreamer", _always_oom_streamer)
    with pytest.raises(RuntimeError, match="out of memory"):
        nodes_mod._init_streamer_with_cuda_checkpoint(torch.nn.Identity(), 28, torch.device("cuda", 0))
    assert attempts == [28, 19, 0]


def test_streamed_load_oom_backoff_updates_all_owners_and_clones(monkeypatch) -> None:
    import nodes as nodes_mod

    gib = 1024**3
    attempts: list[int] = []

    class _ToyBlock(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros((4, 4), dtype=torch.bfloat16), requires_grad=False)

    class _ToyDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([_ToyBlock() for _ in range(50)])
            self.device = torch.device("cpu")

    class _ToyMP:
        def __init__(self, model_obj) -> None:
            self.model = model_obj
            self.load_device = torch.device("cuda", 0)
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = "u0"
            self.object_patches = {}

        def model_size(self) -> int:
            return 10 * gib

        def load(self, *args, **kwargs):
            return None

        def unpatch_model(self, *args, **kwargs):
            return None

        def detach(self, *args, **kwargs):
            return None

        def clone(self):
            c = _ToyMP(self.model)
            c._orbit_auto_budget = dict(getattr(self, "_orbit_auto_budget", {}))
            return c

    dm = _ToyDM()
    model_obj = types.SimpleNamespace(
        diffusion_model=dm,
        device=torch.device("cpu"),
        model_loaded_weight_memory=0,
        model_offload_buffer_memory=0,
        current_weight_patches_uuid=None,
    )
    mp = _ToyMP(model_obj)
    mp._orbit_auto_budget = {"keep_gpu_blocks": 28}

    fx_b = 1 * gib
    blk_b = [int(0.16 * gib)] * 50
    monkeypatch.setattr("orbit_x2v.dense.streaming.measure_model_block_bytes", lambda _dm: (fx_b, list(blk_b)))
    monkeypatch.setattr("orbit_x2v.dense.streaming._move_module_to_device", lambda _dm, _dev: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (10 * gib, 20 * gib))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _dev=None: 0)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def _oom_once_streamer(dm_cur, *, keep_gpu_blocks: int, device):
        attempts.append(keep_gpu_blocks)
        if keep_gpu_blocks >= 28:
            raise RuntimeError("CUDA out of memory")
        return types.SimpleNamespace(
            keep_gpu_blocks=keep_gpu_blocks,
            device=device,
            close=lambda: None,
            restore_host_refs=lambda: None,
            refresh_offloaded_blocks=lambda: None,
        )

    monkeypatch.setattr("orbit_x2v.dense.streaming.FixedSlotBlockStreamer", _oom_once_streamer)

    nodes_mod._attach_h3_block_streamer(mp, dm, keep_gpu_blocks=28)
    state = dm._orbit_streamer_state
    initial_bytes = state["streamed_vram_bytes"]
    mp_sib = mp.clone()

    mp.load(torch.device("cuda", 0))
    assert attempts == [28, 19]
    assert state["keep_gpu_blocks"] == 19
    assert state["streamed_vram_bytes"] < initial_bytes
    assert model_obj.model_loaded_weight_memory == state["streamed_vram_bytes"]
    assert mp.model_size() == state["streamed_vram_bytes"]
    assert mp._orbit_auto_budget["keep_gpu_blocks"] == 19
    assert mp_sib._orbit_auto_budget["keep_gpu_blocks"] == 19

    # Unpatch and reload reuses backed-off keep_gpu_blocks=19 (does NOT retry 28!)
    mp.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    mp.load(torch.device("cuda", 0))
    assert attempts == [28, 19, 19]

    # Fresh clone after OOM backoff inherits keep_gpu_blocks=19 and updated model_size()
    mp_clone2 = mp.clone()
    assert mp_clone2.model_size() == state["streamed_vram_bytes"]
    assert mp_clone2._orbit_auto_budget["keep_gpu_blocks"] == 19
    nodes_mod._release_streamer_state(state)


def test_comfy_auto_discovery_and_compatibility_hints(monkeypatch, tmp_path: Path) -> None:
    """Verify DiT compatibility hints, pi-H3/ClipProj auto-discovery, and no placeholder paths in workflows."""
    import types
    import pytest
    import nodes as nodes_mod
    from safetensors.torch import save_file

    # 1. Practical family compatibility hints
    wan_hints = nodes_mod._build_dit_compatibility_hints("wan22_dense", "wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", 10.0)
    assert any("wan_2.1_vae.safetensors" in h and "wan2.2_vae.safetensors" in h for h in wan_hints)
    assert any("sequential" in h.lower() for h in wan_hints)

    hy_hints = nodes_mod._build_dit_compatibility_hints("hunyuan_video_dense", "hunyuanvideo1.5_480p.safetensors", 10.0)
    assert any("VAEDecodeTiled" in h for h in hy_hints)

    ltx_hints = nodes_mod._build_dit_compatibility_hints("ltx2_av_dit", "ltx-2.5-22b.safetensors", 20.0)
    assert any("48 GB" in h for h in ltx_hints)

    h3_hints = nodes_mod._build_dit_compatibility_hints("minimax_h3_dense", "minimini-h3-fl2va-svdq-v1.0.safetensors", 10.0)
    assert any("16 GB+" in h for h in h3_hints)

    # 2. Fake ComfyUI folder_paths root with Qwen3-VL-8B + ClipProj + pi-H3 DWD
    te_root = tmp_path / "models" / "text_encoders"
    lora_root = tmp_path / "models" / "loras"
    dm_root = tmp_path / "models" / "diffusion_models"
    te_root.mkdir(parents=True)
    lora_root.mkdir(parents=True)
    dm_root.mkdir(parents=True)

    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_folder_paths = lambda k: {
        "text_encoders": [str(te_root)],
        "loras": [str(lora_root)],
        "diffusion_models": [str(dm_root)],
    }.get(k, [])
    fake_fp.get_full_path = lambda k, name: None
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    # Missing assets -> bilingual FileNotFoundError citing public download repos
    with pytest.raises(FileNotFoundError, match="NicoLab28/ClipProj-MiniMax-H3"):
        nodes_mod._resolve_lightweight_encoder_assets("", "/path/to/mmh3-8b-ClipProj-v3.1-mlp.safetensors")

    with pytest.raises(FileNotFoundError, match="Lakonik/pi-H3"):
        nodes_mod._resolve_pi_h3_adapter_path("none", "", enable_dwd=True)

    # Populate assets -> empty or /path/to/ placeholders resolve automatically
    qwen8b_dir = te_root / "Qwen3-VL-8B-Instruct"
    qwen8b_dir.mkdir()
    (qwen8b_dir / "config.json").write_text("{}", encoding="utf-8")
    clip_proj_file = te_root / "mmh3-8b-ClipProj-v3.1-mlp.safetensors"
    save_file({"W": torch.zeros((4, 4), dtype=torch.float16)}, str(clip_proj_file))

    resolved_donor, resolved_proj, auto_flag = nodes_mod._resolve_lightweight_encoder_assets(
        "/path/to/Qwen3-VL-8B-Instruct",
        "",
    )
    assert auto_flag is True
    assert resolved_donor == str(qwen8b_dir.resolve())
    assert resolved_proj == str(clip_proj_file.resolve())

    dwd_dir = lora_root / "pi_h3_1_5_4step_dwd_adapter"
    dwd_dir.mkdir()
    dwd_file = dwd_dir / "diffusion_pytorch_model.safetensors"
    save_file({"x": torch.zeros((2, 2), dtype=torch.float16)}, str(dwd_file))

    resolved_pi = nodes_mod._resolve_pi_h3_adapter_path("auto", "", enable_dwd=True)
    assert resolved_pi == dwd_file.resolve()

    # 3. Tight-VRAM UI template must not contain unedited `/path/to/` placeholders
    ui_tpl = Path(__file__).resolve().parent.parent / "example_workflows" / "ui" / "minimini_h3_tight_vram_pi_h3_dwd.json"
    assert "/path/to/" not in ui_tpl.read_text(encoding="utf-8")


def test_fasth3_preset_node_and_strict_audit(tmp_path: Path) -> None:
    """Verify OrbitX2VApplyFastH3Preset node outputs decoupled sigmas, guidance=1.0, and VSA fallback."""
    import nodes as nodes_mod
    from safetensors.torch import save_file
    from orbit_x2v.dense.loader import audit_h3_state_dict_compatibility

    class _FakeDM:
        def __init__(self, keys: list[str], ckpt_path: str) -> None:
            self._keys = {k: torch.zeros(1) for k in keys}
            self._orbit_ckpt_path = ckpt_path

        def state_dict(self):
            return self._keys

    class _FakeModelPatcher:
        def __init__(self, keys: list[str], ckpt_path: str) -> None:
            self.model = types.SimpleNamespace(diffusion_model=_FakeDM(keys, ckpt_path))

        def get_model_object(self, name: str):
            assert name == "model_sampling"
            return None

    node = nodes_mod.OrbitX2VApplyFastH3Preset()
    m4 = _FakeModelPatcher(
        ["blocks.0.attn.qkv.weight", "blocks.0.attn.vsa_gate.weight"],
        "FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree.safetensors",
    )
    out_m, vid_s, aud_s, cfg, info_json = node.apply_fasth3(m4, variant="auto", attention_backend="auto")
    assert out_m is m4
    assert cfg == 1.0
    assert len(vid_s) == 5 and len(aud_s) == 5
    info = json.loads(info_json)
    assert info["variant"] == "preview_4step"
    assert info["steps"] == 4
    assert info["attention_backend"] == "dense"
    assert info["has_vsa_gates"] is True
    assert info["warnings"]

    m8 = _FakeModelPatcher(
        ["blocks.0.attn.qkv.weight"],
        "fasth3_omniref_8step_pruned_bf16.safetensors",
    )
    _, vid_s8, aud_s8, cfg8, info8_json = node.apply_fasth3(m8, variant="auto", attention_backend="dense")
    assert cfg8 == 1.0
    assert len(vid_s8) == 9 and len(aud_s8) == 9
    info8 = json.loads(info8_json)
    assert info8["variant"] == "omni_8step"
    assert info8["steps"] == 8

    # Check Sulphur-3 curve-grid strict audit helper
    ckpt = tmp_path / "s3_mock.safetensors"
    sd_hdr = {
        **{f"blocks.{i}.attn.qkv.weight": {"shape": [4, 4], "dtype": "BF16"} for i in range(42)},
        "adaln_t_table": {"shape": [1025, 8], "dtype": "BF16"},
        "s3_corrector.proj.weight": {"shape": [8, 8], "dtype": "BF16"},
    }
    save_file(
        {
            **{f"blocks.{i}.attn.qkv.weight": torch.zeros((4, 4), dtype=torch.bfloat16) for i in range(42)},
            "adaln_t_table": torch.zeros((1025, 8), dtype=torch.bfloat16),
            "s3_corrector.proj.weight": torch.zeros((8, 8), dtype=torch.bfloat16),
        },
        str(ckpt),
    )
    audit = audit_h3_state_dict_compatibility(sd_hdr, {}, str(ckpt))
    assert audit.strict_ok is True
    assert audit.num_blocks == 42
    assert audit.uses_adaln_curves is True
    assert audit.adaln_curve_grid == 1025
    assert audit.has_s3_corrector is True


def test_stage2_dynamic_admission_evicts_clip_on_24g_overlap_and_skips_cfg_double_unload(
    tmp_path: Path, monkeypatch
) -> None:
    import types
    orbit_root = ROOT.parent / "orbit-x2v"
    if orbit_root.is_dir() and str(orbit_root) not in sys.path:
        monkeypatch.syspath_prepend(str(orbit_root))
    import nodes as nodes_mod
    from orbit_x2v.dense.stage_admission import GIB

    # 1. Resident 9.29 GiB DiT with a stock 15 GiB CLIP in mm.current_loaded_models on a 24 GiB GPU
    evict_calls: list[tuple[int, object]] = []

    class _FakeClipModel:
        load_device = torch.device("cpu")

    class _FakeLoadedClip:
        def __init__(self, mem_bytes: int) -> None:
            self.model = _FakeClipModel()
            self.device = torch.device("cpu")
            self._mem = mem_bytes

        def model_loaded_memory(self) -> int:
            return self._mem

    class _FakeMM:
        def __init__(self, clip_bytes: int, total_bytes: int) -> None:
            self.current_loaded_models = [_FakeLoadedClip(clip_bytes)]
            self._total = total_bytes
            self.soft_empty_calls = 0

        def get_total_memory(self, _dev) -> int:
            return self._total

        def free_memory(self, memory_required: int, dev, keep_loaded=()) -> None:
            evict_calls.append((int(memory_required), len(list(keep_loaded))))
            self.current_loaded_models = [lm for lm in self.current_loaded_models if lm in keep_loaded]

        def soft_empty_cache(self) -> None:
            self.soft_empty_calls += 1

    fake_mm = _FakeMM(clip_bytes=15 * GIB, total_bytes=24 * GIB)
    fake_comfy = sys.modules.get("comfy") or types.ModuleType("comfy")
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setattr(fake_comfy, "model_management", fake_mm, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    class _DummyDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4)])

    class _DummyMP:
        def __init__(self) -> None:
            self.model = types.SimpleNamespace(diffusion_model=_DummyDM())
            self.load_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.load_calls = 0

        def model_size(self) -> int:
            return int(9.29 * GIB)

        def load(self, *args, **kwargs):
            self.load_calls += 1
            return None

        def unpatch_model(self, *args, **kwargs):
            return None

        def clone(self):
            return self

    mp = _DummyMP()
    nodes_mod._wrap_h3_nonstreamed_clone(mp)
    mp.load(torch.device("cpu"))
    assert mp.load_calls == 1
    assert len(evict_calls) == 1
    assert 0 < evict_calls[0][0] < 24 * GIB
    assert mp._orbit_last_admission.needs_eviction is True
    assert fake_mm.soft_empty_calls == 1

    # 2. Small 4 GiB TE + 9.29 GiB DiT on 24 GiB GPU -> retains CLIP cleanly (zero eviction!)
    evict_calls.clear()
    fake_mm2 = _FakeMM(clip_bytes=4 * GIB, total_bytes=24 * GIB)
    monkeypatch.setattr(fake_comfy, "model_management", fake_mm2, raising=False)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm2)
    mp2 = _DummyMP()
    nodes_mod._wrap_h3_nonstreamed_clone(mp2)
    mp2.load(torch.device("cpu"))
    assert len(evict_calls) == 0
    assert mp2._orbit_last_admission.needs_eviction is False
    assert len(fake_mm2.current_loaded_models) == 1

    # 3. OrbitX2VLoadTextEncoder(unload_after_encode="auto") on 24 GiB retains TE across CFG pos+neg encodes
    from orbit_x2v.plugins.hardware_probe import (
        AcceleratorDevice,
        HardwareSnapshot,
        HostMemorySnapshot,
    )

    fake_hw = HardwareSnapshot(
        backend="cuda",
        vendor="nvidia",
        topology_kind="single_discrete",
        devices=(
            AcceleratorDevice(
                vendor="nvidia",
                backend="cuda",
                index=0,
                name="Fake 24G",
                vram_total_gib=24.0,
                vram_free_gib=23.0,
                arch_version=(8, 6),
            ),
        ),
        host=HostMemorySnapshot(
            ram_total_gib=64.0,
            ram_available_gib=48.0,
            effective_available_gib=48.0,
        ),
    )
    monkeypatch.setattr("orbit_x2v.plugins.hardware_probe.probe_hardware", lambda measure_bandwidth=False: fake_hw)
    clip_file = tmp_path / "te32b.safetensors"
    clip_file.write_bytes(b"\x00" * 1024)
    monkeypatch.setitem(
        sys.modules,
        "folder_paths",
        types.SimpleNamespace(
            get_filename_list=lambda _k: ["te32b.safetensors"],
            get_full_path=lambda _k, _n: str(clip_file),
            get_full_path_or_raise=lambda _k, _n: str(clip_file),
            get_folder_paths=lambda _k: [],
        ),
    )
    clip_events: list[str] = []

    class _CfgClip:
        class _P:
            offload_device = torch.device("cpu")

            def unpatch_model(self, *a, **k):
                clip_events.append("unload")

        patcher = _P()

        def tokenize(self, s):
            return s

        def encode_from_tokens_scheduled(self, t):
            clip_events.append(f"encode:{t}")
            return [[torch.ones((1, 2, 5120)), {}]]

    monkeypatch.setitem(
        sys.modules,
        "nodes",
        types.SimpleNamespace(CLIPLoader=lambda: types.SimpleNamespace(load_clip=lambda *_a, **_kw: (_CfgClip(),))),
    )
    te_node = nodes_mod.OrbitX2VLoadTextEncoder()
    clip_out, info_raw = te_node.load_text_encoder(
        mode="fidelity_32b",
        preserve_fidelity=True,
        clip_name="te32b.safetensors",
        unload_after_encode="auto",
    )
    info = json.loads(info_raw)
    assert info["unload_after_encode_active"] is False
    assert info["unload_after_encode_reason"] == "deferred_to_stage2_admission"
    clip_out.encode_from_tokens_scheduled("pos")
    clip_out.encode_from_tokens_scheduled("neg")
    assert clip_events == ["encode:pos", "encode:neg"]


def test_v053_platos_key_vace_cache_fasth3_meta_and_workflows(tmp_path: Path, monkeypatch) -> None:
    """Verify Qwen3.5-9B Plato's Key auto-discovery, VaceHintStepCache wiring, FastH3 metadata, hints, and new UI workflows."""
    import types
    orbit_root = ROOT.parent / "orbit-x2v"
    if orbit_root.is_dir() and str(orbit_root) not in sys.path:
        monkeypatch.syspath_prepend(str(orbit_root))
    import nodes as nodes_mod
    from safetensors.torch import save_file

    # 1. Plato's Key Qwen3.5-9B + pk_lora_vision auto-discovery
    te_root = tmp_path / "text_encoders"
    qwen9b_dir = te_root / "Qwen3.5-9B"
    qwen9b_dir.mkdir(parents=True)
    (qwen9b_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    pk_file = te_root / "pk_lora_vision_qwen35_9b.safetensors"
    save_file({"proj.weight": torch.zeros((2, 2), dtype=torch.float16)}, str(pk_file))
    monkeypatch.setattr(nodes_mod, "_collect_comfy_search_roots", lambda _kind, **_kw: [te_root])
    resolved_donor, resolved_proj, auto_used = nodes_mod._resolve_lightweight_encoder_assets("", "")
    assert auto_used is True
    assert resolved_donor == str(qwen9b_dir.resolve())
    assert resolved_proj == str(pk_file.resolve())

    # 2. VaceHintStepCache auto-wiring for vace_blocks when step_cache_thresh > 0
    class _DummyVaceDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8)])
            self.vace_blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8)])

    dummy_vace_dm = _DummyVaceDM()
    dummy_mp = types.SimpleNamespace(
        model=types.SimpleNamespace(diffusion_model=dummy_vace_dm),
        load_device=torch.device("cpu"),
        model_size=lambda: 1024,
    )
    fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda *_a, **_k: str(tmp_path / "wan22_vace.safetensors"))
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder_paths)
    monkeypatch.setattr("orbit_x2v.dense.loader.load_pruned_diffusion_model", lambda *_a, **_k: dummy_mp)
    monkeypatch.setattr("orbit_x2v.dense.step_cache.install_dense_step_cache", lambda *_a, **_k: object())
    monkeypatch.setattr(nodes_mod, "_wrap_h3_nonstreamed_clone", lambda *_a, **_k: None)
    _dit_mp, dit_info = nodes_mod._load_dit_model_common(
        unet_name="wan22_vace_a14b.safetensors",
        step_cache_thresh=0.08,
        runtime_paradigm="uma_resident",
    )
    assert dit_info["step_cache_mode"] == "vace_hint_cache"
    assert hasattr(dummy_mp, "_orbit_vace_step_cache")

    # 3. _build_dit_compatibility_hints & OrbitX2VApplyFastH3Preset metadata passthrough
    ltx_hints = nodes_mod._build_dit_compatibility_hints("ltx2_av_dit", "ltx-2.5-22b.safetensors", 16.0)
    assert ltx_hints and "16 GB" in ltx_hints[0] and "Roadmap" not in ltx_hints[0]
    fh_hints = nodes_mod._build_dit_compatibility_hints("minimax_h3_dense", "fasth3_omni_8step.safetensors", 16.0)
    assert any("OrbitX2VApplyFastH3Preset" in h for h in fh_hints)

    class _FakeFastH3DM:
        _orbit_ckpt_path = "custom_renamed_model.safetensors"
        _orbit_ckpt_metadata = {"fasth3_variant": "preview_4step"}

        def state_dict(self):
            return {"blocks.0.attn.qkv.weight": torch.zeros(1), "blocks.0.attn.to_gate_compress.weight": torch.zeros(1)}

    fh_mp = types.SimpleNamespace(
        model=types.SimpleNamespace(diffusion_model=_FakeFastH3DM()),
        get_model_object=lambda _n: None,
    )
    _, _, _, fh_cfg, fh_info_raw = nodes_mod.OrbitX2VApplyFastH3Preset().apply_fasth3(
        fh_mp, variant="auto", attention_backend="auto"
    )
    fh_info = json.loads(fh_info_raw)
    assert fh_cfg == 1.0
    assert fh_info["variant"] == "preview_4step"
    assert fh_info["has_vsa_gates"] is True

    # 4. Validate the new UI workflows (structure, links, widgets_values)
    ui_dir = ROOT / "example_workflows" / "ui"
    for wf_name, expected_nodes in (
        ("fasth3_omni_8step_16g.json", {"OrbitX2VLoadH3UNET", "OrbitX2VApplyFastH3Preset", "OrbitX2VLoadTextEncoder", "SamplerCustomAdvanced"}),
        ("minimini_h3_platos_key_qwen35_9b_12g.json", {"OrbitX2VLoadDiT", "OrbitX2VApplyPiH3Adapter", "OrbitX2VLoadTextEncoder", "SamplerCustomAdvanced"}),
        ("minimini_h3_triprism_8step_16g.json", {"OrbitX2VLoadH3UNET", "OrbitX2VLoadTextEncoder", "BasicGuider", "SamplerCustomAdvanced"}),
        ("minimini_h3_nvfp4_blackwell_16g.json", {"OrbitX2VLoadH3UNET", "OrbitX2VLoadTextEncoder", "BasicGuider", "SamplerCustomAdvanced"}),
        ("minimini_ltx25_22b_16g_2stage.json", {"OrbitX2VLoadDiT", "CLIPLoader", "LatentUpscaleModelLoader", "SamplerCustomAdvanced", "VAEDecodeTiled"}),
    ):
        ui_wf = json.loads((ui_dir / wf_name).read_text(encoding="utf-8"))
        assert {"nodes", "links", "version"} <= set(ui_wf.keys())
        node_ids = {n["id"] for n in ui_wf["nodes"]}
        for lk in ui_wf["links"]:
            assert lk[1] in node_ids and lk[3] in node_ids
        assert expected_nodes <= {n["type"] for n in ui_wf["nodes"]}
        assert "/path/to/" not in (ui_dir / wf_name).read_text(encoding="utf-8")


@pytest.mark.requires_orbit_v057
def test_diagnostics_v2_schema_honest_step_cache_and_load_verified(monkeypatch, tmp_path: Path) -> None:
    """Verify schema_version=2, backwards-compat v1 keys, honest step_cache status, and load_verified propagation."""
    if str(ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT))
    import nodes as nodes_mod
    from orbit_x2v.dense.checkpoint_audit import LoadConsumptionAudit, audit_checkpoint_header, finalize_load_audit

    ckpt = tmp_path / "hy15_mock.safetensors"
    ckpt.write_bytes(b"mock")

    hdr = {
        "__metadata__": {"model_type": "hunyuanvideo1.5_480p_t2v_distilled"},
        "double_blocks.0.img_attn_proj.weight": {"dtype": "F8_E4M3", "shape": [16, 16], "data_offsets": [0, 256]},
        "double_blocks.0.img_in.proj.weight": {"dtype": "F16", "shape": [16, 16, 1, 1, 1], "data_offsets": [256, 768]},
        "img_in.proj.weight": {"dtype": "F16", "shape": [16, 16, 1, 1, 1], "data_offsets": [768, 1280]},
        "cond_type_embedding.weight": {"dtype": "F16", "shape": [2, 16], "data_offsets": [1280, 1344]},
        "scaled_fp8": {"dtype": "F8_E4M3", "shape": [2], "data_offsets": [1344, 1346]},
    }
    hdr_audit = audit_checkpoint_header(hdr, hdr["__metadata__"], ckpt, family_id="hunyuan_video_dense")
    full_audit = finalize_load_audit(
        hdr_audit,
        consumption=LoadConsumptionAudit(load_verified=True, missing_keys=(), unexpected_keys=(), attached_bypasses=0),
    )

    class _DummyHYDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.double_blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8)])

    dummy_dm = _DummyHYDM()
    dummy_mp = types.SimpleNamespace(
        model=types.SimpleNamespace(diffusion_model=dummy_dm),
        load_device=torch.device("cpu"),
        model_size=lambda: 1024,
        _orbit_load_audit=full_audit,
    )

    from orbit_x2v.plugins.model_registry import CheckpointSignature, HunyuanVideoFamilyPlugin

    fake_sig = CheckpointSignature(
        keys=frozenset({"double_blocks.0.img_attn_proj.weight", "img_in.proj.weight", "cond_type_embedding.weight", "scaled_fp8"}),
        shapes={"img_in.proj.weight": (16, 16, 1, 1, 1)},
        dtypes={"double_blocks.0.img_attn_proj.weight": "F8_E4M3"},
        metadata={"model_type": "hunyuanvideo1.5_480p_t2v_distilled"},
        total_bytes=1346,
        num_blocks=1,
        quant_formats=("fp8",),
        has_svdquant_bypass=False,
        has_heterogeneous_blocks=False,
        block_layout=hdr_audit.block_layout,
        quantization=hdr_audit.quantization,
    )

    fake_folder_paths = types.SimpleNamespace(get_full_path_or_raise=lambda *_a, **_k: str(ckpt))
    monkeypatch.setitem(sys.modules, "folder_paths", fake_folder_paths)
    monkeypatch.setattr("orbit_x2v.plugins.model_registry.inspect_safetensors_signature", lambda _p: fake_sig)
    monkeypatch.setattr("orbit_x2v.plugins.model_registry.detect_model_family", lambda _s: (HunyuanVideoFamilyPlugin(), 0.94))
    monkeypatch.setattr("orbit_x2v.dense.parallel_loader.read_safetensors_header", lambda _p: (dict(hdr), 0))
    monkeypatch.setattr("orbit_x2v.dense.loader.load_pruned_diffusion_model", lambda *_a, **_k: dummy_mp)
    monkeypatch.setattr("orbit_x2v.dense.step_cache.install_dense_step_cache", lambda *_a, **_k: object())
    monkeypatch.setattr(nodes_mod, "_wrap_h3_nonstreamed_clone", lambda *_a, **_k: None)

    _mp, info = nodes_mod._load_dit_model_common(
        unet_name="hy15_mock.safetensors",
        step_cache_thresh=0.08,
        runtime_paradigm="uma_resident",
        expect_h3=False,
    )
    assert info["schema_version"] == 2
    assert info["family_id"] == "hunyuan_video_dense"
    assert info["identity"]["generation"] == "hunyuan_1.5"
    assert info["identity"]["task"] == "t2v"
    assert info["identity"]["resolution_profile"] == "480p"
    assert info["quantization"]["formats"] == ["fp8_e4m3fn"]
    assert info["strict_audit"]["load_verified"] is True
    assert info["step_cache_mode"] == "adapter_helper"
    assert info["step_cache"]["requested"] is True
    assert info["step_cache"]["dense_hook_active"] is False
    assert info["step_cache"]["dense_mode"] == "unsupported_no_trunk_hook"
    assert any("DenseStepCache automatic trunk hook is not enabled" in h for h in info["compatibility_hints"])
    assert info["memory"]["phase"] == "planned"
    assert info["memory"]["will_stream"] is False

    # Structural identity.model_scale="a14b" takes precedence over filename "5b" and low-RAM hint reports actual host RAM
    hints_a14b = nodes_mod._build_dit_compatibility_hints(
        family_id="wan22_dense",
        unet_name="wan2.2_v5b_custom.safetensors",
        vram_gib=12.0,
        identity={"model_scale": "a14b"},
        host_avail_gib=18.5,
    )
    assert any("wan_2.1_vae.safetensors" in h for h in hints_a14b)
    assert any("18.5 GiB" in h for h in hints_a14b)
    assert not any("<=32 GB" in h or "`ComfyUI Free`" in h for h in hints_a14b)


@pytest.mark.requires_orbit_v057
def test_pkgB_streamer_evict_to_meta_on_tight_ram_unload_and_rehydrate(monkeypatch) -> None:
    """Verify tight-RAM unload evicts streamed weights to meta (no CPU OOM spike) and reloads seamlessly."""
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _EvictStreamer:
        is_cuda = True

        def __init__(self, dm, keep_gpu_blocks=2, device=None, auto_rebind=True):
            self.dm = dm
            self.device = torch.device("cpu")
            dm._orbit_block_streamer = self

        def close(self):
            if getattr(self.dm, "_orbit_block_streamer", None) is self:
                delattr(self.dm, "_orbit_block_streamer")

    def _make_dm(tag: int) -> torch.nn.Module:
        dm = torch.nn.Module()
        dm.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)])
        with torch.no_grad():
            dm.blocks[0].weight.fill_(float(tag))
        return dm

    rehydrate_calls: list[int] = []
    unpatch_devices: list[object] = []

    class _FakeMP:
        def __init__(self, tag: int = 1):
            self.model = types.SimpleNamespace(
                diffusion_model=_make_dm(tag),
                device=torch.device("cpu"),
                model_loaded_weight_memory=0,
                model_offload_buffer_memory=0,
                current_weight_patches_uuid=None,
            )
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.backup = {"dummy": types.SimpleNamespace(inplace_update=False, weight=torch.zeros(1))}
            self.object_patches = {}
            self.object_patches_backup = {}
            self.hook_backup = {}
            self.cached_patcher_init = (self._reinit, (tag + 1,))

        @staticmethod
        def _reinit(next_tag: int):
            rehydrate_calls.append(next_tag)
            return _FakeMP(next_tag)

        def is_dynamic(self):
            return False

        def model_size(self):
            return 1024

        def load(self, *a, **kw):
            pass

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            unpatch_devices.append((device_to, unpatch_weights))
            if device_to is not None:
                # Simulate Comfy calling model.to(cpu) — must NOT be triggered when weights are meta!
                for p in self.model.diffusion_model.parameters():
                    assert p.device.type != "meta"

        def detach(self, unpatch_all=True):
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)

        def clone(self):
            c = _FakeMP.__new__(_FakeMP)
            c.model = self.model
            c.load_device = self.load_device
            c.offload_device = self.offload_device
            c.patches = {}
            c.patches_uuid = None
            c.backup = {}
            c.object_patches = {}
            c.object_patches_backup = {}
            c.hook_backup = {}
            c.cached_patcher_init = self.cached_patcher_init
            return c

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _EvictStreamer)
    monkeypatch.setattr(
        dense_streaming,
        "should_evict_weights_on_unload",
        lambda _dm: (True, {"host_avail_bytes": 4 * (1024**3)}),
    )

    mp = _FakeMP(tag=1)
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp2 = mp.clone()

    mp.load(torch.device("cpu"))
    assert mp.model.diffusion_model.blocks[0].weight.device.type == "cpu"

    # Unload must evict weights to meta cleanly and pass device_to=None to orig_unpatch
    mp.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    state = mp._orbit_streamer_state
    assert state["weights_evicted"] is True
    assert mp.model.diffusion_model.blocks[0].weight.device.type == "meta"
    assert mp.backup == {}
    assert unpatch_devices[-1] == (None, True)

    # Subsequent load seamlessly re-hydrates model across BOTH mp and sibling clone mp2
    mp2.load(torch.device("cpu"))
    assert rehydrate_calls == [2]
    assert state["weights_evicted"] is False
    assert mp.model is mp2.model
    assert mp.model.diffusion_model.blocks[0].weight.device.type == "cpu"
    assert float(mp.model.diffusion_model.blocks[0].weight[0, 0].item()) == 2.0


@pytest.mark.requires_orbit_v057
def test_pkgD_multilora_auto_concat_and_budget_keep_downshift(monkeypatch) -> None:
    """Package D: native stacked bypass LoRAs auto-compile via exact_concat and downshift keep_gpu_blocks."""
    from nodes import _attach_h3_block_streamer
    import orbit_x2v.dense.runner as dense_runner
    import orbit_x2v.dense.streaming as dense_streaming
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    class _FakeQBase(torch.nn.Module):
        def __init__(self, dim: int = 32) -> None:
            super().__init__()
            self.in_features = dim
            self.out_features = dim
            self.weight = torch.nn.Parameter(torch.ones((dim, dim), dtype=torch.bfloat16) * 0.1, requires_grad=False)
            self.lora_A = torch.nn.Parameter(torch.zeros((4, dim), dtype=torch.bfloat16), requires_grad=False)
            self.lora_B = torch.nn.Parameter(torch.zeros((dim, 4), dtype=torch.bfloat16), requires_grad=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x @ self.weight.t()

    class _MultiloraDM(torch.nn.Module):
        def __init__(self, n_blocks: int = 6, dim: int = 32) -> None:
            super().__init__()
            self.blocks = torch.nn.ModuleList(
                [SVDQuantBypassLinear(_FakeQBase(dim)) for _ in range(n_blocks)]
            )

    built_keeps: list[int] = []

    class _FakeStreamer:
        def __init__(self, dm, keep_gpu_blocks, device=None, pin_host=False, **_kw) -> None:
            self.dm = dm
            self.keep = int(keep_gpu_blocks)
            self.device = device or torch.device("cpu")
            built_keeps.append(self.keep)

        def close(self) -> None:
            pass

    class _MultiMP:
        def __init__(self, dm: torch.nn.Module) -> None:
            self.model = types.SimpleNamespace(diffusion_model=dm, device=torch.device("cpu"), current_weight_patches_uuid=None)
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches: dict[str, list[Any]] = {}
            self.patches_uuid = "p0"
            self.backup = {}
            self.object_patches = {}
            self.object_patches_backup = {}
            self.hook_backup = {}

        def is_dynamic(self):
            return False

        def model_size(self):
            return 1024

        def load(self, *a, **kw):
            pass

        def unpatch_model(self, *a, **kw):
            pass

        def detach(self, *a, **kw):
            return self.model

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _FakeStreamer)
    monkeypatch.setattr(
        dense_streaming,
        "should_evict_weights_on_unload",
        lambda _dm: (False, {}),
    )
    monkeypatch.setattr(
        dense_runner,
        "resolve_keep_gpu_blocks",
        lambda vram_gb, n_blocks, *_a, unet_size_gib=None, **_kw: 2 if (unet_size_gib or 0.0) > 2.5e-5 else 5,
    )

    dm = _MultiloraDM(n_blocks=6, dim=32)
    base_bytes = sum(dense_streaming.measure_model_block_bytes(dm)[1])
    mp = _MultiMP(dm)
    _attach_h3_block_streamer(
        mp,
        dm,
        keep_gpu_blocks=5,
        _full_model_size=base_bytes,
        _exec_opts={"vram_gb": 12.0, "keep_was_auto": True},
    )

    # First load with no LoRAs: keeps 5 blocks
    mp.load(torch.device("cpu"))
    assert built_keeps[-1] == 5

    # Attach 8 native stacked LoRAs via mp.patches -> total_measured > 1.25 * base_bytes, u_gib > 1e-4
    for b_idx in range(6):
        entries = []
        for l_idx in range(8):
            up = torch.ones((32, 4), dtype=torch.float32) * (0.01 * (l_idx + 1))
            down = torch.ones((4, 32), dtype=torch.float32) * 0.01
            entries.append((1.0, ("lora", (up, down, 4.0, None, None)), 1.0, None, None))
        mp.patches[f"blocks.{b_idx}.weight"] = entries
    mp.patches_uuid = "p_8loras"

    mp.load(torch.device("cpu"))
    # Must auto-compile all 8 branches into 1 concatenated branch of rank 32 per layer
    for blk in dm.blocks:
        assert len(blk._lora_adapters) == 1
        assert blk._lora_adapters[0][0].shape == (32, 32)
        assert blk._lora_adapters[0][1].shape == (32, 32)
    # Must downshift keep_gpu_blocks 5 -> 2 and rebuild streamer with streamed_vram_bytes reflecting adapters
    assert built_keeps[-1] == 2
    assert mp._orbit_streamer_state["keep_gpu_blocks"] == 2
    assert mp._orbit_streamer_state["streamed_vram_bytes"] > base_bytes


def test_pkgE_diagnostics_v2_optional_multilora_section() -> None:
    """Package E: build_model_info_v2 omits multilora when None and includes it when provided."""
    from diagnostics import build_model_info_v2

    common_kw = dict(
        unet_name="hy15_480p_svdq.safetensors",
        weight_dtype="default",
        family_id="hunyuan_video_dense",
        family_confidence=0.99,
        paradigm="discrete_offload",
        num_blocks=54,
        keep_gpu_blocks=14,
        will_stream=True,
        auto_decision_reason="orbit_x2v_2slot_streamer",
        mlp_chunk_size=16384,
        sage_fp8_applied=False,
        step_cache_thresh=0.0,
        step_cache_mode="disabled",
        dense_hook_active=False,
        vace_cache_active=False,
        compat_hints=[],
        strict_audit={"audit_status": "verified", "strict_ok": True},
    )
    without_lora = build_model_info_v2(**common_kw)
    assert without_lora["schema_version"] == 2
    assert "multilora" not in without_lora

    ov = {"total_adapter_bytes": 123456, "total_lora_branches": 10}
    with_lora = build_model_info_v2(**common_kw, multilora_overhead=ov)
    assert with_lora["schema_version"] == 2
    assert with_lora["multilora"] == ov


def test_clone_load_audit_attribution_streamed_and_nonstreamed(monkeypatch) -> None:
    """Clone propagates _orbit_load_audit only when sharing the DM, syncs new DM audit, and clears stale audit."""
    if str(ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT))
    from nodes import _attach_h3_block_streamer, _wrap_h3_nonstreamed_clone

    def _make_dm(audit=None):
        dm = torch.nn.Module()
        dm.blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])
        if audit is not None:
            dm._orbit_load_audit = audit
        return dm

    class _CloneableMP:
        def __init__(self, dm, *, copy_stale_audit_on_override: bool = False):
            self.model = types.SimpleNamespace(
                diffusion_model=dm,
                device=torch.device("cpu"),
                current_weight_patches_uuid=None,
            )
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.backup = {}
            self.object_patches = {}
            self.object_patches_backup = {}
            self.hook_backup = {}
            self._copy_stale = copy_stale_audit_on_override

        def is_dynamic(self):
            return False

        def model_size(self):
            return 1024

        def clone(self, model_override=None):
            c = _CloneableMP(
                getattr(model_override, "diffusion_model", self.model.diffusion_model),
                copy_stale_audit_on_override=self._copy_stale,
            )
            c.model = model_override if model_override is not None else self.model
            if self._copy_stale and hasattr(self, "_orbit_load_audit"):
                c._orbit_load_audit = self._orbit_load_audit
            return c

    parent_audit = {"audit_status": "verified", "tag": "parent"}
    other_audit = {"audit_status": "unverified", "tag": "other"}

    for mode in ("nonstreamed", "streamed"):
        dm_parent = _make_dm(audit=parent_audit)
        mp = _CloneableMP(dm_parent, copy_stale_audit_on_override=True)
        mp._orbit_load_audit = parent_audit
        if mode == "nonstreamed":
            _wrap_h3_nonstreamed_clone(mp, exec_opts={"paradigm": "off"})
        else:
            _attach_h3_block_streamer(mp, dm_parent, keep_gpu_blocks=1, _full_model_size=1024)

        same_clone = mp.clone()
        assert getattr(same_clone, "_orbit_load_audit", None) is parent_audit

        dm_clean_other = _make_dm(audit=None)
        override_clean = types.SimpleNamespace(
            diffusion_model=dm_clean_other,
            device=torch.device("cpu"),
            current_weight_patches_uuid=None,
        )
        clean_clone = mp.clone(model_override=override_clean)
        assert not hasattr(clean_clone, "_orbit_load_audit")

        dm_audited_other = _make_dm(audit=other_audit)
        override_audited = types.SimpleNamespace(
            diffusion_model=dm_audited_other,
            device=torch.device("cpu"),
            current_weight_patches_uuid=None,
        )
        audited_clone = mp.clone(model_override=override_audited)
        assert getattr(audited_clone, "_orbit_load_audit", None) is other_audit


@pytest.mark.requires_orbit_v057
def test_rehydration_clears_stale_load_audit_when_reloaded_has_none(monkeypatch) -> None:
    """Re-hydrating an evicted model clears stale _orbit_load_audit when the reloaded patcher/DM has none."""
    if str(ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT))
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _EvictStreamer:
        is_cuda = True

        def __init__(self, dm, keep_gpu_blocks=2, device=None, auto_rebind=True):
            self.dm = dm
            self.device = torch.device("cpu")
            dm._orbit_block_streamer = self

        def close(self):
            if getattr(self.dm, "_orbit_block_streamer", None) is self:
                delattr(self.dm, "_orbit_block_streamer")

    def _make_dm() -> torch.nn.Module:
        dm = torch.nn.Module()
        dm.blocks = torch.nn.ModuleList([torch.nn.Linear(8, 8), torch.nn.Linear(8, 8)])
        return dm

    class _RehydMP:
        def __init__(self, has_audit: bool):
            self.model = types.SimpleNamespace(
                diffusion_model=_make_dm(),
                device=torch.device("cpu"),
                model_loaded_weight_memory=0,
                model_offload_buffer_memory=0,
                current_weight_patches_uuid=None,
            )
            if has_audit:
                self._orbit_load_audit = {"audit_status": "verified"}
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.backup = {}
            self.object_patches = {}
            self.object_patches_backup = {}
            self.hook_backup = {}
            self.cached_patcher_init = (lambda: _RehydMP(has_audit=False), ())

        def is_dynamic(self):
            return False

        def model_size(self):
            return 1024

        def load(self, *a, **kw):
            pass

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            pass

        def clone(self):
            c = _RehydMP.__new__(_RehydMP)
            c.model = self.model
            c.load_device = self.load_device
            c.offload_device = self.offload_device
            c.patches = {}
            c.patches_uuid = None
            c.backup = {}
            c.object_patches = {}
            c.object_patches_backup = {}
            c.hook_backup = {}
            c.cached_patcher_init = self.cached_patcher_init
            return c

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _EvictStreamer)
    monkeypatch.setattr(
        dense_streaming,
        "should_evict_weights_on_unload",
        lambda _dm: (True, {"host_avail_bytes": 4 * (1024**3)}),
    )

    mp = _RehydMP(has_audit=True)
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp2 = mp.clone()
    assert getattr(mp2, "_orbit_load_audit", None) == {"audit_status": "verified"}

    mp.load(torch.device("cpu"))
    mp.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    assert mp._orbit_streamer_state["weights_evicted"] is True

    mp2.load(torch.device("cpu"))
    assert mp._orbit_streamer_state["weights_evicted"] is False
    assert not hasattr(mp, "_orbit_load_audit")
    assert not hasattr(mp2, "_orbit_load_audit")


def test_release_streamer_state_legacy_engine_fallback(monkeypatch) -> None:
    """_release_streamer_state closes streamer cleanly and skips meta eviction when v0.5.7 symbols are absent."""
    if str(ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(ROOT))
    import orbit_x2v.dense as dense_pkg
    from nodes import _release_streamer_state

    stub_streaming = types.ModuleType("orbit_x2v.dense.streaming")
    stub_streaming._move_module_to_device = lambda mod, dev: True
    monkeypatch.setitem(sys.modules, "orbit_x2v.dense.streaming", stub_streaming)
    monkeypatch.setattr(dense_pkg, "streaming", stub_streaming, raising=False)

    closed: list[bool] = []

    class _FakeStreamer:
        is_cuda = False

        def close(self) -> None:
            closed.append(True)

    dm = torch.nn.Linear(4, 4)
    state = {
        "streamer": _FakeStreamer(),
        "offload_failed": False,
        "dm_ref": lambda: dm,
    }
    moved = _release_streamer_state(state)
    assert moved is True
    assert closed == [True]
    assert state["streamer"] is None
    assert not state.get("weights_evicted")


@pytest.mark.requires_orbit_v057
def test_pkgB_3tuple_rehydrate_sibling_stale_dm_and_partial_evict_failure(monkeypatch) -> None:
    """Verify v0.5.8 fixes: 3-tuple cached_patcher_init, sibling dm_ref freshness, and mid-eviction safety."""
    import orbit_x2v.dense.streaming as dense_streaming
    from nodes import _attach_h3_block_streamer

    class _EvictStreamer:
        is_cuda = True

        def __init__(self, dm, keep_gpu_blocks=2, device=None, auto_rebind=True):
            self.dm = dm
            self.device = torch.device("cpu")
            dm._orbit_block_streamer = self

        def close(self):
            if getattr(self.dm, "_orbit_block_streamer", None) is self:
                delattr(self.dm, "_orbit_block_streamer")

    def _make_dm(tag: int, *, fail_sync: bool = False) -> torch.nn.Module:
        dm = torch.nn.Module()
        b0 = torch.nn.Linear(8, 8)
        b1 = torch.nn.Linear(8, 8)
        with torch.no_grad():
            b0.weight.fill_(float(tag))
            b1.weight.fill_(float(tag))
        if fail_sync:
            def _boom() -> None:
                raise RuntimeError("injected mid-eviction sync error")
            b1._sync_base_tensors = _boom  # type: ignore[attr-defined]
        dm.blocks = torch.nn.ModuleList([b0, b1])
        return dm

    rehydrate_calls: list[int] = []
    unpatch_devices: list[object] = []

    class _FakeMP:
        def __init__(self, tag: int = 1, *, use_3tuple: bool = False, fail_sync: bool = False):
            self.model = types.SimpleNamespace(
                diffusion_model=_make_dm(tag, fail_sync=fail_sync),
                device=torch.device("cpu"),
                model_loaded_weight_memory=0,
                model_offload_buffer_memory=0,
                current_weight_patches_uuid=None,
            )
            self.load_device = torch.device("cpu")
            self.offload_device = torch.device("cpu")
            self.patches = {}
            self.patches_uuid = None
            self.backup = {}
            self.object_patches = {}
            self.object_patches_backup = {}
            self.hook_backup = {}
            if use_3tuple:
                self.cached_patcher_init = (self._reinit_tuple, (tag + 1,), 1)
            else:
                self.cached_patcher_init = (self._reinit_2tuple, (tag + 1,))

        @staticmethod
        def _reinit_2tuple(next_tag: int):
            rehydrate_calls.append(next_tag)
            return _FakeMP(next_tag, use_3tuple=False, fail_sync=False)

        @staticmethod
        def _reinit_tuple(next_tag: int):
            rehydrate_calls.append(next_tag)
            return ("unused_clip", _FakeMP(next_tag, use_3tuple=True, fail_sync=False))

        def is_dynamic(self):
            return False

        def model_size(self):
            return 1024

        def load(self, *a, **kw):
            pass

        def unpatch_model(self, device_to=None, unpatch_weights=True):
            unpatch_devices.append((device_to, unpatch_weights))
            if device_to is not None:
                for p in self.model.diffusion_model.parameters():
                    assert p.device.type != "meta"

        def detach(self, unpatch_all=True):
            self.unpatch_model(self.offload_device, unpatch_weights=unpatch_all)

        def clone(self):
            c = _FakeMP.__new__(_FakeMP)
            c.model = self.model
            c.load_device = self.load_device
            c.offload_device = self.offload_device
            c.patches = {}
            c.patches_uuid = None
            c.backup = {}
            c.object_patches = {}
            c.object_patches_backup = {}
            c.hook_backup = {}
            c.cached_patcher_init = self.cached_patcher_init
            return c

    monkeypatch.setattr(dense_streaming, "FixedSlotBlockStreamer", _EvictStreamer)
    monkeypatch.setattr(
        dense_streaming,
        "should_evict_weights_on_unload",
        lambda _dm: (True, {"host_avail_bytes": 4 * (1024**3)}),
    )

    # 1. 3-tuple cached_patcher_init + sibling clone stale dm_ref with strong ref to old DM alive
    rehydrate_calls.clear()
    unpatch_devices.clear()
    mp = _FakeMP(tag=1, use_3tuple=True)
    _attach_h3_block_streamer(mp, mp.model.diffusion_model, keep_gpu_blocks=1)
    mp2 = mp.clone()
    stale_dm_strong_ref = mp.model.diffusion_model  # keep old DM alive intentionally

    mp.load(torch.device("cpu"))
    mp.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    assert mp._orbit_streamer_state["weights_evicted"] is True

    # Reload via mp, then load & clone via sibling mp2: must see NEW DM, not stale_dm_strong_ref
    mp.load(torch.device("cpu"))
    new_dm = mp.model.diffusion_model
    assert new_dm is not stale_dm_strong_ref
    assert rehydrate_calls == [2]

    mp2.load(torch.device("cpu"))
    assert mp2.model.diffusion_model is new_dm
    assert float(mp2.model.diffusion_model.blocks[0].weight[0, 0].item()) == 2.0
    mp2_child = mp2.clone()
    assert mp2_child.model.diffusion_model is new_dm
    assert rehydrate_calls == [2]

    # 2. Mid-eviction failure preserves weights_evicted=True and re-hydrates instead of falling back to CPU offload
    rehydrate_calls.clear()
    unpatch_devices.clear()
    mp_fail = _FakeMP(tag=1, use_3tuple=False, fail_sync=True)
    _attach_h3_block_streamer(mp_fail, mp_fail.model.diffusion_model, keep_gpu_blocks=1)
    mp_fail.load(torch.device("cpu"))
    mp_fail.unpatch_model(torch.device("cpu"), unpatch_weights=True)
    assert mp_fail._orbit_streamer_state["weights_evicted"] is True
    # Must NOT pass non-None device_to to orig_unpatch on half-evicted model
    assert unpatch_devices[-1] == (None, True)
    mp_fail.load(torch.device("cpu"))
    assert rehydrate_calls == [2]
    assert float(mp_fail.model.diffusion_model.blocks[0].weight[0, 0].item()) == 2.0


def test_offload_patched_key_to_device_syncs_svdquant_base() -> None:
    from nodes import _offload_patched_key_to_device
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    base = torch.nn.Linear(4, 4, bias=True)
    wrap = SVDQuantBypassLinear(base)
    root = torch.nn.Module()
    root.proj = wrap

    _offload_patched_key_to_device(root, "proj.weight", torch.device("meta"))
    assert wrap._parameters["weight"].device.type == "meta"
    assert wrap.base._parameters["weight"] is wrap._parameters["weight"]








