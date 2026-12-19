"""Frozen v0.7.0 public ComfyUI node contract snapshot test.

Locks every registered node class_type, display_name, FUNCTION, RETURN_TYPES,
and INPUT_TYPES key order so v0.8.0 refactors cannot break existing v0.7 workflows.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

PLUGIN_DIR = Path(__file__).resolve().parent.parent
COMFY_DIR = PLUGIN_DIR.parent / "ComfyUI"


def _load_nodes_module():
    for p in (str(PLUGIN_DIR), str(COMFY_DIR)):
        if p not in sys.path and Path(p).is_dir():
            sys.path.insert(0, p)
    name = "orbitx2v_nodes_v07_snapshot"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PLUGIN_DIR / "nodes.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V07_NODE_CONTRACT = {
    "OrbitX2VApplyFastH3Preset": {
        "display_name": "OrbitX2V Apply FastH3 / Omni Preset",
        "function": "apply_fasth3",
        "return_types": ["MODEL", "SIGMAS", "SIGMAS", "FLOAT", "STRING"],
        "required_keys": ["model", "variant", "attention_backend", "video_shift", "audio_shift", "steps_override"],
        "optional_keys": [],
    },
    "OrbitX2VApplyPiH3Adapter": {
        "display_name": "OrbitX2V Apply pi-H3 Adapter (2/4-Step + DWD)",
        "function": "apply_pi_h3",
        "return_types": ["MODEL", "SIGMAS", "STRING"],
        "required_keys": ["model", "adapter_name", "strength", "steps", "enable_dwd"],
        "optional_keys": ["adapter_path_override", "min_raw_t", "max_raw_t", "final_step_size_scale"],
    },
    "OrbitX2VApplySVDQuantLoRA": {
        "display_name": "OrbitX2V Apply SVDQuant LoRA",
        "function": "apply_lora",
        "return_types": ["MODEL", "STRING"],
        "required_keys": ["model", "lora_name", "strength_model"],
        "optional_keys": ["clear_existing"],
    },
    "OrbitX2VFastVAEDecode": {
        "display_name": "OrbitX2V Fast VAE Decode (Adaptive)",
        "function": "decode",
        "return_types": ["IMAGE", "STRING"],
        "required_keys": ["samples", "vae"],
        "optional_keys": ["strategy", "vram_reserve_gb", "max_retries"],
    },
    "OrbitX2VHardwareProbe": {
        "display_name": "OrbitX2V Hardware Probe",
        "function": "probe",
        "return_types": ["STRING"],
        "required_keys": ["gpu_index"],
        "optional_keys": [],
    },
    "OrbitX2VLingBotLoader": {
        "display_name": "OrbitX2V LingBot-30B Loader",
        "function": "load_pipeline",
        "return_types": ["ORBIT_LINGBOT_PIPE"],
        "required_keys": [
            "model_root", "hf_mirror", "vram_budget_gb", "precision_mode",
            "step_cache_thresh", "attn_backend", "kernel_mode", "fuse_adaln",
            "fuse_qk_rope", "vae_tiling", "moe_top_k",
        ],
        "optional_keys": [],
    },
    "OrbitX2VLingBotSampler": {
        "display_name": "OrbitX2V LingBot-30B Sampler",
        "function": "generate",
        "return_types": ["IMAGE", "STRING", "STRING"],
        "required_keys": [
            "orbit_pipe", "prompt", "negative_prompt", "width", "height",
            "num_frames", "steps", "guidance_scale", "shift", "seed",
            "batch_cfg", "save_mp4", "output_filename_prefix", "fps", "release_after",
        ],
        "optional_keys": [],
    },
    "OrbitX2VLoRALoader": {
        "display_name": "OrbitX2V LoRA Loader (Universal / Quantized)",
        "function": "load_lora",
        "return_types": ["MODEL", "CLIP", "STRING"],
        "required_keys": ["model", "lora_name", "strength_model"],
        "optional_keys": ["clip", "strength_clip", "mode", "clear_existing"],
    },
    "OrbitX2VLoadDiT": {
        "display_name": "OrbitX2V Load DiT (Universal)",
        "function": "load_dit",
        "return_types": ["MODEL", "STRING"],
        "required_keys": ["unet_name", "weight_dtype"],
        "optional_keys": [
            "parallel_workers", "mlp_chunk_size", "runtime_paradigm",
            "keep_gpu_blocks", "sage_fp8_attention", "step_cache_thresh", "ownership_mode",
            "sparse_attention",
        ],
    },
    "OrbitX2VLoadH3UNET": {
        "display_name": "OrbitX2V Load H3 UNET (MiniMini-H3)",
        "function": "load_unet",
        "return_types": ["MODEL"],
        "required_keys": ["unet_name", "weight_dtype"],
        "optional_keys": [
            "parallel_workers", "mlp_chunk_size", "runtime_paradigm",
            "keep_gpu_blocks", "sage_fp8_attention", "step_cache_thresh", "ownership_mode",
            "sparse_attention",
        ],
    },
    "OrbitX2VLoadTextEncoder": {
        "display_name": "OrbitX2V Load Text Encoder (Dual-Mode)",
        "function": "load_text_encoder",
        "return_types": ["CLIP", "STRING"],
        "required_keys": ["mode", "preserve_fidelity", "weight_quant", "clip_name"],
        "optional_keys": ["vram_budget_gib", "donor_model_path", "projection_path", "mlp_act", "unload_after_encode"],
    },
    "OrbitX2VMagi2Planner": {
        "display_name": "OrbitX2V MAGI-2 114B Planner (CPU)",
        "function": "plan_capacity",
        "return_types": ["STRING", "INT", "FLOAT"],
        "required_keys": ["paradigm", "vram_budget_gb", "vram_budget_gb_gpu1", "split_layer", "activation_reserve_gb"],
        "optional_keys": [],
    },
}


def test_v07_node_contract_snapshot_matches():
    mod = _load_nodes_module()
    actual = {}
    for class_type, cls in sorted(mod.NODE_CLASS_MAPPINGS.items()):
        inp = cls.INPUT_TYPES()
        actual[class_type] = {
            "display_name": mod.NODE_DISPLAY_NAME_MAPPINGS.get(class_type, ""),
            "function": getattr(cls, "FUNCTION", ""),
            "return_types": list(getattr(cls, "RETURN_TYPES", ())),
            "required_keys": list((inp.get("required") or {}).keys()),
            "optional_keys": list((inp.get("optional") or {}).keys()),
        }
    assert actual == V07_NODE_CONTRACT
