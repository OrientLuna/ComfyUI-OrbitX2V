"""Structured v2 diagnostics, model identity reporting, and compatibility hints for ComfyUI-OrbitX2V."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def build_dit_compatibility_hints(
    family_id: str,
    unet_name: str,
    vram_gib: float,
    *,
    identity: Mapping[str, Any] | None = None,
    host_avail_gib: float | None = None,
    step_cache_requested: bool = False,
    dense_hook_active: bool = False,
    vace_cache_active: bool = False,
    strict_audit: Mapping[str, Any] | None = None,
) -> list[str]:
    """Return practical ComfyUI workflow compatibility hints grounded in model identity and hardware state."""
    fam = str(family_id or "").strip().lower()
    uname = str(unet_name or "").strip().lower()
    vram = float(vram_gib or 0.0)
    ident = dict(identity or {})
    scale = str(ident.get("model_scale", "")).lower()
    task = str(ident.get("task", "")).lower()
    hints: list[str] = []

    if fam == "wan22_dense" or "wan2.2" in uname or "wan22" in uname:
        is_5b = (scale == "5b") if scale not in ("", "unknown") else ("5b" in uname)
        if not is_5b:
            hints.append(
                "Wan2.2 A14B outputs 16-channel latents: pair Stage-3 VAELoader with `wan_2.1_vae.safetensors` "
                "(do NOT use 48-channel `wan2.2_vae.safetensors`, which is only for Wan2.2 5B). "
                "/ Wan2.2 14B 须搭配 16 通道 `wan_2.1_vae.safetensors` 解码（48 通道 `wan2.2_vae.safetensors` 仅用于 5B）。"
            )
        avail_ram = float(host_avail_gib) if host_avail_gib is not None else 0.0
        if (0.0 < vram <= 12.5) or (0.0 < avail_ram <= 24.0):
            ram_desc = f" (~{avail_ram:.1f} GiB host RAM available)" if avail_ram > 0.0 else ""
            hints.append(
                f"On <=12 GB GPUs or tight host RAM{ram_desc}, run Wan2.2 A14B `high_noise` and `low_noise` experts in sequential stages "
                "to avoid full CPU-offload host RAM spikes instead of relying on full-model unload alone. "
                "/ 10–12 GB 显存或紧内存建议分步接力高/低噪双专家并分阶段执行，避免整模型卸载回 CPU 造成内存峰值。"
            )
    elif fam == "hunyuan_video_dense" or "hunyuan" in uname:
        if task == "unknown":
            hints.append(
                "HunyuanVideo sub-task (480p T2V vs 720p I2V) could not be determined solely from tensor structure; "
                "verify matching latent resolution and conditioning inputs in workflow. "
                "/ 混元子任务无法仅凭张量结构区分，请在工作流中核对分辨率与图/文条件节点。"
            )
        if 0.0 < vram <= 12.5:
            hints.append(
                "On 10 GB GPUs, HunyuanVideo 1.5 Stage-1 encoders (~9.3 GiB) and untiled Stage-3 VAE (~9.4 GiB) run near the VRAM ceiling: "
                "unload Stage-1 before sampling and enable `VAEDecodeTiled` for >33 frames. "
                "/ 10 GB 显卡运行混元 1.5 时，请先释放编码器再采样；超过 33 帧建议改用 `VAEDecodeTiled`。"
            )
    elif fam == "ltx2_av_dit" or "ltx-2" in uname or "ltx2" in uname:
        if 0.0 < vram < 24.0:
            hints.append(
                "LTX-2.5 22B (`mixed_w6_w4_svdq32` + Gemma-4-12B INT8-ConvRot + x2 Spatial Upscaler) is verified E2E on 16 GB GPUs "
                "with stage isolation and tiled VAE decode (`48 GB` supports resident E2E). "
                "/ LTX-2.5 22B 已在 16 GB 独显通过分阶段 + x2 超分 + 分块 VAE 完整闭环（48 GB 支持全常驻）。"
            )
    elif fam.startswith("minimax_h3") or "minimax" in uname or "minimini" in uname or "fasth3" in uname:
        if "fasth3" in uname:
            hints.append(
                "FastH3 / FastH3-Omni detected: connect `OrbitX2VApplyFastH3Preset` (`video_sigmas` -> `SamplerCustomAdvanced`, `BasicGuider` CFG=1.0). "
                "/ 检测到 FastH3 / FastH3-Omni：请连接 `OrbitX2VApplyFastH3Preset`（`video_sigmas` 接入采样器，配合 `BasicGuider` CFG=1.0）。"
            )
        if "triprism" in uname:
            hints.append(
                "TriPrism detected: run 8 steps with `BasicScheduler(simple, 8)` + `KSamplerSelect(euler)` + `BasicGuider` (CFG=1.0); "
                "on 12 GB GPUs pair with `Plato's Key` Stage-1 (`Qwen3.5-9B INT8`). "
                "/ 检测到 TriPrism 8 步版：请用 `BasicScheduler(simple, 8)` + `euler` + `BasicGuider`（CFG=1.0）；12 GB 显卡请搭配 `Plato's Key` Stage-1。"
            )
        if "nvfp4" in uname:
            hints.append(
                "NVFP4 checkpoint detected: native FP4 execution targets Blackwell (`sm_120/121`) with `comfy-kitchen >= 0.2.42` (20 steps `euler`/`simple`). "
                "/ 检测到 NVFP4 权重：原生 FP4 算子面向 Blackwell（`sm_120/121`）+ `comfy-kitchen >= 0.2.42`（20 步 `euler`/`simple`）。"
            )
        if 0.0 < vram <= 12.5:
            hints.append(
                "On 10–12 GB GPUs, use `OrbitX2VLoadTextEncoder` (`Plato's Key` `Qwen3.5-9B INT8` / `Qwen3.5-2B BF16` or `Qwen3-VL-8B + ClipProj`) "
                "paired with `pi-H3 4-Step DWD` for T2V short clips; use 16 GB+ GPUs with the 32B encoder for 5s (124f) or I2V/FL2V workflows. "
                "/ 10–12 GB 档推荐使用 `OrbitX2VLoadTextEncoder`（`Plato's Key Qwen3.5-9B INT8` / `Qwen3.5-2B` 或 `Qwen3-VL-8B + ClipProj`）搭配 `pi-H3 4 步 DWD`；5 秒长片或图生/首尾帧建议 16 GB+。"
            )

    if step_cache_requested and not dense_hook_active and not vace_cache_active:
        hints.append(
            f"DenseStepCache automatic trunk hook is not enabled for family '{fam or 'unknown'}' (helper-only / 0 automatic skips). "
            "/ 当前家族尚未启用主干 DenseStepCache 自动跳步 Hook（仅保留外部 helper 接口，不会自动跳步）。"
        )

    if isinstance(strict_audit, Mapping) and strict_audit.get("strict_ok") is False:
        hints.append(
            "Strict checkpoint audit flagged structural or quantization warnings; inspect `strict_audit` details before sampling."
        )

    return hints


def build_model_info_v2(
    *,
    unet_name: str,
    weight_dtype: str,
    family_id: str,
    family_confidence: float,
    paradigm: str,
    num_blocks: int,
    keep_gpu_blocks: int,
    will_stream: bool,
    auto_decision_reason: str,
    mlp_chunk_size: int,
    sage_fp8_applied: bool,
    step_cache_thresh: float,
    step_cache_mode: str,
    dense_hook_active: bool,
    vace_cache_active: bool,
    compat_hints: list[str],
    strict_audit: dict[str, Any] | None,
    identity: dict[str, Any] | None = None,
    structure: dict[str, Any] | None = None,
    quantization: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
    multilora_overhead: Mapping[str, Any] | None = None,
    attention: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble backwards-compatible v1 + structured schema_version=2 model_info payload."""
    step_cache_requested = float(step_cache_thresh) > 0.0
    if not step_cache_requested:
        dense_status = "disabled"
    elif dense_hook_active:
        dense_status = "hook"
    else:
        dense_status = "unsupported_no_trunk_hook"

    payload: dict[str, Any] = {
        # Backwards-compatible v1 top-level keys
        "unet_name": unet_name,
        "weight_dtype": weight_dtype,
        "family_id": family_id,
        "family_confidence": round(float(family_confidence), 4),
        "paradigm": paradigm,
        "num_blocks": int(num_blocks),
        "keep_gpu_blocks": int(keep_gpu_blocks),
        "will_stream": bool(will_stream),
        "auto_decision_reason": auto_decision_reason,
        "mlp_chunk_size": int(mlp_chunk_size),
        "sage_fp8_applied": bool(sage_fp8_applied),
        "step_cache_thresh": float(step_cache_thresh),
        "step_cache_mode": step_cache_mode,
        "compatibility_hints": list(compat_hints),
        "strict_audit": strict_audit,
        # v0.5.7 schema_version=2 structured sections
        "schema_version": 2,
        "identity": identity,
        "structure": structure,
        "quantization": quantization,
        "memory": (
            dict(memory)
            if memory is not None
            else {
                "phase": "planned",
                "keep_gpu_blocks": int(keep_gpu_blocks),
                "will_stream": bool(will_stream),
            }
        ),
        "step_cache": {
            "requested": step_cache_requested,
            "dense_mode": dense_status,
            "dense_hook_active": bool(dense_hook_active),
            "vace_cache_active": bool(vace_cache_active),
            "legacy_mode": step_cache_mode,
        },
    }
    if multilora_overhead is not None:
        payload["multilora"] = dict(multilora_overhead)
    if attention is not None:
        payload["attention"] = dict(attention)
    return payload
