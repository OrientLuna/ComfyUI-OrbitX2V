"""Standalone ComfyUI custom nodes for OrbitX2V."""

from __future__ import annotations

import ctypes
import gc
import importlib
import inspect
import json
import logging
import os
import sys
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

HF_MIRROR_CHOICES = [
    "auto (follow env)",
    "https://hf-mirror.com (China Mirror)",
    "https://huggingface.co (Official)",
]


def _apply_hf_mirror(hf_mirror: str) -> str | None:
    """Configure HF_ENDPOINT based on node selector without mutating when set to auto."""
    choice = (hf_mirror or "").strip()
    if choice.startswith("https://hf-mirror.com"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
        return "https://hf-mirror.com"
    if choice.startswith("https://huggingface.co"):
        os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        return "https://huggingface.co"
    return os.environ.get("HF_ENDPOINT")


_DEFAULT_TRUSTED_LINGBOT_REPOS = frozenset(
    {
        "WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static",
    }
)
_ACTIVE_LINGBOT_CODE_ROOT: str | None = None


def _get_admin_trusted_roots() -> tuple[list[Path], set[str], bool]:
    """Return administrator-trusted local model directories, HuggingFace repo allowlist, and override flag."""
    allow_untrusted = os.environ.get("ORBIT_X2V_ALLOW_UNTRUSTED_CUSTOM_CODE", "").strip() == "1"
    trusted_dirs: list[Path] = []
    trusted_repos: set[str] = set(_DEFAULT_TRUSTED_LINGBOT_REPOS)

    try:
        import folder_paths  # type: ignore

        models_dir = getattr(folder_paths, "models_dir", None)
        if models_dir:
            trusted_dirs.append(Path(models_dir).expanduser().resolve())
        get_fp = getattr(folder_paths, "get_folder_paths", None)
        if callable(get_fp):
            for cat in ("diffusion_models", "checkpoints", "unet"):
                try:
                    for folder in get_fp(cat) or ():
                        if folder:
                            trusted_dirs.append(Path(folder).expanduser().resolve())
                except Exception:
                    pass
    except ImportError:
        pass

    env_roots = os.environ.get("ORBIT_X2V_TRUSTED_MODEL_ROOTS", "")
    for raw_item in env_roots.split(os.pathsep):
        token = raw_item.strip()
        if not token:
            continue
        tok_path = Path(token).expanduser()
        if tok_path.exists() or token.startswith(("/", "./", "../", "~")):
            trusted_dirs.append(tok_path.resolve())
        else:
            trusted_repos.add(token)

    return trusted_dirs, trusted_repos, allow_untrusted


def _assert_trusted_model_root(model_ref: str) -> None:
    """Block workflow-controlled untrusted code execution unless admin-trusted."""
    ref = (model_ref or "").strip()
    if not ref:
        raise ValueError(
            "model_root is empty / 模型路径为空。请填写本地模型目录路径，或填写 HuggingFace 仓库 ID "
            "(WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static)。"
        )
    trusted_dirs, trusted_repos, allow_untrusted = _get_admin_trusted_roots()
    if allow_untrusted:
        return

    p = Path(ref).expanduser()
    if p.exists():
        resolved = p.resolve()
        if any(resolved == td or resolved.is_relative_to(td) for td in trusted_dirs):
            return
        raise PermissionError(
            f"Untrusted local LingBot model_root blocked (executes model Python code): {resolved}\n"
            "请将模型置于管理员配置的 ComfyUI models/ 目录下，或在服务端环境变量 ORBIT_X2V_TRUSTED_MODEL_ROOTS 中显式授权。"
        )

    if ref in trusted_repos and ".." not in ref and not ref.startswith(("/", "~", "./", "../")):
        return
    raise PermissionError(
        f"Untrusted LingBot model_root blocked (remote/custom code): {ref!r}\n"
        "仅允许官方白名单仓库、ComfyUI models/ 目录，或服务端 ORBIT_X2V_TRUSTED_MODEL_ROOTS 显式授权路径。"
    )


def _activate_lingbot_code_root(resolved_root: Path) -> None:
    """Switch active LingBot Python runtime cleanly and evict cached modules from any prior root."""
    global _ACTIVE_LINGBOT_CODE_ROOT
    try:
        from orbit_x2v.adapters.lingbot import activate_lingbot_runtime_root

        _ACTIVE_LINGBOT_CODE_ROOT = str(activate_lingbot_runtime_root(resolved_root))
        return
    except ImportError:
        pass
    root_str = str(resolved_root.resolve())
    prev_root = _ACTIVE_LINGBOT_CODE_ROOT
    if prev_root is not None and prev_root != root_str:
        while prev_root in sys.path:
            sys.path.remove(prev_root)
        for mod_name in list(sys.modules.keys()):
            if mod_name == "lingbot_sdnq_runtime" or mod_name == "lingbot_video" or mod_name.startswith("lingbot_video."):
                sys.modules.pop(mod_name, None)
        importlib.invalidate_caches()
    while root_str in sys.path:
        sys.path.remove(root_str)
    sys.path.insert(0, root_str)
    _ACTIVE_LINGBOT_CODE_ROOT = root_str


def _resolve_model_root(model_ref: str, hf_mirror: str = "auto (follow env)") -> Path:
    ref = (model_ref or "").strip()
    _assert_trusted_model_root(ref)
    p = Path(ref).expanduser()
    if p.exists():
        # Local path found on disk: bypass network completely (best for offline/pre-downloaded weights).
        return p.resolve()

    endpoint = _apply_hf_mirror(hf_mirror)
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Missing huggingface-hub / 缺少 huggingface-hub 依赖，请执行：\n"
            "pip install -r custom_nodes/ComfyUI-OrbitX2V/requirements.txt"
        ) from exc

    try:
        dl_kwargs: dict[str, Any] = {}
        if endpoint:
            try:
                sig = inspect.signature(snapshot_download)
                if "endpoint" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    dl_kwargs["endpoint"] = endpoint
            except (TypeError, ValueError):
                pass
        return Path(snapshot_download(ref, **dl_kwargs)).resolve()
    except Exception as exc:
        raise RuntimeError(
            f"无法加载或下载模型 '{ref}' (当前 HF_ENDPOINT={endpoint or 'https://huggingface.co'})。\n"
            "国内用户防超时解决方案：\n"
            "  1) 在节点的 hf_mirror 下拉框直接选择 'https://hf-mirror.com (China Mirror)'；\n"
            "  2) 或提前用魔搭/hf-mirror/迅雷把模型下载到本地文件夹，直接把本地绝对路径填入 model_root。\n"
            f"原始错误 / Underlying error: {exc}"
        ) from exc


def _get_comfy_output_dir() -> Path:
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_output_directory()).resolve()
    except Exception:
        out = Path.cwd() / "output"
        out.mkdir(parents=True, exist_ok=True)
        return out


def _frames_to_comfy_image(frames: Any) -> torch.Tensor:
    """Convert decoded video frames into standard ComfyUI IMAGE tensor [T, H, W, 3] float32 in [0, 1]."""
    if isinstance(frames, torch.Tensor):
        t = frames.detach().cpu()
        if t.ndim == 5 and t.shape[0] == 1:
            t = t[0]
        if t.ndim == 4 and t.shape[1] in (3, 4) and t.shape[-1] not in (3, 4):
            t = t.permute(0, 2, 3, 1)
        if t.dtype == torch.uint8 or float(t.max()) > 1.5:
            t = t.float() / 255.0
        else:
            t = t.float()
        return t[..., :3].clamp(0.0, 1.0).contiguous()

    if isinstance(frames, (list, tuple)):
        items = [np.asarray(x) for x in frames]
        arr = np.stack(items, axis=0)
    else:
        arr = np.asarray(frames)

    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 4 and arr.shape[1] in (3, 4) and arr.shape[-1] not in (3, 4):
        arr = np.transpose(arr, (0, 2, 3, 1))
    if arr.ndim != 4 or arr.shape[-1] < 3:
        raise ValueError(f"Expected decoded video frames shape [T, H, W, 3], got {arr.shape}")

    arr = arr[..., :3]
    if np.issubdtype(arr.dtype, np.integer) or float(np.max(arr)) > 1.5:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    return torch.from_numpy(np.clip(arr, 0.0, 1.0)).contiguous()


@dataclass
class OrbitLingBotHandle:
    stage_pipe: Any
    adapter: Any
    scheduler: Any
    model_root: str
    config: dict[str, Any] = field(default_factory=dict)
    loader_kwargs: dict[str, Any] = field(default_factory=dict)
    closed: bool = False

    def close(self) -> None:
        self.closed = True
        if self.adapter is not None and hasattr(self.adapter, "close"):
            try:
                self.adapter.close()
            except Exception:
                pass


_ACTIVE_HANDLE_CACHE: dict[tuple[Any, ...], OrbitLingBotHandle] = {}


def _clear_cached_handles(keep_key: tuple[Any, ...] | None = None) -> None:
    for key in list(_ACTIVE_HANDLE_CACHE.keys()):
        if key == keep_key:
            continue
        handle = _ACTIVE_HANDLE_CACHE.pop(key)
        handle.close()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class OrbitX2VLingBotLoader:
    """Load LingBot-Video-MoE-30B-A3B with OrbitX2V expert-tiered streaming."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("ORBIT_LINGBOT_PIPE",)
    RETURN_NAMES = ("orbit_pipe",)
    FUNCTION = "load_pipeline"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model_root": (
                    "STRING",
                    {"default": "WaveCut/LingBot-Video-MoE-30B-A3B-SDNQ-uint4-static", "multiline": False},
                ),
                "hf_mirror": (HF_MIRROR_CHOICES, {"default": "auto (follow env)"}),
                "vram_budget_gb": ("FLOAT", {"default": 16.0, "min": 8.0, "max": 80.0, "step": 0.5}),
                "precision_mode": (["fast", "exact"], {"default": "fast"}),
                "step_cache_thresh": ("FLOAT", {"default": 0.05, "min": 0.0, "max": 0.35, "step": 0.01}),
                "attn_backend": (["auto", "native", "flash", "cudnn", "sage_fp8"], {"default": "auto"}),
                "kernel_mode": (["fused_w4a16", "cublas_exact"], {"default": "fused_w4a16"}),
                "fuse_adaln": ("BOOLEAN", {"default": True}),
                "fuse_qk_rope": ("BOOLEAN", {"default": True}),
                "vae_tiling": ("BOOLEAN", {"default": True}),
                "moe_top_k": ("INT", {"default": 0, "min": 0, "max": 16, "step": 1}),
            }
        }

    def load_pipeline(
        self,
        model_root: str,
        hf_mirror: str,
        vram_budget_gb: float,
        precision_mode: str,
        step_cache_thresh: float,
        attn_backend: str,
        kernel_mode: str,
        fuse_adaln: bool,
        fuse_qk_rope: bool,
        vae_tiling: bool,
        moe_top_k: int,
    ) -> tuple[OrbitLingBotHandle]:
        cache_key = (
            model_root,
            hf_mirror,
            float(vram_budget_gb),
            precision_mode,
            round(float(step_cache_thresh), 4),
            attn_backend,
            kernel_mode,
            bool(fuse_adaln),
            bool(fuse_qk_rope),
            bool(vae_tiling),
            int(moe_top_k),
        )
        cached = _ACTIVE_HANDLE_CACHE.get(cache_key)
        if (
            cached is not None
            and not getattr(cached, "closed", False)
            and not getattr(getattr(cached, "adapter", None), "_closed", False)
        ):
            return (cached,)

        _clear_cached_handles(keep_key=cache_key)

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        os.environ.setdefault("LINGBOT_MOE_REORDER_BACKEND", "triton_pack")
        os.environ.setdefault("LINGBOT_MOE_RESTORE_BACKEND", "triton")

        try:
            from orbit_x2v.adapters.lingbot import LingBotMoEAdapter
            from orbit_x2v.backends.runtime import get_device_runtime
            from orbit_x2v.scheduler import StageIsolatedPipeline
            from orbit_x2v.uma import resolve_runtime_policy
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'orbit-x2v' package or LingBot runtime dependency / 未检测到 orbit-x2v 引擎包或 LingBot 依赖。\n"
                "请在当前 ComfyUI Python 环境中安装：\n"
                "  pip install \"orbit-x2v>=0.4.3\"  （或运行 pip install -r requirements.txt）\n"
                f"原始错误 / Underlying error: {exc}"
            ) from exc

        rt = get_device_runtime("auto")
        dev_idx = rt.current_device() if rt.is_available() else 0
        policy = resolve_runtime_policy(dev_idx)
        eff_vae_tiling = bool(policy.tiled_vae) if policy.is_unified_memory else bool(vae_tiling)

        resolved_root = _resolve_model_root(model_root, hf_mirror=hf_mirror)
        _activate_lingbot_code_root(resolved_root)

        try:
            import lingbot_sdnq_runtime
            from lingbot_video.pipeline_lingbot_video import LingBotVideoPipeline
        except ImportError as exc:
            raise RuntimeError(
                f"在 '{resolved_root}' 下未能加载 lingbot_video / sdnq 运行时。\n"
                "请确认模型目录完整（含 lingbot_sdnq_runtime.py 与 lingbot_video/），且已安装 sdnq：\n"
                "  pip install git+https://github.com/Disty0/sdnq.git\n"
                f"原始错误 / Underlying error: {exc}"
            ) from exc

        with lingbot_sdnq_runtime._patch_qwen_loader():
            pipe = LingBotVideoPipeline.from_pretrained(
                str(resolved_root),
                transformer=None,
                trust_remote_code=True,
                torch_dtype={"default": torch.bfloat16, "text_encoder": torch.bfloat16, "vae": torch.float32},
            )

        stage_pipe = StageIsolatedPipeline(
            pipe,
            device="cuda",
            enable_vae_tiling=eff_vae_tiling,
            enable_vae_slicing=eff_vae_tiling,
        )
        adapter = LingBotMoEAdapter.from_pretrained(
            resolved_root,
            vram_budget_gb=float(vram_budget_gb),
            dequant_chunk_experts=64,
            ring_layers=2,
            expected_num_tokens=12000,
            measure_pcie=True,
            defer_gpu_alloc=True,
            step_cache_thresh=float(step_cache_thresh),
            moe_top_k=int(moe_top_k),
            pin_layer0_full=True,
            kernel_mode=kernel_mode,
            fuse_adaln=bool(fuse_adaln),
            fuse_qk_rope=bool(fuse_qk_rope),
            attn_backend=attn_backend,
            precision_mode=precision_mode,
            device="cuda",
        )
        loader_kwargs = {
            "model_root": model_root,
            "hf_mirror": hf_mirror,
            "vram_budget_gb": float(vram_budget_gb),
            "precision_mode": precision_mode,
            "step_cache_thresh": float(step_cache_thresh),
            "attn_backend": attn_backend,
            "kernel_mode": kernel_mode,
            "fuse_adaln": bool(fuse_adaln),
            "fuse_qk_rope": bool(fuse_qk_rope),
            "vae_tiling": bool(vae_tiling),
            "moe_top_k": int(moe_top_k),
        }
        handle = OrbitLingBotHandle(
            stage_pipe=stage_pipe,
            adapter=adapter,
            scheduler=pipe.scheduler,
            model_root=str(resolved_root),
            config={
                "vram_budget_gb": float(vram_budget_gb),
                "precision_mode": precision_mode,
                "step_cache_thresh": float(step_cache_thresh),
                "attn_backend": attn_backend,
                "kernel_mode": kernel_mode,
                "hf_mirror": hf_mirror,
                "runtime_paradigm": policy.paradigm,
            },
            loader_kwargs=loader_kwargs,
            closed=False,
        )
        _ACTIVE_HANDLE_CACHE[cache_key] = handle
        return (handle,)


def _ensure_open_lingbot_handle(handle: OrbitLingBotHandle) -> OrbitLingBotHandle:
    """Reopen a handle in-place if release_after=True previously closed it while ComfyUI kept the node output cached."""
    if not (
        getattr(handle, "closed", False)
        or getattr(getattr(handle, "adapter", None), "_closed", False)
    ):
        return handle
    kwargs = getattr(handle, "loader_kwargs", None)
    if not kwargs:
        raise RuntimeError(
            "OrbitLingBotHandle is closed after release_after=True; re-run OrbitX2VLingBotLoader to reload."
        )
    (reopened,) = OrbitX2VLingBotLoader().load_pipeline(**kwargs)
    handle.stage_pipe = reopened.stage_pipe
    handle.adapter = reopened.adapter
    handle.scheduler = reopened.scheduler
    handle.model_root = reopened.model_root
    handle.config = reopened.config
    handle.closed = False
    for k, v in list(_ACTIVE_HANDLE_CACHE.items()):
        if v is reopened:
            _ACTIVE_HANDLE_CACHE[k] = handle
    return handle


class OrbitX2VLingBotSampler:
    """Run Stage-Isolated Text Encode -> MoE Denoise -> VAE Decode and output ComfyUI IMAGE frames."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("images", "mp4_path", "metrics_json")
    FUNCTION = "generate"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "orbit_pipe": ("ORBIT_LINGBOT_PIPE",),
                "prompt": (
                    "STRING",
                    {
                        "default": "Cinematic anime lighthouse by storm waves at golden sunset, dramatic volumetric light",
                        "multiline": True,
                    },
                ),
                "negative_prompt": ("STRING", {"default": "", "multiline": True}),
                "width": ("INT", {"default": 832, "min": 256, "max": 1920, "step": 16}),
                "height": ("INT", {"default": 480, "min": 256, "max": 1088, "step": 16}),
                "num_frames": ("INT", {"default": 25, "min": 5, "max": 125, "step": 4}),
                "steps": ("INT", {"default": 20, "min": 4, "max": 60, "step": 1}),
                "guidance_scale": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 12.0, "step": 0.1}),
                "shift": ("FLOAT", {"default": 3.0, "min": 1.0, "max": 10.0, "step": 0.1}),
                "seed": ("INT", {"default": 4201, "min": 0, "max": 2147483647}),
                "batch_cfg": ("BOOLEAN", {"default": False}),
                "save_mp4": ("BOOLEAN", {"default": True}),
                "output_filename_prefix": ("STRING", {"default": "orbit_x2v", "multiline": False}),
                "fps": ("INT", {"default": 24, "min": 8, "max": 60, "step": 1}),
                "release_after": ("BOOLEAN", {"default": False}),
            }
        }

    def generate(
        self,
        orbit_pipe: OrbitLingBotHandle,
        prompt: str,
        negative_prompt: str,
        width: int,
        height: int,
        num_frames: int,
        steps: int,
        guidance_scale: float,
        shift: float,
        seed: int,
        batch_cfg: bool,
        save_mp4: bool,
        output_filename_prefix: str,
        fps: int,
        release_after: bool,
    ) -> tuple[torch.Tensor, str, str]:
        from orbit_x2v.scheduler import MoEDenoiseRunner

        try:
            mp4_file: Path | None = None
            if save_mp4:
                out_dir = _get_comfy_output_dir().resolve()
                raw_prefix = str(output_filename_prefix or "").strip() or "orbit_x2v"
                if "\x00" in raw_prefix:
                    raise ValueError(f"output_filename_prefix contains NUL byte: {raw_prefix!r}")
                if Path(raw_prefix).is_absolute():
                    raise ValueError(f"output_filename_prefix must be relative to output dir, got: {raw_prefix!r}")
                mp4_file = (out_dir / f"{raw_prefix}_{int(seed)}_{int(num_frames)}f.mp4").resolve()
                if not mp4_file.is_relative_to(out_dir):
                    raise ValueError(f"output_filename_prefix escapes output dir: {raw_prefix!r}")

            orbit_pipe = _ensure_open_lingbot_handle(orbit_pipe)
            model_root_raw = getattr(orbit_pipe, "model_root", "")
            if model_root_raw:
                root_p = Path(str(model_root_raw)).expanduser()
                if root_p.exists():
                    _activate_lingbot_code_root(root_p)

            neg = negative_prompt.strip()
            if not neg:
                try:
                    from lingbot_video.pipeline_lingbot_video import DEFAULT_NEGATIVE_PROMPT

                    neg = DEFAULT_NEGATIVE_PROMPT
                except Exception:
                    neg = ""

            dev = orbit_pipe.stage_pipe.device
            t0 = time.perf_counter()
            if torch.cuda.is_available() and dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)

            p_emb, p_mask, n_emb, n_mask = orbit_pipe.stage_pipe.encode_prompts(
                prompt, neg, keep_text_encoder_on_cpu=True
            )
            latent_t = (int(num_frames) - 1) // 4 + 1
            gen = torch.Generator(device=dev.type).manual_seed(int(seed))
            latents = torch.randn(
                (1, 16, latent_t, int(height) // 8, int(width) // 8),
                generator=gen,
                device=dev,
                dtype=torch.float32,
            )

            runner = MoEDenoiseRunner(orbit_pipe.scheduler)
            latents, step_counts = runner.run(
                moe_adapter=orbit_pipe.adapter,
                latents=latents,
                prompt_embeds=p_emb,
                prompt_mask=p_mask,
                neg_embeds=n_emb,
                neg_mask=n_mask,
                num_inference_steps=int(steps),
                guidance_scale=float(guidance_scale),
                shift=float(shift),
                generator=gen,
                batch_cfg=bool(batch_cfg),
                device=dev,
            )
            frames = orbit_pipe.stage_pipe.decode_latents(latents, offload_vae_after=True)
            if torch.cuda.is_available() and dev.type == "cuda":
                torch.cuda.synchronize(dev)
            gen_s = time.perf_counter() - t0

            images = _frames_to_comfy_image(frames)

            mp4_path_str = ""
            if save_mp4 and mp4_file is not None:
                from diffusers.utils import export_to_video

                mp4_file.parent.mkdir(parents=True, exist_ok=True)
                np_frames = (images.numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
                export_to_video(list(np_frames), str(mp4_file), fps=int(fps))
                mp4_path_str = str(mp4_file)

            adapter = orbit_pipe.adapter
            metrics = {
                "generation_seconds": round(gen_s, 3),
                "num_frames": int(images.shape[0]),
                "width": int(images.shape[2]),
                "height": int(images.shape[1]),
                "step_counts": step_counts,
                "engine_stats": getattr(getattr(adapter, "engine", None), "stats", {}),
                "step_cache_stats": getattr(getattr(adapter, "step_cache", None), "stats", {}),
                "torch_peak_allocated_mb": (
                    round(torch.cuda.max_memory_allocated(dev) / (1024.0**2), 2)
                    if (torch.cuda.is_available() and dev.type == "cuda")
                    else 0.0
                ),
                "mp4_path": mp4_path_str,
            }
            return (images, mp4_path_str, json.dumps(metrics, indent=2, ensure_ascii=False))
        finally:
            if release_after:
                _clear_cached_handles()
                orbit_pipe.close()


class OrbitX2VMagi2Planner:
    """Pure-CPU Tier-1 / Tier-2 VRAM planner for MAGI-2-preview 114B NVFP4."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("STRING", "INT", "FLOAT")
    RETURN_NAMES = ("plan_json", "tier1_experts_per_layer", "tier2_pinned_gb")
    FUNCTION = "plan_capacity"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "paradigm": (["single", "dual_pp"], {"default": "single"}),
                "vram_budget_gb": ("FLOAT", {"default": 44.0, "min": 24.0, "max": 96.0, "step": 1.0}),
                "vram_budget_gb_gpu1": ("FLOAT", {"default": 44.0, "min": 24.0, "max": 96.0, "step": 1.0}),
                "split_layer": ("INT", {"default": 22, "min": 4, "max": 36, "step": 1}),
                "activation_reserve_gb": ("FLOAT", {"default": 12.0, "min": 4.0, "max": 24.0, "step": 0.5}),
            }
        }

    def plan_capacity(
        self,
        paradigm: str,
        vram_budget_gb: float,
        vram_budget_gb_gpu1: float,
        split_layer: int,
        activation_reserve_gb: float,
    ) -> tuple[str, int, float]:
        from orbit_x2v.adapters.magi2 import compute_magi2_tier1_slots_per_layer

        if paradigm == "single":
            k, summary = compute_magi2_tier1_slots_per_layer(
                vram_budget_gb=float(vram_budget_gb),
                num_moe_layers=36,
                backbone_gb=9.941,
                activation_reserve_gb=float(activation_reserve_gb),
            )
            payload = {"paradigm": "single", "tier1_experts_per_layer": k, "plan": summary}
            tier2_gb = float(summary.get("tier2_pinned_gb", summary.get("tier2_gb", 0.0)))
            return (json.dumps(payload, indent=2), int(k), round(tier2_gb, 3))

        exp0 = max(1, min(36, int(split_layer) - 2))
        exp1 = max(1, 36 - exp0)
        b0 = round(9.941 * (int(split_layer) / 40.0), 3)
        b1 = round(9.941 - b0, 3)
        k0, p0 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=float(vram_budget_gb),
            num_moe_layers=exp0,
            backbone_gb=b0,
            activation_reserve_gb=float(activation_reserve_gb),
        )
        k1, p1 = compute_magi2_tier1_slots_per_layer(
            vram_budget_gb=float(vram_budget_gb_gpu1),
            num_moe_layers=exp1,
            backbone_gb=b1,
            activation_reserve_gb=float(activation_reserve_gb),
        )
        tier2_total = float(p0.get("tier2_pinned_gb", p0.get("tier2_gb", 0.0))) + float(
            p1.get("tier2_pinned_gb", p1.get("tier2_gb", 0.0))
        )
        payload = {
            "paradigm": "dual_pp",
            "split_layer": int(split_layer),
            "stage0": {"moe_layers": exp0, "tier1_experts_per_layer": k0, "plan": p0},
            "stage1": {"moe_layers": exp1, "tier1_experts_per_layer": k1, "plan": p1},
        }
        return (json.dumps(payload, indent=2), int(k0 + k1) // 2, round(tier2_total, 3))


class OrbitX2VHardwareProbe:
    """Detect local GPU VRAM, host RAM, and cgroup v2 headroom inside ComfyUI."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("telemetry_json",)
    FUNCTION = "probe"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "gpu_index": ("INT", {"default": 0, "min": 0, "max": 7, "step": 1}),
            }
        }

    def probe(self, gpu_index: int) -> tuple[str]:
        from orbit_x2v.hardware import detect_hardware, read_cgroup_available_mb
        from orbit_x2v.uma import detect_unified_memory, resolve_runtime_policy

        vm = psutil.virtual_memory()
        payload: dict[str, Any] = {
            "host_total_gb": round(vm.total / (1024.0**3), 2),
            "host_available_gb": round(vm.available / (1024.0**3), 2),
            "host_cgroup_available_mb": read_cgroup_available_mb(),
            "cuda_available": bool(torch.cuda.is_available()),
            "hf_endpoint": os.environ.get("HF_ENDPOINT", "https://huggingface.co"),
        }
        try:
            _, uma_info = detect_unified_memory(int(gpu_index))
            payload["uma_detection"] = uma_info
            payload["resolved_policy"] = resolve_runtime_policy(int(gpu_index)).to_dict()
        except Exception as exc:
            payload["uma_detection"] = {"status": "unavailable", "reason": str(exc)}
        try:
            hw = detect_hardware(int(gpu_index), measure_pcie=False)
            payload["gpu_hardware"] = hw.to_dict()
        except Exception as exc:
            payload["gpu_hardware"] = {"status": "unavailable", "reason": str(exc)}
        try:
            from orbit_x2v.plugins import (
                get_builtin_workload_spec,
                list_accelerator_probes,
                list_lora_mappers,
                list_model_families,
                list_policy_strategies,
                probe_hardware,
                recommend_best_plan,
            )

            try:
                snap = probe_hardware(measure_bandwidth=False, device_indices=[int(gpu_index)])
            except Exception:
                snap = probe_hardware(measure_bandwidth=False)
            payload["hardware_snapshot"] = snap.to_dict()
            payload["registered_plugins"] = {
                "accelerator_probes": list_accelerator_probes(),
                "policy_strategies": list_policy_strategies(),
                "model_families": list_model_families(),
                "lora_mappers": list_lora_mappers(),
            }
            payload["recommended_plans"] = {
                key: recommend_best_plan(snap, get_builtin_workload_spec(key)).to_dict()
                for key in ("minimax_h3_svdq_576p", "minimax_h3_svdq_1080p", "lingbot_moe_30b")
            }
        except Exception as exc:
            payload["hardware_snapshot"] = {"status": "unavailable", "reason": str(exc)}
        return (json.dumps(payload, indent=2),)


def _release_streamer_state(state: dict[str, Any]) -> bool:
    """Release streamer resources held in ``state`` without keeping strong references to ``model_patcher``."""
    from orbit_x2v.dense.streaming import _move_module_to_device

    streamer = state.get("streamer")
    dm_moved = True
    if streamer is not None:
        state["streamer"] = None
        was_cuda = bool(getattr(streamer, "is_cuda", False))
        try:
            streamer.close()
        except Exception:
            pass
        del streamer
        gc.collect()
        if sys.platform.startswith("linux"):
            try:
                ctypes.CDLL("libc.so.6").malloc_trim(0)
            except Exception:
                pass
        if was_cuda and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        offload_dev = torch.device("cpu")
        dm_ref = state.get("dm_ref")
        dm_obj = dm_ref() if dm_ref is not None else None
        if was_cuda and dm_obj is not None:
            try:
                _move_module_to_device(dm_obj, offload_dev)
            except Exception:
                dm_moved = False
        state["offload_failed"] = not dm_moved
        model_ref = state.get("model_ref")
        model_obj = model_ref() if model_ref is not None else None
        if model_obj is not None and dm_moved:
            model_obj.device = offload_dev
            model_obj.model_loaded_weight_memory = 0
            model_obj.model_offload_buffer_memory = 0
    return dm_moved


def _release_if_last_owner(state: dict[str, Any]) -> None:
    refs = state.get("owner_refs")
    if refs is None or not any(r() is not None for r in refs):
        _release_streamer_state(state)
        dm_ref = state.get("dm_ref")
        dm_obj = dm_ref() if dm_ref is not None else None
        if dm_obj is not None and getattr(dm_obj, "_orbit_streamer_state", None) is state:
            dm_obj._orbit_streamer_state = None


def _unwrap_method(obj: Any, attr: str) -> tuple[Any, bool]:
    fn = getattr(obj, attr, None)
    if fn is None:
        return None, False
    if getattr(fn, "__self__", None) is obj and hasattr(fn, "__func__"):
        return fn.__func__, True
    return fn, False


def _resolve_attr_parent(root_obj: Any, parts: list[str]) -> tuple[Any, str] | None:
    if root_obj is None or not parts:
        return None
    cur = root_obj
    for part in parts[:-1]:
        cur = getattr(cur, part, None)
        if cur is None:
            return None
    leaf = parts[-1]
    if not hasattr(cur, leaf):
        return None
    return cur, leaf


def _offload_patched_key_to_device(
    model_obj: Any,
    patch_key: str,
    target_dev: torch.device,
    *,
    fallback_obj: Any = None,
) -> None:
    """Move a single freshly GPU-patched weight/parameter back to target CPU device."""
    if not patch_key:
        return
    parts = [p for p in str(patch_key).split(".") if p]
    resolved = None
    for root in (model_obj, getattr(model_obj, "diffusion_model", None), fallback_obj):
        resolved = _resolve_attr_parent(root, parts)
        if resolved is not None:
            break
    if resolved is None:
        return
    parent, leaf = resolved
    val = getattr(parent, leaf, None)
    if not isinstance(val, torch.Tensor):
        return
    try:
        from orbit_x2v.dense.streaming import _move_tensor_obj
    except ImportError:
        _move_tensor_obj = None
    if _move_tensor_obj is not None:
        if val.device != target_dev or getattr(val, "_qdata", None) is not None:
            moved = _move_tensor_obj(val, target_dev)
        else:
            return
    else:
        if val.device == target_dev:
            return
        moved = val.to(device=target_dev)
    if (not torch.is_inference_mode_enabled()) and moved.is_inference():
        moved = moved.clone()
    if isinstance(val, torch.nn.Parameter):
        param = torch.nn.Parameter(moved, requires_grad=False)
        if hasattr(moved, "_params") and not hasattr(param, "_params"):
            param._params = moved._params  # type: ignore[attr-defined]
        if isinstance(parent, torch.nn.Module):
            parent.register_parameter(leaf, param)
        else:
            setattr(parent, leaf, param)
    else:
        setattr(parent, leaf, moved)


def _bump_dm_weight_epoch(dm_obj: Any) -> None:
    if dm_obj is not None:
        dm_obj._orbit_weight_epoch = int(getattr(dm_obj, "_orbit_weight_epoch", 0)) + 1


def _call_unwrapped(fn: Any, is_method: bool, target: Any, *args: Any, **kwargs: Any) -> Any:
    if not callable(fn):
        return None
    if is_method:
        if target is None:
            return None
        return fn(target, *args, **kwargs)
    return fn(*args, **kwargs)


def _tensor_snapshot_parts(tensor_obj: Any) -> tuple[torch.Tensor, list[tuple[str, torch.Tensor]], list[tuple[str, Any]]]:
    """Capture raw payload plus any QuantizedTensor _params tensors/scalars on CPU for exact structural equality."""
    q = getattr(tensor_obj, "_qdata", None)
    payload = (q if isinstance(q, torch.Tensor) else tensor_obj).detach().cpu()
    extra_tensors: list[tuple[str, torch.Tensor]] = []
    extra_scalars: list[tuple[str, Any]] = []
    params = getattr(tensor_obj, "_params", None)
    if params is not None:
        names: list[str] = []
        if hasattr(params, "__dict__"):
            names.extend(sorted(k for k in vars(params).keys() if not k.startswith("__")))
        for fallback_attr in ("scale", "block_scale", "orig_dtype"):
            if fallback_attr not in names and hasattr(params, fallback_attr):
                names.append(fallback_attr)
        for name in names:
            val = getattr(params, name, None)
            if isinstance(val, torch.Tensor):
                extra_tensors.append((name, val.detach().cpu()))
            elif isinstance(val, (int, float, bool, str, torch.dtype)) or val is None:
                extra_scalars.append((name, val))
    return payload, extra_tensors, extra_scalars


def _tensor_snapshots_equal(a: Any, b: Any) -> bool:
    pa, ta, sa = _tensor_snapshot_parts(a)
    pb, tb, sb = _tensor_snapshot_parts(b)
    if pa.shape != pb.shape or pa.dtype != pb.dtype or not torch.equal(pa, pb):
        return False
    if len(ta) != len(tb):
        return False
    for (na, xa), (nb, xb) in zip(ta, tb):
        if na != nb or xa.shape != xb.shape or xa.dtype != xb.dtype or not torch.equal(xa, xb):
            return False
    return sa == sb


def _get_canonical_dm_state(dm_obj: Any) -> dict[str, Any] | None:
    """Return dm_obj._orbit_streamer_state only if owned by dm_obj; unwrap stale deep-copied streamers."""
    if dm_obj is None:
        return None
    st = getattr(dm_obj, "_orbit_streamer_state", None)
    if isinstance(st, dict):
        st_dm_ref = st.get("dm_ref")
        if st_dm_ref is not None and st_dm_ref() is dm_obj:
            return st
        dm_obj._orbit_streamer_state = None
    existing_blk_st = getattr(dm_obj, "_orbit_block_streamer", None)
    if existing_blk_st is not None:
        try:
            existing_blk_st.restore_host_refs()
        except Exception:
            pass
        orig_rb = getattr(existing_blk_st, "_orig_run_blocks", None)
        streamed_rb = getattr(existing_blk_st, "_run_blocks_streamed", None)
        if orig_rb is not None and streamed_rb is not None:
            if getattr(dm_obj, "_orbit_step_cache_orig_run_blocks", None) == streamed_rb:
                dm_obj._orbit_step_cache_orig_run_blocks = orig_rb
            elif getattr(dm_obj, "_run_blocks", None) == streamed_rb:
                dm_obj._run_blocks = orig_rb
        try:
            delattr(dm_obj, "_orbit_block_streamer")
        except Exception:
            dm_obj._orbit_block_streamer = None
    return None


def _isolate_fresh_clone_hook_state(source_mp: Any, cloned_mp: Any) -> None:
    """Resolve hook_backup ownership per key so unpatching cloned_mp never mutates source or independent override weights."""
    if source_mp is None or cloned_mp is None:
        return
    if isinstance(getattr(cloned_mp, "cached_hook_patches", None), dict):
        cloned_mp.cached_hook_patches = {}
    src_hb = getattr(source_mp, "hook_backup", None)
    cln_hb = getattr(cloned_mp, "hook_backup", None)
    if not (isinstance(cln_hb, dict) and cln_hb is src_hb):
        return
    if not src_hb:
        cloned_mp.hook_backup = {}
        return

    src_model = getattr(source_mp, "model", None)
    cln_model = getattr(cloned_mp, "model", None)
    new_hb: dict[Any, Any] = {}

    def _clone_hb_entry(val: Any) -> Any:
        if isinstance(val, tuple) and len(val) >= 1:
            first = val[0].clone() if isinstance(val[0], torch.Tensor) else val[0]
            return (first, *val[1:])
        if isinstance(val, torch.Tensor):
            return val.clone()
        return val

    for key, bk_entry in src_hb.items():
        parts = [p for p in str(key).split(".") if p]
        cln_res = None
        src_res = None
        for root in (cln_model, getattr(cln_model, "diffusion_model", None)):
            cln_res = _resolve_attr_parent(root, parts)
            if cln_res is not None:
                break
        for root in (src_model, getattr(src_model, "diffusion_model", None)):
            src_res = _resolve_attr_parent(root, parts)
            if src_res is not None:
                break
        bk_tensor = bk_entry[0] if isinstance(bk_entry, tuple) and len(bk_entry) >= 1 else bk_entry
        cln_tensor = getattr(cln_res[0], cln_res[1], None) if cln_res is not None else None
        src_tensor = getattr(src_res[0], src_res[1], None) if src_res is not None else None
        if (
            isinstance(bk_tensor, torch.Tensor)
            and isinstance(cln_tensor, torch.Tensor)
            and isinstance(src_tensor, torch.Tensor)
        ):
            if (not _tensor_snapshots_equal(cln_tensor, bk_tensor)) and _tensor_snapshots_equal(
                cln_tensor, src_tensor
            ):
                new_hb[key] = _clone_hb_entry(bk_entry)
        elif src_res is None and cln_res is None:
            new_hb[key] = _clone_hb_entry(bk_entry)

    cloned_mp.hook_backup = new_hb
    if not new_hb and hasattr(cloned_mp, "current_hooks"):
        cloned_mp.current_hooks = None


def _make_weak_method_delegate(base_fn: Any, target_ref: Any) -> Any:
    """Bind a class method weakly via weakref so instance overrides never create strong reference cycles."""
    def _delegate(*dargs, **dkwargs):
        target = target_ref()
        if target is None:
            return None
        return base_fn(target, *dargs, **dkwargs)

    _delegate.__func__ = base_fn  # type: ignore[attr-defined]
    return _delegate


def _apply_h3_exec_options(
    model_patcher: Any,
    exec_opts: dict[str, Any] | None,
) -> None:
    """Apply saved OrbitX2V H3 execution options (chunked MLP, SageFP8, StepCache) onto a fresh patcher."""
    if not exec_opts or model_patcher is None:
        return
    from orbit_x2v.dense.streaming import install_sequence_chunked_mlp

    mlp_chunk_size = int(exec_opts.get("mlp_chunk_size", 0) or 0)
    paradigm = exec_opts.get("paradigm")
    if mlp_chunk_size > 0 and paradigm != "uma_resident":
        install_sequence_chunked_mlp(model_patcher, chunk_size=mlp_chunk_size)
    if bool(exec_opts.get("sage_fp8_attention", False)):
        from orbit_x2v.dense.fast_attention import install_dense_sage_fp8

        install_dense_sage_fp8(model_patcher)
    step_cache_thresh = float(exec_opts.get("step_cache_thresh", 0.0) or 0.0)
    if step_cache_thresh > 0.0:
        from orbit_x2v.dense.step_cache import install_dense_step_cache

        install_dense_step_cache(model_patcher, thresh=step_cache_thresh)


def _wrap_h3_nonstreamed_clone(
    model_patcher: Any,
    exec_opts: dict[str, Any] | None = None,
    _shared_owner_refs: list[Any] | None = None,
) -> None:
    """Maintain sibling hook guards, weight epochs, and execution options across non-streamed H3 clones."""
    if model_patcher is None:
        return
    mp_ref = weakref.ref(model_patcher)
    if _shared_owner_refs is not None:
        owner_refs = _shared_owner_refs
        owner_refs[:] = [r for r in owner_refs if r() is not None and r() is not model_patcher]
        owner_refs.append(mp_ref)
    else:
        owner_refs = [mp_ref]

    if not getattr(model_patcher, "_orbit_nonstreamed_hook_wrapped", False):
        def _clear_sib_hooks(exclude_mp: Any) -> None:
            for r in owner_refs:
                sib = r()
                if sib is not None and sib is not exclude_mp and hasattr(sib, "current_hooks"):
                    sib.current_hooks = None

        def _wrap_nonstreamed_hook(attr_name: str) -> None:
            orig_hk, hk_is_meth = _unwrap_method(model_patcher, attr_name)
            if not callable(orig_hk):
                return

            def _wrapped_epoch_hook(*hargs, **hkwargs):
                mp_cur = mp_ref()
                if hk_is_meth and mp_cur is None:
                    return None
                if attr_name == "unpatch_hooks":
                    noop = bool(mp_cur is not None and hasattr(mp_cur, "hook_backup") and not mp_cur.hook_backup)
                elif attr_name == "patch_hooks":
                    hooks_arg = hkwargs.get("hooks", hargs[0] if len(hargs) > 0 else None)
                    noop = bool(
                        hooks_arg is None
                        and mp_cur is not None
                        and hasattr(mp_cur, "hook_backup")
                        and not mp_cur.hook_backup
                    )
                else:
                    noop = False
                if noop:
                    return _call_unwrapped(orig_hk, hk_is_meth, mp_cur, *hargs, **hkwargs)
                try:
                    res = _call_unwrapped(orig_hk, hk_is_meth, mp_cur, *hargs, **hkwargs)
                    if attr_name == "patch_hooks" or (
                        attr_name == "unpatch_hooks" and not getattr(mp_cur, "hook_backup", None)
                    ):
                        _clear_sib_hooks(mp_cur)
                    return res
                finally:
                    dm_cur = getattr(getattr(mp_cur, "model", None), "diffusion_model", None) if mp_cur is not None else None
                    _bump_dm_weight_epoch(dm_cur)

            setattr(model_patcher, attr_name, _wrapped_epoch_hook)

        if callable(getattr(model_patcher, "patch_hooks", None)):
            for _ns_hk in ("patch_hooks", "unpatch_hooks"):
                _wrap_nonstreamed_hook(_ns_hk)
            orig_apply_fn, apply_is_meth = _unwrap_method(model_patcher, "apply_hooks")
            if callable(orig_apply_fn):
                def _guarded_nonstreamed_apply_hooks(*hargs, **hkwargs):
                    mp_cur = mp_ref()
                    if apply_is_meth and mp_cur is None:
                        return None
                    hooks_arg = hkwargs.get("hooks", hargs[0] if len(hargs) > 0 else None)
                    res = _call_unwrapped(orig_apply_fn, apply_is_meth, mp_cur, *hargs, **hkwargs)
                    if hooks_arg is None and mp_cur is not None and getattr(mp_cur, "hook_backup", None):
                        unpatch_hooks_fn = getattr(mp_cur, "unpatch_hooks", None)
                        if callable(unpatch_hooks_fn):
                            unpatch_hooks_fn()
                    return res

                model_patcher.apply_hooks = _guarded_nonstreamed_apply_hooks
        else:
            for _ns_hk in ("unpatch_hooks", "apply_hooks"):
                _wrap_nonstreamed_hook(_ns_hk)
        model_patcher._orbit_nonstreamed_hook_wrapped = True

    orig_clone_fn, clone_is_method = _unwrap_method(model_patcher, "clone")
    if not callable(orig_clone_fn):
        return
    opts_copy = dict(exec_opts) if exec_opts else None

    def _cloned_with_h3_opts(*args, **kwargs):
        mp_cur = mp_ref()
        cloned = _call_unwrapped(orig_clone_fn, clone_is_method, mp_cur, *args, **kwargs)
        if cloned is not None:
            cur_dm = getattr(getattr(mp_cur, "model", None), "diffusion_model", None) if mp_cur is not None else None
            cloned_dm = getattr(getattr(cloned, "model", None), "diffusion_model", None)
            same_dm = cloned_dm is not None and cloned_dm is cur_dm
            if not same_dm:
                if cloned_dm is not None:
                    _get_canonical_dm_state(cloned_dm)
                _isolate_fresh_clone_hook_state(mp_cur, cloned)
                if opts_copy:
                    _apply_h3_exec_options(cloned, opts_copy)
            _wrap_h3_nonstreamed_clone(
                cloned,
                opts_copy,
                _shared_owner_refs=(owner_refs if same_dm else None),
            )
        return cloned

    model_patcher.clone = _cloned_with_h3_opts


def _attach_h3_block_streamer(
    model_patcher: Any,
    dm: Any,
    *,
    keep_gpu_blocks: int,
    _shared_state: dict[str, Any] | None = None,
    _full_model_size: int | None = None,
    _exec_opts: dict[str, Any] | None = None,
) -> None:
    """Attach lazy 2-slot FixedSlotBlockStreamer that spins up on `.load()`, shares state across `.clone()`, and cleans up without cycles."""
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer, _find_block_container

    model_obj = getattr(model_patcher, "model", None)
    try:
        dm_ref = weakref.ref(dm) if dm is not None else None
    except TypeError:
        dm_ref = None
    try:
        model_ref = weakref.ref(model_obj) if model_obj is not None else None
    except TypeError:
        model_ref = None

    orig_model_size = getattr(model_patcher, "model_size", None)
    orig_load_fn, load_is_method = _unwrap_method(model_patcher, "load")
    orig_unpatch_fn, unpatch_is_method = _unwrap_method(model_patcher, "unpatch_model")
    orig_detach_fn, detach_is_method = _unwrap_method(model_patcher, "detach")
    orig_clone_fn, clone_is_method = _unwrap_method(model_patcher, "clone")
    mp_ref = weakref.ref(model_patcher)

    if _shared_state is None and dm is not None:
        _shared_state = _get_canonical_dm_state(dm)

    if _shared_state is not None:
        state = _shared_state
        owner_refs = state.setdefault("owner_refs", [])
        owner_refs[:] = [r for r in owner_refs if r() is not None and r() is not model_patcher]
        owner_refs.append(mp_ref)
        streamed_vram_bytes = int(state.get("streamed_vram_bytes", 0))
    else:
        _, blk_container = _find_block_container(dm) if dm is not None else (None, [])
        n_blocks = max(1, len(blk_container) if blk_container is not None else 0)
        if _full_model_size is not None and int(_full_model_size) > 0:
            orig_size = int(_full_model_size)
        else:
            orig_size = int(orig_model_size()) if callable(orig_model_size) else 0
        streamed_vram_bytes = (
            int(orig_size * min(1.0, (max(0, int(keep_gpu_blocks)) + 3.0) / n_blocks))
            if orig_size > 0
            else 0
        )
        state = {
            "streamer": None,
            "dm_ref": dm_ref,
            "model_ref": model_ref,
            "offload_device": torch.device("cpu"),
            "default_device": getattr(model_patcher, "load_device", None),
            "owner_refs": [mp_ref],
            "loaded_owner_refs": [],
            "full_model_size": orig_size,
            "streamed_vram_bytes": streamed_vram_bytes,
            "exec_opts": dict(_exec_opts) if _exec_opts else None,
            "in_hook_sync": False,
            "patched_uuid": None,
            "patched_owner_ref": None,
            "patched_unpatch": None,
            "active_owner_ref": None,
        }
        if dm is not None:
            dm._orbit_streamer_state = state

    def _resolve_dm_cur(mp_cur: Any = None) -> Any:
        dm_cur = dm_ref() if dm_ref is not None else None
        if dm_cur is None and mp_cur is not None:
            dm_cur = getattr(getattr(mp_cur, "model", None), "diffusion_model", None)
        return dm_cur

    def _clear_sibling_current_hooks(exclude_mp: Any = None) -> None:
        for r in state.get("owner_refs", ()):
            sib = r()
            if sib is not None and sib is not exclude_mp and hasattr(sib, "current_hooks"):
                sib.current_hooks = None

    def _unpatch_owner_hooks(owner: Any = None) -> None:
        target = owner
        if target is None or not getattr(target, "hook_backup", None):
            for r in state.get("owner_refs", ()):
                cand = r()
                if cand is not None and getattr(cand, "hook_backup", None):
                    target = cand
                    break
        if target is not None and getattr(target, "hook_backup", None):
            unpatch_hooks_fn = getattr(target, "unpatch_hooks", None)
            if callable(unpatch_hooks_fn):
                unpatch_hooks_fn()
            _clear_sibling_current_hooks(target)

    def _restore_owner_backups(owner: Any) -> None:
        if owner is None:
            return
        restore_fn = getattr(owner, "restore_loaded_backups", None)
        if callable(restore_fn) and getattr(owner, "backup", None):
            restore_fn()
            _bump_dm_weight_epoch(_resolve_dm_cur(owner))

    def _unpatch_previous_cpu_patches(fallback_owner: Any = None) -> None:
        prev_ref = state.get("patched_owner_ref")
        prev_unpatch = state.get("patched_unpatch")
        prev_owner = prev_ref() if prev_ref is not None else None
        restore_target = prev_owner
        if restore_target is None:
            for r in state.get("owner_refs", ()):
                cand = r()
                if cand is not None and getattr(cand, "backup", None):
                    restore_target = cand
                    break
        if restore_target is None:
            restore_target = fallback_owner
        _unpatch_owner_hooks(restore_target)
        _restore_owner_backups(restore_target)
        if restore_target is not None:
            if prev_owner is restore_target and prev_unpatch is not None and callable(prev_unpatch[0]):
                unpatch_fn, unpatch_is_meth = prev_unpatch
            else:
                # Re-resolve original/unbound unpatch if patched_owner was GC'd and fallback sibling shares backup.
                cur_up = getattr(restore_target, "_orbit_orig_unpatch", None)
                if cur_up is not None:
                    unpatch_fn, unpatch_is_meth = cur_up
                else:
                    unpatch_fn, unpatch_is_meth = _unwrap_method(restore_target, "unpatch_model")
            if callable(unpatch_fn):
                try:
                    _call_unwrapped(unpatch_fn, unpatch_is_meth, restore_target, torch.device("cpu"), unpatch_weights=True)
                except TypeError:
                    _call_unwrapped(unpatch_fn, unpatch_is_meth, restore_target, unpatch_weights=True)
        _bump_dm_weight_epoch(_resolve_dm_cur(restore_target))
        state["patched_uuid"] = None
        state["patched_owner_ref"] = None
        state["patched_unpatch"] = None

    def _reapply_object_patches(mp_obj: Any) -> None:
        """Re-apply incoming object_patches after unpatching a sibling clone that shared object_patches_backup."""
        if mp_obj is None:
            return
        obj_patches = getattr(mp_obj, "object_patches", None)
        model_obj = getattr(mp_obj, "model", None)
        if not obj_patches or model_obj is None:
            return
        try:
            import comfy.utils  # type: ignore

            set_attr_fn = comfy.utils.set_attr
        except Exception:
            def set_attr_fn(obj: Any, attr: str, new_value: Any) -> Any:
                parts = attr.split(".")
                cur = obj
                for part in parts[:-1]:
                    cur = getattr(cur, part)
                prev = getattr(cur, parts[-1], None)
                setattr(cur, parts[-1], new_value)
                return prev

        backup = getattr(mp_obj, "object_patches_backup", None)
        for k, val in obj_patches.items():
            old = set_attr_fn(model_obj, k, val)
            if isinstance(backup, dict) and k not in backup:
                backup[k] = old

    def _register_loaded_owner(mp_cur: Any) -> None:
        if mp_cur is None:
            return
        state["active_owner_ref"] = mp_ref
        loaded_refs = state.setdefault("loaded_owner_refs", [])
        loaded_refs[:] = [r for r in loaded_refs if r() is not None and r() is not mp_cur]
        loaded_refs.append(mp_ref)

    def _streamed_load(device_to=None, *args, **kwargs):
        mp_cur = mp_ref()
        if mp_cur is None:
            return None
        m_cur = getattr(mp_cur, "model", None)
        mp_patches = getattr(mp_cur, "patches", None) if mp_cur is not None else None
        cur_uuid = getattr(mp_cur, "patches_uuid", None) if mp_cur is not None else None

        if state["streamer"] is not None:
            if cur_uuid != state.get("patched_uuid") and (bool(mp_patches) or state.get("patched_uuid") is not None):
                _release_streamer_state(state)
                state["active_owner_ref"] = None
                state["loaded_owner_refs"] = []
                _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                _reapply_object_patches(mp_cur)

        if state["streamer"] is None:
            dev = device_to if device_to is not None else state.get("default_device")
            if dev is None and torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
            if dev is not None and getattr(dev, "type", None) == "cuda":
                try:
                    import comfy.model_management as mm  # type: ignore

                    owner_objs = [r() for r in state.get("owner_refs", ()) if r() is not None]
                    keep_self = [
                        lm
                        for lm in getattr(mm, "current_loaded_models", ())
                        if (getattr(lm, "model", None) is mp_cur)
                        or any(getattr(lm, "model", None) is o for o in owner_objs)
                        or (m_cur is not None and getattr(getattr(lm, "model", None), "model", None) is m_cur)
                    ]
                    mm.free_memory(mm.get_total_memory(dev), dev, keep_loaded=keep_self)
                    mm.soft_empty_cache()
                except Exception:
                    pass
            dm_cur = dm_ref() if dm_ref is not None else None
            if dm_cur is None and mp_cur is not None:
                dm_cur = getattr(getattr(mp_cur, "model", None), "diffusion_model", None)
            use_gpu_patch = bool(dev is not None and getattr(dev, "type", None) == "cuda" and torch.cuda.is_available())
            did_apply_patches = False
            needs_patch = bool(
                mp_patches
                and dm_cur is not None
                and not (cur_uuid is not None and state.get("patched_uuid") == cur_uuid)
            )
            try:
                if needs_patch:
                    if state.get("patched_uuid") is not None and state.get("patched_uuid") != cur_uuid:
                        _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                        _reapply_object_patches(mp_cur)
                    cpu_dev = torch.device("cpu")
                    patch_dev = dev if use_gpu_patch else cpu_dev
                    oom_exc_cls = getattr(torch, "OutOfMemoryError", None)
                    patch_key_fn = getattr(mp_cur, "patch_weight_to_device", None)
                    state["patched_owner_ref"] = mp_ref
                    state["patched_unpatch"] = (orig_unpatch_fn, unpatch_is_method) if callable(orig_unpatch_fn) else None
                    if callable(patch_key_fn):
                        if hasattr(mp_cur, "offload_device"):
                            mp_cur.offload_device = cpu_dev
                        for patch_key in list(mp_patches.keys()):
                            if use_gpu_patch:
                                patched_on_gpu = False
                                try:
                                    patch_key_fn(patch_key, device_to=patch_dev)
                                    patched_on_gpu = True
                                except RuntimeError as exc:
                                    is_oom = (oom_exc_cls is not None and isinstance(exc, oom_exc_cls)) or (
                                        "out of memory" in str(exc).lower()
                                    )
                                    if is_oom:
                                        torch.cuda.empty_cache()
                                        patch_key_fn(patch_key, device_to=cpu_dev)
                                    else:
                                        raise
                                if patched_on_gpu:
                                    try:
                                        _offload_patched_key_to_device(m_cur, patch_key, cpu_dev, fallback_obj=dm_cur)
                                    except RuntimeError as exc:
                                        is_oom = (oom_exc_cls is not None and isinstance(exc, oom_exc_cls)) or (
                                            "out of memory" in str(exc).lower()
                                        )
                                        if is_oom:
                                            torch.cuda.empty_cache()
                                            _offload_patched_key_to_device(m_cur, patch_key, cpu_dev, fallback_obj=dm_cur)
                                        else:
                                            raise
                            else:
                                patch_key_fn(patch_key, device_to=cpu_dev)
                        if use_gpu_patch:
                            torch.cuda.empty_cache()
                    elif callable(orig_load_fn):
                        try:
                            _call_unwrapped(
                                orig_load_fn,
                                load_is_method,
                                mp_cur,
                                cpu_dev,
                                lowvram_model_memory=0,
                                force_patch_weights=True,
                                full_load=False,
                            )
                        except TypeError:
                            _call_unwrapped(orig_load_fn, load_is_method, mp_cur, cpu_dev)
                    did_apply_patches = True
                if dm_cur is not None:
                    existing = getattr(dm_cur, "_orbit_block_streamer", None)
                    state["streamer"] = (
                        existing
                        if existing is not None
                        else FixedSlotBlockStreamer(dm_cur, keep_gpu_blocks=int(keep_gpu_blocks), device=dev)
                    )
                if did_apply_patches:
                    state["patched_uuid"] = cur_uuid
                    _bump_dm_weight_epoch(dm_cur)
            except Exception:
                cpu_rollback = torch.device("cpu")
                if dev is not None and getattr(dev, "type", None) == "cuda":
                    moved_to_cpu = dm_cur is None
                    if dm_cur is not None:
                        try:
                            from orbit_x2v.dense.streaming import _move_module_to_device

                            _move_module_to_device(dm_cur, cpu_rollback)
                            moved_to_cpu = True
                        except Exception:
                            moved_to_cpu = False
                    if m_cur is not None and moved_to_cpu:
                        m_cur.device = cpu_rollback
                        m_cur.model_loaded_weight_memory = 0
                        m_cur.model_offload_buffer_memory = 0
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                if needs_patch:
                    _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                raise
        state["offload_failed"] = False
        _register_loaded_owner(mp_cur)
        if m_cur is not None:
            dev_eff = device_to if device_to is not None else state.get("default_device")
            if dev_eff is None and state["streamer"] is not None:
                dev_eff = getattr(state["streamer"], "device", None)
            if dev_eff is not None:
                m_cur.device = dev_eff
            if cur_uuid is not None:
                m_cur.current_weight_patches_uuid = cur_uuid
            m_cur.model_loaded_weight_memory = streamed_vram_bytes
            m_cur.model_offload_buffer_memory = 0
            if mp_cur is not None:
                lowvram_mem = kwargs.get("lowvram_model_memory", args[0] if len(args) > 0 else 0)
                force_patch = bool(kwargs.get("force_patch_weights", args[1] if len(args) > 1 else False))
                full_load_arg = bool(kwargs.get("full_load", args[2] if len(args) > 2 else False))
                get_cbs = getattr(mp_cur, "get_all_callbacks", None)
                if callable(get_cbs):
                    try:
                        from comfy.patcher_extension import CallbacksMP  # type: ignore

                        on_load_key = CallbacksMP.ON_LOAD
                    except ImportError:
                        on_load_key = "on_load"
                    for callback in get_cbs(on_load_key) or ():
                        callback(mp_cur, dev_eff, lowvram_mem, force_patch, full_load_arg)
                apply_hooks = getattr(mp_cur, "apply_hooks", None)
                forced_hooks = getattr(mp_cur, "forced_hooks", None)
                if callable(apply_hooks):
                    apply_hooks(forced_hooks, force_apply=True)
        return None

    def _release_loaded_owner(mp_cur: Any) -> bool:
        loaded_refs = [r for r in state.get("loaded_owner_refs", ()) if r() is not None and r() is not mp_cur]
        state["loaded_owner_refs"] = loaded_refs
        return len(loaded_refs) == 0

    def _finish_unload(mp_cur: Any, should_release: bool, orig_fn: Any, is_method: bool, *args: Any, **kwargs: Any) -> Any:
        remaining_empty = _release_loaded_owner(mp_cur)
        if not remaining_empty:
            return None
        m_cur = getattr(mp_cur, "model", None) if mp_cur is not None else None
        had_failed_offload = bool(state.get("offload_failed"))
        prev_dev = getattr(m_cur, "device", None) if m_cur is not None else None
        prev_loaded_mem = getattr(m_cur, "model_loaded_weight_memory", None) if m_cur is not None else None
        prev_offload_mem = getattr(m_cur, "model_offload_buffer_memory", None) if m_cur is not None else None
        released_cleanly = True
        try:
            if should_release:
                released_cleanly = _release_streamer_state(state)
                had_failed_offload = had_failed_offload or (not released_cleanly)
                state["active_owner_ref"] = None
                _unpatch_owner_hooks(mp_cur)
                patched_owner = state["patched_owner_ref"]() if state.get("patched_owner_ref") is not None else None
                if (patched_owner is not None and patched_owner is not mp_cur) or (
                    patched_owner is None and state.get("patched_uuid") is not None
                ):
                    _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                else:
                    _restore_owner_backups(mp_cur)
                    if patched_owner is None or patched_owner is mp_cur:
                        state["patched_uuid"] = None
                        state["patched_owner_ref"] = None
                        state["patched_unpatch"] = None
                if m_cur is not None and not had_failed_offload:
                    m_cur.current_weight_patches_uuid = None
            return _call_unwrapped(orig_fn, is_method, mp_cur, *args, **kwargs)
        finally:
            if had_failed_offload and m_cur is not None:
                if prev_dev is not None:
                    m_cur.device = prev_dev
                if prev_loaded_mem is not None:
                    m_cur.model_loaded_weight_memory = prev_loaded_mem
                if prev_offload_mem is not None:
                    m_cur.model_offload_buffer_memory = prev_offload_mem

    def _streamed_unpatch(*args, **kwargs):
        unpatch_weights = bool(kwargs["unpatch_weights"]) if "unpatch_weights" in kwargs else (
            bool(args[1]) if len(args) > 1 else True
        )
        if unpatch_weights:
            cpu_dev = torch.device("cpu")
            if "device_to" in kwargs and kwargs["device_to"] is not None:
                kwargs = dict(kwargs, device_to=cpu_dev)
            elif len(args) >= 1 and args[0] is not None:
                args = (cpu_dev,) + args[1:]
        return _finish_unload(mp_ref(), unpatch_weights, orig_unpatch_fn, unpatch_is_method, *args, **kwargs)

    def _streamed_detach(*args, **kwargs):
        unpatch_all = bool(kwargs["unpatch_all"]) if "unpatch_all" in kwargs else (
            bool(args[0]) if len(args) > 0 else True
        )
        return _finish_unload(mp_ref(), unpatch_all, orig_detach_fn, detach_is_method, *args, **kwargs)

    def _streamed_clone(*args, **kwargs):
        mp_cur = mp_ref()
        cloned = _call_unwrapped(orig_clone_fn, clone_is_method, mp_cur, *args, **kwargs)
        if cloned is not None:
            cur_dm = dm_ref() if dm_ref is not None else (getattr(getattr(mp_cur, "model", None), "diffusion_model", None) if mp_cur is not None else None)
            cloned_dm = getattr(getattr(cloned, "model", None), "diffusion_model", None)
            same_dm = cloned_dm is not None and cloned_dm is cur_dm
            existing_dm_state = (
                _get_canonical_dm_state(cloned_dm)
                if (not same_dm and cloned_dm is not None)
                else None
            )
            full_sz = int(state.get("full_model_size", 0) or 0)
            if not same_dm:
                _isolate_fresh_clone_hook_state(mp_cur, cloned)
                if existing_dm_state is None:
                    if full_sz > 0 and hasattr(cloned, "size"):
                        cloned.size = full_sz
                    _apply_h3_exec_options(cloned, state.get("exec_opts"))
            _attach_h3_block_streamer(
                cloned,
                cloned_dm,
                keep_gpu_blocks=keep_gpu_blocks,
                _shared_state=(state if same_dm else existing_dm_state),
                _full_model_size=(full_sz if full_sz > 0 else None),
                _exec_opts=state.get("exec_opts"),
            )
        return cloned

    # Delegate ModelPatcherDynamic hook/load overrides via weakref delegates (no strong reference cycles)
    try:
        import comfy.model_patcher as _comfy_mp_mod  # type: ignore

        _ComfyMP = getattr(_comfy_mp_mod, "ModelPatcher", None)
        _ComfyDynMP = getattr(_comfy_mp_mod, "ModelPatcherDynamic", None)
        if _ComfyMP is not None and _ComfyDynMP is not None and isinstance(model_patcher, _ComfyDynMP):
            mp_cls = type(model_patcher)
            for _dyn_attr in (
                "patch_hook_weight_to_device",
                "patch_cached_hook_weights",
                "unpatch_hooks",
                "partially_load",
            ):
                if getattr(mp_cls, _dyn_attr, None) is getattr(_ComfyDynMP, _dyn_attr, None):
                    _base_fn = getattr(_ComfyMP, _dyn_attr, None)
                    if callable(_base_fn):
                        setattr(model_patcher, _dyn_attr, _make_weak_method_delegate(_base_fn, mp_ref))
    except ImportError:
        pass

    orig_partially_load_fn, pl_is_method = _unwrap_method(model_patcher, "partially_load")
    if callable(orig_partially_load_fn):
        def _streamed_partially_load(*pargs, **pkwargs):
            mp_cur = mp_ref()
            if mp_cur is None:
                return None
            res = _call_unwrapped(orig_partially_load_fn, pl_is_method, mp_cur, *pargs, **pkwargs)
            if state.get("streamer") is not None:
                cur_uuid = getattr(mp_cur, "patches_uuid", None)
                mp_patches = getattr(mp_cur, "patches", None)
                if cur_uuid != state.get("patched_uuid") and (bool(mp_patches) or state.get("patched_uuid") is not None):
                    dev_arg = pkwargs.get("device_to", pargs[0] if len(pargs) > 0 else None)
                    _streamed_load(dev_arg)
                else:
                    _register_loaded_owner(mp_cur)
            return res

        _streamed_partially_load.__func__ = getattr(orig_partially_load_fn, "__func__", orig_partially_load_fn)
        model_patcher.partially_load = _streamed_partially_load

    def _wrap_hook_sync(attr_name: str) -> None:
        orig_hook_fn, hook_is_meth = _unwrap_method(model_patcher, attr_name)
        if not callable(orig_hook_fn):
            return

        def _synced_hook(*hargs, **hkwargs):
            mp_cur = mp_ref()
            if attr_name == "unpatch_hooks":
                noop_unhook = bool(mp_cur is not None and hasattr(mp_cur, "hook_backup") and not mp_cur.hook_backup)
            elif attr_name == "patch_hooks":
                hooks_arg = hkwargs.get("hooks", hargs[0] if len(hargs) > 0 else None)
                noop_unhook = bool(
                    hooks_arg is None
                    and mp_cur is not None
                    and hasattr(mp_cur, "hook_backup")
                    and not mp_cur.hook_backup
                )
            else:
                noop_unhook = False
            if noop_unhook:
                return _call_unwrapped(orig_hook_fn, hook_is_meth, mp_cur, *hargs, **hkwargs)

            streamer = state.get("streamer")
            is_outer = not state.get("in_hook_sync")
            if is_outer:
                state["in_hook_sync"] = True
                if streamer is not None:
                    streamer.restore_host_refs()
            try:
                res = _call_unwrapped(orig_hook_fn, hook_is_meth, mp_cur, *hargs, **hkwargs)
                if is_outer and (
                    attr_name == "patch_hooks"
                    or (attr_name == "unpatch_hooks" and not getattr(mp_cur, "hook_backup", None))
                ):
                    _clear_sibling_current_hooks(mp_cur)
                return res
            finally:
                if is_outer:
                    try:
                        cur_streamer = state.get("streamer")
                        if cur_streamer is not None:
                            cur_streamer.refresh_offloaded_blocks()
                        else:
                            _bump_dm_weight_epoch(_resolve_dm_cur(mp_cur))
                    finally:
                        state["in_hook_sync"] = False

        setattr(model_patcher, attr_name, _synced_hook)

    if callable(getattr(model_patcher, "patch_hooks", None)):
        for _hk_attr in ("patch_hooks", "unpatch_hooks"):
            _wrap_hook_sync(_hk_attr)
        orig_apply_fn, apply_is_meth = _unwrap_method(model_patcher, "apply_hooks")
        if callable(orig_apply_fn):
            def _guarded_apply_hooks(*hargs, **hkwargs):
                mp_cur = mp_ref()
                hooks_arg = hkwargs.get("hooks", hargs[0] if len(hargs) > 0 else None)
                res = _call_unwrapped(orig_apply_fn, apply_is_meth, mp_cur, *hargs, **hkwargs)
                if hooks_arg is None and mp_cur is not None and getattr(mp_cur, "hook_backup", None):
                    unpatch_hooks_fn = getattr(mp_cur, "unpatch_hooks", None)
                    if callable(unpatch_hooks_fn):
                        unpatch_hooks_fn()
                return res

            model_patcher.apply_hooks = _guarded_apply_hooks
    else:
        for _hk_attr in ("unpatch_hooks", "apply_hooks"):
            _wrap_hook_sync(_hk_attr)

    model_patcher._orbit_streamer_state = state
    if hasattr(model_patcher, "offload_device"):
        model_patcher.offload_device = torch.device("cpu")
    model_patcher.load = _streamed_load
    model_patcher.model_size = lambda: streamed_vram_bytes
    if hasattr(model_patcher, "is_dynamic"):
        model_patcher.is_dynamic = lambda: False
    if hasattr(model_patcher, "partially_unload"):
        model_patcher.partially_unload = lambda *args, **kwargs: 0
    if callable(orig_unpatch_fn):
        model_patcher._orbit_orig_unpatch = (orig_unpatch_fn, unpatch_is_method)
        model_patcher.unpatch_model = _streamed_unpatch
    if callable(orig_detach_fn):
        model_patcher.detach = _streamed_detach
    if callable(orig_clone_fn):
        model_patcher.clone = _streamed_clone
    weakref.finalize(model_patcher, _release_if_last_owner, state)


class OrbitX2VLoadH3UNET:
    """Load heterogeneous pruned/mixed-precision SVDQuant MiniMini-H3 / MiniMax-H3 UNET."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_unet"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        try:
            import folder_paths  # type: ignore

            files = folder_paths.get_filename_list("diffusion_models") or [
                "minimini-h3-fl2va-svdq-v1.0.safetensors"
            ]
        except Exception:
            files = ["minimini-h3-fl2va-svdq-v1.0.safetensors"]
        return {
            "required": {
                "unet_name": (files,),
                "weight_dtype": (["default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"],),
            },
            "optional": {
                "parallel_workers": ("INT", {"default": 8, "min": 1, "max": 16, "step": 1}),
                "mlp_chunk_size": ("INT", {"default": 0, "min": 0, "max": 65536, "step": 1024}),
                "runtime_paradigm": (["auto", "discrete_offload", "uma_resident", "uma_staged_resident"], {"default": "auto"}),
                "keep_gpu_blocks": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 64,
                        "step": 1,
                        "tooltip": "-1 = auto by VRAM budget; 0..N (up to 64, e.g. 0..50 for 50-block H3) keeps N blocks on GPU and streams remaining blocks via 2-slot FixedSlotBlockStreamer.",
                    },
                ),
                "sage_fp8_attention": ("BOOLEAN", {"default": False}),
                "step_cache_thresh": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.30, "step": 0.01}),
            },
        }

    def load_unet(
        self,
        unet_name: str,
        weight_dtype: str = "default",
        parallel_workers: int = 8,
        mlp_chunk_size: int = 0,
        runtime_paradigm: str = "auto",
        keep_gpu_blocks: int = -1,
        sage_fp8_attention: bool = False,
        step_cache_thresh: float = 0.0,
    ):
        import folder_paths  # type: ignore

        try:
            from orbit_x2v.backends.runtime import get_device_runtime
            from orbit_x2v.dense.loader import load_pruned_diffusion_model
            from orbit_x2v.dense.runner import resolve_keep_gpu_blocks
            from orbit_x2v.dense.streaming import _find_block_container, install_sequence_chunked_mlp
            from orbit_x2v.plugins.model_registry import detect_model_family, inspect_safetensors_signature
            from orbit_x2v.uma import install_uma_mem_info_patch, resolve_runtime_policy
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'orbit-x2v>=0.4.3' dense loader runtime / 缺少 orbit-x2v>=0.4.3 引擎包。\n"
                "请在当前 ComfyUI Python 环境中执行：\n"
                "  pip install -r custom_nodes/ComfyUI-OrbitX2V/requirements.txt\n"
                f"原始错误 / Underlying error: {exc}"
            ) from exc

        model_options: dict[str, Any] = {}
        if weight_dtype == "fp8_e4m3fn":
            model_options["dtype"] = torch.float8_e4m3fn
        elif weight_dtype == "fp8_e4m3fn_fast":
            model_options["dtype"] = torch.float8_e4m3fn
            model_options["fp8_optimizations"] = True
        elif weight_dtype == "fp8_e5m2":
            model_options["dtype"] = torch.float8_e5m2

        rt = get_device_runtime("auto")
        dev_idx = rt.current_device() if rt.is_available() else 0
        override = None if runtime_paradigm == "auto" else runtime_paradigm
        policy = resolve_runtime_policy(dev_idx, override_paradigm=override)
        if policy.is_unified_memory:
            install_uma_mem_info_patch(dev_idx, headroom_gib=policy.memory_pool_headroom_gib)

        unet_path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        try:
            if str(unet_path).endswith(".safetensors") and os.path.isfile(unet_path):
                sig = inspect_safetensors_signature(unet_path)
                fam, _ = detect_model_family(sig)
                if not fam.family_id.startswith("minimax_h3"):
                    logging.warning(
                        "OrbitX2VLoadH3UNET detected non-H3 family '%s' for %s; proceeding generically.",
                        fam.family_id,
                        unet_name,
                    )
        except Exception:
            pass

        if policy.offload:
            # Always stage offload-policy models on CPU during construction to avoid HIGH_VRAM CUDA OOM before eviction
            model_options["offload_device"] = torch.device("cpu")

        model_patcher = load_pruned_diffusion_model(
            unet_path,
            model_options=model_options,
            parallel_workers=int(parallel_workers),
        )
        if int(mlp_chunk_size) > 0 and policy.paradigm != "uma_resident":
            install_sequence_chunked_mlp(model_patcher, chunk_size=int(mlp_chunk_size))

        dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
        _, dm_blocks = _find_block_container(dm) if dm is not None else (None, None)
        n_blocks = len(dm_blocks) if dm_blocks is not None else 0
        req_keep = "auto" if int(keep_gpu_blocks) < 0 else int(keep_gpu_blocks)
        load_dev = getattr(model_patcher, "load_device", None)
        vram_gb = 16.0
        if rt.is_available() and rt.backend_name in ("cuda", "rocm"):
            try:
                target_dev = rt.normalize_device(load_dev if load_dev is not None else dev_idx)
                free_b, total_b = rt.mem_get_info(target_dev)
                evictable_b = 0
                try:
                    import comfy.model_management as mm  # type: ignore

                    for lm in getattr(mm, "current_loaded_models", ()):
                        lm_dev = getattr(lm, "device", None) or getattr(getattr(lm, "model", None), "load_device", None)
                        if lm_dev == target_dev:
                            loaded_fn = getattr(lm, "model_loaded_memory", None)
                            if callable(loaded_fn):
                                evictable_b += int(loaded_fn())
                            else:
                                evictable_b += int(getattr(lm, "model_memory", lambda: 0)())
                except Exception:
                    evictable_b = 0
                vram_gb = min(float(total_b), float(free_b + evictable_b) + 0.5 * (1024.0**3)) / (1024.0**3)
            except Exception:
                vram_gb = (
                    torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0**3)
                    if torch.cuda.is_available()
                    else 16.0
                )
        unet_size_gib: float | None = None
        try:
            if os.path.isfile(unet_path):
                unet_size_gib = os.path.getsize(unet_path) / (1024.0**3)
        except OSError:
            unet_size_gib = None
        if unet_size_gib is None and hasattr(model_patcher, "model_size"):
            try:
                sz_b = int(model_patcher.model_size())
                if sz_b > 0:
                    unet_size_gib = sz_b / (1024.0**3)
            except Exception:
                pass
        resolved_keep = resolve_keep_gpu_blocks(
            vram_gb,
            n_blocks,
            req_keep,
            runtime_paradigm=policy.paradigm,
            unet_size_gib=unet_size_gib,
            chunked_mlp=(int(mlp_chunk_size) > 0),
        )
        exec_opts = {
            "mlp_chunk_size": int(mlp_chunk_size),
            "paradigm": policy.paradigm,
            "sage_fp8_attention": bool(sage_fp8_attention),
            "step_cache_thresh": float(step_cache_thresh),
        }
        will_stream = bool(dm is not None and n_blocks > 0 and policy.offload and resolved_keep < n_blocks)
        if will_stream:
            _attach_h3_block_streamer(
                model_patcher,
                dm,
                keep_gpu_blocks=resolved_keep,
                _exec_opts=exec_opts,
            )
            logging.info(
                f"OrbitX2VLoadH3UNET enabled 2-slot FixedSlotBlockStreamer (keep_gpu_blocks={resolved_keep}/{n_blocks})"
            )
        else:
            _wrap_h3_nonstreamed_clone(model_patcher, exec_opts)

        if bool(sage_fp8_attention):
            from orbit_x2v.dense.fast_attention import install_dense_sage_fp8

            install_dense_sage_fp8(model_patcher)

        if float(step_cache_thresh) > 0.0:
            from orbit_x2v.dense.step_cache import install_dense_step_cache

            install_dense_step_cache(model_patcher, thresh=float(step_cache_thresh))

        return (model_patcher,)


NODE_CLASS_MAPPINGS = {
    "OrbitX2VLingBotLoader": OrbitX2VLingBotLoader,
    "OrbitX2VLingBotSampler": OrbitX2VLingBotSampler,
    "OrbitX2VLoadH3UNET": OrbitX2VLoadH3UNET,
    "OrbitX2VMagi2Planner": OrbitX2VMagi2Planner,
    "OrbitX2VHardwareProbe": OrbitX2VHardwareProbe,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OrbitX2VLingBotLoader": "OrbitX2V LingBot-30B Loader",
    "OrbitX2VLingBotSampler": "OrbitX2V LingBot-30B Sampler",
    "OrbitX2VLoadH3UNET": "OrbitX2V Load H3 UNET (MiniMini-H3)",
    "OrbitX2VMagi2Planner": "OrbitX2V MAGI-2 114B Planner (CPU)",
    "OrbitX2VHardwareProbe": "OrbitX2V Hardware Probe",
}
