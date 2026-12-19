"""Standalone ComfyUI custom nodes for OrbitX2V."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import wraps
import threading
import gc
import importlib
import inspect
import json
import logging
import os
import sys
import time
import traceback
import uuid
import weakref
from dataclasses import asdict, dataclass, field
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


def _load_orbit_lifecycle_module() -> Any:
    try:
        from . import orbit_lifecycle as ol_mod  # type: ignore

        return ol_mod
    except ImportError:
        try:
            import orbit_lifecycle as ol_mod  # type: ignore

            return ol_mod
        except ImportError:
            import hashlib
            import importlib.util

            ol_path = (Path(__file__).resolve().parent / "orbit_lifecycle.py").resolve()
            path_hash = hashlib.sha256(str(ol_path).encode("utf-8")).hexdigest()[:12]
            mod_name = f"_orbitx2v_lifecycle_local_{path_hash}"
            cached = sys.modules.get(mod_name)
            cached_file = getattr(cached, "__file__", None)
            if cached is not None and cached_file and Path(cached_file).resolve() == ol_path:
                return cached
            spec = importlib.util.spec_from_file_location(mod_name, str(ol_path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load orbit_lifecycle module from {ol_path}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            try:
                spec.loader.exec_module(mod)
            except Exception:
                sys.modules.pop(mod_name, None)
                raise
            return mod


_ol_mod = _load_orbit_lifecycle_module()
ResidencyBusyError = _ol_mod.ResidencyBusyError
decide_comfy_ownership_safe = _ol_mod.decide_comfy_ownership_safe
header_requires_static_patcher_safe = _ol_mod.header_requires_static_patcher_safe
in_loaded_model_unload = _ol_mod.in_loaded_model_unload
in_unload_callback = _ol_mod.in_unload_callback
install_loaded_model_unload_guard = _ol_mod.install_loaded_model_unload_guard
is_valid_cached_patcher_init = _ol_mod.is_valid_cached_patcher_init
maybe_create_residency_handle = _ol_mod.maybe_create_residency_handle
plan_memory_budget_safe = _ol_mod.plan_memory_budget_safe
rehydrate_from_cached_patcher_init = _ol_mod.rehydrate_from_cached_patcher_init
resolve_comfy_ownership_mode = _ol_mod.resolve_comfy_ownership_mode
streamed_partially_unload = _ol_mod.streamed_partially_unload
unload_reentrancy_guard = _ol_mod.unload_reentrancy_guard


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
                "  pip install \"orbit-x2v>=0.5.4.1\"  （或运行 pip install -r requirements.txt）\n"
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
            try:
                from orbit_x2v.dense.text_encoder import recommend_stage1_encoder

                payload["recommended_stage1_encoder"] = recommend_stage1_encoder(snap)
            except Exception:
                pass
        except Exception as exc:
            payload["hardware_snapshot"] = {"status": "unavailable", "reason": str(exc)}
        return (json.dumps(payload, indent=2),)


_legacy_gate = threading.RLock()
# free_memory can re-enter a different model's detach. Serialize admissions
# before taking the per-model gate, while independent forwards stay concurrent.
_admission_gate = threading.RLock()


def _canonical_model_gate(dm: Any) -> Any | None:
    """Return shared _ModelGate instance from orbit_x2v when available (safe on 0.5.4.1 floor)."""
    if dm is None or not hasattr(dm, "__dict__"):
        return None
    try:
        from orbit_x2v.dense import streaming

        gate_fn = getattr(streaming, "_model_lifecycle_gate", None)
        return gate_fn(dm) if callable(gate_fn) else None
    except Exception:
        return None


def _model_lock(dm):
    # Older supported engines do not expose the streamer's forward lock.
    from orbit_x2v.dense import streaming
    factory = getattr(streaming, "model_lifecycle_lock", None)
    return factory(dm) if factory and hasattr(dm, "__dict__") else _legacy_gate


def _locked(lock):
    def decorate(fn):
        @wraps(fn)
        def guarded(*args, **kwargs):
            with lock:
                return fn(*args, **kwargs)
        return guarded
    return decorate


def _state_locked(fn):
    @wraps(fn)
    def guarded(state, *args, **kwargs):
        gate = state.get("lifecycle_gate")
        if gate is not None:
            lock = gate.lock
        else:
            ref = state.get("dm_ref")
            lock = _model_lock(ref() if ref else None)
        with lock:
            return fn(state, *args, **kwargs)
    return guarded


@_state_locked
def _release_streamer_state(
    state: dict[str, Any],
    *,
    _evict_already_claimed: bool = False,
    _deferred_residency: dict[str, Any] | None = None,
) -> bool:
    """Release streamer resources held in ``state`` without keeping strong references to ``model_patcher``."""
    from orbit_x2v.dense.streaming import _move_module_to_device

    try:
        from orbit_x2v.dense.streaming import (
            evict_module_weights_to_meta,
            measure_module_device_bytes,
            should_evict_weights_on_unload,
        )
    except ImportError:
        evict_module_weights_to_meta = None
        measure_module_device_bytes = None

        def should_evict_weights_on_unload(_dm: Any) -> tuple[bool, dict[str, Any]]:
            return False, {"reason": "unsupported_engine_version"}

    streamer = state.get("streamer")
    residency = state.get("residency")
    dm_moved = True
    residual_vram_bytes = 0
    residual_host_bytes = 0
    if streamer is not None or state.get("offload_failed"):
        evict_claimed = bool(_evict_already_claimed and residency is not None)
        evict_claim_box: list[bool] = []
        evict_finalized = False
        release_body_entered = False
        release_completed = False
        try:
            if not evict_claimed and residency is not None:
                try:
                    claimed_ret = residency.begin_evict(_claim_box=evict_claim_box)
                except TypeError:
                    claimed_ret = residency.begin_evict()
                    if claimed_ret:
                        evict_claim_box.append(True)
                if not claimed_ret:
                    return False
                evict_claimed = True
            release_body_entered = True
            was_cuda = streamer is None or bool(getattr(streamer, "is_cuda", False))
            if streamer is not None:
                # Never publish a vacant slot until all outstanding copies have drained.
                streamer.close()
                state["streamer"] = None
            del streamer
            # Do not invoke gc.collect() synchronously inside ModelPatcher.detach() /
            # LoadedModel.model_unload(): collecting dereferenced LoadedModel instances
            # triggers cleanup_models() mid-iteration inside ComfyUI free_memory().
            from orbit_x2v.pinned_memory import malloc_trim
            malloc_trim()
            if was_cuda and torch.cuda.is_available():
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            offload_dev = torch.device("cpu")
            dm_ref = state.get("dm_ref")
            dm_obj = dm_ref() if dm_ref is not None else None
            evicted_to_meta = False
            if was_cuda and dm_obj is not None:
                can_rehydrate = False
                for r in state.get("owner_refs", ()):
                    owner = r() if callable(r) else None
                    init_info = getattr(owner, "cached_patcher_init", None) if owner is not None else None
                    if is_valid_cached_patcher_init(init_info):
                        can_rehydrate = True
                        break

                already_weights_evicted = bool(state.get("weights_evicted"))
                force_evict = state.get("evict_on_unload")
                should_evict = already_weights_evicted
                evict_diag: dict[str, Any] = {}
                if not should_evict and can_rehydrate:
                    if force_evict is True:
                        should_evict = True
                    elif force_evict is False:
                        should_evict = False
                    else:
                        should_evict, evict_diag = should_evict_weights_on_unload(dm_obj)
                logging.info(
                    "OrbitX2V unload eviction check: can_rehydrate=%s should_evict=%s diag=%s",
                    can_rehydrate,
                    should_evict,
                    evict_diag,
                )

                if should_evict:
                    state["weights_evicted"] = True
                    try:
                        freed_bytes = evict_module_weights_to_meta(dm_obj)
                        evicted_to_meta = True
                        dm_moved = True
                        state["last_evicted_bytes"] = int(freed_bytes)
                        malloc_trim()
                        if torch.cuda.is_available():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                        logging.info(
                            "OrbitX2V evicted %.2f GiB streamed weights to meta on tight-RAM unload "
                            "(host_avail=%.2f GiB; will re-hydrate on next load)",
                            freed_bytes / (1024.0**3),
                            float(evict_diag.get("host_avail_bytes", 0)) / (1024.0**3),
                        )
                    except Exception as exc:
                        logging.warning(
                            "OrbitX2V meta eviction failed mid-eviction (%s: %s); retaining evicted state for factory re-hydration",
                            type(exc).__name__,
                            exc,
                        )
                        evicted_to_meta = True
                        if callable(measure_module_device_bytes):
                            try:
                                rem = measure_module_device_bytes(dm_obj)
                                residual_vram_bytes = int(rem.get("cuda", 0))
                                residual_host_bytes = int(rem.get("cpu", 0))
                            except Exception:
                                residual_vram_bytes = int(state.get("streamed_vram_bytes", 0) or 0)
                                residual_host_bytes = int(state.get("full_model_size", 0) or 0)
                        else:
                            residual_vram_bytes = int(state.get("streamed_vram_bytes", 0) or 0)
                            residual_host_bytes = int(state.get("full_model_size", 0) or 0)
                        dm_moved = residual_vram_bytes == 0
                        try:
                            malloc_trim()
                        except Exception:
                            pass
                        if torch.cuda.is_available():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass

                if not evicted_to_meta:
                    state["weights_evicted"] = False
                    try:
                        _move_module_to_device(dm_obj, offload_dev)
                        residual_host_bytes = int(state.get("full_model_size", 0) or 0)
                    except Exception:
                        dm_moved = False
                        residual_vram_bytes = int(state.get("streamed_vram_bytes", 0) or 0)
                        residual_host_bytes = int(state.get("full_model_size", 0) or 0)
            model_ref = state.get("model_ref")
            model_obj = model_ref() if model_ref is not None else None
            if model_obj is not None and dm_moved:
                model_obj.device = offload_dev
                model_obj.model_loaded_weight_memory = 0
                model_obj.model_offload_buffer_memory = 0
            state["offload_failed"] = not dm_moved
            if evict_claimed and residency is not None:
                if not dm_moved and not evicted_to_meta:
                    method_name = "fail_evict"
                    method_kwargs: dict[str, Any] = {
                        "vram_bytes": int(residual_vram_bytes or state.get("streamed_vram_bytes", 0) or 0),
                        "host_bytes": int(residual_host_bytes or state.get("full_model_size", 0) or 0),
                    }
                elif evicted_to_meta:
                    method_name = "commit_evict"
                    method_kwargs = {
                        "to_meta": True,
                        "vram_bytes": int(residual_vram_bytes),
                        "host_bytes": int(residual_host_bytes),
                    }
                else:
                    method_name = "commit_evict"
                    method_kwargs = {
                        "to_meta": False,
                        "vram_bytes": 0,
                        "host_bytes": int(residual_host_bytes or state.get("full_model_size", 0) or 0),
                    }
                if _deferred_residency is not None:
                    _deferred_residency["action"] = (method_name, method_kwargs)
                else:
                    getattr(residency, method_name)(**method_kwargs)
                evict_finalized = True
            release_completed = True
        finally:
            claimed_now = evict_claimed or bool(evict_claim_box)
            if not release_body_entered:
                if claimed_now and not evict_finalized and residency is not None:
                    residency.cancel_evict()
                    if _deferred_residency is not None:
                        _deferred_residency["finalized"] = True
            else:
                if not release_completed:
                    state["offload_failed"] = True
                if claimed_now and not evict_finalized and residency is not None:
                    if state.get("weights_evicted"):
                        residency.commit_evict(
                            to_meta=True,
                            vram_bytes=int(state.get("streamed_vram_bytes", 0) or 0),
                            host_bytes=int(state.get("full_model_size", 0) or 0),
                        )
                    else:
                        residency.fail_evict(
                            vram_bytes=int(state.get("streamed_vram_bytes", 0) or 0),
                            host_bytes=int(state.get("full_model_size", 0) or 0),
                        )
                    if _deferred_residency is not None:
                        _deferred_residency["finalized"] = True
    return dm_moved


@_state_locked
def _release_if_last_owner(state: dict[str, Any]) -> None:
    for key in ("owner_refs", "loaded_owner_refs"):
        state[key] = [r for r in state.get(key, ()) if r() is not None]
    dm_ref = state.get("dm_ref")
    dm = dm_ref() if dm_ref else None
    if dm is not None and getattr(dm, "_orbit_streamer_state", None) is not state:
        return
    if not state["loaded_owner_refs"]:
        try:
            released = _release_streamer_state(state)
        except Exception:
            logging.exception("Deferred streamer release failed")
            return
        if released and not state["owner_refs"] and dm is not None:
            dm._orbit_streamer_state = None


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
    if hasattr(parent, "_sync_base_tensors"):
        parent._sync_base_tensors()
    if hasattr(parent, "_invalidate_bypass_caches"):
        parent._invalidate_bypass_caches()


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
        if not isinstance(st, dict) or getattr(existing_blk_st, "dm", None) is not dm_obj:
            raise RuntimeError("Cannot adopt a streamer owned by another caller")
        if callable(getattr(existing_blk_st, "_remove_hooks", None)):
            existing_blk_st._remove_hooks()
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


def _compute_streamed_vram_bytes(dm: Any, keep_gpu_blocks: int, full_model_size: int) -> int:
    """Compute exact GPU VRAM footprint (fixed + resident prefix + 2-slot arenas) with proportional fallback for mocks."""
    from orbit_x2v.dense.streaming import find_block_containers, measure_model_block_bytes

    _, blk_container = find_block_containers(dm) if dm is not None else ((), [])
    n_blocks = max(1, len(blk_container))
    k = max(0, min(int(keep_gpu_blocks), n_blocks))
    if dm is not None and blk_container:
        fixed_b, block_b = measure_model_block_bytes(dm)
        total_measured = fixed_b + sum(block_b)
        # Keep proportional fallback strictly for undersized mock modules; never discard LoRA/delta growth above full_model_size
        if total_measured > 0 and (
            full_model_size <= 0 or total_measured >= int(0.75 * full_model_size)
        ):
            arena_b = 2 * max(block_b[k:]) if k < len(block_b) else 0
            return int(fixed_b + sum(block_b[:k]) + arena_b)
    if full_model_size > 0:
        return int(full_model_size * min(1.0, (k + 3.0) / n_blocks))
    return 0


def _compile_dm_multilora_if_needed(dm: Any) -> Any | None:
    """Compile stacked LoRAs on any SVDQuantBypassLinear with >=2 branches (call inside weight-edit/lock)."""
    if dm is None or not hasattr(dm, "modules"):
        return None
    needs_compile = False
    for mod in dm.modules():
        if len(getattr(mod, "_lora_adapters", ()) or ()) >= 2:
            needs_compile = True
            break
    if not needs_compile:
        return None
    try:
        from orbit_x2v.dense.loader import _compile_model_multilora_unlocked
    except ImportError:
        return None

    return _compile_model_multilora_unlocked(dm, mode="exact_concat")


def _rebalance_streamer_for_adapters(state: dict[str, Any], dm: Any) -> bool:
    """Recompute streamed VRAM footprint including stacked adapters and downshift ``keep_gpu_blocks`` if needed."""
    if dm is None:
        return False
    from orbit_x2v.dense.runner import resolve_keep_gpu_blocks
    from orbit_x2v.dense.streaming import measure_model_block_bytes

    try:
        from orbit_x2v.dense.streaming import measure_multilora_overhead_bytes
    except ImportError:
        def measure_multilora_overhead_bytes(_dm: Any) -> dict[str, int]:
            return {"total_adapter_bytes": 0}

    full_sz = int(state.get("full_model_size", 0) or 0)
    cur_keep = int(state.get("keep_gpu_blocks", 0) or 0)
    state["streamed_vram_bytes"] = _compute_streamed_vram_bytes(dm, cur_keep, full_sz)

    budget_gb = state.get("auto_keep_budget_gb")
    if budget_gb is None:
        return False
    fixed_b, blk_b = measure_model_block_bytes(dm)
    if not blk_b or (fixed_b + sum(blk_b)) <= 0:
        return False
    exec_opts = state.get("exec_opts") or {}
    mlp_chunk_size = int(exec_opts.get("mlp_chunk_size", 0) or 0)
    safe_keep = int(
        resolve_keep_gpu_blocks(
            float(budget_gb),
            len(blk_b),
            None,
            runtime_paradigm=str(exec_opts.get("paradigm") or "discrete_offload"),
            unet_size_gib=float(fixed_b + sum(blk_b)) / (1024.0**3),
            chunked_mlp=(mlp_chunk_size > 0),
            block_bytes=blk_b,
            fixed_bytes=fixed_b,
        )
    )
    if safe_keep >= cur_keep:
        return False
    overhead = measure_multilora_overhead_bytes(dm)
    state["keep_gpu_blocks"] = safe_keep
    state["streamed_vram_bytes"] = _compute_streamed_vram_bytes(dm, safe_keep, full_sz)
    for ref in state.get("owner_refs", ()):
        sib = ref() if callable(ref) else None
        meta = getattr(sib, "_orbit_auto_budget", None) if sib is not None else None
        if isinstance(meta, dict):
            meta["keep_gpu_blocks"] = safe_keep
    logging.info(
        "OrbitX2V Multi-LoRA budget rebalance: downshifted keep_gpu_blocks %d -> %d (adapter_overhead=%.2f MiB)",
        cur_keep,
        safe_keep,
        float(overhead.get("total_adapter_bytes", 0)) / (1024.0**2),
    )
    return True


def _load_lora_state_dict(lora_path: str) -> dict[str, torch.Tensor]:
    try:
        import comfy.utils  # type: ignore

        return comfy.utils.load_torch_file(lora_path, safe_load=True)
    except (ImportError, AttributeError):
        from safetensors.torch import load_file as st_load_file

        return st_load_file(lora_path, device="cpu")


@contextmanager
def _edit_streamed_weights(streamer):
    edit = getattr(streamer, "edit_weights", None)
    if callable(edit):
        with edit():
            yield
    elif callable(getattr(streamer, "restore_host_refs", None)):
        streamer.restore_host_refs()
        try:
            yield
        finally:
            streamer.refresh_offloaded_blocks()
    else:
        yield


def _lock_patch_sync(fn):
    @wraps(fn)
    def guarded(mp, dm, *args, **kwargs):
        with _model_lock(dm):
            return fn(mp, dm, *args, **kwargs)
    return guarded


@_lock_patch_sync
def _sync_svdquant_loras_to_dm(
    mp: Any,
    dm: Any,
    *,
    streamer: Any = None,
    preloaded_loras: dict[str, dict[str, torch.Tensor]] | None = None,
    force: bool = False,
) -> tuple[int, Any | None]:
    """Declaratively synchronize `mp._orbit_svdquant_loras` onto `dm` with clone/re-run isolation and exception safety."""
    if dm is None:
        return 0, None
    desired = tuple(getattr(mp, "_orbit_svdquant_loras", ()) or ())
    applied = tuple(getattr(dm, "_orbit_applied_svdquant_loras", ()) or ())
    if not force and desired == applied:
        return 0, None

    from orbit_x2v.dense.loader import apply_lora_to_svdquant_model, clear_svdquant_lora_adapters

    last_report = None
    with _edit_streamed_weights(streamer):
        cleared = int(clear_svdquant_lora_adapters(mp, source="orbit"))
        dm._orbit_applied_svdquant_loras = ()
        done_specs: list[tuple[str, float]] = []
        cache = preloaded_loras or {}
        for lpath, lstrength in desired:
            if float(lstrength) == 0.0:
                done_specs.append((lpath, 0.0))
                continue
            lsd = cache[lpath] if lpath in cache else _load_lora_state_dict(lpath)
            last_report = apply_lora_to_svdquant_model(
                mp,
                lsd,
                strength_model=float(lstrength),
                log_unmatched=True,
            )
            done_specs.append((lpath, float(lstrength)))
        dm._orbit_applied_svdquant_loras = tuple(done_specs)
        _compile_dm_multilora_if_needed(dm)
        _bump_dm_weight_epoch(dm)
    return cleared, last_report


def _native_patches_signature(mp: Any) -> tuple[Any, ...]:
    mp_patches = getattr(mp, "patches", None)
    if not mp_patches:
        return ("empty",)
    entries: list[tuple[Any, ...]] = []
    for k in sorted(mp_patches.keys()):
        plist = mp_patches[k]
        if isinstance(plist, list):
            p_sig = tuple(
                (p[0], id(p[1]), p[2], p[3], id(p[4]))
                if isinstance(p, tuple) and len(p) >= 5
                else (repr(p), id(p))
                for p in plist
            )
            entries.append((k, len(plist), p_sig))
        else:
            entries.append((k, id(plist), repr(plist)))
    return (getattr(mp, "patches_uuid", None), tuple(entries))


def _resolve_dm_target_for_patch(dm: Any, patch_key: str) -> tuple[Any | None, str | None, str | None]:
    if dm is None or not isinstance(patch_key, str):
        return None, None, None
    key = patch_key[len("diffusion_model.") :] if patch_key.startswith("diffusion_model.") else patch_key
    if key.endswith(".weight"):
        mod_path = key[: -len(".weight")]
        attr_tail = "weight"
    elif key.endswith(".bias"):
        mod_path = key[: -len(".bias")]
        attr_tail = "bias"
    else:
        return None, None, None
    if not mod_path:
        return None, None, None
    parts = mod_path.split(".")
    cur: Any = dm
    try:
        for p in parts:
            cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None, None, None
    return cur, mod_path, attr_tail


def _is_quantized_or_bypass_target(mod: Any) -> bool:
    if mod is None:
        return False
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    if isinstance(mod, SVDQuantBypassLinear):
        return True
    if not (hasattr(mod, "in_features") and hasattr(mod, "out_features")):
        return False
    w = getattr(mod, "weight", None)
    return getattr(w, "_qdata", None) is not None


def _ensure_bypass_wrapped_module(dm: Any, mod_path: str, mod: Any) -> Any:
    from orbit_x2v.dense.loader import SVDQuantBypassLinear

    if isinstance(mod, SVDQuantBypassLinear):
        return mod
    parts = mod_path.split(".")
    parent: Any = dm
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    wrapped = SVDQuantBypassLinear(mod, lora_A=None, lora_B=None, scale=1.0)
    setattr(parent, parts[-1], wrapped)
    return wrapped


def _attach_single_native_patch_entry(
    mod: Any,
    attr_tail: str,
    entry: tuple[Any, ...],
) -> bool:
    """Attach one ComfyUI ModelPatcher patch tuple to SVDQuantBypassLinear(source='native'); return False to fallback."""
    if not isinstance(entry, tuple) or len(entry) < 5:
        return False
    strength_patch, patch_val, strength_model, offset, function = entry[:5]
    swap_halves = False
    if function is not None:
        if getattr(function, "__name__", "") == "swap_scale_shift":
            swap_halves = True
        else:
            return False
    if float(strength_model) != 1.0:
        return False
    out_slice: tuple[int, int] | None = None
    if offset is not None:
        if not (isinstance(offset, (tuple, list)) and len(offset) == 3 and int(offset[0]) == 0):
            return False
        out_slice = (int(offset[1]), int(offset[2]))

    eff_strength = float(strength_patch)
    if eff_strength == 0.0:
        return True

    patch_type: str | None = None
    payload: Any = patch_val
    adapter_name = getattr(patch_val, "name", None)
    if isinstance(adapter_name, str) and hasattr(patch_val, "weights"):
        patch_type = adapter_name
        payload = patch_val.weights
    elif isinstance(patch_val, tuple):
        if len(patch_val) == 1:
            patch_type = "diff"
            payload = patch_val
        elif len(patch_val) == 2 and isinstance(patch_val[0], str):
            patch_type = patch_val[0]
            payload = patch_val[1]
    if patch_type is None:
        return False

    if attr_tail == "bias":
        if patch_type != "diff" or not isinstance(payload, (tuple, list)) or not payload:
            return False
        db = payload[0]
        if not (isinstance(db, torch.Tensor) and db.ndim == 1):
            return False
        mod.add_delta_adapter(
            None,
            db,
            strength=eff_strength,
            out_slice=out_slice,
            swap_halves=swap_halves,
            source="native",
        )
        return True

    if patch_type == "lora":
        if not isinstance(payload, (tuple, list)) or len(payload) < 3:
            return False
        up_t, down_t, alpha = payload[0], payload[1], payload[2]
        mid_t = payload[3] if len(payload) > 3 else None
        dora_scale = payload[4] if len(payload) > 4 else None
        reshape = payload[5] if len(payload) > 5 else None
        if reshape is not None or not (isinstance(up_t, torch.Tensor) and isinstance(down_t, torch.Tensor)):
            return False
        if up_t.ndim != 2 or down_t.ndim != 2:
            return False
        if mid_t is not None:
            if not (isinstance(mid_t, torch.Tensor) and mid_t.ndim == 2):
                return False
            down_t = (mid_t.detach().float() @ down_t.detach().float()).to(dtype=up_t.dtype)
        rank = int(down_t.shape[0])
        if rank <= 0:
            return False
        alpha_val = float(alpha) if alpha is not None else float(rank)
        if dora_scale is not None and not swap_halves:
            base_w = getattr(mod, "weight", None)
            if (
                isinstance(base_w, torch.Tensor)
                and getattr(base_w, "_qdata", None) is None
                and base_w.is_floating_point()
                and base_w.ndim == 2
                and getattr(mod, "lora_A", None) is None
                and out_slice is None
            ):
                w_orig = base_w.detach().float()
                delta = (alpha_val / float(rank)) * (
                    up_t.detach().to(device=w_orig.device, dtype=torch.float32)
                    @ down_t.detach().to(device=w_orig.device, dtype=torch.float32)
                )
                w_eff = w_orig + eff_strength * delta
                row_norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
                d_vec = dora_scale.detach().to(device=w_orig.device, dtype=torch.float32).reshape(-1, 1)
                dora_delta = (d_vec / row_norm) * w_eff - w_orig
                mod.add_delta_adapter(dora_delta, None, strength=1.0, out_slice=None, source="native")
                return True
        mod.add_lora_adapter(
            down_t,
            up_t,
            alpha=alpha_val,
            strength=eff_strength,
            out_slice=out_slice,
            swap_halves=swap_halves,
            source="native",
        )
        return True

    if patch_type == "loha":
        if not isinstance(payload, (tuple, list)) or len(payload) < 7:
            return False
        if len(payload) > 7 and payload[7] is not None:
            return False
        from orbit_x2v.dense.loader import _materialize_loha_delta

        loha_pair: dict[str, Any] = {
            "hada_w1_a": payload[0],
            "hada_w1_b": payload[1],
            "alpha": payload[2],
            "hada_w2_a": payload[3],
            "hada_w2_b": payload[4],
        }
        if payload[5] is not None and payload[6] is not None:
            loha_pair["hada_t1"] = payload[5]
            loha_pair["hada_t2"] = payload[6]
        delta, alpha_scale = _materialize_loha_delta(loha_pair)
        if delta.ndim != 2:
            return False
        mod.add_delta_adapter(
            delta,
            None,
            strength=eff_strength * float(alpha_scale),
            out_slice=out_slice,
            swap_halves=swap_halves,
            source="native",
        )
        return True

    if patch_type == "lokr":
        if not isinstance(payload, (tuple, list)) or len(payload) < 8:
            return False
        if len(payload) > 8 and payload[8] is not None:
            return False
        from orbit_x2v.dense.loader import _materialize_lokr_delta

        lokr_pair: dict[str, Any] = {"alpha": payload[2]}
        for key_name, val in zip(
            ("lokr_w1", "lokr_w2", "lokr_w1_a", "lokr_w1_b", "lokr_w2_a", "lokr_w2_b", "lokr_t2"),
            (payload[0], payload[1], payload[3], payload[4], payload[5], payload[6], payload[7]),
        ):
            if val is not None:
                lokr_pair[key_name] = val
        delta, alpha_scale = _materialize_lokr_delta(lokr_pair)
        if delta.ndim != 2:
            return False
        mod.add_delta_adapter(
            delta,
            None,
            strength=eff_strength * float(alpha_scale),
            out_slice=out_slice,
            swap_halves=swap_halves,
            source="native",
        )
        return True

    if patch_type == "diff":
        if not isinstance(payload, (tuple, list)) or not payload:
            return False
        if len(payload) > 1 and isinstance(payload[1], dict) and payload[1].get("pad_weight"):
            return False
        dw = payload[0]
        if not (isinstance(dw, torch.Tensor) and dw.ndim == 2):
            return False
        mod.add_delta_adapter(
            dw,
            None,
            strength=eff_strength,
            out_slice=out_slice,
            swap_halves=swap_halves,
            source="native",
        )
        return True

    if patch_type == "set" and attr_tail == "weight" and out_slice is None and eff_strength == 1.0:
        if not isinstance(payload, (tuple, list)) or not payload:
            return False
        w_val = payload[0]
        if not (isinstance(w_val, torch.Tensor) and w_val.ndim == 2):
            return False
        mod.set_weight_override(w_val, swap_halves=swap_halves, source="native")
        return True

    return False


def _clear_native_comfy_bypass_adapters(mp: Any, dm: Any) -> int:
    if dm is None:
        return 0
    from orbit_x2v.dense.loader import clear_svdquant_lora_adapters

    removed = int(clear_svdquant_lora_adapters(mp if mp is not None else dm, source="native"))
    dm._orbit_native_bypass_sig = None
    dm._orbit_native_intercepted_keys = frozenset()
    if removed > 0:
        _bump_dm_weight_epoch(dm)
    return removed


@_lock_patch_sync
def _sync_native_comfy_patches_via_bypass(
    mp: Any,
    dm: Any,
    *,
    streamer: Any = None,
    force: bool = False,
) -> tuple[set[str], list[str], bool]:
    """Route ComfyUI `mp.patches` targeting SVDQuant / quantized layers into zero-repack runtime bypass.

    Returns ``(intercepted_keys, remaining_keys, changed)``.
    """
    mp_patches = getattr(mp, "patches", None) or {}
    if _is_dynamic_patcher(mp):
        # Dynamic patchers own their low-VRAM functions and module pin lists.
        return set(), list(mp_patches or ()), False
    if dm is None:
        return set(), list(mp_patches.keys()), False

    cur_sig = _native_patches_signature(mp)
    prev_sig = getattr(dm, "_orbit_native_bypass_sig", None)
    if not force and cur_sig == prev_sig:
        prev_intercepted = set(getattr(dm, "_orbit_native_intercepted_keys", ()) or ())
        remaining = [k for k in mp_patches.keys() if k not in prev_intercepted]
        return prev_intercepted, remaining, False

    intercepted: set[str] = set()
    remaining: list[str] = []
    prior_intercepted = bool(getattr(dm, "_orbit_native_intercepted_keys", None))
    # Pre-check if any patch target is quantized/bypassed (avoid unnecessary streamer host restore on mock/plain DMs)
    has_bypass_candidates = prior_intercepted or any(
        _is_quantized_or_bypass_target(_resolve_dm_target_for_patch(dm, pk)[0])
        for pk in mp_patches.keys()
    )
    if not has_bypass_candidates:
        dm._orbit_native_bypass_sig = cur_sig
        dm._orbit_native_intercepted_keys = frozenset()
        return set(), list(mp_patches.keys()), False

    with _edit_streamed_weights(streamer):
        try:
            _clear_native_comfy_bypass_adapters(mp, dm)
            for patch_key, patch_entries in mp_patches.items():
                mod, mod_path, attr_tail = _resolve_dm_target_for_patch(dm, patch_key)
                if mod is None or mod_path is None or attr_tail is None or not _is_quantized_or_bypass_target(mod):
                    remaining.append(patch_key)
                    continue
                if (getattr(mod, "_combined_linear", None) is not None or getattr(mod, "_prefetch", None) is not None
                        or getattr(mod, "_pins", None)):
                    remaining.append(patch_key)
                    continue
                wrapped_mod = _ensure_bypass_wrapped_module(dm, mod_path, mod)
                prev_len_l = len(wrapped_mod._lora_adapters)
                prev_len_d = len(wrapped_mod._delta_adapters)
                prev_wo = wrapped_mod._weight_override
                prev_wo_src = wrapped_mod._weight_override_source
                all_supported = True
                for entry in patch_entries:
                    if not _attach_single_native_patch_entry(wrapped_mod, attr_tail, entry):
                        all_supported = False
                        break
                if all_supported:
                    intercepted.add(patch_key)
                else:
                    # Roll back only entries attached for this patch_key and fall back to ComfyUI native patcher
                    del wrapped_mod._lora_adapters[prev_len_l:]
                    del wrapped_mod._lora_sources[prev_len_l:]
                    del wrapped_mod._delta_adapters[prev_len_d:]
                    del wrapped_mod._delta_sources[prev_len_d:]
                    wrapped_mod._weight_override = prev_wo
                    wrapped_mod._weight_override_source = prev_wo_src
                    remaining.append(patch_key)
            _compile_dm_multilora_if_needed(dm)
            dm._orbit_native_bypass_sig = cur_sig
            dm._orbit_native_intercepted_keys = frozenset(intercepted)
            _bump_dm_weight_epoch(dm)
        except Exception:
            _clear_native_comfy_bypass_adapters(mp, dm)
            raise

    return intercepted, remaining, True


_SPARSE_ATTENTION_MODES = ("none", "sol_attn", "sol_attn_fast", "sla")


def _resolve_fast_attention_config(sparse_attention: str = "none", sage_fp8_attention: bool = False) -> dict[str, Any] | None:
    """Resolve ComfyUI node inputs into `install_dense_fast_attention` kwargs."""
    mode = str(sparse_attention or "none").strip().lower()
    if mode not in _SPARSE_ATTENTION_MODES:
        raise ValueError(f"Unsupported sparse_attention={sparse_attention!r}; expected one of {_SPARSE_ATTENTION_MODES}")
    if mode == "none":
        return {"backend": "sage_fp8"} if bool(sage_fp8_attention) else None
    if mode == "sol_attn":
        return {"backend": "sol_attn", "sol_tau": 1.0, "dense_blocks": (0, 1), "key_order_from": None}
    if mode == "sol_attn_fast":
        return {"backend": "sol_attn", "sol_tau": 1.5, "dense_blocks": (0, 1), "key_order_from": None}
    return {"backend": "sla", "sla_topk_ratio": 0.25, "dense_blocks": (0, 1), "key_order_from": None}


def _install_fast_attn_from_cfg(model_patcher: Any, cfg: dict[str, Any]) -> Any:
    """Install fast/sparse attention onto a ModelPatcher using orbit_x2v."""
    if str(cfg.get("backend", "sage_fp8")) == "sage_fp8":
        from orbit_x2v.dense.fast_attention import install_dense_sage_fp8

        return install_dense_sage_fp8(model_patcher)
    from orbit_x2v.dense.fast_attention import install_dense_fast_attention

    return install_dense_fast_attention(model_patcher, **cfg)


def _apply_h3_exec_options(
    model_patcher: Any,
    exec_opts: dict[str, Any] | None,
) -> None:
    """Apply saved OrbitX2V H3 execution options (chunked MLP, fast/sparse attention, StepCache) onto a fresh patcher."""
    if not exec_opts or model_patcher is None:
        return
    from orbit_x2v.dense.streaming import install_sequence_chunked_mlp

    mlp_chunk_size = int(exec_opts.get("mlp_chunk_size", 0) or 0)
    paradigm = exec_opts.get("paradigm")
    if mlp_chunk_size > 0 and paradigm != "uma_resident":
        install_sequence_chunked_mlp(model_patcher, chunk_size=mlp_chunk_size)
    fast_attn_cfg = exec_opts.get("fast_attn_cfg")
    if isinstance(fast_attn_cfg, dict):
        model_patcher._orbit_sage_handle = _install_fast_attn_from_cfg(model_patcher, fast_attn_cfg)
    elif bool(exec_opts.get("sage_fp8_attention", False)):
        from orbit_x2v.dense.fast_attention import install_dense_sage_fp8

        model_patcher._orbit_sage_handle = install_dense_sage_fp8(model_patcher)
    step_cache_thresh = float(exec_opts.get("step_cache_thresh", 0.0) or 0.0)
    if step_cache_thresh > 0.0:
        from orbit_x2v.dense.step_cache import install_dense_step_cache

        handle = install_dense_step_cache(model_patcher, thresh=step_cache_thresh)
        if hasattr(handle, "auto_distilled_guard"):
            handle.auto_distilled_guard = True
        model_patcher._orbit_step_cache = handle
        dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
        if dm is not None and (callable(getattr(dm, "forward_vace", None)) or bool(getattr(dm, "vace_blocks", None))):
            from orbit_x2v.adapters.wan22 import VaceHintStepCache

            vram_gb_opt = float(exec_opts.get("vram_gb", 16.0) or 16.0)
            if "storage_mode" in inspect.signature(VaceHintStepCache).parameters:
                vace_cache = VaceHintStepCache(
                    threshold=step_cache_thresh,
                    storage_mode="auto",
                )
            else:
                vace_cache = VaceHintStepCache(
                    threshold=step_cache_thresh,
                    cpu_offload=(vram_gb_opt < 32.0),
                )
            if vace_cache.wrap_vace_forward(dm):
                model_patcher._orbit_vace_step_cache = vace_cache


def _record_orbit_raw_methods(mp: Any) -> None:
    if mp is None or hasattr(mp, "_orbit_raw_methods"):
        return
    saved: dict[str, tuple[bool, Any]] = {}
    mp_dict = getattr(mp, "__dict__", {})
    for attr in ("load", "unpatch_model", "detach", "clone", "partially_load", "partially_unload",
                 "model_size", "is_dynamic", "patch_hooks", "unpatch_hooks", "apply_hooks"):
        if attr in mp_dict:
            saved[attr] = (True, mp_dict[attr])
        else:
            saved[attr] = (False, None)
    mp._orbit_raw_methods = saved


def _restore_orbit_raw_methods(mp: Any) -> None:
    if mp is None:
        return
    saved = getattr(mp, "_orbit_raw_methods", None)
    if not isinstance(saved, dict):
        return
    mp_dict = getattr(mp, "__dict__", None)
    if isinstance(mp_dict, dict):
        for attr, (had_inst, orig_val) in saved.items():
            if had_inst:
                mp_dict[attr] = orig_val
            else:
                mp_dict.pop(attr, None)
        mp_dict.pop("_orbit_nonstreamed_load_wrapped", None)
        mp_dict.pop("_orbit_nonstreamed_hook_wrapped", None)


def _admit_stage2_vram(
    mp_cur: Any,
    dev: Any,
    *,
    resident_bytes: int,
    owner_refs: list[Any] | None = None,
    is_streamed: bool = False,
    policy_mode: str = "auto",
) -> Any | None:
    """Run Stage-2 VRAM/RAM budget admission before loading DiT weights, evicting only when needed."""
    if mp_cur is None or dev is None:
        return None
    try:
        import comfy.model_management as mm  # type: ignore
        from orbit_x2v.dense.stage_admission import StageMemorySnapshot, plan_stage2_admission
    except Exception:
        return None

    dev_type = getattr(dev, "type", None)
    cur_loaded = list(getattr(mm, "current_loaded_models", ()))
    if dev_type != "cuda" and not cur_loaded:
        return None

    m_cur = getattr(mp_cur, "model", None)
    owner_objs = [r() for r in (owner_refs or ()) if r() is not None]
    keep_self = [
        lm
        for lm in cur_loaded
        if (getattr(lm, "model", None) is mp_cur)
        or any(getattr(lm, "model", None) is o for o in owner_objs)
        or (m_cur is not None and getattr(getattr(lm, "model", None), "model", None) is m_cur)
    ]
    keep_ids = {id(lm) for lm in keep_self}

    def _resident_bytes(entries):
        sizes = {}
        for lm in entries:
            if not _same_dev(lm):
                continue
            mp = getattr(lm, "model", None)
            model = getattr(mp, "model", None)
            key = id(model if model is not None else mp if mp is not None else lm)
            for obj, attr in ((lm, "model_loaded_memory"), (mp, "loaded_size"),
                              (lm, "model_memory"), (mp, "model_size")):
                fn = getattr(obj, attr, None)
                if callable(fn):
                    try:
                        sizes[key] = max(sizes.get(key, 0), int(fn()))
                        break  # zero resident bytes is meaningful
                    except (TypeError, ValueError, RuntimeError, AttributeError):
                        continue
        return sum(sizes.values())

    def _same_dev(lm: Any) -> bool:
        lm_dev = getattr(lm, "device", None) or getattr(getattr(lm, "model", None), "load_device", None)
        if lm_dev is None:
            return True
        if lm_dev == dev:
            return True
        return getattr(lm_dev, "type", None) == dev_type and getattr(lm_dev, "index", None) == getattr(dev, "index", None)

    loaded_self_bytes = _resident_bytes(keep_self)
    loaded_other_bytes = _resident_bytes(lm for lm in cur_loaded if id(lm) not in keep_ids)

    free_b = 0
    total_b = 0
    if dev_type == "cuda" and torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(dev)
        except Exception:
            free_b, total_b = 0, 0
    if total_b <= 0:
        try:
            total_b = int(mm.get_total_memory(dev))
        except Exception:
            total_b = max(resident_bytes + loaded_other_bytes, 1)
        free_b = max(0, int(total_b) - int(loaded_self_bytes) - int(loaded_other_bytes))

    # Use the same free-memory basis as Comfy (including allocator cache).
    if callable(getattr(mm, "get_free_memory", None)):
        try:
            free_b = int(mm.get_free_memory(dev))
        except (KeyError, RuntimeError, TypeError, ValueError, AttributeError):
            # Some CPU builds/backends lack CUDA allocator statistics.
            pass
    budget_meta = getattr(mp_cur, "_orbit_auto_budget", None) or {}
    is_uma = bool(budget_meta.get("paradigm") == "uma_resident")
    host_avail_bytes = int(max(0.0, _effective_host_available_gib()) * (1024**3))
    act_reserve = int(min(2 * (1024**3), max(256 * 1024 * 1024, int(round(0.10 * total_b)))))

    snapshot = StageMemorySnapshot(
        device_total_bytes=int(total_b),
        driver_free_bytes=int(free_b),
        loaded_self_bytes=int(loaded_self_bytes),
        loaded_other_bytes=int(loaded_other_bytes),
        host_available_bytes=int(host_avail_bytes),
        is_unified_memory=is_uma,
        aimdo_active=_detect_comfy_aimdo_active(mp_cur),
    )
    dm_cur = getattr(m_cur, "diffusion_model", None)
    plan = plan_stage2_admission(
        snapshot,
        dit_resident_bytes=max(0, int(resident_bytes)),
        activation_reserve_bytes=act_reserve,
        is_quantized_dm=_model_has_quantized_or_svdquant_layers(dm_cur) if dm_cur is not None else False,
        orbit_streamer_owns_weights=bool(is_streamed),
        policy_mode=policy_mode,
    )
    try:
        mp_cur._orbit_last_admission = plan
    except Exception:
        pass

    if plan.needs_eviction and plan.target_free_bytes > 0 and not in_unload_callback():
        prev_count = len(cur_loaded)
        target = int(plan.target_free_bytes)
        mm.free_memory(target, dev, keep_loaded=keep_self)
        after_count = len(getattr(mm, "current_loaded_models", ()))
        if after_count < prev_count and callable(getattr(mm, "soft_empty_cache", None)):
            try:
                mm.soft_empty_cache()
            except Exception:
                pass
        logging.info(
            "OrbitX2V Stage-2 admission requested eviction (%s): target_free=%.2f GiB, self=%.2f GiB, prior_other=%.2f GiB.",
            plan.reason,
            target / (1024.0**3),
            resident_bytes / (1024.0**3),
            loaded_other_bytes / (1024.0**3),
        )
    return plan


def _sync_cloned_load_audit(mp_cur: Any, cloned: Any, cloned_dm: Any, *, same_dm: bool) -> None:
    """Propagate ``_orbit_load_audit`` only when sharing the same DM; otherwise sync from ``cloned_dm`` or clear stale audit."""
    if same_dm:
        audit = getattr(mp_cur, "_orbit_load_audit", None) if mp_cur is not None else None
        if audit is None and cloned_dm is not None:
            audit = getattr(cloned_dm, "_orbit_load_audit", None)
    else:
        audit = getattr(cloned_dm, "_orbit_load_audit", None) if cloned_dm is not None else None
    if audit is not None:
        cloned._orbit_load_audit = audit
    elif hasattr(cloned, "_orbit_load_audit"):
        delattr(cloned, "_orbit_load_audit")


def _wrap_h3_nonstreamed_clone(
    model_patcher: Any,
    exec_opts: dict[str, Any] | None = None,
    _shared_owner_refs: list[Any] | None = None,
) -> None:
    """Maintain sibling hook guards, weight epochs, and execution options across non-streamed H3 clones."""
    if model_patcher is None:
        return
    _record_orbit_raw_methods(model_patcher)
    locked = _locked(_model_lock(getattr(getattr(model_patcher, "model", None), "diffusion_model", None)))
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

            @locked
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
                @locked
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

    if not getattr(model_patcher, "_orbit_nonstreamed_load_wrapped", False):
        orig_ns_load_fn, ns_load_is_meth = _unwrap_method(model_patcher, "load")
        orig_ns_unpatch_fn, ns_unpatch_is_meth = _unwrap_method(model_patcher, "unpatch_model")
        if callable(orig_ns_load_fn):
            @_locked(_admission_gate)
            @locked
            def _nonstreamed_load(*largs, **lkwargs):
                mp_cur = mp_ref()
                dm_cur = getattr(getattr(mp_cur, "model", None), "diffusion_model", None) if mp_cur is not None else None
                if mp_cur is not None:
                    dev_arg = lkwargs.get("device_to", largs[0] if largs else None)
                    load_dev = dev_arg if dev_arg is not None else getattr(mp_cur, "load_device", None)
                    if load_dev is None and torch.cuda.is_available():
                        load_dev = torch.device("cuda", torch.cuda.current_device())
                    res_b = 0
                    if callable(getattr(mp_cur, "model_size", None)):
                        try:
                            res_b = int(mp_cur.model_size())
                        except Exception:
                            res_b = 0
                    if res_b <= 0:
                        bmeta = getattr(mp_cur, "_orbit_auto_budget", None) or {}
                        if bmeta.get("unet_size_gib"):
                            res_b = int(float(bmeta["unet_size_gib"]) * (1024**3))
                    if load_dev is not None and res_b > 0:
                        _admit_stage2_vram(
                            mp_cur,
                            load_dev,
                            resident_bytes=res_b,
                            owner_refs=owner_refs,
                            is_streamed=False,
                        )
                if mp_cur is not None and dm_cur is not None and (
                    getattr(mp_cur, "_orbit_svdquant_loras", None) is not None
                    or getattr(dm_cur, "_orbit_applied_svdquant_loras", None) is not None
                ):
                    _sync_svdquant_loras_to_dm(mp_cur, dm_cur, streamer=None)
                intercepted_keys: set[str] = set()
                if mp_cur is not None and dm_cur is not None and (
                    getattr(mp_cur, "patches", None)
                    or getattr(dm_cur, "_orbit_native_bypass_sig", None) is not None
                ):
                    intercepted_keys, _, _ = _sync_native_comfy_patches_via_bypass(
                        mp_cur, dm_cur, streamer=None
                    )
                if not intercepted_keys or mp_cur is None or not callable(getattr(mp_cur, "patch_weight_to_device", None)):
                    return _call_unwrapped(orig_ns_load_fn, ns_load_is_meth, mp_cur, *largs, **lkwargs)

                orig_pw, pw_is_meth = _unwrap_method(mp_cur, "patch_weight_to_device")

                def _guarded_patch_weight(key, device_to=None, *pwargs, **pwkwargs):
                    if key in intercepted_keys:
                        return None
                    return _call_unwrapped(orig_pw, pw_is_meth, mp_cur, key, device_to=device_to, *pwargs, **pwkwargs)

                prev_attr = getattr(mp_cur, "patch_weight_to_device")
                mp_cur.patch_weight_to_device = _guarded_patch_weight
                try:
                    return _call_unwrapped(orig_ns_load_fn, ns_load_is_meth, mp_cur, *largs, **lkwargs)
                finally:
                    mp_cur.patch_weight_to_device = prev_attr

            model_patcher.load = _nonstreamed_load
            model_patcher._orbit_nonstreamed_load_wrapped = True
        if callable(orig_ns_unpatch_fn):
            @locked
            def _nonstreamed_unpatch(*uargs, **ukwargs):
                mp_cur = mp_ref()
                unpatch_weights = bool(ukwargs["unpatch_weights"]) if "unpatch_weights" in ukwargs else (
                    bool(uargs[1]) if len(uargs) > 1 else True
                )
                if unpatch_weights and mp_cur is not None:
                    dm_cur = getattr(getattr(mp_cur, "model", None), "diffusion_model", None)
                    if dm_cur is not None and getattr(dm_cur, "_orbit_native_bypass_sig", None) is not None:
                        _clear_native_comfy_bypass_adapters(mp_cur, dm_cur)
                return _call_unwrapped(orig_ns_unpatch_fn, ns_unpatch_is_meth, mp_cur, *uargs, **ukwargs)

            model_patcher.unpatch_model = _nonstreamed_unpatch

    orig_clone_fn, clone_is_method = _unwrap_method(model_patcher, "clone")
    if not callable(orig_clone_fn):
        return
    opts_copy = dict(exec_opts) if exec_opts else None

    @locked
    def _cloned_with_h3_opts(*args, **kwargs):
        mp_cur = mp_ref()
        cloned = _call_unwrapped(orig_clone_fn, clone_is_method, mp_cur, *args, **kwargs)
        if cloned is not None:
            if mp_cur is not None and hasattr(mp_cur, "_orbit_svdquant_loras"):
                cloned._orbit_svdquant_loras = tuple(getattr(mp_cur, "_orbit_svdquant_loras", ()))
            if mp_cur is not None and isinstance(getattr(mp_cur, "_orbit_auto_budget", None), dict):
                cloned._orbit_auto_budget = dict(mp_cur._orbit_auto_budget)
            cur_dm = getattr(getattr(mp_cur, "model", None), "diffusion_model", None) if mp_cur is not None else None
            cloned_dm = getattr(getattr(cloned, "model", None), "diffusion_model", None)
            same_dm = cloned_dm is not None and cloned_dm is cur_dm
            _sync_cloned_load_audit(mp_cur, cloned, cloned_dm, same_dm=same_dm)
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


def _init_streamer_with_cuda_checkpoint(
    dm_cur: Any,
    keep_gpu_blocks: int,
    dev: Any,
    *,
    state: dict[str, Any] | None = None,
    mp_cur: Any = None,
) -> Any:
    """Instantiate FixedSlotBlockStreamer with pre-load CUDA pressure check and bounded OOM backoff."""
    from orbit_x2v.dense.streaming import FixedSlotBlockStreamer, _move_module_to_device

    is_cuda = bool(_resolve_cuda_device(dev) is not None)
    if is_cuda:
        ckpt = _cuda_live_vram_checkpoint(dev)
        if ckpt.get("checked") and float(ckpt.get("free_gib", 999.0)) < 1.5:
            logging.warning(
                "OrbitX2V CUDA checkpoint before streamer load on %s: only %.2f GiB free (external %.2f GiB); flushing CUDA cache.",
                ckpt.get("device"),
                float(ckpt.get("free_gib", 0.0)),
                float(ckpt.get("external_occupied_gib", 0.0)),
            )
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    eff_keep = max(0, int(keep_gpu_blocks))
    oom_exc_cls = getattr(torch, "OutOfMemoryError", None)
    for attempt in range(3):
        oom_backoff = False
        try:
            streamer_kw: dict[str, Any] = {"keep_gpu_blocks": eff_keep, "device": dev}
            try:
                if "auto_rebind" in inspect.signature(FixedSlotBlockStreamer).parameters:
                    streamer_kw["auto_rebind"] = True
            except (TypeError, ValueError):
                pass
            streamer = FixedSlotBlockStreamer(dm_cur, **streamer_kw)
        except RuntimeError as exc:
            is_oom = (oom_exc_cls is not None and isinstance(exc, oom_exc_cls)) or (
                "out of memory" in str(exc).lower()
            )
            if not (is_oom and is_cuda and eff_keep > 0 and attempt < 2):
                raise
            traceback.clear_frames(exc.__traceback__)
            oom_backoff = True

        if not oom_backoff:
            if eff_keep != int(keep_gpu_blocks):
                if isinstance(state, dict):
                    state["keep_gpu_blocks"] = eff_keep
                    state["streamed_vram_bytes"] = _compute_streamed_vram_bytes(
                        dm_cur,
                        eff_keep,
                        int(state.get("full_model_size", 0) or 0),
                    )
                    for r in state.get("owner_refs", ()):
                        sib = r() if callable(r) else None
                        if sib is not None and isinstance(getattr(sib, "_orbit_auto_budget", None), dict):
                            sib._orbit_auto_budget["keep_gpu_blocks"] = eff_keep
                if mp_cur is not None and isinstance(getattr(mp_cur, "_orbit_auto_budget", None), dict):
                    mp_cur._orbit_auto_budget["keep_gpu_blocks"] = eff_keep
            return streamer

        # Perform cleanup outside the `except` block after exc traceback frames are cleared.
        try:
            _move_module_to_device(dm_cur, torch.device("cpu"))
        except Exception:
            pass
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        next_keep = 0 if attempt == 1 else max(0, eff_keep - max(4, eff_keep // 3))
        logging.warning(
            "OrbitX2V CUDA OOM checkpoint triggered during FixedSlotBlockStreamer init; "
            "backing off keep_gpu_blocks %d -> %d and retrying.",
            eff_keep,
            next_keep,
        )
        eff_keep = next_keep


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
    if _is_dynamic_patcher(model_patcher):
        raise RuntimeError("Select a static ModelPatcher before attaching the block streamer")
    if getattr(model_patcher, "_orbit_streamer_state", None) is not None:
        attached = model_patcher._orbit_streamer_state
        if any(ref() is model_patcher for ref in attached.get("owner_refs", ())):
            if attached is getattr(dm, "_orbit_streamer_state", None):
                return
            raise RuntimeError("Patcher already attached to a different model")
    if any(getattr(m, "_v", None) is not None or getattr(m, "_prefetch", None) is not None
           for m in getattr(dm, "modules", lambda: ())()):
        raise RuntimeError("Cannot take ownership of active DynamicVRAM allocations")
    _record_orbit_raw_methods(model_patcher)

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
        state.setdefault("keep_gpu_blocks", int(keep_gpu_blocks))
        if state.get("lifecycle_gate") is None:
            state["lifecycle_gate"] = _canonical_model_gate(dm)
        streamed_vram_bytes = int(state.get("streamed_vram_bytes", 0))
    else:
        if _full_model_size is not None and int(_full_model_size) > 0:
            orig_size = int(_full_model_size)
        else:
            orig_size = int(orig_model_size()) if callable(orig_model_size) else 0
        streamed_vram_bytes = _compute_streamed_vram_bytes(dm, keep_gpu_blocks, orig_size)
        ownership_mode = resolve_comfy_ownership_mode(
            _exec_opts.get("ownership_mode") if isinstance(_exec_opts, dict) else None
        )
        residency_handle = maybe_create_residency_handle(dm, ownership_mode=ownership_mode)
        install_loaded_model_unload_guard()
        lifecycle_gate = _canonical_model_gate(dm)
        state = {
            "streamer": None,
            "dm_ref": dm_ref,
            "model_ref": model_ref,
            "residency": residency_handle,
            "lifecycle_gate": lifecycle_gate,
            "ownership_mode": ownership_mode,
            "offload_device": torch.device("cpu"),
            "default_device": getattr(model_patcher, "load_device", None),
            "owner_refs": [mp_ref],
            "loaded_owner_refs": [],
            "full_model_size": orig_size,
            "streamed_vram_bytes": streamed_vram_bytes,
            "keep_gpu_blocks": int(keep_gpu_blocks),
            "exec_opts": dict(_exec_opts) if _exec_opts else None,
            "auto_keep_budget_gb": (
                float(_exec_opts["vram_gb"])
                if isinstance(_exec_opts, dict) and _exec_opts.get("vram_gb") is not None
                else None
            ),
            "keep_was_auto": bool(_exec_opts.get("keep_was_auto", False)) if isinstance(_exec_opts, dict) else False,
            "in_hook_sync": False,
            "patched_uuid": None,
            "patched_owner_ref": None,
            "patched_unpatch": None,
            "active_owner_ref": None,
        }
        if dm is not None:
            dm._orbit_streamer_state = state

    gate_obj = state.get("lifecycle_gate")
    locked = _locked(gate_obj.lock if gate_obj is not None else _model_lock(dm))

    def _resolve_dm_cur(mp_cur: Any = None) -> Any:
        st_dm_ref = state.get("dm_ref")
        dm_cur = st_dm_ref() if st_dm_ref is not None else None
        if dm_cur is None and dm_ref is not None:
            dm_cur = dm_ref()
        if dm_cur is None and mp_cur is not None:
            dm_cur = getattr(getattr(mp_cur, "model", None), "diffusion_model", None)
        return dm_cur

    def _rehydrate_evicted_model(mp_cur: Any) -> tuple[Any, Any]:
        nonlocal dm_ref, model_ref
        init_info = getattr(mp_cur, "cached_patcher_init", None) if mp_cur is not None else None
        if not is_valid_cached_patcher_init(init_info):
            for r in state.get("owner_refs", ()):
                cand = r() if callable(r) else None
                cand_init = getattr(cand, "cached_patcher_init", None) if cand is not None else None
                if is_valid_cached_patcher_init(cand_init):
                    init_info = cand_init
                    break
        if not is_valid_cached_patcher_init(init_info):
            raise RuntimeError("Evicted model cannot be re-hydrated because cached_patcher_init is missing")
        residency = state.get("residency")
        rehydrate_token: int | None = None
        rehydrate_token_box: list[int] = []
        prev_dm_ref = dm_ref
        prev_model_ref = model_ref
        prev_state_snapshot = {
            "model_ref": state.get("model_ref"),
            "dm_ref": state.get("dm_ref"),
            "weights_evicted": state.get("weights_evicted"),
            "patched_uuid": state.get("patched_uuid"),
            "patched_owner_ref": state.get("patched_owner_ref"),
            "patched_unpatch": state.get("patched_unpatch"),
            "offload_failed": state.get("offload_failed"),
        }
        touched_owners: list[tuple[Any, Any, bool, Any]] = []
        rehydrate_committed = False
        try:
            if residency is not None:
                try:
                    rehydrate_token = residency.begin_rehydrate(_token_box=rehydrate_token_box)
                except TypeError:
                    rehydrate_token = residency.begin_rehydrate()
                if rehydrate_token is None:
                    raise RuntimeError("Evicted model re-hydration rejected: active lease or concurrent transition")
            reloaded_mp = rehydrate_from_cached_patcher_init(init_info)
            new_model = getattr(reloaded_mp, "model", None)
            new_dm = getattr(new_model, "diffusion_model", None)
            if new_model is None or new_dm is None:
                raise RuntimeError("Re-hydration loader returned a model without diffusion_model")
            try:
                new_model_ref = weakref.ref(new_model)
            except TypeError:
                new_model_ref = None
            try:
                new_dm_ref = weakref.ref(new_dm)
            except TypeError:
                new_dm_ref = None
            model_ref = new_model_ref
            dm_ref = new_dm_ref
            state["model_ref"] = new_model_ref
            state["dm_ref"] = new_dm_ref
            state["weights_evicted"] = False
            state["patched_uuid"] = None
            state["patched_owner_ref"] = None
            state["patched_unpatch"] = None
            state["offload_failed"] = False
            if state.get("lifecycle_gate") is not None and hasattr(new_dm, "__dict__"):
                new_dm._orbit_lifecycle_gate = state["lifecycle_gate"]
            new_dm._orbit_streamer_state = state
            reloaded_audit = getattr(reloaded_mp, "_orbit_load_audit", None)
            if reloaded_audit is None and new_dm is not None:
                reloaded_audit = getattr(new_dm, "_orbit_load_audit", None)
            for r in state.get("owner_refs", ()):
                sib = r() if callable(r) else None
                if sib is not None:
                    had_audit = hasattr(sib, "_orbit_load_audit")
                    prev_audit = getattr(sib, "_orbit_load_audit", None)
                    touched_owners.append((sib, getattr(sib, "model", None), had_audit, prev_audit))
                    sib.model = new_model
                    if reloaded_audit is not None:
                        sib._orbit_load_audit = reloaded_audit
                    elif hasattr(sib, "_orbit_load_audit"):
                        delattr(sib, "_orbit_load_audit")
            if mp_cur is not None:
                if all(t[0] is not mp_cur for t in touched_owners):
                    had_audit = hasattr(mp_cur, "_orbit_load_audit")
                    prev_audit = getattr(mp_cur, "_orbit_load_audit", None)
                    touched_owners.append((mp_cur, getattr(mp_cur, "model", None), had_audit, prev_audit))
                mp_cur.model = new_model
                if reloaded_audit is not None:
                    mp_cur._orbit_load_audit = reloaded_audit
                elif hasattr(mp_cur, "_orbit_load_audit"):
                    delattr(mp_cur, "_orbit_load_audit")
                if state.get("exec_opts"):
                    _apply_h3_exec_options(mp_cur, state.get("exec_opts"))
            if residency is not None:
                residency.commit_rehydrate(
                    new_dm,
                    host_bytes=int(state.get("full_model_size", 0) or 0),
                    token=rehydrate_token,
                )
            rehydrate_committed = True
        finally:
            active_token = (
                rehydrate_token
                if rehydrate_token is not None
                else (rehydrate_token_box[0] if rehydrate_token_box else None)
            )
            needs_rollback = (not rehydrate_committed) and (
                residency is None or (active_token is not None and residency.needs_rehydrate())
            )
            if needs_rollback:
                try:
                    dm_ref = prev_dm_ref
                    model_ref = prev_model_ref
                    state.update(prev_state_snapshot)
                    for owner_obj, prev_owner_model, had_audit, prev_audit in touched_owners:
                        try:
                            owner_obj.model = prev_owner_model
                        except Exception:
                            pass
                        try:
                            if had_audit:
                                owner_obj._orbit_load_audit = prev_audit
                            elif hasattr(owner_obj, "_orbit_load_audit"):
                                delattr(owner_obj, "_orbit_load_audit")
                        except Exception:
                            pass
                finally:
                    if residency is not None and active_token is not None:
                        residency.fail_rehydrate(token=active_token)
        logging.info(
            "OrbitX2V re-hydrated evicted model from disk (previous eviction=%.2f GiB)",
            float(state.get("last_evicted_bytes", 0)) / (1024.0**3),
        )
        return new_model, new_dm

    def _clear_sibling_current_hooks(exclude_mp: Any = None) -> None:
        for r in state.get("owner_refs", ()):
            sib = r()
            if sib is not None and sib is not exclude_mp and hasattr(sib, "current_hooks"):
                sib.current_hooks = None

    def _unpatch_owner_hooks(owner: Any = None, *, always_call_owner: bool = False) -> None:
        target = owner
        if target is None or not getattr(target, "hook_backup", None):
            for r in state.get("owner_refs", ()):
                cand = r()
                if cand is not None and getattr(cand, "hook_backup", None):
                    target = cand
                    break
        called_owner = False
        if target is not None and getattr(target, "hook_backup", None):
            unpatch_hooks_fn = getattr(target, "unpatch_hooks", None)
            if callable(unpatch_hooks_fn):
                unpatch_hooks_fn()
                if target is owner:
                    called_owner = True
            _clear_sibling_current_hooks(target)
        if always_call_owner and owner is not None and not called_owner:
            owner_unpatch_hooks = getattr(owner, "unpatch_hooks", None)
            if callable(owner_unpatch_hooks):
                owner_unpatch_hooks()
            _clear_sibling_current_hooks(owner)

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
        evicted = bool(state.get("weights_evicted"))
        _unpatch_owner_hooks(restore_target)
        if evicted:
            if restore_target is not None and getattr(restore_target, "backup", None):
                restore_target.backup.clear()
        else:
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
                unpatch_dev = None if evicted else torch.device("cpu")
                try:
                    _call_unwrapped(unpatch_fn, unpatch_is_meth, restore_target, unpatch_dev, unpatch_weights=True)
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

    @_locked(_admission_gate)
    @locked
    def _streamed_load(device_to=None, *args, **kwargs):
        mp_cur = mp_ref()
        if mp_cur is None:
            return None
        m_cur = getattr(mp_cur, "model", None)
        mp_patches = getattr(mp_cur, "patches", None) if mp_cur is not None else None
        cur_uuid = getattr(mp_cur, "patches_uuid", None) if mp_cur is not None else None

        requested = device_to if device_to is not None else state.get("default_device")
        current = getattr(state["streamer"], "device", None)
        if state.get("offload_failed") and not _release_streamer_state(state):
            raise RuntimeError("Previous streamer offload has not completed")
        if current is not None and requested is not None and torch.device(current) != torch.device(requested):
            if not _release_streamer_state(state):
                raise RuntimeError("Failed to offload streamer before device change")
            state["loaded_owner_refs"] = []
        if state["streamer"] is not None:
            dm_live = _resolve_dm_cur(mp_cur)
            native_remaining = list(mp_patches.keys()) if mp_patches else []
            native_changed = False
            if dm_live is not None and (
                mp_patches or getattr(dm_live, "_orbit_native_bypass_sig", None) is not None
            ):
                _, native_remaining, native_changed = _sync_native_comfy_patches_via_bypass(
                    mp_cur, dm_live, streamer=state["streamer"]
                )
            weight_patches_differ = (
                bool(native_remaining)
                and cur_uuid != state.get("patched_uuid")
            ) or (not native_remaining and state.get("patched_uuid") is not None)
            if weight_patches_differ:
                if not _release_streamer_state(state):
                    raise RuntimeError("Failed to offload before patch switch")
                state["active_owner_ref"] = None
                state["loaded_owner_refs"] = []
                _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                _reapply_object_patches(mp_cur)
            else:
                svdq_changed = False
                if dm_live is not None and (
                    getattr(mp_cur, "_orbit_svdquant_loras", None) is not None
                    or getattr(dm_live, "_orbit_applied_svdquant_loras", None) is not None
                ):
                    cleared_svdq, rep_svdq = _sync_svdquant_loras_to_dm(mp_cur, dm_live, streamer=state["streamer"])
                    svdq_changed = bool(cleared_svdq or rep_svdq is not None)
                if dm_live is not None and (native_changed or svdq_changed):
                    if _rebalance_streamer_for_adapters(state, dm_live):
                        if not _release_streamer_state(state):
                            raise RuntimeError("Failed to offload streamer for Multi-LoRA budget rebalance")
                        state["active_owner_ref"] = None
                        state["loaded_owner_refs"] = []

        if state["streamer"] is None:
            dm_pre = _resolve_dm_cur(mp_cur)
            if state.get("weights_evicted") or getattr(dm_pre, "_orbit_weights_evicted", False):
                m_cur, dm_pre = _rehydrate_evicted_model(mp_cur)
            if state.get("patched_uuid") is not None and cur_uuid != state["patched_uuid"]:
                _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                _reapply_object_patches(mp_cur)
            if getattr(_resolve_dm_cur(mp_cur), "_orbit_block_streamer", None) is not None:
                raise RuntimeError("Another streamer already owns the diffusion model")
            dev = device_to if device_to is not None else state.get("default_device")
            if dev is None and torch.cuda.is_available():
                dev = torch.device("cuda", torch.cuda.current_device())
            if mp_cur is not None and dev is not None:
                _admit_stage2_vram(
                    mp_cur,
                    dev,
                    resident_bytes=max(0, int(state["streamed_vram_bytes"])),
                    owner_refs=state.get("owner_refs"),
                    is_streamed=True,
                )
            dm_cur = _resolve_dm_cur(mp_cur)
            use_gpu_patch = bool(dev is not None and getattr(dev, "type", None) == "cuda" and torch.cuda.is_available())
            remaining_patch_keys = list(mp_patches.keys()) if mp_patches else []
            if dm_cur is not None and (
                mp_patches or getattr(dm_cur, "_orbit_native_bypass_sig", None) is not None
            ):
                _, remaining_patch_keys, _ = _sync_native_comfy_patches_via_bypass(
                    mp_cur, dm_cur, streamer=None
                )
            did_apply_patches = False
            needs_patch = bool(
                remaining_patch_keys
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
                        for patch_key in remaining_patch_keys:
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
                    if getattr(mp_cur, "object_patches", None):
                        _reapply_object_patches(mp_cur)
                    if getattr(mp_cur, "_orbit_svdquant_loras", None) is not None or getattr(dm_cur, "_orbit_applied_svdquant_loras", None) is not None:
                        _sync_svdquant_loras_to_dm(mp_cur, dm_cur, streamer=None)
                    _rebalance_streamer_for_adapters(state, dm_cur)
                    state["streamer"] = _init_streamer_with_cuda_checkpoint(
                        dm_cur, int(state["keep_gpu_blocks"]), dev, state=state, mp_cur=mp_cur,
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
        state["load_epoch"] = state.get("load_epoch", 0) + 1
        residency = state.get("residency")
        if residency is not None:
            residency.commit_load(
                "resident_streamed",
                vram_bytes=int(state.get("streamed_vram_bytes", 0) or 0),
                host_bytes=int(state.get("full_model_size", 0) or 0),
                dm=_resolve_dm_cur(mp_cur),
            )
        _register_loaded_owner(mp_cur)
        if m_cur is not None:
            dev_eff = device_to if device_to is not None else state.get("default_device")
            if dev_eff is None and state["streamer"] is not None:
                dev_eff = getattr(state["streamer"], "device", None)
            if dev_eff is not None:
                m_cur.device = dev_eff
            if cur_uuid is not None:
                m_cur.current_weight_patches_uuid = cur_uuid
            m_cur.model_loaded_weight_memory = int(state.get("streamed_vram_bytes", 0))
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
        active = state.get("active_owner_ref")
        if active is None or active() is None or active() is mp_cur:
            state["active_owner_ref"] = loaded_refs[-1] if loaded_refs else None
        return len(loaded_refs) == 0

    def _clear_evicted_owner_hooks(owner: Any = None) -> None:
        if owner is not None:
            if isinstance(getattr(owner, "hook_backup", None), dict):
                owner.hook_backup.clear()
            if hasattr(owner, "current_hooks"):
                owner.current_hooks = None
        for r in state.get("owner_refs", ()):
            sib = r() if callable(r) else None
            if sib is not None:
                if isinstance(getattr(sib, "hook_backup", None), dict):
                    sib.hook_backup.clear()
                if hasattr(sib, "current_hooks"):
                    sib.current_hooks = None

    @contextmanager
    def _suppress_owner_unpatch_hooks(owner: Any):
        """Suppress redundant unpatch_hooks() calls after upfront hook unpatching succeeds."""
        if owner is None or not hasattr(owner, "__dict__"):
            yield
            return
        had_custom = "unpatch_hooks" in owner.__dict__
        prev_fn = owner.__dict__.get("unpatch_hooks") if had_custom else None
        owner.unpatch_hooks = lambda *_a, **_kw: None
        try:
            yield
        finally:
            if had_custom:
                owner.__dict__["unpatch_hooks"] = prev_fn
            else:
                owner.__dict__.pop("unpatch_hooks", None)

    def _finish_unload(mp_cur: Any, should_release: bool, orig_fn: Any, is_method: bool, *args: Any, **kwargs: Any) -> Any:
        with unload_reentrancy_guard():
            if state.get("unloading") is mp_ref or (not should_release and orig_fn is orig_unpatch_fn):
                return _call_unwrapped(orig_fn, is_method, mp_cur, *args, **kwargs)
            residency = state.get("residency")
            evict_claimed = False
            evict_claim_box: list[bool] = []
            release_entered = False
            hook_unpatch_failed = False
            post_release_entered = False
            post_release_ok = False
            deferred_residency: dict[str, Any] = {}
            try:
                if should_release and residency is not None:
                    try:
                        claimed_ret = residency.begin_evict(_claim_box=evict_claim_box)
                    except TypeError:
                        claimed_ret = residency.begin_evict()
                        if claimed_ret:
                            evict_claim_box.append(True)
                    if not claimed_ret:
                        # Fail loudly instead of silently returning None so LoadedModel.model_unload()
                        # never removes an active resident model from ComfyUI's current_loaded_models.
                        raise ResidencyBusyError("Cannot unload/detach model while residency lease or transition is active")
                    evict_claimed = True
                remaining_refs = [r for r in state.get("loaded_owner_refs", ()) if r() is not None and r() is not mp_cur]
                if remaining_refs:
                    _release_loaded_owner(mp_cur)
                    # detach(False) still delivers Comfy callbacks, without touching
                    # weights that the remaining sibling uses.
                    if not should_release:
                        return _call_unwrapped(orig_fn, is_method, mp_cur, *args, **kwargs)
                    return None
                m_cur = getattr(mp_cur, "model", None) if mp_cur is not None else None
                had_failed_offload = bool(state.get("offload_failed"))
                prev_dev = getattr(m_cur, "device", None) if m_cur is not None else None
                prev_loaded_mem = getattr(m_cur, "model_loaded_weight_memory", None) if m_cur is not None else None
                prev_offload_mem = getattr(m_cur, "model_offload_buffer_memory", None) if m_cur is not None else None
                released_cleanly = True
                if should_release:
                    # Unpatch hooks BEFORE releasing owner or meta eviction so hook_backup copy_to_param
                    # sees full-shape weights; pre-arm failure flag so BaseException/KeyboardInterrupt
                    # also marks offload_failed instead of waking leases on partial mutations.
                    hook_unpatch_failed = True
                    if state.get("weights_evicted"):
                        _clear_evicted_owner_hooks(mp_cur)
                    else:
                        _unpatch_owner_hooks(mp_cur, always_call_owner=True)
                    hook_unpatch_failed = False
                _release_loaded_owner(mp_cur)
                try:
                    if should_release:
                        will_run_release = state.get("streamer") is not None or bool(state.get("offload_failed"))
                        if will_run_release:
                            try:
                                release_entered = True
                                released_cleanly = _release_streamer_state(
                                    state,
                                    _evict_already_claimed=evict_claimed,
                                    _deferred_residency=deferred_residency,
                                )
                            except BaseException:
                                had_failed_offload = True
                                if not state.get("weights_evicted"):
                                    state["offload_failed"] = True
                                if mp_cur is not None:
                                    _register_loaded_owner(mp_cur)
                                raise
                        else:
                            released_cleanly = _release_streamer_state(state, _evict_already_claimed=False)
                        had_failed_offload = not released_cleanly
                        if had_failed_offload:
                            if mp_cur is not None:
                                _register_loaded_owner(mp_cur)
                            if in_loaded_model_unload():
                                raise ResidencyBusyError(
                                    "CPU offload failed; keeping model registered in ComfyUI for retry"
                                )
                        else:
                            state["active_owner_ref"] = None
                        if state.get("weights_evicted"):
                            _clear_evicted_owner_hooks(mp_cur)
                    post_release_entered = bool(should_release)
                    try:
                        with _suppress_owner_unpatch_hooks(mp_cur) if should_release else nullcontext():
                            if should_release:
                                dm_rel = _resolve_dm_cur(mp_cur)
                                if dm_rel is not None and getattr(dm_rel, "_orbit_native_bypass_sig", None) is not None:
                                    _clear_native_comfy_bypass_adapters(mp_cur, dm_rel)
                                patched_owner = state["patched_owner_ref"]() if state.get("patched_owner_ref") is not None else None
                                if (patched_owner is not None and patched_owner is not mp_cur) or (
                                    patched_owner is None and state.get("patched_uuid") is not None
                                ):
                                    _unpatch_previous_cpu_patches(fallback_owner=mp_cur)
                                if state.get("weights_evicted"):
                                    if getattr(mp_cur, "backup", None):
                                        mp_cur.backup.clear()
                                    state["patched_uuid"] = None
                                    state["patched_owner_ref"] = None
                                    state["patched_unpatch"] = None
                                    if orig_fn is orig_unpatch_fn:
                                        if "device_to" in kwargs:
                                            kwargs = dict(kwargs, device_to=None)
                                        elif len(args) >= 1 and args[0] is not None:
                                            args = (None,) + args[1:]
                                else:
                                    _restore_owner_backups(mp_cur)
                                    if patched_owner is None or patched_owner is mp_cur:
                                        state["patched_uuid"] = None
                                        state["patched_owner_ref"] = None
                                        state["patched_unpatch"] = None
                                if m_cur is not None and not had_failed_offload:
                                    m_cur.current_weight_patches_uuid = None
                            state["unloading"] = mp_ref
                            try:
                                res = _call_unwrapped(orig_fn, is_method, mp_cur, *args, **kwargs)
                                post_release_ok = True
                                return res
                            finally:
                                state["unloading"] = None
                    except BaseException:
                        if should_release:
                            had_failed_offload = True
                            if not state.get("weights_evicted"):
                                state["offload_failed"] = True
                            if mp_cur is not None:
                                _register_loaded_owner(mp_cur)
                        raise
                finally:
                    if had_failed_offload and m_cur is not None:
                        if prev_dev is not None:
                            m_cur.device = prev_dev
                        if prev_loaded_mem is not None:
                            m_cur.model_loaded_weight_memory = prev_loaded_mem
                        if prev_offload_mem is not None:
                            m_cur.model_offload_buffer_memory = prev_offload_mem
            finally:
                unload_aborted_non_meta = (
                    hook_unpatch_failed or (post_release_entered and not post_release_ok)
                ) and not state.get("weights_evicted")
                if unload_aborted_non_meta:
                    state["offload_failed"] = True
                    if mp_cur is not None:
                        _register_loaded_owner(mp_cur)
                claimed_now = evict_claimed or bool(evict_claim_box)
                if claimed_now and residency is not None:
                    if not release_entered:
                        if unload_aborted_non_meta:
                            residency.fail_evict(
                                vram_bytes=int(state.get("streamed_vram_bytes", 0) or 0),
                                host_bytes=int(state.get("full_model_size", 0) or 0),
                            )
                        else:
                            residency.cancel_evict()
                    elif not deferred_residency.get("finalized"):
                        action = deferred_residency.get("action")
                        if (post_release_ok or state.get("weights_evicted")) and action is not None:
                            method_name, method_kwargs = action
                            getattr(residency, method_name)(**method_kwargs)
                        else:
                            residency.fail_evict(
                                vram_bytes=int(state.get("streamed_vram_bytes", 0) or 0),
                                host_bytes=int(state.get("full_model_size", 0) or 0),
                            )
                        deferred_residency["finalized"] = True

    @locked
    def _streamed_unpatch(*args, **kwargs):
        unpatch_weights = bool(kwargs["unpatch_weights"]) if "unpatch_weights" in kwargs else (
            bool(args[1]) if len(args) > 1 else True
        )
        if unpatch_weights:
            target_dev = None if state.get("weights_evicted") else torch.device("cpu")
            if "device_to" in kwargs and kwargs["device_to"] is not None:
                kwargs = dict(kwargs, device_to=target_dev)
            elif len(args) >= 1 and args[0] is not None:
                args = (target_dev,) + args[1:]
        return _finish_unload(mp_ref(), unpatch_weights, orig_unpatch_fn, unpatch_is_method, *args, **kwargs)

    @locked
    def _streamed_detach(*args, **kwargs):
        unpatch_all = bool(kwargs["unpatch_all"]) if "unpatch_all" in kwargs else (
            bool(args[0]) if len(args) > 0 else True
        )
        return _finish_unload(mp_ref(), unpatch_all, orig_detach_fn, detach_is_method, *args, **kwargs)

    @locked
    def _streamed_clone(*args, **kwargs):
        mp_cur = mp_ref()
        copying = bool(args or kwargs.get("force_deepcopy") or kwargs.get("model_override") is not None)
        cloning = getattr(state["streamer"], "cloning", nullcontext)
        with cloning() if copying else nullcontext():
            cloned = _call_unwrapped(orig_clone_fn, clone_is_method, mp_cur, *args, **kwargs)
        if cloned is not None:
            if mp_cur is not None and hasattr(mp_cur, "_orbit_svdquant_loras"):
                cloned._orbit_svdquant_loras = tuple(getattr(mp_cur, "_orbit_svdquant_loras", ()))
            if mp_cur is not None and isinstance(getattr(mp_cur, "_orbit_auto_budget", None), dict):
                cloned._orbit_auto_budget = dict(mp_cur._orbit_auto_budget)
            cur_dm = _resolve_dm_cur(mp_cur)
            cloned_dm = getattr(getattr(cloned, "model", None), "diffusion_model", None)
            same_dm = cloned_dm is not None and cloned_dm is cur_dm
            _sync_cloned_load_audit(mp_cur, cloned, cloned_dm, same_dm=same_dm)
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
                keep_gpu_blocks=int(state.get("keep_gpu_blocks", keep_gpu_blocks)),
                _shared_state=(state if same_dm else existing_dm_state),
                _full_model_size=(full_sz if full_sz > 0 else None),
                _exec_opts=state.get("exec_opts"),
            )
        return cloned

    orig_partially_load_fn, pl_is_method = _unwrap_method(model_patcher, "partially_load")
    if callable(orig_partially_load_fn):
        @_locked(_admission_gate)
        @locked
        def _streamed_partially_load(*pargs, **pkwargs):
            mp_cur = mp_ref()
            if mp_cur is None:
                return None
            epoch = state.get("load_epoch", 0)
            res = _call_unwrapped(orig_partially_load_fn, pl_is_method, mp_cur, *pargs, **pkwargs)
            if state.get("streamer") is not None and state.get("load_epoch", 0) == epoch:
                # Already resident: Comfy may skip load() even across sibling changes.
                _reapply_object_patches(mp_cur)
                _streamed_load(pkwargs.get("device_to", pargs[0] if pargs else None))
            return res

        _streamed_partially_load.__func__ = getattr(orig_partially_load_fn, "__func__", orig_partially_load_fn)
        model_patcher.partially_load = _streamed_partially_load

    def _wrap_hook_sync(attr_name: str) -> None:
        orig_hook_fn, hook_is_meth = _unwrap_method(model_patcher, attr_name)
        if not callable(orig_hook_fn):
            return

        @locked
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
            restored = False
            try:
                if is_outer and streamer is not None:
                    streamer.restore_host_refs()
                    restored = True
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
                        if cur_streamer is streamer and restored:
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
            @locked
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

    @locked
    def _streamed_partially_unload(device_to=None, memory_to_free=0, force_patch_weights=False):
        return streamed_partially_unload(
            mp_ref(),
            state,
            device_to=device_to,
            memory_to_free=memory_to_free,
            force_patch_weights=force_patch_weights,
        )

    model_patcher._orbit_streamer_state = state
    if hasattr(model_patcher, "offload_device"):
        model_patcher.offload_device = torch.device("cpu")
    model_patcher.load = _streamed_load
    model_patcher.model_size = lambda: int(state.get("streamed_vram_bytes", 0))
    if hasattr(model_patcher, "partially_unload"):
        model_patcher.partially_unload = _streamed_partially_unload
    if callable(orig_unpatch_fn):
        model_patcher._orbit_orig_unpatch = (orig_unpatch_fn, unpatch_is_method)
        model_patcher.unpatch_model = _streamed_unpatch
    if callable(orig_detach_fn):
        model_patcher.detach = _streamed_detach
    if callable(orig_clone_fn):
        model_patcher.clone = _streamed_clone
    weakref.finalize(model_patcher, _release_if_last_owner, state).atexit = False


def _is_dynamic_patcher(mp):
    # Never infer ownership of this model from the process-wide aimdo flag.
    check = getattr(mp, "is_dynamic", None)
    return callable(check) and bool(check())


def _detect_comfy_aimdo_active(model_patcher: Any = None) -> bool:
    """Prefer the actual patcher and initialized device state over library presence."""
    is_dynamic = getattr(model_patcher, "is_dynamic", None)
    if callable(is_dynamic):
        return bool(is_dynamic())
    memory = sys.modules.get("comfy.memory_management")
    if hasattr(memory, "aimdo_enabled"):
        return bool(memory.aimdo_enabled)
    try:
        aimdo_ctrl = sys.modules.get("comfy_aimdo.control")
        if aimdo_ctrl is not None and getattr(aimdo_ctrl, "lib", None) is not None:
            return True
    except Exception:
        pass
    try:
        mm = sys.modules.get("comfy.model_management")
        if mm is not None and bool(getattr(mm, "dynamic_vram", False) or getattr(mm, "AIMDO_ENABLED", False)):
            return True
    except Exception:
        pass
    return False


def _model_has_quantized_or_svdquant_layers(dm: Any) -> bool:
    """Detect non-FP8 quantized / SVDQuant / W4A8 / NVFP4 layers requiring OrbitX2V streaming/bypass."""
    if dm is None:
        return False
    try:
        from orbit_x2v.dense.loader import SVDQuantBypassLinear

        for mod in dm.modules():
            if isinstance(mod, SVDQuantBypassLinear):
                return True
            w = getattr(mod, "weight", None)
            if getattr(w, "quant_state", None) is not None:
                return True
            if getattr(w, "_qdata", None) is not None:
                layout_cls = getattr(w, "_layout_cls", None) or getattr(w, "layout_type", None)
                layout_name = str(getattr(layout_cls, "__name__", layout_cls) or "").upper()
                # Standard scaled FP8 (TensorCoreFP8*) is handled natively by comfy_aimdo.
                is_std_fp8 = "FP8" in layout_name and not any(
                    tok in layout_name for tok in ("NVFP4", "W4A8", "W3A8", "INT8", "INT4", "CONVROT", "SVDQ")
                )
                if not is_std_fp8:
                    return True
    except Exception:
        return False
    return False


def _effective_host_available_gib() -> float:
    try:
        import psutil  # type: ignore

        avail = float(psutil.virtual_memory().available) / (1024.0**3)
    except Exception:
        avail = 0.0
    try:
        from orbit_x2v.hardware import read_cgroup_available_mb

        cg_mb = read_cgroup_available_mb()
        if cg_mb is not None:
            avail = min(avail, float(cg_mb) / 1024.0) if avail > 0 else float(cg_mb) / 1024.0
    except Exception:
        pass
    return avail


def _load_dit_model_common(
    unet_name: str,
    weight_dtype: str = "default",
    parallel_workers: int = 8,
    mlp_chunk_size: int = 0,
    runtime_paradigm: str = "auto",
    keep_gpu_blocks: int = -1,
    sage_fp8_attention: bool = False,
    step_cache_thresh: float = 0.0,
    ownership_mode: str | None = None,
    sparse_attention: str = "none",
    *,
    expect_h3: bool = True,
    caller_name: str = "OrbitX2VLoadH3UNET",
) -> tuple[Any, dict[str, Any]]:
    import folder_paths  # type: ignore

    try:
        from orbit_x2v.backends.runtime import get_device_runtime
        from orbit_x2v.dense.block_protocol import find_block_containers
        from orbit_x2v.dense.loader import audit_h3_state_dict_compatibility, load_pruned_diffusion_model
        from orbit_x2v.dense.parallel_loader import read_safetensors_header
        from orbit_x2v.dense.runner import resolve_keep_gpu_blocks
        from orbit_x2v.dense.streaming import install_sequence_chunked_mlp
        from orbit_x2v.plugins.model_registry import detect_model_family, inspect_safetensors_signature
        from orbit_x2v.uma import install_uma_mem_info_patch, resolve_runtime_policy
    except ImportError as exc:
        raise RuntimeError(
            "Missing 'orbit-x2v>=0.5.4.1' dense loader runtime / 缺少 orbit-x2v>=0.5.4.1 引擎包。\n"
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
    detected_family = "unknown"
    detected_confidence = 0.0
    strict_audit_dict: dict[str, Any] | None = None
    detected_identity_dict: dict[str, Any] | None = None
    detected_structure_dict: dict[str, Any] | None = None
    detected_quant_dict: dict[str, Any] | None = None
    try:
        if str(unet_path).endswith(".safetensors") and os.path.isfile(unet_path):
            sig = inspect_safetensors_signature(unet_path)
            fam, fam_conf = detect_model_family(sig)
            detected_family = fam.family_id
            detected_confidence = float(fam_conf)
            if hasattr(fam, "detect_identity"):
                detected_identity_dict = fam.detect_identity(sig).to_dict()
            if getattr(sig, "block_layout", None) is not None:
                detected_structure_dict = sig.block_layout.to_dict()
            if getattr(sig, "quantization", None) is not None:
                detected_quant_dict = sig.quantization.to_dict()
            hdr, _ = read_safetensors_header(unet_path)
            strict_audit_dict = audit_h3_state_dict_compatibility(hdr, hdr.get("__metadata__"), unet_path).to_dict()
            if expect_h3 and not detected_family.startswith("minimax_h3"):
                logging.warning(
                    "%s detected non-H3 family '%s' for %s; proceeding generically.",
                    caller_name,
                    detected_family,
                    unet_name,
                )
    except Exception:
        pass

    effective_ownership_req = resolve_comfy_ownership_mode(ownership_mode)
    pre_disable_dynamic = header_requires_static_patcher_safe(
        detected_quant_dict,
        requested_mode=effective_ownership_req,
        policy_offload=bool(policy.offload),
        explicit_keep_or_paradigm=(int(keep_gpu_blocks) >= 0 or runtime_paradigm != "auto"),
    )

    if policy.offload:
        # Always stage offload-policy models on CPU during construction to avoid HIGH_VRAM CUDA OOM before eviction
        model_options["offload_device"] = torch.device("cpu")

    from orbit_x2v.dense.streaming import find_block_containers, install_sequence_chunked_mlp, measure_model_block_bytes

    model_patcher = load_pruned_diffusion_model(
        unet_path,
        model_options=model_options,
        parallel_workers=int(parallel_workers),
        **({"disable_dynamic": True} if pre_disable_dynamic else {}),
    )
    if int(mlp_chunk_size) > 0 and policy.paradigm != "uma_resident":
        install_sequence_chunked_mlp(model_patcher, chunk_size=int(mlp_chunk_size))

    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    _, dm_blocks = find_block_containers(dm) if dm is not None else ((), [])
    n_blocks = len(dm_blocks)
    req_keep = "auto" if int(keep_gpu_blocks) < 0 else int(keep_gpu_blocks)
    load_dev = getattr(model_patcher, "load_device", None)
    vram_gb = 16.0
    total_vram_gb = 16.0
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
            total_vram_gb = float(total_b) / (1024.0**3)
            vram_gb = min(float(total_b), float(free_b + evictable_b) + 0.5 * (1024.0**3)) / (1024.0**3)
        except Exception:
            if torch.cuda.is_available():
                vram_gb = torch.cuda.get_device_properties(dev_idx).total_memory / (1024.0**3)
                total_vram_gb = float(vram_gb)
            else:
                vram_gb = 16.0
                total_vram_gb = 16.0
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
    fixed_bytes, block_bytes = measure_model_block_bytes(dm) if dm is not None else (0, [])
    resolved_keep = resolve_keep_gpu_blocks(
        vram_gb,
        n_blocks,
        req_keep,
        runtime_paradigm=policy.paradigm,
        unet_size_gib=unet_size_gib,
        chunked_mlp=(int(mlp_chunk_size) > 0),
        block_bytes=(block_bytes if sum(block_bytes) > 0 else None),
        fixed_bytes=fixed_bytes,
    )
    fast_attn_cfg = _resolve_fast_attention_config(sparse_attention, sage_fp8_attention)
    is_h3_family = expect_h3 or detected_family.startswith("minimax_h3")
    will_apply_fast_attn = fast_attn_cfg is not None and is_h3_family
    will_apply_sage = will_apply_fast_attn and str(fast_attn_cfg.get("backend")) == "sage_fp8"
    exec_opts = {
        "mlp_chunk_size": int(mlp_chunk_size),
        "paradigm": policy.paradigm,
        "sage_fp8_attention": will_apply_sage,
        "sparse_attention": str(sparse_attention or "none").strip().lower(),
        "fast_attn_cfg": (dict(fast_attn_cfg) if will_apply_fast_attn and fast_attn_cfg is not None else None),
        "step_cache_thresh": float(step_cache_thresh),
        "vram_gb": float(vram_gb),
        "keep_was_auto": bool(req_keep == "auto"),
    }
    is_quantized_dm = _model_has_quantized_or_svdquant_layers(dm)
    host_avail_gib = _effective_host_available_gib()
    from orbit_x2v.dense.stage_admission import StageMemorySnapshot, plan_stage2_admission

    _adm_snap = StageMemorySnapshot(
        device_total_bytes=int(total_vram_gb * (1024**3)),
        driver_free_bytes=int(vram_gb * (1024**3)),
        loaded_self_bytes=0,
        loaded_other_bytes=0,
        host_available_bytes=int(max(0.0, host_avail_gib) * (1024**3)),
        is_unified_memory=(policy.paradigm == "uma_resident"),
        aimdo_active=_detect_comfy_aimdo_active(model_patcher),
    )
    _adm_plan = plan_stage2_admission(
        _adm_snap,
        dit_resident_bytes=int(float(unet_size_gib or 0.0) * (1024**3)),
        activation_reserve_bytes=int(2.0 * (1024**3)),
        is_quantized_dm=is_quantized_dm,
        orbit_streamer_owns_weights=False,
    )
    host_avail_bytes_opt = int(host_avail_gib * (1024**3)) if host_avail_gib > 0.0 else None
    mem_plan = plan_memory_budget_safe(
        fixed_bytes=fixed_bytes,
        block_bytes=block_bytes,
        vram_available_bytes=int(max(0.0, float(vram_gb)) * (1024**3)),
        host_available_bytes=host_avail_bytes_opt,
        activation_reserve_bytes=int(2.0 * (1024**3)),
        vram_cap_bytes=(int(float(total_vram_gb) * (1024**3)) if total_vram_gb > 0 else None),
        is_unified_memory=(policy.paradigm == "uma_resident"),
        requested_keep_gpu_blocks=(None if req_keep == "auto" else int(req_keep)),
    )
    ownership_decision = decide_comfy_ownership_safe(
        effective_ownership_req,
        is_quantized=is_quantized_dm,
        will_stream_by_budget=(resolved_keep < n_blocks),
        aimdo_active=_detect_comfy_aimdo_active(model_patcher),
        aimdo_verified=bool(_adm_plan.delegate_aimdo),
        has_blocks=(dm is not None and n_blocks > 0),
        policy_offload=bool(policy.offload),
        is_unified_memory=(policy.paradigm == "uma_resident"),
    )
    defer_aimdo = bool(ownership_decision.delegate_aimdo)
    will_stream = bool(ownership_decision.attach_streamer)
    active_keep_blocks = int(resolved_keep) if will_stream else int(n_blocks)
    exec_mem_plan = plan_memory_budget_safe(
        fixed_bytes=fixed_bytes,
        block_bytes=block_bytes,
        vram_available_bytes=int(max(0.0, float(vram_gb)) * (1024**3)),
        host_available_bytes=host_avail_bytes_opt,
        activation_reserve_bytes=int(2.0 * (1024**3)),
        vram_cap_bytes=(int(float(total_vram_gb) * (1024**3)) if total_vram_gb > 0 else None),
        is_unified_memory=(policy.paradigm == "uma_resident"),
        requested_keep_gpu_blocks=active_keep_blocks,
    )
    residency_owner = "orbit_streamer" if will_stream else ("comfy_aimdo" if defer_aimdo else "comfy_model_patcher")
    orbit_streamer_host_peak_mib = (
        round(float(exec_mem_plan.estimated_host_peak_bytes) / (1024.0**2), 2) if will_stream else 0.0
    )
    estimated_host_peak_mib: float | None = (
        orbit_streamer_host_peak_mib if will_stream else (0.0 if not policy.offload else None)
    )
    exec_opts["ownership_mode"] = ownership_decision.resolved_mode
    exec_opts["ownership_requested"] = ownership_decision.requested_mode
    if ownership_decision.reason == "auto_native_aimdo_verified":
        auto_decision_reason = "deferred_to_comfy_aimdo_standard_dense"
    elif ownership_decision.reason == "auto_streamed_budget":
        auto_decision_reason = "orbit_x2v_2slot_streamer"
    elif policy.paradigm == "uma_resident" and not will_stream:
        auto_decision_reason = "uma_resident"
    elif ownership_decision.requested_mode == "auto":
        auto_decision_reason = "resident_or_explicit_keep"
    else:
        auto_decision_reason = str(ownership_decision.reason)

    if will_stream:
        if _is_dynamic_patcher(model_patcher):
            # Auto policy is decided only after measuring the actual blocks.
            # This fresh patcher has no user patches. Reload without retaining
            # a second checkpoint via clone.parent on low-RAM machines.
            del dm_blocks, dm, model_patcher
            gc.collect()
            static = load_pruned_diffusion_model(
                unet_path, model_options=model_options, parallel_workers=int(parallel_workers), disable_dynamic=True,
            )
            if _is_dynamic_patcher(static):
                raise RuntimeError("ComfyUI did not provide an independent static model")
            model_patcher = static
            dm = static.model.diffusion_model
            if int(mlp_chunk_size) > 0:
                install_sequence_chunked_mlp(static, chunk_size=int(mlp_chunk_size))
        _attach_h3_block_streamer(
            model_patcher,
            dm,
            keep_gpu_blocks=resolved_keep,
            _exec_opts=exec_opts,
        )
        logging.info(
            f"{caller_name} enabled 2-slot FixedSlotBlockStreamer (keep_gpu_blocks={resolved_keep}/{n_blocks})"
        )
    else:
        _wrap_h3_nonstreamed_clone(model_patcher, exec_opts)
        if defer_aimdo:
            logging.info(
                "%s auto mode deferred unquantized dense block management to active comfy_aimdo dynamic VRAM.",
                caller_name,
            )

    model_patcher._orbit_auto_budget = {
        "auto_keep": bool(req_keep == "auto"),
        "vram_gb": float(vram_gb),
        "total_vram_gb": float(total_vram_gb),
        "unet_size_gib": unet_size_gib,
        "mlp_chunk_size": int(mlp_chunk_size),
        "paradigm": policy.paradigm,
        "offload": bool(policy.offload),
        "keep_gpu_blocks": int(resolved_keep),
        "ownership_requested": ownership_decision.requested_mode,
        "ownership_resolved": ownership_decision.resolved_mode,
        "ownership_reason": ownership_decision.reason,
        "residency_owner": residency_owner,
        "delegate_aimdo": bool(defer_aimdo),
        "estimated_vram_peak_mib": round(float(exec_mem_plan.estimated_vram_peak_bytes) / (1024.0**2), 2),
        "orbit_streamer_host_peak_mib": orbit_streamer_host_peak_mib,
        "estimated_host_peak_mib": estimated_host_peak_mib,
        "host_tight_evict_on_unload": bool(exec_mem_plan.host_tight_evict_on_unload),
        "allow_pinned_staging": bool(exec_mem_plan.allow_pinned_staging),
        "exec_opts": dict(exec_opts),
    }

    sage_applied = False
    attn_diag: dict[str, Any] = {
        "requested": str(sparse_attention or "none").strip().lower(),
        "backend": str(fast_attn_cfg.get("backend")) if fast_attn_cfg is not None else "native_sdpa",
        "hook_installed": False,
        "static_fallback": "none",
    }
    if fast_attn_cfg is not None:
        if will_apply_fast_attn:
            attn_handle = _install_fast_attn_from_cfg(model_patcher, fast_attn_cfg)
            model_patcher._orbit_sage_handle = attn_handle
            static_fb = str(getattr(attn_handle, "static_fallback", "none") or "none")
            hook_installed = static_fb == "none"
            attn_diag["hook_installed"] = hook_installed
            attn_diag["static_fallback"] = static_fb
            sage_applied = hook_installed and str(fast_attn_cfg.get("backend")) == "sage_fp8"
        else:
            from orbit_x2v.perf_telemetry import emit_perf_line

            attn_diag["static_fallback"] = f"family_policy:{detected_family}"
            emit_perf_line(
                "attention",
                fast_path=False,
                backend="native_sdpa",
                fallback=f"family_policy:{detected_family}",
                patched_blocks=0,
            )
            logging.info(
                "%s skipped MiniMax-H3 fast/sparse attention '%s' install for generic family '%s'.",
                caller_name,
                fast_attn_cfg.get("backend"),
                detected_family,
            )

    step_cache_mode = "disabled"
    dense_hook_active = False
    vace_cache_active = False
    if float(step_cache_thresh) > 0.0:
        from orbit_x2v.dense.step_cache import install_dense_step_cache

        sc_handle = install_dense_step_cache(model_patcher, thresh=float(step_cache_thresh))
        if hasattr(sc_handle, "auto_distilled_guard"):
            sc_handle.auto_distilled_guard = True
        model_patcher._orbit_step_cache = sc_handle
        dense_hook_active = callable(getattr(dm, "_run_blocks", None))
        step_cache_mode = "hook" if dense_hook_active else "adapter_helper"
        if dm is not None and (callable(getattr(dm, "forward_vace", None)) or bool(getattr(dm, "vace_blocks", None))):
            from orbit_x2v.adapters.wan22 import VaceHintStepCache

            if "storage_mode" in inspect.signature(VaceHintStepCache).parameters:
                vace_cache = VaceHintStepCache(
                    threshold=float(step_cache_thresh),
                    storage_mode="auto",
                )
            else:
                vace_cache = VaceHintStepCache(
                    threshold=float(step_cache_thresh),
                    cpu_offload=(float(vram_gb) < 32.0),
                )
            if vace_cache.wrap_vace_forward(dm):
                model_patcher._orbit_vace_step_cache = vace_cache
                vace_cache_active = True
                step_cache_mode = "hook+vace_hint_cache" if dense_hook_active else "vace_hint_cache"

    patcher_audit = getattr(model_patcher, "_orbit_load_audit", None)
    if patcher_audit is not None and hasattr(patcher_audit, "to_dict"):
        strict_audit_dict = patcher_audit.to_dict()
    elif strict_audit_dict is not None:
        strict_audit_dict = {**strict_audit_dict, "load_verified": bool(strict_audit_dict.get("load_verified", False))}

    compat_hints = _build_dit_compatibility_hints(
        family_id=detected_family,
        unet_name=unet_name,
        vram_gib=float(vram_gb),
        identity=detected_identity_dict,
        host_avail_gib=host_avail_gib,
        step_cache_requested=(float(step_cache_thresh) > 0.0),
        dense_hook_active=dense_hook_active,
        vace_cache_active=vace_cache_active,
        strict_audit=strict_audit_dict,
    )
    for hint_msg in compat_hints:
        logging.info("%s compatibility hint: %s", caller_name, hint_msg)

    diag_mod = _load_diagnostics_module()
    memory_diag = {
        "phase": "planned",
        "keep_gpu_blocks": int(active_keep_blocks),
        "will_stream": bool(will_stream),
        "ownership_requested": ownership_decision.requested_mode,
        "ownership_resolved": ownership_decision.resolved_mode,
        "ownership_reason": ownership_decision.reason,
        "residency_owner": residency_owner,
        "delegate_aimdo": bool(defer_aimdo),
        "estimated_vram_peak_mib": round(float(exec_mem_plan.estimated_vram_peak_bytes) / (1024.0**2), 2),
        "orbit_streamer_host_peak_mib": orbit_streamer_host_peak_mib,
        "estimated_host_peak_mib": estimated_host_peak_mib,
        "host_tight_evict_on_unload": bool(exec_mem_plan.host_tight_evict_on_unload),
        "allow_pinned_staging": bool(exec_mem_plan.allow_pinned_staging),
        "budget_recommendation": {
            "recommended_keep_gpu_blocks": int(mem_plan.recommended_keep_gpu_blocks),
            "reason": mem_plan.reason,
        },
    }
    info = diag_mod.build_model_info_v2(
        unet_name=unet_name,
        weight_dtype=weight_dtype,
        family_id=detected_family,
        family_confidence=detected_confidence,
        paradigm=policy.paradigm,
        num_blocks=n_blocks,
        keep_gpu_blocks=resolved_keep,
        will_stream=will_stream,
        auto_decision_reason=auto_decision_reason,
        mlp_chunk_size=int(mlp_chunk_size),
        sage_fp8_applied=sage_applied,
        step_cache_thresh=float(step_cache_thresh),
        step_cache_mode=step_cache_mode,
        dense_hook_active=dense_hook_active,
        vace_cache_active=vace_cache_active,
        compat_hints=compat_hints,
        strict_audit=strict_audit_dict,
        identity=detected_identity_dict,
        structure=detected_structure_dict,
        quantization=detected_quant_dict,
        memory=memory_diag,
        attention=attn_diag,
    )
    return model_patcher, info


def _load_diagnostics_module() -> Any:
    try:
        from . import diagnostics as diag_mod  # type: ignore

        return diag_mod
    except ImportError:
        try:
            import diagnostics as diag_mod  # type: ignore

            return diag_mod
        except ImportError:
            import importlib.util

            diag_path = Path(__file__).resolve().parent / "diagnostics.py"
            mod_name = "_orbitx2v_diagnostics_local"
            if mod_name in sys.modules:
                return sys.modules[mod_name]
            spec = importlib.util.spec_from_file_location(mod_name, str(diag_path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load diagnostics module from {diag_path}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = mod
            spec.loader.exec_module(mod)
            return mod


def _build_dit_compatibility_hints(
    family_id: str,
    unet_name: str,
    vram_gib: float,
    *,
    identity: dict[str, Any] | None = None,
    host_avail_gib: float | None = None,
    step_cache_requested: bool = False,
    dense_hook_active: bool = False,
    vace_cache_active: bool = False,
    strict_audit: dict[str, Any] | None = None,
) -> list[str]:
    """Return practical ComfyUI workflow compatibility hints for the detected DiT family & VRAM."""
    diag_mod = _load_diagnostics_module()
    return diag_mod.build_dit_compatibility_hints(
        family_id=family_id,
        unet_name=unet_name,
        vram_gib=vram_gib,
        identity=identity,
        host_avail_gib=host_avail_gib,
        step_cache_requested=step_cache_requested,
        dense_hook_active=dense_hook_active,
        vace_cache_active=vace_cache_active,
        strict_audit=strict_audit,
    )


def _dit_loader_input_types(default_example: str) -> dict[str, Any]:
    try:
        import folder_paths  # type: ignore

        files = folder_paths.get_filename_list("diffusion_models") or [default_example]
    except Exception:
        files = [default_example]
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
            "ownership_mode": (
                ["auto", "native", "streamed"],
                {
                    "default": "auto",
                    "tooltip": "auto = OrbitX2V decides safely (native aimdo for verified unquantized/FP8, 2-slot streamer for quantized/tight-VRAM); native = delegate residency to ComfyUI ModelPatcher; streamed = force OrbitX2V 2-slot FixedSlotBlockStreamer.",
                },
            ),
            "sparse_attention": (
                list(_SPARSE_ATTENTION_MODES),
                {
                    "default": "none",
                    "tooltip": "Optional experimental v0.9 sparse attention backend (overrides sage_fp8_attention when not 'none'; keeps blocks 0-1 dense). Requires PyTorch cu130+ with comfy_kitchen CUDA backend.",
                },
            ),
        },
    }


class OrbitX2VLoadH3UNET:
    """Load heterogeneous pruned/mixed-precision SVDQuant MiniMini-H3 / MiniMax-H3 UNET."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_unet"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return _dit_loader_input_types("minimini-h3-fl2va-svdq-v1.1.safetensors")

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
        ownership_mode: str = "auto",
        sparse_attention: str = "none",
    ):
        model_patcher, _ = _load_dit_model_common(
            unet_name=unet_name,
            weight_dtype=weight_dtype,
            parallel_workers=parallel_workers,
            mlp_chunk_size=mlp_chunk_size,
            runtime_paradigm=runtime_paradigm,
            keep_gpu_blocks=keep_gpu_blocks,
            sage_fp8_attention=sage_fp8_attention,
            step_cache_thresh=step_cache_thresh,
            ownership_mode=(None if str(ownership_mode).strip().lower() == "auto" else ownership_mode),
            sparse_attention=sparse_attention,
            expect_h3=True,
            caller_name="OrbitX2VLoadH3UNET",
        )
        return (model_patcher,)


class OrbitX2VLoadDiT:
    """Universal family-aware DiT loader for MiniMax-H3, Wan2.2, HunyuanVideo, and LTX-2."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "model_info_json")
    FUNCTION = "load_dit"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return _dit_loader_input_types("minimini-h3-fl2va-svdq-v1.1.safetensors")

    def load_dit(
        self,
        unet_name: str,
        weight_dtype: str = "default",
        parallel_workers: int = 8,
        mlp_chunk_size: int = 0,
        runtime_paradigm: str = "auto",
        keep_gpu_blocks: int = -1,
        sage_fp8_attention: bool = False,
        step_cache_thresh: float = 0.0,
        ownership_mode: str = "auto",
        sparse_attention: str = "none",
    ):
        model_patcher, info = _load_dit_model_common(
            unet_name=unet_name,
            weight_dtype=weight_dtype,
            parallel_workers=parallel_workers,
            mlp_chunk_size=mlp_chunk_size,
            runtime_paradigm=runtime_paradigm,
            keep_gpu_blocks=keep_gpu_blocks,
            sage_fp8_attention=sage_fp8_attention,
            step_cache_thresh=step_cache_thresh,
            ownership_mode=(None if str(ownership_mode).strip().lower() == "auto" else ownership_mode),
            sparse_attention=sparse_attention,
            expect_h3=False,
            caller_name="OrbitX2VLoadDiT",
        )
        return (model_patcher, json.dumps(info, indent=2, ensure_ascii=False))


def _lora_input_files() -> list[str]:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_filename_list("loras") or ["minimax_h3_turbo_lora.safetensors"]
    except Exception:
        return ["minimax_h3_turbo_lora.safetensors"]


def _is_clip_only_lora_key(key: str) -> bool:
    return key.startswith(("lora_te", "text_encoders.", "cond_stage_model.", "clip_l.", "clip_g.", "t5xxl."))


def _apply_orbit_runtime_lora_to_model(
    model: Any,
    lora_path: str,
    lora_sd: dict[str, torch.Tensor],
    *,
    strength_model: float,
    clear_existing: bool,
) -> tuple[Any, Any | None, int, tuple[tuple[str, float], ...], bool]:
    if _is_dynamic_patcher(model):
        # Explicit runtime LoRA needs stable leaf identities across VBAR faults.
        mp_out = model.clone(disable_dynamic=True)
        if mp_out.model is model.model or _is_dynamic_patcher(mp_out):
            raise RuntimeError("Runtime LoRA requires an independent static patcher")
    else:
        mp_out = model.clone() if hasattr(model, "clone") else model
    prev_stack = () if bool(clear_existing) else tuple(getattr(model, "_orbit_svdquant_loras", ()) or ())
    new_stack = prev_stack if float(strength_model) == 0.0 else (prev_stack + ((lora_path, float(strength_model)),))
    mp_out._orbit_svdquant_loras = new_stack
    if hasattr(mp_out, "patches_uuid"):
        mp_out.patches_uuid = uuid.uuid4()

    dm = getattr(getattr(mp_out, "model", None), "diffusion_model", None)
    if dm is None and hasattr(mp_out, "diffusion_model"):
        dm = mp_out.diffusion_model

    with _model_lock(dm):
        state = _get_canonical_dm_state(dm)
        streamer = state.get("streamer") if isinstance(state, dict) else None
        cleared, report = _sync_svdquant_loras_to_dm(
            mp_out, dm, streamer=streamer, preloaded_loras={lora_path: lora_sd}, force=False,
        )
    return mp_out, report, cleared, new_stack, bool(streamer is not None)


def _format_lora_report_payload(
    *,
    report: Any | None,
    lora_name: str,
    strength_model: float,
    cleared: int,
    active_lora_count: int,
    refreshed_streamer: bool,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if report is not None:
        rep_dict = asdict(report)
        consumed_keys = rep_dict.pop("consumed_sd_keys", [])
        rep_dict["consumed_sd_key_count"] = len(consumed_keys)
    else:
        rep_dict = {
            "matched_keys": 0,
            "svdquant_wrapped_hits": 0,
            "standard_module_hits": 0,
            "total_lora_modules": active_lora_count,
            "unmatched_keys": [],
            "wrapped_modules_newly_adapted": 0,
            "adapter_formats": {},
            "dora_keys": [],
            "consumed_sd_key_count": 0,
        }
    payload = {
        **rep_dict,
        "lora_name": lora_name,
        "strength_model": float(strength_model),
        "cleared_adapters": cleared,
        "active_lora_count": active_lora_count,
        "refreshed_streamer": bool(refreshed_streamer),
    }
    if extra:
        payload.update(extra)
    return payload


class OrbitX2VApplySVDQuantLoRA:
    """Attach runtime LoRA/LoCon/LoHa/LoKr/DoRA adapters without eager W4A8/NVFP4/INT8 requantization on CPU."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "lora_report_json")
    FUNCTION = "apply_lora"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (_lora_input_files(),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
            },
            "optional": {
                "clear_existing": ("BOOLEAN", {"default": False}),
            },
        }

    def apply_lora(
        self,
        model: Any,
        lora_name: str,
        strength_model: float = 1.0,
        clear_existing: bool = False,
    ):
        import folder_paths  # type: ignore

        try:
            from orbit_x2v.dense.loader import SVDQuantLoRAReport, apply_lora_to_svdquant_model  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'orbit-x2v>=0.5.4.1' dense LoRA runtime / 缺少 orbit-x2v>=0.5.4.1 LoRA 运行时。"
            ) from exc

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_sd = _load_lora_state_dict(lora_path)
        mp_out, report, cleared, new_stack, refreshed_streamer = _apply_orbit_runtime_lora_to_model(
            model,
            lora_path,
            lora_sd,
            strength_model=float(strength_model),
            clear_existing=bool(clear_existing),
        )
        payload = _format_lora_report_payload(
            report=report,
            lora_name=lora_name,
            strength_model=float(strength_model),
            cleared=cleared,
            active_lora_count=len(new_stack),
            refreshed_streamer=refreshed_streamer,
        )
        return (mp_out, json.dumps(payload, indent=2, ensure_ascii=False))


class OrbitX2VLoRALoader:
    """Universal LoRA/LoCon/LoHa/LoKr/DoRA loader for quantized/streamed DiTs, optional CLIP, and ComfyUI fallback."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("MODEL", "CLIP", "STRING")
    RETURN_NAMES = ("model", "clip", "lora_report_json")
    FUNCTION = "load_lora"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (_lora_input_files(),),
                "strength_model": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
            },
            "optional": {
                "clip": ("CLIP",),
                "strength_clip": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.05}),
                "mode": (
                    ["hybrid_bypass_and_comfy", "auto_runtime_bypass", "comfy_native_patch"],
                    {"default": "hybrid_bypass_and_comfy"},
                ),
                "clear_existing": ("BOOLEAN", {"default": False}),
            },
        }

    def load_lora(
        self,
        model: Any,
        lora_name: str,
        strength_model: float = 1.0,
        clip: Any = None,
        strength_clip: float = 1.0,
        mode: str = "hybrid_bypass_and_comfy",
        clear_existing: bool = False,
    ):
        import folder_paths  # type: ignore

        try:
            from orbit_x2v.dense.loader import apply_lora_to_svdquant_model  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'orbit-x2v>=0.5.4.1' dense LoRA runtime / 缺少 orbit-x2v>=0.5.4.1 LoRA 运行时。"
            ) from exc

        lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
        lora_sd = _load_lora_state_dict(lora_path)
        clip_out = clip
        s_model = float(strength_model)
        s_clip = float(strength_clip)

        if mode == "comfy_native_patch":
            try:
                import comfy.sd  # type: ignore
            except ImportError as exc:
                raise RuntimeError("ComfyUI `comfy.sd` is required for `comfy_native_patch` mode.") from exc
            mp_in = model.clone() if hasattr(model, "clone") else model
            cleared = 0
            if clear_existing:
                mp_in._orbit_svdquant_loras = ()
                dm = getattr(getattr(mp_in, "model", None), "diffusion_model", None)
                state = _get_canonical_dm_state(dm)
                streamer = state.get("streamer") if isinstance(state, dict) else getattr(dm, "_orbit_block_streamer", None)
                cleared, _ = _sync_svdquant_loras_to_dm(mp_in, dm, streamer=streamer)
            preserved_stack = () if clear_existing else tuple(getattr(model, "_orbit_svdquant_loras", ()) or ())
            mp_out, clip_patched = comfy.sd.load_lora_for_models(
                mp_in,
                clip,
                lora_sd,
                s_model,
                s_clip if clip is not None else 0.0,
            )
            if mp_out is not None and preserved_stack:
                mp_out._orbit_svdquant_loras = preserved_stack
            if clip is not None and clip_patched is not None:
                clip_out = clip_patched
            payload = _format_lora_report_payload(
                report=None,
                lora_name=lora_name,
                strength_model=s_model,
                cleared=cleared,
                active_lora_count=len(preserved_stack),
                refreshed_streamer=False,
                extra={
                    "mode": mode,
                    "strength_clip": s_clip if clip is not None else 0.0,
                    "clip_patched": bool(clip is not None and s_clip != 0.0),
                    "comfy_fallback_key_count": len(lora_sd) if s_model != 0.0 else 0,
                },
            )
            return (mp_out, clip_out, json.dumps(payload, indent=2, ensure_ascii=False))

        mp_out, report, cleared, new_stack, refreshed_streamer = _apply_orbit_runtime_lora_to_model(
            model,
            lora_path,
            lora_sd,
            strength_model=s_model,
            clear_existing=bool(clear_existing),
        )

        comfy_fallback_key_count = 0
        comfy_fallback_skipped = False
        if mode == "hybrid_bypass_and_comfy" and s_model != 0.0:
            consumed = set(getattr(report, "consumed_sd_keys", ()) or ())
            remaining_unet_sd = {
                k: v for k, v in lora_sd.items() if k not in consumed and not _is_clip_only_lora_key(str(k))
            }
            if remaining_unet_sd:
                try:
                    import comfy.sd  # type: ignore

                    mp_hybrid, _ = comfy.sd.load_lora_for_models(
                        mp_out,
                        None,
                        remaining_unet_sd,
                        s_model,
                        0.0,
                    )
                    if mp_hybrid is not None:
                        mp_hybrid._orbit_svdquant_loras = new_stack
                        mp_out = mp_hybrid
                    comfy_fallback_key_count = len(remaining_unet_sd)
                except ImportError:
                    comfy_fallback_skipped = True
                    logging.warning(
                        "OrbitX2VLoRALoader hybrid fallback skipped %d unmatched non-runtime keys (comfy.sd unavailable).",
                        len(remaining_unet_sd),
                    )

        clip_patched_flag = False
        if clip is not None and s_clip != 0.0:
            try:
                import comfy.sd  # type: ignore
            except ImportError as exc:
                raise RuntimeError("ComfyUI `comfy.sd` is required to patch connected `CLIP` LoRA weights.") from exc
            _, clip_patched = comfy.sd.load_lora_for_models(None, clip, lora_sd, 0.0, s_clip)
            if clip_patched is not None:
                clip_out = clip_patched
            clip_patched_flag = True

        payload = _format_lora_report_payload(
            report=report,
            lora_name=lora_name,
            strength_model=s_model,
            cleared=cleared,
            active_lora_count=len(new_stack),
            refreshed_streamer=refreshed_streamer,
            extra={
                "mode": mode,
                "strength_clip": s_clip if clip is not None else 0.0,
                "clip_patched": clip_patched_flag,
                "comfy_fallback_key_count": comfy_fallback_key_count,
                "comfy_fallback_skipped": comfy_fallback_skipped,
            },
        )
        return (mp_out, clip_out, json.dumps(payload, indent=2, ensure_ascii=False))


def _resolve_cuda_device(device: Any = None) -> Any:
    if not torch.cuda.is_available():
        return None
    if device is None:
        return torch.device("cuda", torch.cuda.current_device())
    if isinstance(device, int):
        norm = torch.device("cuda", device)
    elif isinstance(device, torch.device):
        norm = device
    else:
        try:
            norm = torch.device(device)
        except (RuntimeError, TypeError, ValueError):
            return None
    return norm if norm.type == "cuda" else None


def _get_qparam_convrot_groupsize(q_params: Any) -> int | None:
    if isinstance(q_params, dict):
        gs = q_params.get("convrot_groupsize")
    else:
        gs = getattr(q_params, "convrot_groupsize", None)
    return int(gs) if gs is not None else None


def _probe_non_256_convrot(dm: Any) -> bool:
    if dm is None:
        return False
    iters = []
    for attr in ("parameters", "buffers"):
        fn = getattr(dm, attr, None)
        if callable(fn):
            try:
                iters.extend(fn())
            except Exception:
                continue
    for item in iters:
        for obj in (item, getattr(item, "data", None)):
            if obj is None:
                continue
            try:
                q_params = getattr(obj, "_params", None)
                if q_params is None:
                    continue
                gs = _get_qparam_convrot_groupsize(q_params)
                if gs is not None and gs > 0 and gs != 256:
                    return True
            except Exception:
                continue
    return False


def _detect_dm_quant_ops(dm: Any) -> tuple[str, ...]:
    """Identify which comfy_kitchen linear ops (`w4a8_int8_linear`, `scaled_mm_svdquant_w4a4`) `dm` uses."""
    if dm is None:
        return ("w4a8_int8_linear", "scaled_mm_svdquant_w4a4")
    has_w4a8 = False
    has_w4a4 = False
    try:
        mods = dm.modules() if callable(getattr(dm, "modules", None)) else ()
        for mod in mods:
            try:
                m_name = type(mod).__name__.upper()
                if "W4A8" in m_name:
                    has_w4a8 = True
                if "W4A4" in m_name:
                    has_w4a4 = True
                w = getattr(mod, "weight", None)
                if w is not None:
                    l_cls = getattr(w, "_layout_cls", None) or getattr(w, "layout_type", None)
                    l_name = str(getattr(l_cls, "__name__", l_cls) or "").upper()
                    if any(tok in l_name for tok in ("W4A8", "INT8", "CONVROT")):
                        has_w4a8 = True
                    if "W4A4" in l_name:
                        has_w4a4 = True
                    q_params = getattr(w, "_params", None)
                    if q_params is not None and _get_qparam_convrot_groupsize(q_params) is not None:
                        has_w4a8 = True
            except Exception:
                continue
    except Exception:
        pass
    for attr in ("parameters", "buffers"):
        fn = getattr(dm, attr, None)
        if not callable(fn):
            continue
        try:
            for item in fn():
                for obj in (item, getattr(item, "data", None)):
                    if obj is None:
                        continue
                    try:
                        l_cls = getattr(obj, "_layout_cls", None) or getattr(obj, "layout_type", None)
                        l_name = str(getattr(l_cls, "__name__", l_cls) or "").upper()
                        if any(tok in l_name for tok in ("W4A8", "INT8", "CONVROT")):
                            has_w4a8 = True
                        if "W4A4" in l_name:
                            has_w4a4 = True
                        q_params = getattr(obj, "_params", None)
                        if q_params is not None and _get_qparam_convrot_groupsize(q_params) is not None:
                            has_w4a8 = True
                    except Exception:
                        continue
        except Exception:
            continue
    if has_w4a8 and not has_w4a4:
        return ("w4a8_int8_linear",)
    if has_w4a4 and not has_w4a8:
        return ("scaled_mm_svdquant_w4a4",)
    return ("w4a8_int8_linear", "scaled_mm_svdquant_w4a4")


def _probe_quant_backend_overhead_gib(device: Any = None, dm: Any = None) -> tuple[float, dict[str, Any]]:
    """Query live comfy_kitchen backend capabilities + CUDA state to estimate quantized fallback overhead."""
    cuda_ver = getattr(getattr(torch, "version", None), "cuda", None)
    cuda_major: int | None = None
    if cuda_ver:
        try:
            cuda_major = int(str(cuda_ver).split(".", 1)[0])
        except Exception:
            cuda_major = None

    cuda_dev = _resolve_cuda_device(device)
    if cuda_dev is None:
        return 0.0, {
            "skipped_reason": "non_cuda_device",
            "cuda_runtime": str(cuda_ver) if cuda_ver else None,
            "cuda_major": cuda_major,
            "eager_fallback_detected": False,
            "overhead_gib": 0.0,
        }

    if dm is not None and not _model_has_quantized_or_svdquant_layers(dm):
        return 0.0, {
            "skipped_reason": "unquantized_model",
            "cuda_runtime": str(cuda_ver) if cuda_ver else None,
            "cuda_major": cuda_major,
            "eager_fallback_detected": False,
            "overhead_gib": 0.0,
        }

    cc: tuple[int, int] | None = None
    try:
        raw_cc = torch.cuda.get_device_capability(cuda_dev)
        cc = (int(raw_cc[0]), int(raw_cc[1]))
    except Exception:
        cc = None

    relevant_ops = _detect_dm_quant_ops(dm)
    check_w4a8 = "w4a8_int8_linear" in relevant_ops

    ck_installed = False
    ck_import_error: str | None = None
    cuda_backend_avail: bool | None = None
    cuda_backend_disabled: bool | None = None
    w4a8_backend: str | None = None
    svdquant_w4a4_backend: str | None = None
    cuda_ext_available: bool | None = None
    w4a8_chunked: bool | None = None
    cublaslt_available: bool | None = None
    cc_below_min = False
    op_eager_fallback = False

    try:
        import comfy_kitchen as ck  # type: ignore

        ck_installed = True
        try:
            b_map = ck.list_backends()
            if isinstance(b_map, dict) and isinstance(b_map.get("cuda"), dict):
                cuda_backend_avail = bool(b_map["cuda"].get("available"))
                cuda_backend_disabled = bool(b_map["cuda"].get("disabled"))
        except Exception:
            pass

        reg = getattr(ck, "registry", None)
        if reg is not None:
            for op_name in relevant_ops:
                try:
                    raw_cap = reg.get_capable_backend(op_name)
                    capable = str(raw_cap).strip().lower() if raw_cap is not None else "none"
                except Exception:
                    capable = "eager"
                if op_name == "w4a8_int8_linear":
                    w4a8_backend = capable
                else:
                    svdquant_w4a4_backend = capable
                if capable not in ("cuda", "triton"):
                    op_eager_fallback = True
                if cc is not None:
                    try:
                        cons = reg.get_constraints("cuda", op_name)
                        min_cc = getattr(cons, "min_compute_capability", None)
                        if min_cc is not None and len(min_cc) >= 2:
                            if tuple(cc) < (int(min_cc[0]), int(min_cc[1])):
                                cc_below_min = True
                    except Exception:
                        pass

        ck_backends = getattr(ck, "backends", None)
        ck_cuda = getattr(ck_backends, "cuda", None) if ck_backends is not None else None
        if ck_cuda is None:
            try:
                ck_cuda = importlib.import_module("comfy_kitchen.backends.cuda")
            except Exception:
                ck_cuda = None
        if ck_cuda is not None:
            if hasattr(ck_cuda, "_EXT_AVAILABLE"):
                cuda_ext_available = bool(getattr(ck_cuda, "_EXT_AVAILABLE"))
            if hasattr(ck_cuda, "_W4A8_CHUNKED"):
                w4a8_chunked = bool(getattr(ck_cuda, "_W4A8_CHUNKED"))
            if hasattr(ck_cuda, "_CUBLASLT_AVAILABLE"):
                cublaslt_available = bool(getattr(ck_cuda, "_CUBLASLT_AVAILABLE"))
    except ImportError:
        ck_installed = False
    except (OSError, RuntimeError) as exc:
        ck_installed = True
        cuda_ext_available = False
        ck_import_error = str(exc)

    non_256_convrot = _probe_non_256_convrot(dm) if check_w4a8 else False
    eager_fallback_detected = bool(
        op_eager_fallback
        or cuda_ext_available is False
        or (check_w4a8 and w4a8_chunked is False)
        or cuda_backend_avail is False
        or cuda_backend_disabled is True
        or cc_below_min
        or non_256_convrot
        or (check_w4a8 and cc is not None and tuple(cc) < (8, 0) and cublaslt_available is False)
    )

    if eager_fallback_detected:
        overhead_gib = 1.0
    elif cuda_major is not None and cuda_major < 13:
        overhead_gib = 0.8
    else:
        overhead_gib = 0.0

    probe_info = {
        "comfy_kitchen_installed": ck_installed,
        "comfy_kitchen_error": ck_import_error,
        "probed_ops": list(relevant_ops),
        "cuda_runtime": str(cuda_ver) if cuda_ver else None,
        "cuda_major": cuda_major,
        "compute_capability": list(cc) if cc is not None else None,
        "cuda_backend_available": cuda_backend_avail,
        "cuda_backend_disabled": cuda_backend_disabled,
        "w4a8_backend": w4a8_backend,
        "svdquant_w4a4_backend": svdquant_w4a4_backend,
        "cuda_ext_available": cuda_ext_available,
        "w4a8_chunked": w4a8_chunked,
        "cublaslt_available": cublaslt_available,
        "cc_below_min": cc_below_min,
        "non_256_convrot": non_256_convrot,
        "eager_fallback_detected": eager_fallback_detected,
        "overhead_gib": overhead_gib,
    }
    return overhead_gib, probe_info


def _eager_w4a8_fallback_overhead_gib(device: Any = None, dm: Any = None) -> float:
    """Compatibility wrapper returning live backend-probed quantized fallback headroom (GiB)."""
    overhead_gib, _ = _probe_quant_backend_overhead_gib(device=device, dm=dm)
    return overhead_gib


def _cuda_live_vram_checkpoint(device: Any = None, *, base_context_gib: float = 0.8) -> dict[str, Any]:
    """Query live CUDA free/total VRAM to detect external GPU memory pressure safely."""
    dev = _resolve_cuda_device(device)
    if dev is None:
        return {"checked": False, "external_pressure_gib": 0.0}
    try:
        free_b, total_b = torch.cuda.mem_get_info(dev)
        reserved_b = torch.cuda.memory_reserved(dev)
        total_gib = float(total_b) / (1024.0**3)
        free_gib = float(free_b) / (1024.0**3)
        reserved_gib = float(reserved_b) / (1024.0**3)
        external_occupied_gib = max(0.0, float(int(total_b) - int(free_b) - int(reserved_b)) / (1024.0**3))
        external_pressure_gib = max(0.0, external_occupied_gib - float(base_context_gib))
        return {
            "checked": True,
            "device": str(dev),
            "total_gib": round(total_gib, 3),
            "free_gib": round(free_gib, 3),
            "torch_reserved_gib": round(reserved_gib, 3),
            "external_occupied_gib": round(external_occupied_gib, 3),
            "external_pressure_gib": round(external_pressure_gib, 3),
        }
    except Exception as exc:
        return {"checked": False, "external_pressure_gib": 0.0, "error": str(exc)}


def _rebalance_model_for_extra_vram(
    model_patcher: Any,
    extra_vram_gib: float,
    *,
    headroom_gib: float = 0.4,
    patch_vram_gib: float = 0.0,
    use_cuda_checkpoint: bool = True,
    cuda_checkpoint: dict[str, Any] | None = None,
) -> int | None:
    """Recompute auto `keep_gpu_blocks` and re-attach streamer when a heavy adapter/head (e.g. DWD) is mounted."""
    budget = getattr(model_patcher, "_orbit_auto_budget", None)
    if not isinstance(budget, dict) or not budget.get("auto_keep") or not budget.get("offload"):
        return None
    if budget.get("paradigm") == "uma_resident":
        return None

    if cuda_checkpoint is not None:
        ckpt = cuda_checkpoint
    elif bool(use_cuda_checkpoint):
        ckpt = _cuda_live_vram_checkpoint(getattr(model_patcher, "load_device", None))
    else:
        ckpt = {"checked": False, "external_pressure_gib": 0.0}

    ext_pressure = float(ckpt.get("external_pressure_gib", 0.0) or 0.0)
    base_vram_gb = float(budget["vram_gb"])
    if ckpt.get("checked") and float(ckpt.get("total_gib", 0.0) or 0.0) > 0.0:
        live_cap_gb = max(2.0, float(ckpt["total_gib"]) - ext_pressure)
        eff_base_vram_gb = min(base_vram_gb, live_cap_gb)
    else:
        eff_base_vram_gb = base_vram_gb

    if float(extra_vram_gib) <= 0.0 and float(patch_vram_gib) <= 0.0 and eff_base_vram_gb >= base_vram_gb:
        return None

    dm = getattr(getattr(model_patcher, "model", None), "diffusion_model", None)
    if dm is None:
        return None

    from orbit_x2v.dense.runner import resolve_keep_gpu_blocks
    from orbit_x2v.dense.streaming import find_block_containers, measure_model_block_bytes

    _, dm_blocks = find_block_containers(dm)
    n_blocks = len(dm_blocks)
    if n_blocks <= 0:
        return None

    adj_vram_gb = max(
        2.0,
        eff_base_vram_gb - float(extra_vram_gib) - float(headroom_gib),
    )
    fixed_bytes, block_bytes = measure_model_block_bytes(dm)
    if float(patch_vram_gib) > 0.0:
        patch_b = int(round(float(patch_vram_gib) * (1024.0**3)))
        fixed_bytes = int(fixed_bytes) + int(round(0.15 * patch_b))
        if sum(block_bytes) > 0:
            per_blk = int(round((0.85 * patch_b) / n_blocks))
            block_bytes = [int(b) + per_blk for b in block_bytes]

    base_unet_gib = budget.get("unet_size_gib")
    eff_unet_size_gib = (
        float(base_unet_gib) + max(0.0, float(patch_vram_gib))
        if base_unet_gib is not None
        else None
    )
    new_keep = int(
        resolve_keep_gpu_blocks(
            adj_vram_gb,
            n_blocks,
            "auto",
            runtime_paradigm=budget.get("paradigm"),
            unet_size_gib=eff_unet_size_gib,
            chunked_mlp=(int(budget.get("mlp_chunk_size", 0)) > 0),
            block_bytes=(block_bytes if sum(block_bytes) > 0 else None),
            fixed_bytes=fixed_bytes,
        )
    )
    cur_keep = int(budget.get("keep_gpu_blocks", n_blocks))
    if new_keep >= cur_keep or new_keep >= n_blocks:
        return None

    with _model_lock(dm):
        existing_state = _get_canonical_dm_state(dm)
        if existing_state is not None:
            if not _release_streamer_state(existing_state):
                raise RuntimeError("Failed to offload before changing the block budget")
            existing_state.update(keep_gpu_blocks=new_keep, loaded_owner_refs=[], active_owner_ref=None,
                                  streamed_vram_bytes=_compute_streamed_vram_bytes(
                                      dm, new_keep, existing_state["full_model_size"]))
            for ref in existing_state["owner_refs"]:
                sibling = ref()
                meta = getattr(sibling, "_orbit_auto_budget", None)
                if isinstance(meta, dict):
                    meta["keep_gpu_blocks"] = new_keep
        elif _is_dynamic_patcher(model_patcher):
            # A live DynamicVRAM model cannot be converted in place.
            return None
        else:
            _restore_orbit_raw_methods(model_patcher)
            _attach_h3_block_streamer(model_patcher, dm, keep_gpu_blocks=new_keep,
                                      _exec_opts=dict(budget.get("exec_opts") or {}))
    budget["keep_gpu_blocks"] = new_keep
    logging.info(
        "OrbitX2VApplyPiH3Adapter eff_base=%.2f GiB (ext_pressure=%.2f GiB), "
        "deducted extra=%.2f GiB + patch=%.2f GiB + headroom=%.2f GiB (keep_gpu_blocks %d -> %d/%d).",
        eff_base_vram_gb,
        ext_pressure,
        float(extra_vram_gib),
        float(patch_vram_gib),
        float(headroom_gib),
        cur_keep,
        new_keep,
        n_blocks,
    )
    return new_keep


def _is_placeholder_asset_path(raw: str | None) -> bool:
    s = str(raw or "").strip()
    if not s:
        return True
    low = s.lower()
    return low == "none" or low.startswith("/path/to/") or low.startswith("<path/to/")


def _collect_comfy_search_roots(*folder_keys: str, extra_subdirs: tuple[str, ...] = ()) -> list[Path]:
    roots: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        key = str(p)
        if key not in seen and p.is_dir():
            seen.add(key)
            roots.append(p)

    try:
        import folder_paths  # type: ignore

        for fk in folder_keys:
            try:
                for raw in folder_paths.get_folder_paths(fk) or ():
                    p = Path(raw).expanduser()
                    _add(p)
                    for sub in extra_subdirs:
                        _add(p.parent / sub)
                        _add(p / sub)
            except Exception:
                continue
    except Exception:
        pass
    return roots


def _resolve_pi_h3_adapter_path(
    adapter_name: str,
    adapter_path_override: str,
    *,
    enable_dwd: bool = True,
) -> Path:
    """Resolve pi-H3 adapter path via override, ComfyUI loras registry, or recursive auto-discovery."""
    override = "" if _is_placeholder_asset_path(adapter_path_override) else str(adapter_path_override).strip()
    if override:
        p = Path(override).expanduser().resolve()
        if p.is_dir():
            cand = p / "diffusion_pytorch_model.safetensors"
            if cand.is_file():
                return cand
        if p.is_file():
            return p
        raise FileNotFoundError(
            f"pi-H3 adapter not found at `adapter_path_override={override}`.\n"
            "未在指定的 `adapter_path_override` 找到 pi-H3 权重。"
            "Please download `pi_h3_1_5_4step_dwd_adapter` / `pi_h3_1_5_4step_adapter` from "
            "`https://huggingface.co/Lakonik/pi-H3` (or `https://hf-mirror.com/Lakonik/pi-H3`) "
            "into `ComfyUI/models/loras/`."
        )

    aname = "" if _is_placeholder_asset_path(adapter_name) else str(adapter_name).strip()
    if aname:
        try:
            import folder_paths  # type: ignore

            hit = folder_paths.get_full_path("loras", aname)
            if hit and os.path.isfile(hit):
                return Path(hit).resolve()
        except Exception:
            pass

    roots = _collect_comfy_search_roots("loras", "diffusion_models", extra_subdirs=("pi_h3",))
    candidates: list[tuple[int, Path]] = []
    for root in roots:
        for base, dirs, files in os.walk(root):
            depth = len(Path(base).relative_to(root).parts)
            if depth > 2:
                dirs[:] = []
                continue
            for fn in files:
                if not fn.endswith(".safetensors"):
                    continue
                fp = Path(base) / fn
                low = str(fp).lower()
                if "pi_h3" not in low:
                    continue
                is_dwd_file = "dwd" in low
                if enable_dwd and is_dwd_file:
                    score = 0 if fn == "diffusion_pytorch_model.safetensors" else 1
                elif not enable_dwd and not is_dwd_file:
                    score = 2
                else:
                    score = 5
                candidates.append((score, fp.resolve()))

    if candidates:
        candidates.sort(key=lambda item: (item[0], str(item[1])))
        return candidates[0][1]

    raise FileNotFoundError(
        f"Could not find pi-H3 adapter (`adapter_name={adapter_name or 'none'}`).\n"
        "未找到 pi-H3 适配器权重（`ComfyUI/models/loras/` 中缺失，且自动扫描未发现 `pi_h3*` 权重）。\n"
        "Download from `https://huggingface.co/Lakonik/pi-H3` (CN mirror: `https://hf-mirror.com/Lakonik/pi-H3`) "
        "and place inside `ComfyUI/models/loras/` (e.g. `pi_h3_1_5_4step_dwd_adapter/diffusion_pytorch_model.safetensors`)."
    )


def _resolve_lightweight_encoder_assets(
    donor_model_path: str,
    projection_path: str,
) -> tuple[str, str, bool]:
    """Resolve Qwen3-VL-8B donor directory & ClipProj checkpoint via explicit path or ComfyUI text_encoders scan."""
    raw_donor = str(donor_model_path or "").strip()
    raw_proj = str(projection_path or "").strip()
    donor_explicit = not _is_placeholder_asset_path(raw_donor)
    proj_explicit = not _is_placeholder_asset_path(raw_proj)
    auto_used = False

    resolved_donor = str(Path(raw_donor).expanduser()) if donor_explicit else ""
    resolved_proj = str(Path(raw_proj).expanduser()) if proj_explicit else ""

    if not donor_explicit or not proj_explicit:
        roots = _collect_comfy_search_roots("text_encoders", extra_subdirs=("clip_proj", "plato_keys"))
        donor_cands: list[tuple[int, str]] = []
        proj_cands: list[tuple[int, str]] = []
        for root in roots:
            for base, dirs, files in os.walk(root):
                depth = len(Path(base).relative_to(root).parts)
                if depth > 2:
                    dirs[:] = []
                    continue
                bpath = Path(base)
                blow = bpath.name.lower()
                if not donor_explicit and depth >= 1 and (bpath / "config.json").is_file():
                    if any(tag in blow for tag in ("qwen3.5-9b", "qwen3_5_9b", "qwen3.5_9b")):
                        donor_cands.append((0, str(bpath.resolve())))
                    elif "qwen3-vl-8b" in blow or "qwen3_vl_8b" in blow:
                        donor_cands.append((1, str(bpath.resolve())))
                    elif any(tag in blow for tag in ("qwen3.5-2b", "qwen3_5_2b", "qwen3.5_2b")):
                        donor_cands.append((2, str(bpath.resolve())))
                    elif "qwen3-vl-2b" in blow or "qwen3_vl_2b" in blow:
                        donor_cands.append((3, str(bpath.resolve())))
                    elif "qwen3" in blow and any(sz in blow for sz in ("8b", "9b", "2b")):
                        donor_cands.append((4, str(bpath.resolve())))
                if not proj_explicit:
                    for fn in files:
                        if not fn.endswith(".safetensors"):
                            continue
                        low_fn = fn.lower()
                        if "pk_lora_vision" in low_fn:
                            proj_cands.append((0, str((bpath / fn).resolve())))
                        elif "clipproj" in low_fn and "v3.1-mlp" in low_fn:
                            proj_cands.append((1, str((bpath / fn).resolve())))
                        elif any(tag in low_fn for tag in ("te_pk", "plato_key", "platos_key")) or (
                            "plato" in low_fn and "proj" in low_fn
                        ):
                            proj_cands.append((2, str((bpath / fn).resolve())))
                        elif "clipproj" in low_fn or "kamahara" in low_fn:
                            proj_cands.append((3, str((bpath / fn).resolve())))
        if not donor_explicit and donor_cands:
            donor_cands.sort(key=lambda item: (item[0], item[1]))
            resolved_donor = donor_cands[0][1]
            auto_used = True
        if not proj_explicit and proj_cands:
            proj_cands.sort(key=lambda item: (item[0], item[1]))
            resolved_proj = proj_cands[0][1]
            auto_used = True

    missing_msgs: list[str] = []
    if not resolved_donor or not os.path.isdir(resolved_donor):
        missing_msgs.append(
            f"donor_model_path (`Qwen3.5-9B` / `Qwen3-VL-8B-Instruct` directory) not found: {raw_donor or '(auto-discover empty)'}"
        )
    if not resolved_proj or not os.path.isfile(resolved_proj):
        missing_msgs.append(
            f"projection_path (`pk_lora_vision*.safetensors` / `mmh3-8b-ClipProj-v3.1-mlp.safetensors`) not found: {raw_proj or '(auto-discover empty)'}"
        )
    if missing_msgs:
        raise FileNotFoundError(
            "Lightweight Plato's Key encoder assets missing / 轻量文本编码器依赖缺失:\n"
            + "\n".join(f"  - {m}" for m in missing_msgs)
            + "\nDownload `Qwen/Qwen3.5-9B` + `Alissonerdx/TE-PK-Minimax-H3` (`pk_lora_vision*.safetensors`), "
            "or `Qwen/Qwen3-VL-8B-Instruct` + `NicoLab28/ClipProj-MiniMax-H3` "
            "(CN mirror: `https://hf-mirror.com/...`) into `ComfyUI/models/text_encoders/`, "
            "or leave paths empty after placing them there for automatic discovery."
        )
    return resolved_donor, resolved_proj, auto_used


class OrbitX2VApplyPiH3Adapter:
    """Apply a pi-H3 (2/4-step DX + optional DWD pixel head) adapter onto MiniMax-H3 cleanly."""

    @classmethod
    def INPUT_TYPES(cls):
        lora_list: list[str] = ["auto", "none"]
        try:
            import folder_paths  # type: ignore

            lora_list = ["auto", "none", *list(folder_paths.get_filename_list("loras"))]
        except Exception:
            pass
        return {
            "required": {
                "model": ("MODEL",),
                "adapter_name": (lora_list,),
                "strength": ("FLOAT", {"default": 1.0, "min": -2.0, "max": 2.0, "step": 0.05}),
                "steps": ([4, 2], {"default": 4}),
                "enable_dwd": ("BOOLEAN", {"default": True}),
            },
            "optional": {
                "adapter_path_override": ("STRING", {"default": ""}),
                "min_raw_t": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "max_raw_t": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.001}),
                "final_step_size_scale": ("FLOAT", {"default": 1.0, "min": 0.01, "max": 10.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("MODEL", "SIGMAS", "STRING")
    RETURN_NAMES = ("model", "sigmas", "pi_h3_info")
    FUNCTION = "apply_pi_h3"
    CATEGORY = "OrbitX2V"

    def apply_pi_h3(
        self,
        model,
        adapter_name: str,
        strength: float = 1.0,
        steps: int = 4,
        enable_dwd: bool = True,
        adapter_path_override: str = "",
        min_raw_t: float = 0.0,
        max_raw_t: float = 1.0,
        final_step_size_scale: float = 1.0,
    ):
        from orbit_x2v.dense.pi_h3 import apply_pi_h3_adapter, build_pi_h3_sigmas

        adapter_path = _resolve_pi_h3_adapter_path(
            adapter_name=adapter_name,
            adapter_path_override=adapter_path_override,
            enable_dwd=bool(enable_dwd),
        )

        patched, contract = apply_pi_h3_adapter(
            model,
            adapter_path,
            strength=float(strength),
            steps=int(steps),
            enable_dwd=bool(enable_dwd),
        )
        rebalanced_keep = None
        dwd_rebalance_budget = None
        if bool(enable_dwd) and contract.is_dwd and float(contract.dwd_size_gib) > 0.0:
            dm_obj = getattr(getattr(patched, "model", None), "diffusion_model", None)
            dev_obj = getattr(patched, "load_device", None)
            backend_overhead_gib, backend_probe = _probe_quant_backend_overhead_gib(device=dev_obj, dm=dm_obj)
            cuda_ckpt = _cuda_live_vram_checkpoint(dev_obj)
            dwd_headroom_gib = 3.6 + backend_overhead_gib
            patch_vram_gib = float(getattr(contract, "adapter_patch_size_gib", 0.0) or 0.0)
            rebalanced_keep = _rebalance_model_for_extra_vram(
                patched,
                float(contract.dwd_size_gib),
                headroom_gib=dwd_headroom_gib,
                patch_vram_gib=patch_vram_gib,
                use_cuda_checkpoint=True,
                cuda_checkpoint=cuda_ckpt,
            )
            dwd_rebalance_budget = {
                "dwd_size_gib": float(contract.dwd_size_gib),
                "adapter_patch_size_gib": patch_vram_gib,
                "headroom_gib": round(dwd_headroom_gib, 3),
                "rebalanced_keep_gpu_blocks": rebalanced_keep,
                "backend_probe": backend_probe,
                "cuda_checkpoint": cuda_ckpt,
            }
        model_sampling = patched.get_model_object("model_sampling")
        sigmas = build_pi_h3_sigmas(
            model_sampling,
            steps=int(steps),
            min_raw_t=float(min_raw_t),
            max_raw_t=float(max_raw_t),
            final_step_size_scale=float(final_step_size_scale),
        )
        info_dict = contract.to_dict()
        info_dict["rebalanced_keep_gpu_blocks"] = rebalanced_keep
        if dwd_rebalance_budget is not None:
            info_dict["dwd_rebalance_budget"] = dwd_rebalance_budget
        return (patched, sigmas, json.dumps(info_dict, indent=2, ensure_ascii=False))


class OrbitX2VApplyFastH3Preset:
    """Configure decoupled video/audio shift sigmas, guidance=1.0, and VSA/Dense attention for FastH3 / FastH3-Omni."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "variant": (["auto", "omni_8step", "preview_4step"], {"default": "auto"}),
                "attention_backend": (["auto", "dense", "vsa", "vsa2"], {"default": "auto"}),
                "video_shift": ("FLOAT", {"default": 12.0, "min": 0.1, "max": 30.0, "step": 0.5}),
                "audio_shift": ("FLOAT", {"default": 3.0, "min": 0.1, "max": 30.0, "step": 0.5}),
                "steps_override": ("INT", {"default": 0, "min": 0, "max": 50}),
            }
        }

    RETURN_TYPES = ("MODEL", "SIGMAS", "SIGMAS", "FLOAT", "STRING")
    RETURN_NAMES = ("model", "video_sigmas", "audio_sigmas", "guidance_scale", "fasth3_info")
    FUNCTION = "apply_fasth3"
    CATEGORY = "OrbitX2V"

    def apply_fasth3(
        self,
        model,
        variant: str = "auto",
        attention_backend: str = "auto",
        video_shift: float = 12.0,
        audio_shift: float = 3.0,
        steps_override: int = 0,
    ):
        from orbit_x2v.dense.fasth3 import (
            build_fasth3_sigmas,
            detect_fasth3_checkpoint,
            resolve_fasth3_attention_backend,
        )

        dm = getattr(getattr(model, "model", None), "diffusion_model", None)
        ckpt_path = getattr(dm, "_orbit_ckpt_path", "") if dm is not None else ""
        ckpt_meta = getattr(dm, "_orbit_ckpt_metadata", {}) or {} if dm is not None else {}
        sd_keys = {k: None for k in dm.state_dict().keys()} if hasattr(dm, "state_dict") else {}
        detected = detect_fasth3_checkpoint(sd_keys, ckpt_meta, ckpt_path, attention_backend=attention_backend)

        if variant == "auto":
            eff_variant = detected.variant if detected is not None else "omni_8step"
            has_vsa = detected.has_vsa_gates if detected is not None else False
        else:
            eff_variant = variant  # type: ignore[assignment]
            has_vsa = detected.has_vsa_gates if detected is not None else False

        eff_backend, attn_warn = resolve_fasth3_attention_backend(attention_backend, has_vsa_gates=has_vsa)
        warnings_list = [attn_warn] if attn_warn else []
        if eff_backend == "vsa2":
            warnings_list.append(
                "vsa2 is experimental and requires per-call THW/gate/token_order wiring in the runtime; "
                "this preset node reports the resolved backend only and does not install a VSA2 patch."
            )
        model_sampling = model.get_model_object("model_sampling")
        vid_sigmas, aud_sigmas = build_fasth3_sigmas(
            model_sampling,
            variant=eff_variant,
            steps=(int(steps_override) if int(steps_override) > 0 else None),
            video_shift=float(video_shift),
            audio_shift=float(audio_shift),
        )
        eff_steps = int(steps_override) if int(steps_override) > 0 else (4 if eff_variant == "preview_4step" else 8)
        info = {
            "variant": eff_variant,
            "steps": eff_steps,
            "guidance_scale": 1.0,
            "video_shift": float(video_shift),
            "audio_shift": float(audio_shift),
            "attention_backend": eff_backend,
            "has_vsa_gates": has_vsa,
            "warnings": warnings_list,
        }
        return (model, vid_sigmas, aud_sigmas, 1.0, json.dumps(info, indent=2, ensure_ascii=False))


def _offload_comfy_clip_vram(clip_obj: Any) -> None:
    """Release ComfyUI CLIP GPU allocations after Stage-1 encode so Video VAE has full headroom."""
    patcher = getattr(clip_obj, "patcher", None)
    if patcher is None:
        return
    mm = sys.modules.get("comfy.model_management")
    registry = getattr(mm, "current_loaded_models", [])
    try:
        underlying = getattr(patcher, "model", None)
        if underlying is not None and any(
            getattr(lm, "model", None) is not patcher
            and getattr(getattr(lm, "model", None), "model", None) is underlying
            for lm in registry
        ):
            return
        matches = [lm for lm in registry if getattr(lm, "model", None) is patcher]
        if matches:
            for lm in matches:
                if any(item is lm for item in registry) and lm.model_unload() is not False:
                    registry[:] = [item for item in registry if item is not lm]
        elif callable(getattr(patcher, "unpatch_model", None)):
            patcher.unpatch_model(getattr(patcher, "offload_device", torch.device("cpu")), unpatch_weights=True)
        if mm is not None:
            mm.soft_empty_cache()
    except Exception:
        logging.warning("CLIP offload failed", exc_info=True)


class _AutoUnloadClipProxy:
    """Duck-typed ComfyUI CLIP wrapper that offloads CLIP VRAM immediately after encoding."""

    def __init__(self, clip: Any) -> None:
        self._clip = clip

    def __getattr__(self, name: str) -> Any:
        return getattr(self._clip, name)

    def clone(self) -> "_AutoUnloadClipProxy":
        cloned = self._clip.clone() if callable(getattr(self._clip, "clone", None)) else self._clip
        return _AutoUnloadClipProxy(cloned)

    def encode_from_tokens_scheduled(self, tokens: Any, **kwargs: Any) -> Any:
        with _model_lock(getattr(getattr(self._clip, "patcher", None), "model", self._clip)):
            try:
                return self._clip.encode_from_tokens_scheduled(tokens, **kwargs)
            finally:
                _offload_comfy_clip_vram(self._clip)

    def encode_from_tokens(self, tokens: Any, **kwargs: Any) -> Any:
        with _model_lock(getattr(getattr(self._clip, "patcher", None), "model", self._clip)):
            try:
                return self._clip.encode_from_tokens(tokens, **kwargs)
            finally:
                _offload_comfy_clip_vram(self._clip)


def _text_encoder_input_files() -> list[str]:
    try:
        import folder_paths  # type: ignore

        return folder_paths.get_filename_list("text_encoders") or ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]
    except Exception:
        return ["qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"]


class OrbitX2VLoadTextEncoder:
    """Dual-mode Stage-1 encoder loader (`auto` / `fidelity_32b` / `lightweight_plato`) with strict fidelity guard."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("CLIP", "STRING")
    RETURN_NAMES = ("clip", "encoder_info_json")
    FUNCTION = "load_text_encoder"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "mode": (["auto", "fidelity_32b", "lightweight_plato"], {"default": "auto"}),
                "preserve_fidelity": ("BOOLEAN", {"default": True}),
                "weight_quant": (["auto", "bf16", "int8", "nf4"], {"default": "auto"}),
                "clip_name": (_text_encoder_input_files(),),
            },
            "optional": {
                "vram_budget_gib": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 256.0, "step": 0.5}),
                "donor_model_path": ("STRING", {"default": ""}),
                "projection_path": ("STRING", {"default": ""}),
                "mlp_act": (["gelu", "silu", "relu"], {"default": "gelu"}),
                "unload_after_encode": (["auto", "stage_end", "always", "never"], {"default": "auto"}),
            },
        }

    def load_text_encoder(
        self,
        mode: str = "auto",
        preserve_fidelity: bool = True,
        weight_quant: str = "auto",
        clip_name: str = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        vram_budget_gib: float = 0.0,
        donor_model_path: str = "",
        projection_path: str = "",
        mlp_act: str = "gelu",
        unload_after_encode: str = "auto",
    ):
        from orbit_x2v.dense.text_encoder import (
            LightweightPlatoClipProxy,
            Stage1EncodeConfig,
            enforce_stage1_mode_policy,
        )
        from orbit_x2v.encoder_runtime import resolve_encoder_quant_mode
        from orbit_x2v.plugins.hardware_probe import probe_hardware
        from orbit_x2v.runtime_primitives import OrbitBudgetExceededError

        hw = probe_hardware(measure_bandwidth=False)
        eff_vram = (
            float(vram_budget_gib)
            if float(vram_budget_gib) > 0.0
            else (max(float(d.vram_total_gib) for d in hw.devices) if hw.devices else 0.0)
        )
        eff_ram = float(hw.host.effective_available_gib)

        req_mode = str(mode or "auto").strip().lower()
        chosen_mode = req_mode
        if req_mode == "auto":
            chosen_mode = "fidelity_32b"
            if not bool(preserve_fidelity):
                if float(eff_vram) <= 12.5:
                    try:
                        _resolve_lightweight_encoder_assets(donor_model_path, projection_path)
                        chosen_mode = "lightweight_plato"
                    except FileNotFoundError:
                        chosen_mode = "fidelity_32b"
                if chosen_mode != "lightweight_plato":
                    try:
                        enforce_stage1_mode_policy(
                            Stage1EncodeConfig(
                                mode="fidelity_32b",
                                preserve_fidelity=False,
                                vram_budget_gib=eff_vram,
                                ram_budget_gib=eff_ram,
                            ),
                            hw=hw,
                        )
                    except OrbitBudgetExceededError:
                        chosen_mode = "lightweight_plato"

        if chosen_mode == "fidelity_32b":
            clip_full_path = None
            try:
                import folder_paths  # type: ignore

                clip_full_path = folder_paths.get_full_path("text_encoders", clip_name)
            except Exception:
                clip_full_path = None
            cfg = Stage1EncodeConfig(
                mode="fidelity_32b",
                preserve_fidelity=bool(preserve_fidelity),
                clip_path=clip_full_path,
                vram_budget_gib=eff_vram,
                ram_budget_gib=eff_ram,
                device=(f"cuda:{hw.devices[0].index}" if hw.backend == "cuda" and hw.devices else "cpu"),
            )
            try:
                dec = enforce_stage1_mode_policy(cfg, hw=hw)
            except OrbitBudgetExceededError as exc:
                raise RuntimeError(
                    "Stage-1 fidelity_32b text encoder rejected under current memory/VRAM budget "
                    "(preserve_fidelity=True prevents silent quality downgrade).\n"
                    "当前显存/内存预算不足以运行保真 32B Stage-1 编码器，且 preserve_fidelity=True 已拒绝静默降级。\n"
                    "Fix / 处理建议：在 `OrbitX2VLoadTextEncoder` 将 `mode` 设为 `lightweight_plato` 并关闭 `preserve_fidelity=False` "
                    "（`donor_model_path`/`projection_path` 留空即可自动扫描 `ComfyUI/models/text_encoders/` 内的 Plato's Key 权重），"
                    "或直接拖入 `example_workflows/ui/minimini_h3_platos_key_qwen35_9b_12g.json`。\n"
                    f"Details: {exc}"
                ) from exc

            comfy_nodes = sys.modules.get("nodes")
            if comfy_nodes is not None and hasattr(comfy_nodes, "CLIPLoader"):
                clip_obj = comfy_nodes.CLIPLoader().load_clip(clip_name, type="minimax", device="default")[0]
            else:
                import comfy.sd  # type: ignore
                import folder_paths  # type: ignore

                c_path = folder_paths.get_full_path_or_raise("text_encoders", clip_name)
                clip_type = getattr(comfy.sd.CLIPType, "MINIMAX", comfy.sd.CLIPType.STABLE_DIFFUSION)
                clip_obj = comfy.sd.load_clip(
                    ckpt_paths=[c_path],
                    embedding_directory=folder_paths.get_folder_paths("embeddings"),
                    clip_type=clip_type,
                    model_options={},
                )
            from orbit_x2v.dense.stage_admission import should_eager_unload_stage1_clip

            clip_est_bytes = int(15.0 * (1024**3))
            if clip_full_path and os.path.isfile(clip_full_path):
                try:
                    clip_est_bytes = int(os.path.getsize(clip_full_path))
                except OSError:
                    pass
            should_auto_unload, unload_reason = should_eager_unload_stage1_clip(
                unload_mode=unload_after_encode,
                clip_estimated_bytes=clip_est_bytes,
                effective_vram_bytes=int(eff_vram * (1024**3)),
                is_unified_memory=(
                    getattr(hw, "topology_kind", "") == "single_uma"
                    or any(bool(getattr(d, "is_unified_memory", False)) for d in getattr(hw, "devices", ()))
                ),
            )
            returned_clip = _AutoUnloadClipProxy(clip_obj) if should_auto_unload else clip_obj
            info = {
                "requested_mode": req_mode,
                "resolved_mode": "fidelity_32b",
                "preserve_fidelity": bool(preserve_fidelity),
                "clip_name": clip_name,
                "vram_budget_gib": round(eff_vram, 2),
                "admission_state": dec.state,
                "unload_after_encode_active": bool(should_auto_unload),
                "unload_after_encode_reason": unload_reason,
            }
            return (returned_clip, json.dumps(info, indent=2, ensure_ascii=False))

        donor_p, proj_p, auto_discovered = _resolve_lightweight_encoder_assets(donor_model_path, projection_path)
        dev_str = f"cuda:{hw.devices[0].index}" if hw.backend == "cuda" and hw.devices else "cpu"
        eff_q, q_note = resolve_encoder_quant_mode(
            weight_quant,  # type: ignore[arg-type]
            vram_budget_gib=eff_vram,
            ram_budget_gib=eff_ram,
            device_type=("cuda" if dev_str.startswith("cuda") else "cpu"),
        )
        cfg = Stage1EncodeConfig(
            mode="lightweight_plato",
            preserve_fidelity=bool(preserve_fidelity),
            donor_model_path=donor_p,
            projection_path=proj_p,
            mlp_act=mlp_act,  # type: ignore[arg-type]
            weight_quant=weight_quant,  # type: ignore[arg-type]
            vram_budget_gib=eff_vram,
            ram_budget_gib=eff_ram,
            device=dev_str,
        )
        dec = enforce_stage1_mode_policy(cfg, hw=hw)
        proxy = LightweightPlatoClipProxy(cfg)
        info = {
            "requested_mode": req_mode,
            "resolved_mode": "lightweight_plato",
            "preserve_fidelity": bool(preserve_fidelity),
            "requested_weight_quant": weight_quant,
            "resolved_weight_quant": eff_q,
            "quant_note": q_note,
            "resolved_donor_model_path": donor_p,
            "resolved_projection_path": proj_p,
            "auto_discovered": auto_discovered,
            "capability_note": (
                "Supports T2V prompts; I2V/FL2V workflows require the 32B encoder on 16 GB+ GPUs. / "
                "当前轻量编码适配文生视频；图生与首尾帧工作流建议使用 16 GB+ 显存搭配 32B 编码器。"
            ),
            "vram_budget_gib": round(eff_vram, 2),
            "admission_state": dec.state,
        }
        return (proxy, json.dumps(info, indent=2, ensure_ascii=False))


class OrbitX2VFastVAEDecode:
    """Budget-aware adaptive VAE decoder preferring full-spatial temporal chunking with bounded OOM backoff."""

    CATEGORY = "OrbitX2V"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "decode_info_json")
    FUNCTION = "decode"

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, Any]:
        return {
            "required": {
                "samples": ("LATENT",),
                "vae": ("VAE",),
            },
            "optional": {
                "strategy": (
                    ["auto", "prefer_full_spatial", "whole_clip", "low_vram"],
                    {
                        "default": "auto",
                        "tooltip": "auto = whole-clip when safe, else full-spatial + largest temporal chunk; whole_clip = force untiled with fallback; low_vram = smaller temporal/spatial tiles.",
                    },
                ),
                "vram_reserve_gb": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.5, "max": 8.0, "step": 0.25},
                ),
                "max_retries": (
                    "INT",
                    {"default": 3, "min": 0, "max": 5, "step": 1},
                ),
            },
        }

    def decode(
        self,
        samples: Any,
        vae: Any,
        strategy: str = "auto",
        vram_reserve_gb: float = 2.0,
        max_retries: int = 3,
    ):
        from orbit_x2v.vae_scheduler import execute_fast_vae_decode

        res = execute_fast_vae_decode(
            vae,
            samples,
            strategy=str(strategy),
            vram_reserve_gb=float(vram_reserve_gb),
            max_retries=int(max_retries),
        )
        sel = res.selected_candidate
        info = {
            "capability": {
                "family_kind": res.capability.family_kind,
                "supports_tiling": res.capability.supports_tiling,
                "handles_internal_tiling": res.capability.handles_internal_tiling,
                "spatial_compression": res.capability.spatial_compression,
                "temporal_compression": res.capability.temporal_compression,
                "model_class": res.capability.model_class,
            },
            "selected": {
                "mode": sel.mode,
                "tile_px": sel.tile_px,
                "temporal_frames": sel.temporal_frames,
                "tile_xy_lat": sel.tile_xy_lat,
                "tile_t_lat": sel.tile_t_lat,
                "estimated_gib": round(sel.estimated_bytes / float(1024**3), 3),
                "reason": sel.reason,
            },
            "oom_retries": res.oom_retries,
            "elapsed_s": res.elapsed_s,
            "peak_vram_gib": res.peak_vram_gib,
            "was_nested_av": res.was_nested_av,
            "perf_line": res.perf_line,
            "images_shape": [int(x) for x in res.images.shape],
            "attempts": res.attempted_candidates,
        }
        return (res.images, json.dumps(info, indent=2, ensure_ascii=False))


NODE_CLASS_MAPPINGS = {
    "OrbitX2VLingBotLoader": OrbitX2VLingBotLoader,
    "OrbitX2VLingBotSampler": OrbitX2VLingBotSampler,
    "OrbitX2VLoadH3UNET": OrbitX2VLoadH3UNET,
    "OrbitX2VLoadDiT": OrbitX2VLoadDiT,
    "OrbitX2VLoadTextEncoder": OrbitX2VLoadTextEncoder,
    "OrbitX2VApplySVDQuantLoRA": OrbitX2VApplySVDQuantLoRA,
    "OrbitX2VLoRALoader": OrbitX2VLoRALoader,
    "OrbitX2VApplyPiH3Adapter": OrbitX2VApplyPiH3Adapter,
    "OrbitX2VApplyFastH3Preset": OrbitX2VApplyFastH3Preset,
    "OrbitX2VFastVAEDecode": OrbitX2VFastVAEDecode,
    "OrbitX2VMagi2Planner": OrbitX2VMagi2Planner,
    "OrbitX2VHardwareProbe": OrbitX2VHardwareProbe,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OrbitX2VLingBotLoader": "OrbitX2V LingBot-30B Loader",
    "OrbitX2VLingBotSampler": "OrbitX2V LingBot-30B Sampler",
    "OrbitX2VLoadH3UNET": "OrbitX2V Load H3 UNET (MiniMini-H3)",
    "OrbitX2VLoadDiT": "OrbitX2V Load DiT (Universal)",
    "OrbitX2VLoadTextEncoder": "OrbitX2V Load Text Encoder (Dual-Mode)",
    "OrbitX2VApplySVDQuantLoRA": "OrbitX2V Apply SVDQuant LoRA",
    "OrbitX2VLoRALoader": "OrbitX2V LoRA Loader (Universal / Quantized)",
    "OrbitX2VApplyPiH3Adapter": "OrbitX2V Apply pi-H3 Adapter (2/4-Step + DWD)",
    "OrbitX2VApplyFastH3Preset": "OrbitX2V Apply FastH3 / Omni Preset",
    "OrbitX2VFastVAEDecode": "OrbitX2V Fast VAE Decode (Adaptive)",
    "OrbitX2VMagi2Planner": "OrbitX2V MAGI-2 114B Planner (CPU)",
    "OrbitX2VHardwareProbe": "OrbitX2V Hardware Probe",
}
