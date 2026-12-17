"""ComfyUI-OrbitX2V lifecycle contracts: ownership routing, 2/3-tuple rehydration, unload guards, and partial-unload honesty."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import os
import threading
from typing import Any, Literal

OwnershipMode = Literal["auto", "native", "streamed"]
_VALID_OWNERSHIP_MODES: tuple[str, ...] = ("auto", "native", "streamed")

try:
    from orbit_x2v.dense.residency import ResidencyBusyError  # type: ignore
except ImportError:
    class ResidencyBusyError(RuntimeError):  # type: ignore[no-redef]
        """Raised when unload/detach is rejected because an active residency lease or transition holds the model."""

        _orbit_residency_busy = True

_TLS = threading.local()


def _get_unload_depth() -> int:
    return int(getattr(_TLS, "unload_depth", 0) or 0)


def in_unload_callback() -> bool:
    """Return True when the current thread is inside an unload/detach callback."""
    return _get_unload_depth() > 0


def in_loaded_model_unload() -> bool:
    """Return True when the current thread is inside ComfyUI LoadedModel.model_unload()."""
    return int(getattr(_TLS, "loaded_model_unload_depth", 0) or 0) > 0


@contextmanager
def unload_reentrancy_guard() -> Iterator[None]:
    """Prevent recursive free_memory() calls from inside unload/detach callbacks on the same thread."""
    prev = _get_unload_depth()
    _TLS.unload_depth = prev + 1
    try:
        yield
    finally:
        _TLS.unload_depth = prev


def resolve_comfy_ownership_mode(
    override: str | None = None,
    *,
    env_var: str = "ORBIT_COMFY_OWNERSHIP_MODE",
) -> OwnershipMode:
    """Resolve explicit or environment-configured ComfyUI/OrbitX2V residency ownership mode."""
    raw = override if override is not None else os.environ.get(env_var, "auto")
    val = str(raw or "auto").strip().lower()
    if val not in _VALID_OWNERSHIP_MODES:
        raise ValueError(f"Unsupported ownership_mode={raw!r}; expected one of {_VALID_OWNERSHIP_MODES}")
    return val  # type: ignore[return-value]


def parse_cached_patcher_init(info: Any) -> tuple[Callable[..., Any], tuple[Any, ...], int | None]:
    """Parse ComfyUI ModelPatcher.cached_patcher_init (2-tuple or 3-tuple with index)."""
    if not isinstance(info, tuple) or len(info) < 2:
        raise ValueError(f"Invalid cached_patcher_init: expected 2-tuple or 3-tuple, got {type(info).__name__}")
    init_fn = info[0]
    init_args = info[1]
    if not callable(init_fn) or not isinstance(init_args, (tuple, list)):
        raise ValueError("Invalid cached_patcher_init: element 0 must be callable and element 1 tuple/list")
    if len(info) == 2:
        return init_fn, tuple(init_args), None
    if len(info) >= 3:
        idx = info[2]
        if isinstance(idx, bool) or not isinstance(idx, int):
            raise ValueError(f"Invalid cached_patcher_init index {idx!r}: expected int")
        return init_fn, tuple(init_args), int(idx)
    raise ValueError("Invalid cached_patcher_init tuple")


def is_valid_cached_patcher_init(info: Any) -> bool:
    """Return True if ``info`` is a valid 2-tuple or 3-tuple ComfyUI cached_patcher_init."""
    try:
        parse_cached_patcher_init(info)
        return True
    except ValueError:
        return False


def rehydrate_from_cached_patcher_init(info: Any) -> Any:
    """Invoke a ComfyUI cached_patcher_init factory and unpack indexed 3-tuple returns cleanly."""
    init_fn, init_args, idx = parse_cached_patcher_init(info)
    loaded = init_fn(*init_args)
    if idx is not None:
        if not isinstance(loaded, (tuple, list)) or not (-len(loaded) <= idx < len(loaded)):
            raise RuntimeError(
                f"Re-hydration loader 3-tuple index {idx} out of range for {type(loaded).__name__}"
            )
        return loaded[idx]
    return loaded


def maybe_create_residency_handle(
    dm: Any,
    *,
    weight_source: str | None = None,
    ownership_mode: OwnershipMode = "auto",
) -> Any | None:
    """Lazily create an orbit_x2v ModelResidencyHandle when available (safe on >= 0.5.4.1 floor)."""
    try:
        from orbit_x2v.dense.residency import ModelResidencyHandle  # type: ignore

        return ModelResidencyHandle(dm, weight_source=weight_source, ownership_mode=ownership_mode)
    except ImportError:
        return None


def streamed_partially_unload(
    mp_cur: Any,
    state: dict[str, Any],
    device_to: Any = None,
    memory_to_free: int = 0,
    force_patch_weights: bool = False,
) -> int:
    """Handle ModelPatcher.partially_unload for streamer-owned models without corrupting slots.

    FixedSlotBlockStreamer enforces full-model eviction granularity via detach(): if partially_unload
    reported freed >= memory_to_free after dropping the streamer, ComfyUI's LoadedModel.model_unload
    would keep an evicted LoadedModel inside current_loaded_models. Returning 0 honestly signals
    ComfyUI to proceed directly to detach() when full eviction is required, while blocking stock
    ModelPatcher.partially_unload from walking streamed blocks behind the streamer's back.
    """
    _ = mp_cur, state, device_to, memory_to_free, force_patch_weights
    return 0


def install_loaded_model_unload_guard() -> bool:
    """Wrap ComfyUI LoadedModel.model_unload so ResidencyBusyError cleanly aborts single-model unload.

    ComfyUI free_memory() pops unloaded models only after finishing its candidate loop; letting an
    exception escape mid-loop strands earlier unloaded models inside current_loaded_models with
    real_model=None. Returning False when ResidencyBusyError occurs keeps the busy model active
    and allows free_memory() to continue cleanly.
    """
    try:
        import comfy.model_management as mm  # type: ignore
    except ImportError:
        return False

    loaded_cls = getattr(mm, "LoadedModel", None)
    if loaded_cls is None:
        return False
    orig = getattr(loaded_cls, "model_unload", None)
    if orig is None:
        return False
    if getattr(orig, "_orbit_residency_busy_guarded", False):
        return True

    def _orbit_guarded_model_unload(self: Any, *args: Any, **kwargs: Any) -> Any:
        prev_depth = int(getattr(_TLS, "loaded_model_unload_depth", 0) or 0)
        _TLS.loaded_model_unload_depth = prev_depth + 1
        try:
            return orig(self, *args, **kwargs)
        except BaseException as exc:
            if isinstance(exc, ResidencyBusyError) or getattr(exc, "_orbit_residency_busy", False):
                return False
            # ComfyUI's free_memory() pops succeeded candidates only after its loop finishes.
            # If a later candidate raises, earlier unloaded entries already had real_model=None
            # set and would remain in current_loaded_models, crashing subsequent is_dead() calls.
            cur_list = getattr(mm, "current_loaded_models", None)
            if isinstance(cur_list, list):
                cur_list[:] = [lm for lm in cur_list if getattr(lm, "real_model", None) is not None]
            raise
        finally:
            _TLS.loaded_model_unload_depth = prev_depth

    _orbit_guarded_model_unload._orbit_residency_busy_guarded = True  # type: ignore[attr-defined]
    _orbit_guarded_model_unload._orbit_wrapped_orig = orig  # type: ignore[attr-defined]
    loaded_cls.model_unload = _orbit_guarded_model_unload  # type: ignore[method-assign]
    return True


_MIB = 1024 * 1024
_GIB = 1024**3
_STATIC_QUANT_TOKENS: tuple[str, ...] = (
    "w4a8",
    "w3a8",
    "w6a8",
    "nvfp4",
    "svdq",
    "svdquant",
    "mixed_w6_w4",
    "int8",
    "int4",
    "convrot",
)


@dataclass(frozen=True)
class FallbackOwnershipDecision:
    """Fallback ComfyUI vs OrbitX2V ownership decision when orbit-x2v < 0.6.0."""

    requested_mode: OwnershipMode
    resolved_mode: Literal["native", "streamed"]
    attach_streamer: bool
    delegate_aimdo: bool
    reason: str


@dataclass(frozen=True)
class FallbackMemoryBudgetPlan:
    """Fallback separate VRAM/RAM budget plan when orbit-x2v < 0.6.0."""

    recommended_keep_gpu_blocks: int
    estimated_vram_peak_bytes: int
    estimated_host_peak_bytes: int
    vram_budget_bytes: int
    host_available_bytes: int
    host_tight_evict_on_unload: bool
    allow_pinned_staging: bool
    reason: str


def _iter_fallback_quant_tokens(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj.strip().lower()
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            if k == "layer_counts" and isinstance(v, Mapping):
                for fmt, cnt in v.items():
                    try:
                        if int(cnt) > 0:
                            yield str(fmt).strip().lower()
                    except Exception:
                        pass
                continue
            if isinstance(k, str) and k in ("format", "formats", "scheme", "quant_type", "summary", "dtypes", "layouts", "legacy_quant_formats"):
                yield from _iter_fallback_quant_tokens(v)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for item in obj:
            yield from _iter_fallback_quant_tokens(item)


def decide_comfy_ownership_safe(
    requested_mode: str | None = "auto",
    *,
    is_quantized: bool,
    will_stream_by_budget: bool,
    aimdo_active: bool = False,
    aimdo_verified: bool = False,
    has_blocks: bool = True,
    policy_offload: bool = True,
    is_unified_memory: bool = False,
) -> Any:
    """Delegate ownership decision to orbit-x2v when available, with >= 0.5.4.1 fallback."""
    try:
        from orbit_x2v.dense.residency import decide_comfy_ownership  # type: ignore

        return decide_comfy_ownership(
            requested_mode,
            is_quantized=is_quantized,
            will_stream_by_budget=will_stream_by_budget,
            aimdo_active=aimdo_active,
            aimdo_verified=aimdo_verified,
            has_blocks=has_blocks,
            policy_offload=policy_offload,
            is_unified_memory=is_unified_memory,
        )
    except ImportError:
        norm = resolve_comfy_ownership_mode(requested_mode)
        if norm == "streamed":
            if has_blocks and policy_offload and not is_unified_memory:
                return FallbackOwnershipDecision("streamed", "streamed", True, False, "explicit_streamed")
            return FallbackOwnershipDecision("streamed", "native", False, False, "explicit_streamed_no_offload_blocks")
        if norm == "native":
            use_aimdo = bool(aimdo_active and not is_unified_memory)
            return FallbackOwnershipDecision(
                "native",
                "native",
                False,
                use_aimdo,
                "explicit_native_aimdo" if use_aimdo else "explicit_native_model_patcher",
            )
        if aimdo_active and not is_quantized and aimdo_verified and policy_offload and not is_unified_memory:
            return FallbackOwnershipDecision("auto", "native", False, True, "auto_native_aimdo_verified")
        if has_blocks and policy_offload and not is_unified_memory and will_stream_by_budget:
            return FallbackOwnershipDecision("auto", "streamed", True, False, "auto_streamed_budget")
        return FallbackOwnershipDecision("auto", "native", False, False, "auto_native_resident")


def header_requires_static_patcher_safe(
    quant_dict: Mapping[str, Any] | None,
    *,
    requested_mode: str | None = "auto",
    policy_offload: bool = True,
    explicit_keep_or_paradigm: bool = False,
) -> bool:
    """Delegate header static-patcher check to orbit-x2v when available, with >= 0.5.4.1 fallback."""
    try:
        from orbit_x2v.dense.residency import header_requires_static_patcher  # type: ignore

        return bool(
            header_requires_static_patcher(
                quant_dict,
                requested_mode=requested_mode,
                policy_offload=policy_offload,
                explicit_keep_or_paradigm=explicit_keep_or_paradigm,
            )
        )
    except ImportError:
        norm = resolve_comfy_ownership_mode(requested_mode)
        if not policy_offload:
            return False
        if norm == "streamed":
            return True
        if norm == "native":
            return False
        if explicit_keep_or_paradigm:
            return True
        if isinstance(quant_dict, Mapping):
            for token in _iter_fallback_quant_tokens(quant_dict):
                if any(qtok in token for qtok in _STATIC_QUANT_TOKENS):
                    return True
        return False


def plan_memory_budget_safe(
    *,
    fixed_bytes: int,
    block_bytes: Sequence[int],
    vram_available_bytes: int | None,
    host_available_bytes: int | None,
    activation_reserve_bytes: int,
    workspace_reserve_bytes: int = 512 * _MIB,
    overlap_reserve_bytes: int = 0,
    vram_cap_bytes: int | None = None,
    host_headroom_bytes: int = 4 * _GIB,
    pinned_staging_bytes: int | None = None,
    dual_expert_overlap_bytes: int = 0,
    is_unified_memory: bool = False,
    requested_keep_gpu_blocks: int | None = None,
) -> Any:
    """Delegate separate VRAM/RAM budget plan to orbit-x2v when available, with >= 0.5.4.1 fallback."""
    try:
        from orbit_x2v.dense.stage_admission import plan_memory_budget  # type: ignore

        return plan_memory_budget(
            fixed_bytes=fixed_bytes,
            block_bytes=block_bytes,
            vram_available_bytes=vram_available_bytes,
            host_available_bytes=host_available_bytes,
            activation_reserve_bytes=activation_reserve_bytes,
            workspace_reserve_bytes=workspace_reserve_bytes,
            overlap_reserve_bytes=overlap_reserve_bytes,
            vram_cap_bytes=vram_cap_bytes,
            host_headroom_bytes=host_headroom_bytes,
            pinned_staging_bytes=pinned_staging_bytes,
            dual_expert_overlap_bytes=dual_expert_overlap_bytes,
            is_unified_memory=is_unified_memory,
            requested_keep_gpu_blocks=requested_keep_gpu_blocks,
        )
    except ImportError:
        fx = max(0, int(fixed_bytes))
        blk_b = [max(0, int(x)) for x in block_bytes]
        n_blocks = len(blk_b)
        vram_known = vram_available_bytes is not None
        vram_avail = 0 if not vram_known else max(0, int(vram_available_bytes))  # type: ignore[arg-type]
        host_known = host_available_bytes is not None
        host_avail = 0 if not host_known else max(0, int(host_available_bytes))  # type: ignore[arg-type]
        act_b = max(0, int(activation_reserve_bytes))
        ws_b = max(0, int(workspace_reserve_bytes))
        ov_b = max(0, int(overlap_reserve_bytes))
        host_hr = max(0, int(host_headroom_bytes))
        dual_ov = max(0, int(dual_expert_overlap_bytes))
        raw_budget = (host_avail if host_known else None) if is_unified_memory else (vram_avail if vram_known else None)
        if vram_cap_bytes is not None and int(vram_cap_bytes) > 0:
            cap = int(vram_cap_bytes)
            eff_budget = cap if raw_budget is None else min(raw_budget, cap)
        else:
            eff_budget = 0 if raw_budget is None else raw_budget
        weight_budget = max(0, eff_budget - act_b - ws_b - ov_b)
        total_model = fx + sum(blk_b)
        if n_blocks == 0:
            rec_k = 0
            est_vram = fx + act_b + ws_b + ov_b
            offloaded = 0
            eff_pinned = 0
            reason = "no_partitioned_blocks"
        else:
            if requested_keep_gpu_blocks is not None:
                rec_k = max(0, min(int(requested_keep_gpu_blocks), n_blocks))
                reason = "explicit_keep_gpu_blocks"
            elif is_unified_memory:
                rec_k = n_blocks
                reason = "uma_resident"
            elif total_model <= weight_budget:
                rec_k = n_blocks
                reason = "resident_fits_vram"
            else:
                best_k = 0
                fits_any = False
                prefix_sum = 0
                for k in range(n_blocks):
                    needed = fx + prefix_sum + 2 * max(blk_b[k:])
                    if needed <= weight_budget:
                        best_k = k
                        fits_any = True
                    prefix_sum += blk_b[k]
                rec_k = best_k
                reason = "streamed_budget_fit" if fits_any else "minimal_keep_exceeds_vram"
            is_streaming = rec_k < n_blocks
            max_stream = max(blk_b[rec_k:]) if is_streaming else 0
            est_vram = fx + sum(blk_b[:rec_k]) + (2 * max_stream if is_streaming else 0) + act_b + ws_b + ov_b
            offloaded = sum(blk_b[rec_k:]) if is_streaming else 0
            eff_pinned = max(0, int(pinned_staging_bytes)) if pinned_staging_bytes is not None else ((2 * max_stream) if is_streaming else 0)
        est_host = offloaded + eff_pinned + dual_ov
        allow_pinned = (not host_known) or (host_avail >= (est_host + host_hr // 2))
        host_tight = (not is_unified_memory) and host_known and ((total_model + host_hr) > host_avail)
        return FallbackMemoryBudgetPlan(
            recommended_keep_gpu_blocks=int(rec_k),
            estimated_vram_peak_bytes=int(est_vram),
            estimated_host_peak_bytes=int(est_host),
            vram_budget_bytes=int(eff_budget),
            host_available_bytes=int(host_avail),
            host_tight_evict_on_unload=bool(host_tight),
            allow_pinned_staging=bool(allow_pinned),
            reason=reason,
        )
