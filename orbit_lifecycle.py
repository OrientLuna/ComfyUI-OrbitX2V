"""ComfyUI-OrbitX2V lifecycle contracts: ownership routing, 2/3-tuple rehydration, unload guards, and partial-unload honesty."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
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
