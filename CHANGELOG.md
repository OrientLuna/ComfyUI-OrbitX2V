# ComfyUI-OrbitX2V

## v0.5.8 — 2026-12-17

- **Tight-RAM Eviction & Sibling Clone Re-Hydration Fixes (`nodes.py`)**:
  - Preserved `weights_evicted = True` across mid-eviction failures so half-evicted models trigger factory re-hydration instead of falling back to CPU offload of `meta` tensors.
  - Added full support for ComfyUI native 3-tuple `(factory, args, index)` `cached_patcher_init` signatures in both eviction admission and `_rehydrate_evicted_model()`.
  - Updated `_streamed_load` and `_streamed_clone` to resolve the canonical `state["dm_ref"]` via `_resolve_dm_cur()`, preventing sibling clones from reading stale diffusion model references after reload.
  - Synced `SVDQuantBypassLinear._base_mod` and cleared bypass caches after single-key CPU offload in `_offload_patched_key_to_device()`.
- **Workflow & Engine Pairing**: Added `example_workflows/ui/wan22_fun_vace_w4a8_16g.json`. Pair with **`orbit-x2v >= 0.5.8`** for the `evict_module_weights_to_meta()` `_sync_base_tensors()` fix and budget-aware `VaceHintStepCache("auto")` (minimum floor remains `>= 0.5.4.1`).

- **紧宿主内存驱逐与兄弟 Clone 重载修复（`nodes.py`）**：
  - 驱逐中途失败时保持 `weights_evicted = True`，确保下次加载走工厂重载而非回退到对半 `meta` 模型做 CPU 卸载。
  - 在准入判定与 `_rehydrate_evicted_model()` 中兼容 ComfyUI 原生三元组 `(factory, args, index)` 恢复工厂。
  - `_streamed_load` 与 `_streamed_clone` 统一通过 `_resolve_dm_cur()` 获取规范 `state["dm_ref"]`，避免兄弟 clone 在重载后仍命中旧扩散模型对象。
  - `_offload_patched_key_to_device()` 逐 key 回落 CPU 后同步刷新 `SVDQuantBypassLinear._base_mod` 与派生缓存。
- **工作流与引擎配套**：新增 `example_workflows/ui/wan22_fun_vace_w4a8_16g.json`；建议搭配 **`orbit-x2v >= 0.5.8`** 获取完整的 `meta` 驱逐同步修复与预算感知 `VaceHintStepCache("auto")`（最低兼容下限保持 `>= 0.5.4.1`）。

## v0.5.7 — 2026-12-16

- **Schema v2 Diagnostics & Strict Load Audit**: Upgraded `model_info_json` to `schema_version = 2` with backwards-compatible v1 keys, honest `step_cache` activation reporting, and `strict_audit.load_verified` propagation across streamed/non-streamed clones and disk re-hydration.
- **Tight-RAM Unload & Re-Entrancy Fix**: Removed synchronous `gc.collect()` inside `_release_streamer_state` (fixing `IndexError`/`TypeError` re-entrancy crashes inside ComfyUI `free_memory()`), added meta weight eviction + transparent disk re-hydration on tight-RAM hosts, and added `ImportError` fallbacks for `orbit-x2v >= 0.5.4.1` floor compatibility.
- **Native Multi-LoRA Compile & Budget Rebalance**: Automatically compiles stacked native `mp.patches` LoRA branches via `exact_concat`, recalculates streamed adapter overhead, and rebalances `keep_gpu_blocks` to prevent unexpected VRAM overruns.
- **Verified Compatibility**: Passed paired Ubuntu 24.04 / Windows 2025 CI (including `min-engine-floor` `orbit-x2v==0.5.4.1` and ComfyUI `v0.49.0` contract tests) plus RTX 5060 Ti 16 GB lifecycle/compatibility checks on ComfyUI `v0.47.0`, `v0.49.0`, and `master` (`d01a947`). Pair with **`orbit-x2v >= 0.5.7`** for all v0.5.7 features (minimum floor remains `>= 0.5.4.1`).

- **v2 诊断输出与严格加载审计**：将 `model_info_json` 升级至 `schema_version = 2`（向后兼容 v1 字段），如实汇报 `step_cache` 启用状态并透传 `strict_audit.load_verified`；修复流式/非流式 `clone()` 与紧内存重建后的审计属性归属边界。
- **紧宿主内存卸载与 ComfyUI 卸载重入修复**：移除 `_release_streamer_state` 内会打乱 ComfyUI `free_memory()` 遍历的同步 `gc.collect()`，支持紧宿主内存下的 `meta` 权重驱逐与磁盘无感重载，并为旧版引擎（`>= 0.5.4.1`）提供安全降级。
- **原生多 LoRA 自动合并编译与显存预算重平衡**：挂载多个原生 `mp.patches` LoRA 时自动触发 `exact_concat` 编译并重算适配层显存占用、下调 `keep_gpu_blocks`。
- **兼容验证**：已通过 Ubuntu 24.04 / Windows 2025 双仓 CI（含 `min-engine-floor` `0.5.4.1` 与 ComfyUI `v0.49.0` 契约测试）以及 RTX 5060 Ti 16 GB 上 ComfyUI `v0.47.0` / `v0.49.0` / `master`（`d01a947`）生命周期/兼容验证；建议搭配 **`orbit-x2v >= 0.5.7`**（最低兼容下限保持 `>= 0.5.4.1`）。

## v0.5.5 — 2026-12-15

- The loaders now check whether Dynamic VRAM is active for the current model before delegating memory management to ComfyUI.
- Pair with `orbit-x2v 0.5.4.1` for the Windows loading and SVDQuant prefetch fixes. Restart ComfyUI after updating both components. On 10 GB GPUs, keep `keep_gpu_blocks = -1` (automatic).

- 加载节点会先检查当前模型是否启用动态显存管理，再决定是否交由 ComfyUI 管理显存。
- 配合 `orbit-x2v 0.5.4.1` 修复 Windows 加载和 SVDQuant 预取报错。更新引擎与节点后请重启 ComfyUI。10 GB 显卡建议保留 `keep_gpu_blocks = -1`（自动）。
