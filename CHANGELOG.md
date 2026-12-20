# ComfyUI-OrbitX2V

## v0.9.0 — Unreleased (Pre-release)

- **Sparse Attention Controls & FastH3 `vsa2` Preset (`nodes.py`)**:
  - Exposed `sparse_attention` (`Sol-Attn` / `SLA` / `VSA2`) and FastH3 `vsa2` options with `cu128`/CPU fallback guards and diagnostic key `attn_diag["hook_installed"]`.
  - Minimum engine dependency floor remains **`orbit-x2v >= 0.6.1`**; pair with **`orbit-x2v >= 0.9.0`** for sparse attention backends, atomic mixed SVDQ LoRA attachment, and 42-block pruned H3 compatibility.

- **稀疏注意力开关与 FastH3 `vsa2` 预设（`nodes.py`）**：
  - 在节点暴露 `sparse_attention`（`Sol-Attn` / `SLA` / `VSA2`）与 FastH3 `vsa2` 预设，补齐 `cu128`/CPU 回退守卫，并将诊断键名规范为 `attn_diag["hook_installed"]`。
  - 最低引擎依赖下限保持 **`orbit-x2v >= 0.6.1`**；建议搭配 **`orbit-x2v >= 0.9.0`** 使用完整稀疏注意力、原子混合 SVDQ LoRA 挂载与 42 块剪枝 H3 兼容性。

## v0.8.0 — 2026-12-20

- **Frozen 12-Node Contract Verification & Expanded CI Matrix (`tests/test_v07_node_contract_snapshot.py`, `.github/workflows/test-unit.yml`)**:
  - Preserved all 12 public ComfyUI node contracts with zero breaking changes, backed by a frozen snapshot test added to both CI unit jobs.
  - Verified live on `RTX 4090 D 24 GB` (`OrbitX2VFastVAEDecode`: `1.034–1.058 s`, `3.502 GiB`, `oom_retries=0`) and cross-platform CI.
  - Minimum engine dependency floor remains **`orbit-x2v >= 0.6.1`**; **`orbit-x2v >= 0.8.0`** is recommended for the decoupled headless CLI, pixel TUI, Playbooks, and unified `[orbit:perf]` telemetry.

- **12 个公开节点契约冻结验证与 CI 矩阵扩展（`tests/test_v07_node_contract_snapshot.py`、`.github/workflows/test-unit.yml`）**：
  - 保持全部 12 个公开 ComfyUI 节点契约零破坏性变更，并将契约快照测试纳入 CI 双任务矩阵。
  - 已在 `RTX 4090 D 24 GB` 实机端到端回归通过（`OrbitX2VFastVAEDecode`：`1.034–1.058 s`，`3.502 GiB`，`oom_retries=0`）。
  - 最低引擎依赖下限保持 **`orbit-x2v >= 0.6.1`**；推荐搭配 **`orbit-x2v >= 0.8.0`** 以获取独立无头 CLI、像素风 TUI、Playbooks 与统一 `[orbit:perf]` 遥测。

## v0.7.0 — 2026-12-18

- **SM120 `SageFP8` Attention Toggle & Auto Distilled `StepCache` Guard (`nodes.py`, `orbit_lifecycle.py`)**:
  - Exposed `sage_fp8_attention` and `step_cache_thresh` across `OrbitX2VLoadDiT` and `OrbitX2VLoadH3UNET`, routing MiniMax-H3 runs through Blackwell SM120 FP8 attention and audio-drift-guarded StepCache while keeping VSA-gated distilled checkpoints (`FastH3-Omni`) and generic families (`ltx2_av_dit`) protected from accidental quality regressions.
  - Verified full RTX 5060 Ti Scene D (`MiniMini-H3-FL2VA NVFP4`, `276.89 s → 161.28 s`, **`1.72×` E2E**, `28.42 dB` PSNR) and Scene E (`Ref2VA` A+V dialogue, `276.93 s → 166.07 s`, **`1.67×` E2E**, `6 audio_vetoes`) end-to-end with `[orbit:perf]` single-line telemetry and `+0.000 MiB` cleanup delta.
  - Updated dual-theme hero banners and a 2×2 MiniMax-H3 family GIF demo grid (`assets/gifs/v070_*.gif`). Unified minimum engine dependency floor at **`orbit-x2v >= 0.6.1`** (`OrbitX2VFastVAEDecode` + `[orbit:perf]`), and recommend **`orbit-x2v >= 0.7.0`** for `SageFP8`, `audio_drift_guard`, and automatic distilled StepCache protection.

- **SM120 `SageFP8` 注意力开关与蒸馏模型 `StepCache` 自动防护（`nodes.py`、`orbit_lifecycle.py`）**：
  - 在 `OrbitX2VLoadDiT` 与 `OrbitX2VLoadH3UNET` 接入 `sage_fp8_attention` 及受 `distilled_short_step_guard` 保护的 `step_cache_thresh`，为 Blackwell 显卡开启 `SageFP8` + 音画双流保护 `StepCache`，同时自动隔离 VSA 门控蒸馏模型（`FastH3-Omni`）及保守家族（`ltx2_av_dit`）。
  - 完成 RTX 5060 Ti Scene D（`276.89 s → 161.28 s`，端到端 **`1.72×`**，`28.42 dB` PSNR）与 Scene E（音画对话 **`1.67×`**、`6` 次防漂移否决）端到端闭环实测与 `+0.000 MiB` 卸载验证，并在 README 新增 MiniMax-H3 衍生家族 2×2 场景对比。最低引擎依赖已统一提升至 **`orbit-x2v >= 0.6.1`**，建议搭配 **`orbit-x2v >= 0.7.0`**。

## v0.6.1 — 2026-12-18

- **Adaptive Budget-Aware `OrbitX2VFastVAEDecode` Node & Dual Preview Workflow (`nodes.py`, `example_workflows/ui/orbitx2v_fast_vae_dual_preview.json`)**:
  - Added the `OrbitX2VFastVAEDecode` node (`auto` / `prefer_full_spatial` / `whole_clip` / `low_vram`, `vram_reserve_gb`, `max_retries`) backed by `orbit_x2v.vae_scheduler`, outputting `images` and rich JSON diagnostics (`decode_info_json`) alongside single-line `[orbit:perf]` telemetry.
  - Added Swiss Aperture light/dark vector branding (`assets/brand/`) and refreshed EN/ZH READMEs with `v0.6.1` FastVAE (`-28.9%` LTX-2.5; H3 90f `Comfy-Org INT8-ConvRot` VAE `3.85 s / 2.47 GiB` vs FP16 VAE `13.85 s / 5.40 GiB`) & 4-bit Multi-LoRA NVFP4 (`+3.7%`, no full-base dequantization on attach) highlights.
  - Minimum engine compatibility floor remains `orbit-x2v >= 0.5.4.1`; pair with **`orbit-x2v >= 0.6.1`** for `OrbitX2VFastVAEDecode` and `[orbit:perf]` telemetry.

- **自适应预算 `OrbitX2VFastVAEDecode` 节点与双预览工作流（`nodes.py`、`example_workflows/ui/orbitx2v_fast_vae_dual_preview.json`）**：
  - 新增 `OrbitX2VFastVAEDecode` 节点（支持 `auto` / `prefer_full_spatial` / `whole_clip` / `low_vram` 策略、`vram_reserve_gb` 与 `max_retries` 阶梯退避），输出解码图像与 `decode_info_json` 并打印 `[orbit:perf]` 零静默回退遥测。
  - 引入瑞士工业镜头风矢量 SVG 品牌标识（`assets/brand/`）并重构中英文 README 与效果演示区。最低引擎下限保持 `orbit-x2v >= 0.5.4.1`，建议搭配 **`orbit-x2v >= 0.6.1`** 使用完整 `v0.6.1` 特性。

## v0.6.0 — 2026-12-17

- **Ownership-Routed Residency & Single-Load Bypass (`orbit_lifecycle.py`, `nodes.py`)**:
  - Wired `ownership_mode` (`"auto"`, `"native"`, `"streamed"`) through loader nodes so models that fit within available VRAM resolve cleanly to native ComfyUI `ModelPatcher` (`residency_owner = "comfy_model_patcher"` or `"comfy_aimdo"`), while tight-VRAM workloads resolve to OrbitX2V 2-slot streaming (`residency_owner = "orbit_streamer"`).
  - Enabled header-first checkpoint inspection before weight materialization, eliminating double disk loads (`load_calls == 1`) across MiniMini-H3 SVDQ, LTX-2.5 22B SVDQ, HunyuanVideo 1.5 FP8, and Wan2.2 Fun-VACE 14B FP8.
  - Upgraded node diagnostics to `schema_version = 3` with honest `estimated_host_peak_mib` (`None` under native offload, rather than conflating streamer staging estimates with native ComfyUI offload) and `orbit_streamer_host_peak_mib`, plus added a 3-tier `_load_orbit_lifecycle_module()` fallback for direct `spec_from_file_location` plugin imports.
  - Added ComfyUI ownership routing, direct file-import isolation (`tests/conftest.py` CPU-mode init), and contract tests (`tests/test_v06_comfy_contracts.py`, `tests/test_v06_ownership_routing.py`) to GitHub Actions CI (`test-unit.yml` and `test-comfyui.yml`). Verified across Ubuntu/Windows `py3.11–3.13`, `min-engine-floor` (`orbit-x2v==0.5.4.1`), `ComfyUI v0.49.0` baseline probes, and multi-family physical RTX 5060 Ti 16 GB / RTX 3080 20 GB / CMP 90HX 10 GB runs. Pair with **`orbit-x2v >= 0.6.0`** for full v0.6.0 ownership routing and schema v3 diagnostics (minimum engine floor remains `>= 0.5.4.1`).

- **所有权路由与单次加载旁路（`orbit_lifecycle.py`、`nodes.py`）**：
  - 在加载节点接入 `ownership_mode`（`auto` / `native` / `streamed`）：显存充裕时直接交由 ComfyUI 原生 `ModelPatcher` / `aimdo` 托管，显存受限时自动切换为 OrbitX2V 双槽流式管理。
  - 引入基于文件头的预判旁路，在实例化权重前识别需求，使仅加载一次完整权重即可完成架构识别与所有权决策（`load_calls == 1`），已覆盖 MiniMini-H3 SVDQ、LTX-2.5 22B SVDQ、HunyuanVideo 1.5 FP8 与 Wan2.2 Fun-VACE 14B FP8。
  - 诊断 JSON 升级至 `schema_version = 3`，区分原生路径与流式路径的 `estimated_host_peak_mib` / `orbit_streamer_host_peak_mib` 上报（原生路径下不再误报流式预估值），补充 `spec_from_file_location` 直接导入插件时的按路径哈希三层 `orbit_lifecycle` 回退加载及异常清理，并通过 Ubuntu/Windows `py3.11–3.13`、`orbit-x2v==0.5.4.1` 最低兼容下限、`ComfyUI v0.49.0` 实测基线以及 RTX 5060 Ti / RTX 3080 / CMP 90HX 多显卡真机矩阵验证。建议搭配 **`orbit-x2v >= 0.6.0`** 获取完整的 v0.6.0 路由与架构特性（最低引擎下限保持 `>= 0.5.4.1`）。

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
