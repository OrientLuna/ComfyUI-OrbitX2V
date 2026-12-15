# ComfyUI-OrbitX2V

## v0.5.4.1 — 2026-12-15

- The loaders now check whether Dynamic VRAM is active for the current model before delegating memory management to ComfyUI.
- Pair with `orbit-x2v 0.5.4.1` for the Windows loading and SVDQuant prefetch fixes. Restart ComfyUI after updating both components. On 10 GB GPUs, keep `keep_gpu_blocks = -1` (automatic).

- 加载节点会先检查当前模型是否启用动态显存管理，再决定是否交由 ComfyUI 管理显存。
- 配合 `orbit-x2v 0.5.4.1` 修复 Windows 加载和 SVDQuant 预取报错。更新引擎与节点后请重启 ComfyUI。10 GB 显卡建议保留 `keep_gpu_blocks = -1`（自动）。
