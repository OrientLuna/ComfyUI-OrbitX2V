<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="360">
  </picture>

  <h2>OrbitX2V for ComfyUI</h2>

  <p><strong>Run large video models directly in ComfyUI.</strong></p>

  <p>
    <a href="CHANGELOG.md">v0.6.1</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Install</a>
    &nbsp;·&nbsp;
    <a href="example_workflows/ui/orbitx2v_fast_vae_dual_preview.json"><strong>Download Sample Workflow</strong></a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>
</div>

- **Automatic VRAM management.** Keep `ownership_mode="auto"` to let ComfyUI manage weights when they fit, or stream blocks when memory is tight down to 10 GB GPUs.
- **Adaptive OOM-safe VAE decoding.** Drop in `OrbitX2VFastVAEDecode` to prioritize full-spatial temporal chunking over tiny spatial tiles with automatic OOM backoff.

<a id="demos"></a>

## Demos

### Stack two LoRAs on a 4-bit model: no OOM, 3.7% latency cost

Conventional LoRA loaders often dequantize 4-bit / NVFP4 weights back to BF16 (spiking VRAM until OOM) or require offline merging. OrbitX2V stacks multiple LoRAs dynamically right on quantized layers with essentially flat VRAM (MiniMini-H3-NVFP4 · RTX 5060 Ti · 16 GB):

| Base Model | +2 Stacked LoRAs |
| :---: | :---: |
| <img src="assets/gifs/v061_h3_nvfp4_base.gif" width="400" alt="NVFP4 Base Model"> | <img src="assets/gifs/v061_h3_nvfp4_2lora.gif" width="400" alt="NVFP4 Stacked LoRAs"> |
| 246.37 s · 12.11 GiB | **255.46 s · 12.03 GiB** |

[More model demos & visual comparisons →](https://github.com/OrientLuna/OrbitX2V#demos)

<a id="quickstart"></a>

## Quick Start

### 1. Install Nodes

Install `comfyui-orbitx2v` via ComfyUI-Manager, or clone and install into ComfyUI's exact Python environment:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
python -m pip install -U orbit-x2v
python -m pip install -r requirements.txt
```

Restart ComfyUI after installation.

<details>
<summary>Windows Portable Install</summary>

```powershell
.\python_embeded\python.exe -m pip install -U orbit-x2v
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt
```

</details>

### 2. Place Weights

```text
ComfyUI/models/
├── diffusion_models/
├── text_encoders/
├── vae/
└── loras/
```

[MiniMini-H3 Weights](https://huggingface.co/OrientLuna) · [NVFP4 Weights](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4)

### 3. Drop a Workflow onto Canvas

Download a JSON below, drag it into ComfyUI, pick your checkpoint, and queue:

| Example Workflow | Purpose |
| :--- | :--- |
| **[Fast VAE Dual Preview](example_workflows/ui/orbitx2v_fast_vae_dual_preview.json)** | Try adaptive VAE decoding |
| [MiniMini-H3 FL2VA](example_workflows/ui/minimini_h3_fl2va_16g.json) | 16 GB audio-video generation |
| [MiniMini-H3 NVFP4](example_workflows/ui/minimini_h3_nvfp4_blackwell_16g.json) | Blackwell quantized workflow |

[Browse all UI workflows →](example_workflows/ui/)

Keep default settings on first run; if you ever need to trace backend selection or fallback reasons, search `[orbit:perf]` in the console output.

<a id="hardware-weights"></a>

## Supported Models & Hardware

| VRAM | Verified Models &amp; Floor Examples |
| :--- | :--- |
| 10 GB (physical) | HunyuanVideo 1.5 (6.33 GiB), Wan2.2 A14B (7.02 GiB), MiniMini-H3 lightweight configs (8.40 GiB) |
| 12 GB* (simulated) | MiniMini-H3 FL2VA (8.08 GiB), NVFP4 FL2VA E2E pass (33/33 lifecycle stress tests) |
| 16 GB | MiniMini-H3, LTX-2.5 22B (1536 × 896 2-stage), LingBot-30B |
| 20–48 GB | Higher-resolution &amp; resident configurations |

\* Tiers marked `*` were measured under simulated VRAM caps on physical 16 GB GPUs. Inference requires CUDA.

[Full hardware matrix →](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/HARDWARE_MATRIX.md)

<a id="benchmarks"></a>

## Benchmarks

RTX 5060 Ti · 16 GB

| Benchmark | Baseline | Optimized | Change |
| :--- | ---: | ---: | ---: |
| LTX-2.5 22B VAE decode | 39.93 s | 28.40 s | **28.9% faster (VRAM −41.6%)** |
| MiniMax-H3 VAE decode | 13.85 s | 3.85 s | **3.60× (VRAM −54.3%)** |
| Quantized 2-LoRA stack | 246.37 s | 255.46 s | **+3.7% latency (0 dequant)** |

[Full low-VRAM floor, tight host RAM &amp; PSNR tables →](https://github.com/OrientLuna/OrbitX2V#benchmarks)

## Documentation

- [Canvas Workflows](example_workflows/ui/) · [API Prompts](example_workflows/api/)
- [OrbitX2V Inference Engine](https://github.com/OrientLuna/OrbitX2V)
- [Changelog](CHANGELOG.md)

<details>
<summary>FAQ</summary>

**How do I check who owns model residency?**

Inspect `memory.residency_owner` in `model_info_json`.

**Nothing happens when dragging a workflow into ComfyUI?**

Use JSONs from `example_workflows/ui/` in the UI; files under `example_workflows/api/` are for API prompts.

**Missing the Fast VAE node?**

Confirm both `ComfyUI-OrbitX2V` and `orbit-x2v` are updated to `v0.6.1` (`orbit-x2v >= 0.6.1`) and restart ComfyUI.

</details>

[Apache-2.0](LICENSE)
