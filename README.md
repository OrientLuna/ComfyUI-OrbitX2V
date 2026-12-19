<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="360">
  </picture>

  <h2>OrbitX2V for ComfyUI</h2>

  <p><strong>Run large video models directly in ComfyUI — up to 1.70× faster.</strong></p>

  <p>
    <a href="CHANGELOG.md">v0.8.0</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Install</a>
    &nbsp;·&nbsp;
    <a href="example_workflows/ui/orbitx2v_fast_vae_dual_preview.json"><strong>Download Sample Workflow</strong></a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/hero_v070_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/hero_v070_dark.png">
      <img src="assets/brand/hero_v070_dark.png"
           width="840"
           alt="Physical 10 GB GPU floor and 1.70x E2E speedup on RTX 5060 Ti in OrbitX2V">
    </picture>
  </a>
</div>

- **Runs end-to-end down to 10 GB VRAM.** Keep `ownership_mode="auto"` to let ComfyUI manage weights when they fit, or switch automatically to block streaming (verified on physical 10 GB GPUs across HunyuanVideo 1.5, Wan2.2 A14B, and MiniMini-H3).
- **Built for RTX 30 / 40 / 50 series &amp; UMA, with one-toggle speedup.** Every CUDA GPU benefits from audio-guarded `step_cache_thresh` and `OrbitX2VFastVAEDecode`; RTX 50 series GPUs additionally unlock `sage_fp8_attention` for up to 1.70× E2E speedup, while 4–8 step distilled checkpoints are guarded automatically.

<a id="demos"></a>

## Demos

### One RTX 5060 Ti (16 GB) across the full MiniMax-H3 derivative family

| MiniMini-H3-FL2VA NVFP4 (First-Last Audio-Video) | MiniMini-H3-Ref2VA NVFP4 (Character Ref + Dialogue) |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_v070.gif" width="400" alt="MiniMini-H3-FL2VA Coastal Viaduct Dawn"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="MiniMini-H3-Ref2VA Morning Terminal Dialogue"> |
| **164.09 s (1.70× E2E · 0 fallbacks)** — 20-step fast stack | **166.07 s (1.67× E2E · 6 audio vetoes)** — English lip-sync |

| FastH3-Omni (8-Step Distilled Audio-Video) | MiniMini-H3-NVFP4 + 2 LoRAs (Zero-Repack Stack) |
| :---: | :---: |
| <img src="assets/gifs/v070_fasth3_8step_dawn.gif" width="400" alt="FastH3-Omni 8-Step Guarded Output"> | <img src="assets/gifs/v061_h3_nvfp4_2lora.gif" width="400" alt="NVFP4 Zero-Repack 2-LoRA Stack"> |
| **109.11 s · 124 frames** — VSA &amp; short-step auto-guarded | **12.03 GiB flat (+3.7% latency)** — 2 LoRAs, 0 BF16 dequant |

The same node suite also includes **Regen2K 1080p 3-step refinement** and **pi-H3 DWD low-VRAM acceleration** (**8.40 GiB** E2E on a physical 10 GB GPU); [view baseline parity &amp; multi-family benchmarks →](https://github.com/OrientLuna/OrbitX2V#demos)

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

## Supported Models &amp; Hardware

| VRAM | Verified Models &amp; Floor Examples |
| :--- | :--- |
| 10 GB (physical GPU, comparable to RTX 3080 10 GB) | HunyuanVideo 1.5 (6.33 GiB), Wan2.2 A14B (7.02 GiB), MiniMini-H3 lightweight configs (8.40 GiB) |
| 12 GB* (simulated cap) | MiniMini-H3 FL2VA (8.08 GiB), NVFP4 FL2VA E2E pass (33/33 lifecycle stress tests) |
| 16 GB | MiniMini-H3, LTX-2.5 22B (1536 × 896 2-stage), LingBot-30B |
| 20–48 GB | Higher-resolution &amp; resident configurations |

\* Tiers marked `*` were measured under simulated VRAM caps on physical 16 GB GPUs. Inference requires CUDA.

[Full hardware matrix →](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/HARDWARE_MATRIX.md)

<a id="benchmarks"></a>

## Benchmarks

RTX 5060 Ti · 16 GB

| Benchmark | Baseline | Optimized | Change |
| :--- | ---: | ---: | :--- |
| MiniMini-H3 NVFP4 E2E (Scene D) | 278.27 s | **164.09 s** | **1.70× E2E (−41.0%, 0 fallbacks)** |
| MiniMini-H3 NVFP4 A+V (Scene E) | 276.93 s | **166.07 s** | **1.67× E2E (6 audio vetoes)** |
| LTX-2.5 22B VAE decode | 39.93 s | **28.40 s** | **28.9% faster (VRAM −41.6%)** |
| MiniMax-H3 VAE decode | 13.85 s | **3.85 s** | **3.60× (VRAM −54.3%)** |
| Quantized 2-LoRA stack | 246.37 s | **255.46 s** | **+3.7% latency (0 dequant)** |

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

**SageFP8 or StepCache did not skip steps on FastH3-Omni?**

That is intentional: `vsa_gate_active` and short-step distilled guards automatically protect 4–8 step checkpoints from quality degradation. Confirm both `ComfyUI-OrbitX2V` and `orbit-x2v` are on `v0.8.0` and restart ComfyUI.

</details>

[Apache-2.0](LICENSE)
