<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="360">
  </picture>

  <h2>OrbitX2V for ComfyUI</h2>

  <p><strong>Generate video or video with audio in ComfyUI.</strong></p>

  <p>
    <a href="CHANGELOG.md">v0.9.0 (pre-release)</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">Install</a>
    &nbsp;·&nbsp;
    <a href="example_workflows/ui/orbitx2v_fast_vae_dual_preview.json"><strong>View Sample Workflow</strong></a>
    &nbsp;·&nbsp;
    <a href="README_zh.md">简体中文</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/comfy_hero_v090_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/comfy_hero_v090_dark.png">
      <img src="assets/brand/comfy_hero_v090_dark.png"
           width="840"
           alt="ComfyUI-OrbitX2V v0.9.0 Sol-Attn DiT-only benchmarks: RTX 5060 Ti 16 GB 249.89 s to 117.05 s, RTX 4090 D 24 GB 89.35 s to 42.82 s">
    </picture>
  </a>
</div>

- **Run ComfyUI workflows on 10 GB of physical VRAM.** With the default `ownership_mode="auto"`, ComfyUI manages the model when VRAM allows, and the node switches to block streaming when memory is tight. Tested on a 10 GB CMP 90HX with HunyuanVideo 1.5, Wan2.2 A14B, and MiniMini-H3 FL2VA.
- **Choose quantized weights for your GPU.** For RTX 30, 40, and 50 series GPUs and unified-memory devices, check the hardware matrix for compatible W4A8, INT8, or FP8 configurations. RTX 50 series users can also run the Blackwell NVFP4 workflow and enable SageFP8 attention.
- **Control sampling, sparse attention, and VAE decoding separately.** Choose `sparse_attention` (`Sol-Attn` / `SLA` / `VSA2`; note that sparse attention can alter composition and trajectories), tune AV StepCache with `step_cache_thresh` (4–8-step distilled models such as FastH3-Omni are protected automatically), and use `OrbitX2VFastVAEDecode` for adaptive VAE decoding.

<a id="demos"></a>

## Demos

### H3 Audio-Video Examples on RTX 5060 Ti 16 GB

| MiniMini-H3-FL2VA NVFP4 (First-Last A+V) | MiniMini-H3-Ref2VA NVFP4 (Character Ref + Dialogue) |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_v070.gif" width="400" alt="MiniMini-H3-FL2VA Coastal Viaduct Dawn"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="MiniMini-H3-Ref2VA Morning Terminal Dialogue"> |
| **164.09 s** · 832 × 480 · 124f · 20 steps | **166.07 s** · English lip-sync; audio guard vetoed 6 skips |

| FastH3-Omni (8-Step Distilled) | MiniMini-H3-NVFP4 + 2 LoRAs |
| :---: | :---: |
| <img src="assets/gifs/v070_fasth3_8step_dawn.gif" width="400" alt="FastH3-Omni 8-Step Output"> | <img src="assets/gifs/v061_h3_nvfp4_2lora.gif" width="400" alt="NVFP4 2-LoRA Stack"> |
| **109.11 s** · 124 frames · short-step guard triggered | 2 LoRAs: **255.46 s**, 12.03 GiB steady (246.37 s without LoRAs) |

Regen2K supports 1080p 3-step refinement. MiniMini-H3 FL2VA with pi-H3 DWD generated 22 frames on a 10 GB card in 50.73 s at 8.40 GiB sampling peak. [Reference strips &amp; model benchmark table →](https://github.com/OrientLuna/OrbitX2V#demos)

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
<summary>Windows Portable: after cloning the node, run from the root folder containing `python_embeded`</summary>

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

[Browse OrientLuna Checkpoints](https://huggingface.co/OrientLuna) · [MiniMini-H3-NVFP4](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4)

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

| VRAM | Verified Models &amp; Configs |
| :--- | :--- |
| 10 GB (physical CMP 90HX) | HunyuanVideo 1.5 (6.33 GiB), Wan2.2 A14B (7.02 GiB), MiniMini-H3 FL2VA 56f (7.46 GiB) / +DWD 22f (8.40 GiB) |
| 12 GB* (16 GB GPU capped to 12 GB) | MiniMini-H3 FL2VA (8.08 GiB), NVFP4 FL2VA (33/33 tests passed) |
| 16 GB | MiniMini-H3, LTX-2.5 22B (1536 × 896 2-stage), LingBot-30B |
| 24 GB (RTX 4090 D) | TriPrism 8-step 960 × 544 (98.77 s), LTX-2.5 22B 768 × 448 (83.86 s) |

\* Tiers marked `*` were measured under simulated VRAM caps on physical 16 GB GPUs. Inference requires CUDA.

[Full hardware matrix →](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/HARDWARE_MATRIX.md)

<a id="benchmarks"></a>

## Benchmarks

RTX 5060 Ti · 16 GB

### LoRA Attach, DiT Sampling, and VAE Decode

| Test | Config A | Config B | Scope |
| :--- | ---: | ---: | :--- |
| 4-bit base LoRA attach | No LoRA: 246.37 s (12.11 GiB) | 2 LoRAs: **255.46 s (12.03 GiB)** | +3.7% runtime, no full-base dequantization on attach |
| MiniMini-H3 FL2VA NVFP4 (124f, 20 steps) | 249.89 s (SDPA) | **197.02 s (SageFP8)** | DiT sampling only |
| LTX-2.5 22B tiled VAE decode (1536×896, 97f) | 39.93 s (14.77 GiB) | **28.40 s (8.63 GiB)** | VAE decode only (−28.9% time, −41.6% decode VRAM) |

### MiniMini-H3 NVFP4 End-to-End Time

| Test | FP16 VAE Baseline | SageFP8 + AV StepCache + Comfy-Org INT8-ConvRot VAE | Notes |
| :--- | ---: | ---: | :--- |
| Scene D (FL2VA, 832×480, 124f, 20 steps) | 278.27 s | **164.09 s** | End to end |
| Scene E (Ref2VA, 832×480, 124f, 20 steps) | 276.93 s | **166.07 s** | End to end, audio guard vetoed 6 skips |

*H3, 90 frames, VAE decode only*: FP16 VAE takes 13.85 s / 5.40 GiB; Comfy-Org INT8-ConvRot VAE takes 3.85 s / 2.47 GiB.

[Full low-VRAM runs, tight host RAM &amp; PSNR tables →](https://github.com/OrientLuna/OrbitX2V#benchmarks)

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

**Why did FastH3-Omni not skip steps after enabling AV StepCache?**

4–8-step distilled workflows can trigger short-step protection. Check `[orbit:perf]` logs to inspect the protection state for that run. Confirm `ComfyUI-OrbitX2V` is on `v0.8.0` with `orbit-x2v >= 0.8.0`, then restart ComfyUI.

</details>

[Apache-2.0](LICENSE)
