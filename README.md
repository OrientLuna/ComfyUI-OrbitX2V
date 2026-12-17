# ComfyUI-OrbitX2V (`v0.6.0`)

> **[中文安装与使用指南 / Chinese Guide](README_zh.md)** · [Release notes](CHANGELOG.md) · [Engine `v0.6.0` Notes](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/RELEASE_NOTES_v0.6.0.md)

Native ComfyUI custom nodes for **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)**—run co-designed **`MiniMini-H3`** (`FL2VA` / `Ref2VA v1.1` / `Regen2K`, **`pi-H3` 2/4-step + DWD** & **`Plato's Key` `Qwen3.5-9B/2B` INT8 encoders**), **`FastH3-Omni`**, **`Sulphur-3`**, **`TriPrism`**, **`Wan2.2 A14B` / `VACE`**, **`HunyuanVideo 1.5`**, **`LTX-2.5 22B` (`16 GB` & `48 GB`)**, and **`LingBot-Video-MoE`** directly in ComfyUI, or plan **`MAGI-2`** deployments on your canvas.

## Offline / Mirror Setup Tips & Companion Weights

1. **Zero-Config Auto-Discovery & Placement**:
   - Place diffusion models in `ComfyUI/models/diffusion_models/`, text encoders (`Qwen3.5-9B/` + `pk_lora_vision*.safetensors`, `Qwen3-VL-8B-Instruct/` + `mmh3-8b-ClipProj-v3.1-mlp.safetensors`, or `qwen3vl_32b_*.safetensors`) in `ComfyUI/models/text_encoders/`, VAEs in `ComfyUI/models/vae/`, and `pi-H3` adapters (`pi_h3_1_5_4step_dwd_adapter/`) in `ComfyUI/models/loras/`.
   - Leave `donor_model_path` / `projection_path` empty on `OrbitX2VLoadTextEncoder` and set `adapter_name="auto"` (or `"none"`) on `OrbitX2VApplyPiH3Adapter` to auto-discover companion weights—or get bilingual download hints if missing.
2. **Public Companion Weight Sources** *(no private uploads needed)*:
   - **`MiniMini-H3`** (`FL2VA` / `Ref2VA` / `Regen2K` + `Fast 24L VAE`): [HuggingFace `OrientLuna`](https://huggingface.co/OrientLuna) · [ModelScope `OrientLuna`](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **`pi-H3` 4-Step + DWD**: [`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3) (`https://hf-mirror.com/Lakonik/pi-H3`)
   - **`Qwen3-VL-8B` + `ClipProj-v3.1` (`10 GB` T2V)**: [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3)
   - **`Wan2.2 A14B FP8` VAE Pairing**: Always pair `Wan2.2 14B` with 16-channel **`wan_2.1_vae.safetensors`** (do **not** use 48-channel `wan2.2_vae.safetensors`, which is only for Wan2.2 5B). `OrbitX2VLoadDiT` emits this reminder automatically in `model_info_json` and ComfyUI logs.
3. **`LingBot-30B` mirror or offline path**: Select `https://hf-mirror.com (China Mirror)` in `OrbitX2VLingBotLoader`, or pass a local trusted directory to `model_root`.
4. **Windows Portable ComfyUI**: Install with `.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt`. Fully restart ComfyUI after updating.

## Hardware Tiers

| Hardware Tier | Supported Models | Typical Behavior & Verified Highlights |
| :--- | :--- | :--- |
| **10–16 GB VRAM + 20–32 GB RAM** | `MiniMini-H3` (`576p` A+V / `pi-H3 DWD` / `1080p` refine), `Wan2.2 A14B FP8`, `HunyuanVideo 1.5 FP8`, `LingBot-30B` (`12 GB*+`) | **`10 GB`**: `MiniMini-H3 + pi-H3 DWD` T2V short clip (`0.9s` A+V, `8.40 GiB` auto `9/50`), `Wan2.2 A14B` `480p×33f` dual-expert (`7.02 GiB` Stage-2), `HunyuanVideo 1.5` `480p×33f` (`6.33 GiB` Stage-2 / `159.8s`); **`12 GB*`**: `MiniMini-H3 576p` (`11.44 GiB`), `LingBot-30B` (`10.0 GiB`); **`16 GB`**: `576p` `5s`/I2V in `11.5–15.5 GiB` (`1.61×` E2E), `1080p` Stage-2 `12.68 GiB` |
| **20–48 GB VRAM + 32–64 GB RAM** | `MiniMini-H3` (+ `pi-H3 DWD` / `1080p/2K`), `HunyuanVideo 1.5 FP8`, `Wan2.2 A14B`, `LTX-2.5 22B INT8` (`48 GB` E2E), `LingBot-30B`, `MAGI-2` (`48 GB`) | **`20 GB`**: `MiniMini-H3 576p×124f + pi-H3 DWD` Stage-1 auto `32B` unload (`16.86 GiB`) + Stage-2 (`26/50`, `15.52 GiB`); **`24 GB*`**: Official `MiniMax-H3` (`23.77 GiB`); **`48 GB`**: `MiniMini-H3` **`2.18×`** (`4.36×` `DP=2`), `LTX-2.5 22B` A+V E2E (`20.29 GiB`, `3.47 it/s`), `UlyssesSP SP=2` **`1.671×`** |
| **128 GB+ Unified Memory (UMA)** | Full `MiniMini-H3` (incl. untiled `2K`), zero-swap `LingBot-30B` | Automatic `uma_resident`; **`1.84×`** at `576p` and **`1.10×`** untiled `1080p`/`2K` |

\* Measured under simulated VRAM cap on physical 16 GB hardware. For `LTX-2.5 22B` (`16 GB` 2-Stage & `48 GB`), `mixed_w6_w4_svdq32` + official `Gemma-4-12B INT8-ConvRot` is verified E2E on physical **RTX 5060 Ti 16G** (`14.51 GiB` Base -> `x2 Spatial Upscaler` -> `13.95 GiB` `1536×1024×97` Refine -> `4.35 GiB` Tiled VAE, `17.01 GiB` peak RSS).
### Planned Support (Roadmap)
- **Non-CUDA Backends (`ROCm` / `NPU` / `MPS` / `XPU`)**: Currently unavailable (abstraction contracts only).

## Installation

```bash
# Option 1: ComfyUI-Manager / Comfy CLI
comfy node install comfyui-orbitx2v

# Option 2: Git clone
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
# Optional: enable bitsandbytes NF4 for 10 GB Qwen3-VL-8B encoders:
pip install bitsandbytes
# Also install SDNQ runtime for LingBot-30B:
pip install git+https://github.com/Disty0/sdnq.git
```

### Runtime Requirements

- Core engine dependency: **`orbit-x2v >= 0.6.0`** recommended for `ownership_mode` residency routing, single weight-load header bypass, and `schema_version = 3` diagnostics (minimum compatibility floor remains `>= 0.5.4.1`, with `comfy-kitchen >= 0.2.42`).
- MiniMini-H3 checkpoints containing `w3a8_int8` layers require a ComfyUI build that supports that format.
- On 10 GB GPUs, leave `keep_gpu_blocks = -1` (automatic) to reserve VRAM for sampling.
- Primary accelerator execution targets **CUDA**; non-CUDA accelerator backends (`ROCm` / `NPU` / `MPS` / `XPU`) are currently unavailable (abstraction contracts only).
- We recommend **more than 32 GB of system RAM** for two-UNET Regen2K workflows. To reduce memory use, save the latent between stages or run `orbit-x2v dense`.
- `OrbitX2VLingBotLoader` / `Sampler` keeps VAE/encoder cached in host RAM (`~30 GB` recommended) for interactive reruns; for tighter `20–32 GB` hosts, use `orbit-x2v run` CLI.

## Example Workflows (`example_workflows/`)

- **`example_workflows/ui/`**: Drag-and-drop directly into ComfyUI Canvas.
- **`example_workflows/api/`**: Headless API prompts (Dev Mode → *Load (API Format)*).

| Workflow File | Format | Description |
| :--- | :---: | :--- |
| [`example_workflows/ui/minimini_h3_fl2va_16g.json`](example_workflows/ui/minimini_h3_fl2va_16g.json) | UI Canvas | `MiniMini-H3-FL2VA v1.1` T2V / I2V / First-Last-Frame (`1024×576×124f` + 32 kHz audio) |
| [`example_workflows/ui/minimini_h3_fidelity_native_lora.json`](example_workflows/ui/minimini_h3_fidelity_native_lora.json) | UI Canvas | `MiniMini-H3` with stock `LoraLoaderModelOnly` zero-repack bypass & `fidelity_32b` encoder |
| [`example_workflows/ui/minimini_h3_tight_vram_pi_h3_dwd.json`](example_workflows/ui/minimini_h3_tight_vram_pi_h3_dwd.json) | UI Canvas | Tight-VRAM `10 GB` `MiniMini-H3` (`Qwen3-VL-8B` NF4/INT8 encoder + `pi-H3` 4-step DWD head) |
| [`example_workflows/ui/minimini_h3_platos_key_qwen35_9b_12g.json`](example_workflows/ui/minimini_h3_platos_key_qwen35_9b_12g.json) | UI Canvas | `12 GB+` `MiniMini-H3 FL2VA v1.1` + auto-discovered `Plato's Key` (`Qwen3.5-9B INT8`) + `pi-H3` 4-step DWD |
| [`example_workflows/ui/fasth3_omni_8step_16g.json`](example_workflows/ui/fasth3_omni_8step_16g.json) | UI Canvas | `MiniMini-H3-FastOmni` (`W4A8+SVDQ32`) 8-step decoupled video/audio shifts via `OrbitX2VApplyFastH3Preset` (`16 GB+`, `12 GB*` w/ `Plato's Key`) |
| [`example_workflows/ui/minimini_h3_triprism_8step_16g.json`](example_workflows/ui/minimini_h3_triprism_8step_16g.json) | UI Canvas | `MiniMini-H3-TriPrism` (`Mixed-W6W4+SVDQ32`) 8-step CFG-free generation (`16 GB+`, `12 GB*` w/ `Plato's Key`) |
| [`example_workflows/ui/minimini_h3_nvfp4_blackwell_16g.json`](example_workflows/ui/minimini_h3_nvfp4_blackwell_16g.json) | UI Canvas | `MiniMini-H3-NVFP4` Blackwell `sm_120` 20-step FL2VA / Ref2VA workflow (`16 GB`, `12 GB*` FL2VA w/ `Plato's Key`) |
| [`example_workflows/ui/minimini_ltx25_22b_16g_2stage.json`](example_workflows/ui/minimini_ltx25_22b_16g_2stage.json) | UI Canvas | `MiniMini-LTX2.5-22B` (`Mixed-W6W4+SVDQ32` + `Gemma-4-12B INT8-ConvRot`) 2-stage x2 `1024p` pipeline (`16 GB+`) |
| [`example_workflows/ui/wan22_tight_vram_zero_swap_stream.json`](example_workflows/ui/wan22_tight_vram_zero_swap_stream.json) | UI Canvas | `Wan2.2 14B` zero-swap tight-RAM/VRAM 2-slot block streaming |
| [`example_workflows/ui/wan22_fun_vace_w4a8_16g.json`](example_workflows/ui/wan22_fun_vace_w4a8_16g.json) | UI Canvas | `Wan2.2-Fun-VACE-A14B` dual-expert Pure W4A8 16 GB workflow (`stepcache_auto`) |
| [`example_workflows/ui/minimini_h3_image_16g.json`](example_workflows/ui/minimini_h3_image_16g.json) | UI Canvas | `MiniMax-H3-Image` (`--task image`) generation workflow (`minimini_h3_image_16g_api.json` for API) |
| [`example_workflows/ui/minimini_h3_ref2va_16g.json`](example_workflows/ui/minimini_h3_ref2va_16g.json) | UI Canvas | `MiniMini-H3-Ref2VA v1.1` Full-Width `50B` Multi-image / AV reference |
| [`example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json) | UI Canvas | `MiniMini-H3-Regen2K v1.1` `1080p` refine + Fast 24L VAE |
| [`example_workflows/ui/lingbot_30b_16g_t2v.json`](example_workflows/ui/lingbot_30b_16g_t2v.json) | UI Canvas | `LingBot-30B` (`832×480` on `16 GB` GPU) |
| `example_workflows/api/minimini_h3_*_api.json` | API Prompt | Headless API equivalents for `MiniMini-H3` video & image graphs |

## Included Nodes (`OrbitX2V`)

| Node | Purpose |
| :--- | :--- |
| **`OrbitX2VLoadH3UNET`** / **`OrbitX2VLoadDiT`** | Supports explicit `ownership_mode` (`auto` / `native` / `streamed`), header-first single weight-load bypass, native `ModelPatcher`/`aimdo` delegation or 2-slot block streaming, encoder offload, `Wan2.2-VACE` hint caching, and `schema_version = 3` diagnostics. |
| **`OrbitX2VLoadTextEncoder`** | Dual-mode Stage-1 encoder (`auto` / `fidelity_32b` / `lightweight_plato`; `unload_after_encode` `auto`/`stage_end`/`always`/`never` controls encoder reuse) with recursive auto-discovery for `Qwen3.5-9B/2B + pk_lora_vision` and `Qwen3-VL-8B + ClipProj` |
| **`OrbitX2VLoRALoader`** / **`OrbitX2VApplySVDQuantLoRA`** | Zero-repack runtime `LoRA / LoCon / LoHa / LoKr / DoRA` loader & ComfyUI hybrid bypass (zero-copy `.t()` + fused `addmm_`) |
| **`OrbitX2VApplyPiH3Adapter`** | Applies `pi-H3` 2/4-step & `DWD` pixel head with recursive `ComfyUI/models/loras/` auto-discovery (`adapter_name="auto"`/`"none"`), live `comfy_kitchen` backend probing, external CUDA VRAM checkpoints, and full adapter/DWD `keep_gpu_blocks` auto-rebalance |
| **`OrbitX2VApplyFastH3Preset`** | Configures decoupled video/audio shift sigmas (`video_shift=12.0`, `audio_shift=3.0`), `guidance_scale=1.0`, `omni_8step`/`preview_4step` detection from keys/metadata, and VSA-to-Dense automatic fallback |
| **`OrbitX2VLingBotLoader`** / **`OrbitX2VLingBotSampler`** | Loads and samples `LingBot-Video-MoE` with built-in mirror switching and `release_after` cleanup |
| **`OrbitX2VMagi2Planner`** | Pure-CPU slot planner for `MAGI-2` (`single` / `dual_pp`) |
| **`OrbitX2VHardwareProbe`** | Probes hardware topology, registered plugins, OOM-safe recommendations, and active `HF_ENDPOINT` |

## Troubleshooting FAQ

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: Unsupported quantization format: w3a8_int8` or `codebook must have shape (16,), got (8,)` | Outdated ComfyUI or `comfy-kitchen <= 0.2.40` | Upgrade ComfyUI to a `w3a8_int8`-capable version and run `pip install -U "comfy-kitchen>=0.2.42"` |
| Stage-3 `MiniMaxH3VideoVAE` OOM on `≤20 GB` GPUs (`decode_tiled`) | Upstream ComfyUI `MiniMaxH3VideoVAE.decode_tiled` currently ignores tiling on long frames | Enable `pi-H3 DWD` via `OrbitX2VApplyPiH3Adapter` to bypass Video VAE, or shorten frame count / resolution |
| `16–20 GB` GPU OOMs inside `CLIPLoader` + `MiniMaxH3ImageToVideo` | Stock `CLIPLoader` + Video VAE co-reside during Stage 1 | Use `OrbitX2VLoadTextEncoder(unload_after_encode="auto")`, or launch ComfyUI with `--reserve-vram 3.0`–`3.5` |
| Single-graph `minimini_h3_regen2k_1080p_balanced.json` OOM-killed on `≤32 GB` RAM | Dual-UNET + encoders simultaneously exceed host RAM without swap | Split Stage 1 & Stage 2 into separate runs, enable swap, or use `orbit-x2v dense` |
| Dragging `example_workflows/api/*.json` into browser fails | API prompts require Dev Mode | Use `example_workflows/ui/` for browser drag-and-drop |
| Download stalls or `ConnectTimeout` | Cannot reach `huggingface.co` directly | Select `https://hf-mirror.com (China Mirror)` in `hf_mirror` or pass a local path |
| `Missing 'orbit-x2v>=0.5.4.1'` | Core engine not installed or outdated in ComfyUI's Python | Run `python -m pip install -U orbit-x2v` in the **exact Python environment** running ComfyUI and restart (`0.5.4.1` is the minimum baseline floor; `>=0.6.0` unlocks all v0.6.0 features) |
| Missing `lingbot_video` or `sdnq` | `sdnq` runtime not installed | Run `pip install git+https://github.com/Disty0/sdnq.git` |
| VRAM error after switching resolution on `32 GB` host | Previous workflow weights stayed resident | Enable `release_after = True` on `OrbitX2VLingBotSampler` or click ComfyUI **Free** |

## License

Apache-2.0 — see [LICENSE](LICENSE).
