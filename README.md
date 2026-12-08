# ComfyUI-OrbitX2V (`v0.4.3`)

> **[中文安装与使用指南 / Chinese Guide](README_zh.md)**

Native ComfyUI custom nodes for **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)** — run engine co-designed **`MiniMini-H3` (`FL2VA` / `Ref2VA` / `Regen2K`)**, compatible **`MiniMax-H3`** family/community derivatives (including `H3-Image` / `P-H3` structural probing and LoRA workflows), and **`LingBot-Video-MoE`** directly inside ComfyUI across consumer GPUs, workstations, and unified-memory systems, or plan **`MAGI-2`** deployments on your canvas.

## Offline / China Mainland Quick Tips (国内与离线使用要点)

1. **Offline Local Model Placement (`MiniMini-H3` / `MiniMax-H3`)**: Place downloaded `.safetensors` checkpoints directly under `ComfyUI/models/diffusion_models/` (and clips under `ComfyUI/models/text_encoders/`, VAEs under `ComfyUI/models/vae/`) and select them in `OrbitX2VLoadH3UNET`.
2. **Dual-hosted `MiniMini-H3` downloads (HuggingFace + ModelScope)**: Grab `MiniMini-H3-FL2VA / Ref2VA / Regen2K` directly without proxies on **ModelScope** (`https://modelscope.cn/models/OrientLuna/MiniMini-H3-*`) or **HuggingFace** (`https://huggingface.co/OrientLuna/MiniMini-H3-*`):
   - **FL2VA**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **Ref2VA**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)
   - **Regen2K**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)
3. **Zero-proxy `LingBot-30B` HuggingFace mirror**: Switch `hf_mirror` right inside **`OrbitX2VLingBotLoader`** to **`https://hf-mirror.com (China Mirror)`** (or paste a pre-downloaded local folder path into `model_root` for 100% offline loading).
4. **Windows Portable ComfyUI (秋葉 / 绘世)**: Install dependencies with `.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt`.

## Hardware Tiers

| GPU + System RAM | Supported Models & Workloads | Measured Performance & Notes |
| :--- | :--- | :--- |
| **12–16 GB VRAM + 20–32 GB RAM** | **`MiniMini-H3-FL2VA / Ref2VA / Regen2K`** (`1024×576` A+V & `1080p` refine) + **`LingBot-30B`** (`832×480`, `25f`–`73f`, 3-shot) | Resident `11.5–15.5 GiB` (`MiniMini-H3`); **`1.61×` E2E / `1.70×` Stage-2** (`SageFP8 + StepCache 0.08`); `1080p` Stage-2 `keep=32` under `aimdo` (`is_dynamic=False`) peaks at **`12.68 GiB`** NVML (`-5.25 GiB` `VAEDecode` CUDA peak) |
| **24–48 GB VRAM + 32–64 GB RAM** *(Single / Dual GPU)* | **`MiniMini-H3`** (all variants + `1080p/2K` Regen2K) + **`LingBot-30B`** + **`MAGI-2 114B`** (`48 GB`) | Full 50-block resident; `576p` up to `80.1 s/video` (1× GPU) or **`89.64 videos/hr`** (2× GPU `DP=2`) |
| **128 GB+ Unified Memory** | **Full `MiniMini-H3` (including untiled `2K` Regen2K)** + **Zero-Swap `LingBot-30B`** | Automatic `uma_resident` policy (`49×` warm Stage-1 speedup, zero reload; ComfyUI default `DynamicVRAM` **`276.95 s`** FL2VA; **`1.84×`** `576p` E2E; **`1.10×` E2E / `1.20–1.23×` Attn** at `1080p`/`2K`) |

## Installation

### Option 1: ComfyUI-Manager / Comfy CLI
```bash
comfy node install comfyui-orbitx2v
```

### Option 2: Git Clone
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
# Also install SDNQ runtime if using LingBot-30B:
pip install git+https://github.com/Disty0/sdnq.git
```

### Runtime Requirements (Required for `MiniMini-H3`)

- Running `MiniMini-H3-Ref2VA v1.0` (which contains 128 `w3a8_int8` 8-entry codebook layers) requires **a ComfyUI release supporting `w3a8_int8`** AND **`comfy-kitchen >= 0.2.42`** (`pip install -U "comfy-kitchen>=0.2.42"`), plus **`orbit-x2v >= 0.4.3`**.
- On physical `16 GB` GPUs without `comfy_aimdo` DynamicVRAM enabled, launch ComfyUI with **`--reserve-vram 3.0`**–**`3.5`** (or `--lowvram`) when running multi-image `MiniMaxH3ReferenceToVideo` so 32B Qwen3-VL has enough headroom in Stage 1.
- The single-graph two-UNET `Regen2K` UI workflow (`minimini_h3_regen2k_1080p_balanced.json`) requires **`>32 GB` host RAM** (or active swap) when executed end-to-end inside one process; on `≤32 GB` / tight-memory setups, run Stage 1 and Stage 2 in separate ComfyUI runs (save the Stage-1 latent, clear models, then run Stage-2 `Regen2K` standalone or via `orbit-x2v dense --preset configs/minimini_h3_regen2k_svdq_16g.json`).
- **LingBot Host Memory Note**: `OrbitX2VLingBotLoader` / `OrbitX2VLingBotSampler` caches the VAE + CPU text encoder for interactive canvas re-runs (`~30 GB` host RAM recommended for `LingBot-30B`); on tighter `20–32 GB` host memory, use the 3-stage isolated `orbit-x2v run` CLI instead.

## Example Workflows (`example_workflows/`)

- **`example_workflows/ui/`**: Standard ComfyUI Canvas workflows (drag-and-drop directly into the browser).
- **`example_workflows/api/`**: Headless API Prompt JSONs (Dev Mode → *Load (API Format)* or `/prompt` queue scripts).

| Workflow File | Format | Description |
| :--- | :---: | :--- |
| [`example_workflows/ui/minimini_h3_fl2va_16g.json`](example_workflows/ui/minimini_h3_fl2va_16g.json) | UI Canvas | `MiniMini-H3-FL2VA v1.0` T2V / I2V / First-Last-Frame (`1024×576×124f` + 32 kHz audio) |
| [`example_workflows/ui/minimini_h3_ref2va_16g.json`](example_workflows/ui/minimini_h3_ref2va_16g.json) | UI Canvas | `MiniMini-H3-Ref2VA v1.0` Multi-image / AV reference (`MiniMaxH3ReferenceToVideo`) |
| [`example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json) | UI Canvas | `MiniMini-H3-Regen2K v1.0` `1080p` refinement + Fast 24L VAE + CJK/Hanzi schedule (`0.5, 0.3, 0.12, 0.0`) |
| [`example_workflows/ui/lingbot_30b_16g_t2v.json`](example_workflows/ui/lingbot_30b_16g_t2v.json) | UI Canvas | `LingBot-30B` MoE (`832×480` on `16 GB` GPU + `30–32 GB` RAM) |
| `example_workflows/api/minimini_h3_*_api.json` | API Prompt | Headless API equivalents for all three `MiniMini-H3` graphs |

## Included Nodes (`OrbitX2V`)

| Node | Purpose |
| :--- | :--- |
| **`OrbitX2VLoadH3UNET`** | Structurally loads heterogeneous pruned, mixed-precision, and SVDQuant checkpoints across **`MiniMini-H3`** and same-architecture **`MiniMax-H3`** derivatives (zero filename/SHA256 coupling via `ModelFamilyPlugin`), with rotational HDD sequential guard, GPU-assisted single-key LoRA patching with CPU OOM fallback & `ModelPatcherDynamic` clone/sibling backup restoration, `mlp_chunk_size`, lazy 2-slot `keep_gpu_blocks` block streaming (`-1` auto or `0..N` up to `64`, overriding `is_dynamic=False` so `VAEDecode` evicts cleanly), plus `sage_fp8_attention` and `step_cache_thresh` stacking with streamer |
| **`OrbitX2VLingBotLoader`** | Loads LingBot-Video-MoE with built-in `hf_mirror` selector, UMA-aware tiling policy, and single-slot eviction cache |
| **`OrbitX2VLingBotSampler`** | Runs isolated Text Encode → MoE Denoise → VAE Decode; outputs `[T, H, W, 3]` `float32` `IMAGE` batch + optional MP4 + JSON telemetry |
| **`OrbitX2VMagi2Planner`** | Pure-CPU capacity planner for MAGI-2 (`single` / `dual_pp`) |
| **`OrbitX2VHardwareProbe`** | Outputs vendor-agnostic `hardware_snapshot` (single/homogeneous/heterogeneous/UMA topology & `cgroup v2` headroom), `registered_plugins`, analytical OOM-safe `recommended_plans`, legacy `gpu_hardware` telemetry, and active `HF_ENDPOINT` |

## Troubleshooting FAQ

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: Unsupported quantization format: w3a8_int8` or `codebook must have shape (16,), got (8,)` | Older ComfyUI or `comfy-kitchen <= 0.2.40` lacks 8-entry `w3a8_int8` support | Upgrade ComfyUI to a `w3a8_int8`-capable version and run `pip install -U "comfy-kitchen>=0.2.42"` |
| Physical `16 GB` GPU OOMs inside `CLIPLoader` / multi-image `MiniMaxH3ReferenceToVideo` | Without `comfy_aimdo` DynamicVRAM, Stage-1 32B Qwen3-VL vision encoding needs extra reserved headroom | Start ComfyUI with `--reserve-vram 3.0`–`3.5` (or `--lowvram`); the `orbit-x2v` CLI sets this headroom automatically on 16G cards |
| Single-graph `minimini_h3_regen2k_1080p_balanced.json` gets OOM-killed on `≤32 GB` RAM | Holding both 32B Qwen3-VL, VAEs, and two UNETs simultaneously in one ComfyUI process exceeds `20–32 GB` host RAM without swap | Split Stage 1 (save latent) and Stage 2 `Regen2K` into separate graphs, enable host swap, or run via `orbit-x2v dense` CLI |
| Dragging `example_workflows/api/*.json` into browser fails | API prompt JSONs require Dev Mode | Use files in `example_workflows/ui/` for browser drag-and-drop |
| Download stalls or `ConnectTimeout` | Cannot reach `huggingface.co` directly | Select `https://hf-mirror.com (China Mirror)` in `hf_mirror` or enter a local folder path |
| `Missing 'orbit-x2v>=0.4.3'` | Core engine not installed or outdated in ComfyUI's Python | Run `pip install -U "orbit-x2v>=0.4.3"` in the **exact Python environment** running ComfyUI |
| Missing `lingbot_video` or `sdnq` | `sdnq` quantization package not installed | Run `pip install git+https://github.com/Disty0/sdnq.git` |
| VRAM error after switching resolution on `32 GB` PC | Previous workflow model remained resident | Enable `release_after = True` on `OrbitX2VLingBotSampler` or click ComfyUI **Free** |

## License

Apache-2.0 — see [LICENSE](LICENSE).
