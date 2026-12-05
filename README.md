# ComfyUI-OrbitX2V (`v0.4.0`)

> **[中文安装与使用指南 / Chinese Guide](README_zh.md)**

Native ComfyUI custom nodes for **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)** — run engine co-designed **`MiniMini-H3` (`FL2VA` / `Ref2VA` / `Regen2K`)**, compatible **`MiniMax-H3`** family checkpoints, and **`LingBot-Video-MoE`** directly inside ComfyUI across consumer GPUs, workstations, and unified-memory systems, or plan **`MAGI-2`** deployments on your canvas.

## China Mainland Creators Quick Tips (国内使用要点)

1. **Dual-hosted `MiniMini-H3` downloads (HuggingFace + ModelScope)**: Grab `MiniMini-H3-FL2VA / Ref2VA / Regen2K` directly without proxies on **ModelScope** (`https://modelscope.cn/models/OrientLuna/MiniMini-H3-*`) or **HuggingFace** (`https://huggingface.co/OrientLuna/MiniMini-H3-*`):
   - **FL2VA**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **Ref2VA**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)
   - **Regen2K**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)
2. **Zero-proxy `LingBot-30B` HuggingFace mirror**: Switch `hf_mirror` right inside **`OrbitX2VLingBotLoader`** to **`https://hf-mirror.com (China Mirror)`** (or paste a pre-downloaded local folder path into `model_root` for 100% offline loading).
3. **Windows Portable ComfyUI (秋葉 / 绘世)**: Install dependencies with `.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt`.

## Hardware Tiers

| GPU + System RAM | Supported Models & Workloads | Notes |
| :--- | :--- | :--- |
| **12–16 GB VRAM + 32 GB RAM** *(RTX 4060 Ti 16G / 5060 Ti 16G)* | **`MiniMini-H3-FL2VA / Ref2VA / Regen2K`** (`1024×576` A+V & `1080p` refine) + **`LingBot-30B`** (`832×480`, `25f`–`73f`, 3-shot) | Resident `11.5–12.2 GiB` (`MiniMini-H3`); `20.24 GiB` cgroup peak, zero swap (`LingBot-30B`) |
| **24 GB VRAM + 32 GB RAM** *(RTX 3090 / 4090 24G)* | **`MiniMini-H3` (all variants + `1080p` Regen2K)** + **`LingBot-30B`** | Higher Tier-1 residency and full 50-block resident Regen2K |
| **1× or 2× 48 GB VRAM + 32–64 GB RAM** | **`MAGI-2-preview 114B NVFP4`** (`540p` 10s audio+video) | Practical production floor for 114B audio-video |
| **128 GB Unified Memory** *(DGX Spark GB10)* | **Full `MiniMini-H3` (`2K` Regen2K)** + **Zero-Swap `LingBot-30B`** | Automatic `uma_resident` policy via `orbit-x2v` |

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

## Example Workflows (`example_workflows/`)

| Workflow File | Model | Description |
| :--- | :--- | :--- |
| [`example_workflows/minimini_h3_fl2va_16g.json`](example_workflows/minimini_h3_fl2va_16g.json) | `MiniMini-H3-FL2VA v1.0` | API workflow for T2V / I2V / First-Last-Frame (`1024×576×124f` + 32 kHz audio) |
| [`example_workflows/minimini_h3_ref2va_16g.json`](example_workflows/minimini_h3_ref2va_16g.json) | `MiniMini-H3-Ref2VA v1.0` | API workflow for multi-image / image+audio reference conditioning (`MiniMaxH3ReferenceToVideo`) |
| [`example_workflows/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/minimini_h3_regen2k_1080p_balanced.json) | `MiniMini-H3-Regen2K v1.0` | API workflow for `1080p` Stage-2 refinement with CJK/Hanzi signage preservation (`sigmas = 0.5, 0.3, 0.12, 0.0`) |
| [`example_workflows/lingbot_30b_16g_t2v.json`](example_workflows/lingbot_30b_16g_t2v.json) | `LingBot-30B` | UI workflow running 30B MoE on `16 GB` GPU + `30–32 GB` RAM |

## Included Nodes (`OrbitX2V`)

| Node | Purpose |
| :--- | :--- |
| **`OrbitX2VLoadH3UNET`** | Loads heterogeneous pruned, mixed-precision, and SVDQuant checkpoints across **`MiniMini-H3`** and compatible **`MiniMax-H3`** models, with parallel mmap loading and optional activation chunking |
| **`OrbitX2VLingBotLoader`** | Loads LingBot-Video-MoE with built-in `hf_mirror` selector, UMA-aware tiling policy, and single-slot eviction cache |
| **`OrbitX2VLingBotSampler`** | Runs isolated Text Encode → MoE Denoise → VAE Decode; outputs `[T, H, W, 3]` `float32` `IMAGE` batch + optional MP4 + JSON telemetry |
| **`OrbitX2VMagi2Planner`** | Pure-CPU capacity planner for MAGI-2 (`single` / `dual_pp`) |
| **`OrbitX2VHardwareProbe`** | Inspects local GPU VRAM, host RAM, cgroup headroom, UMA detection/policy, and active `HF_ENDPOINT` |

## License

Apache-2.0 — see [LICENSE](LICENSE).
