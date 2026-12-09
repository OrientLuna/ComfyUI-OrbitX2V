# ComfyUI-OrbitX2V (`v0.4.3`)

> **[中文安装与使用指南 / Chinese Guide](README_zh.md)**

Native ComfyUI custom nodes for **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)**—run co-designed **`MiniMini-H3` (`FL2VA` / `Ref2VA` / `Regen2K`)**, compatible **`MiniMax-H3`** family derivatives, and **`LingBot-Video-MoE`** directly in ComfyUI, or plan **`MAGI-2`** deployments on your canvas.

## Offline / Mirror Setup Tips

1. **Offline Local Checkpoints (`MiniMini-H3` / `MiniMax-H3`)**: Place `.safetensors` files under `ComfyUI/models/diffusion_models/` (`text_encoders/` / `vae/` as needed) and select them in `OrbitX2VLoadH3UNET`.
2. **Dual-hosted `MiniMini-H3` downloads**: Available without proxies on both HuggingFace and ModelScope:
   - **FL2VA**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **Ref2VA**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)
   - **Regen2K**: [HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) · [ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)
3. **`LingBot-30B` mirror or offline path**: Select `https://hf-mirror.com (China Mirror)` in `OrbitX2VLingBotLoader`, or pass a local trusted directory to `model_root`.
4. **Windows Portable ComfyUI**: Install with `.\python_embeded\python.exe -m pip install -r ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt`.

## Hardware Tiers

| Hardware Tier | Supported Models | Typical Performance |
| :--- | :--- | :--- |
| **12–16 GB VRAM + 20–32 GB RAM** | `MiniMini-H3` (`576p` A+V & `1080p` refine), `LingBot-30B` | `11.5–15.5 GiB` at `576p` on `16 GB` (**`1.61×`** via `SageFP8 + StepCache`); **`12.68 GiB`** in `1080p` Stage-2; `12 GB*` streaming `9.02–11.44 GiB` |
| **24–48 GB VRAM + 32–64 GB RAM** | `MiniMini-H3` (incl. `1080p/2K`), `LingBot-30B`, `MAGI-2 114B` (`48 GB`) | `24 GB*` runs `19.5G INT8` (`23.77 GiB`); `48 GB` resident hits **`2.18×`** vs `v0.4.0` (**`4.36×`** `DP=2`) |
| **128 GB+ Unified Memory (UMA)** | Full `MiniMini-H3` (incl. untiled `2K`), zero-swap `LingBot-30B` | Automatic `uma_resident`; **`1.84×`** at `576p` and **`1.10×`** untiled `1080p`/`2K` |

\* Measured under simulated VRAM cap.

## Installation

```bash
# Option 1: ComfyUI-Manager / Comfy CLI
comfy node install comfyui-orbitx2v

# Option 2: Git clone
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
# Also install SDNQ runtime for LingBot-30B:
pip install git+https://github.com/Disty0/sdnq.git
```

### Runtime Requirements

- Running `MiniMini-H3-Ref2VA v1.0` (`w3a8_int8`) requires a **ComfyUI release supporting `w3a8_int8`**, **`comfy-kitchen >= 0.2.42`**, and **`orbit-x2v >= 0.4.3`**.
- On `16 GB` GPUs without `comfy_aimdo` DynamicVRAM enabled, start ComfyUI with `--reserve-vram 3.0`–`3.5` when running multi-image `MiniMaxH3ReferenceToVideo`.
- The single-process two-UNET `Regen2K` UI workflow needs **`>32 GB` host RAM** (or swap); on `≤32 GB` systems, run Stage 1 (save latent) and Stage 2 separately, or use `orbit-x2v dense`.
- `OrbitX2VLingBotLoader` / `Sampler` keeps VAE/encoder cached in host RAM (`~30 GB` recommended) for interactive reruns; for tighter `20–32 GB` hosts, use `orbit-x2v run` CLI.

## Example Workflows (`example_workflows/`)

- **`example_workflows/ui/`**: Drag-and-drop directly into ComfyUI Canvas.
- **`example_workflows/api/`**: Headless API prompts (Dev Mode → *Load (API Format)*).

| Workflow File | Format | Description |
| :--- | :---: | :--- |
| [`example_workflows/ui/minimini_h3_fl2va_16g.json`](example_workflows/ui/minimini_h3_fl2va_16g.json) | UI Canvas | `MiniMini-H3-FL2VA v1.0` T2V / I2V / First-Last-Frame (`1024×576×124f` + 32 kHz audio) |
| [`example_workflows/ui/minimini_h3_ref2va_16g.json`](example_workflows/ui/minimini_h3_ref2va_16g.json) | UI Canvas | `MiniMini-H3-Ref2VA v1.0` Multi-image / AV reference |
| [`example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json) | UI Canvas | `MiniMini-H3-Regen2K v1.0` `1080p` refine + Fast 24L VAE |
| [`example_workflows/ui/lingbot_30b_16g_t2v.json`](example_workflows/ui/lingbot_30b_16g_t2v.json) | UI Canvas | `LingBot-30B` (`832×480` on `16 GB` GPU) |
| `example_workflows/api/minimini_h3_*_api.json` | API Prompt | Headless API equivalents for all three `MiniMini-H3` graphs |

## Included Nodes (`OrbitX2V`)

| Node | Purpose |
| :--- | :--- |
| **`OrbitX2VLoadH3UNET`** | Structurally loads `MiniMini-H3` and compatible `MiniMax-H3` checkpoints with `keep_gpu_blocks` streaming (`-1` auto or `0..64`), HDD sequential loading guard, dynamic LoRA, `mlp_chunk_size`, plus `SageFP8` and `StepCache` acceleration |
| **`OrbitX2VLingBotLoader`** | Loads `LingBot-Video-MoE` with built-in mirror switching and UMA-aware policy |
| **`OrbitX2VLingBotSampler`** | Runs isolated Text Encode → MoE Denoise → VAE Decode with optional MP4 export and `release_after` cleanup |
| **`OrbitX2VMagi2Planner`** | Pure-CPU slot planner for `MAGI-2` (`single` / `dual_pp`) |
| **`OrbitX2VHardwareProbe`** | Probes hardware topology, registered plugins, OOM-safe recommendations, and active `HF_ENDPOINT` |

## Troubleshooting FAQ

| Symptom / Error | Cause | Fix |
| :--- | :--- | :--- |
| `ValueError: Unsupported quantization format: w3a8_int8` or `codebook must have shape (16,), got (8,)` | Outdated ComfyUI or `comfy-kitchen <= 0.2.40` | Upgrade ComfyUI to a `w3a8_int8`-capable version and run `pip install -U "comfy-kitchen>=0.2.42"` |
| `16 GB` GPU OOMs inside `CLIPLoader` / multi-image `MiniMaxH3ReferenceToVideo` | Without `comfy_aimdo` DynamicVRAM, Stage-1 vision encoding needs extra headroom | Launch ComfyUI with `--reserve-vram 3.0`–`3.5` (or `--lowvram`) |
| Single-graph `minimini_h3_regen2k_1080p_balanced.json` OOM-killed on `≤32 GB` RAM | Dual-UNET + encoders simultaneously exceed host RAM without swap | Split Stage 1 & Stage 2 into separate runs, enable swap, or use `orbit-x2v dense` |
| Dragging `example_workflows/api/*.json` into browser fails | API prompts require Dev Mode | Use `example_workflows/ui/` for browser drag-and-drop |
| Download stalls or `ConnectTimeout` | Cannot reach `huggingface.co` directly | Select `https://hf-mirror.com (China Mirror)` in `hf_mirror` or pass a local path |
| `Missing 'orbit-x2v>=0.4.3'` | Core engine not installed or outdated in ComfyUI's Python | Run `pip install -U "orbit-x2v>=0.4.3"` in the **exact Python environment** running ComfyUI |
| Missing `lingbot_video` or `sdnq` | `sdnq` runtime not installed | Run `pip install git+https://github.com/Disty0/sdnq.git` |
| VRAM error after switching resolution on `32 GB` host | Previous workflow weights stayed resident | Enable `release_after = True` on `OrbitX2VLingBotSampler` or click ComfyUI **Free** |

## License

Apache-2.0 — see [LICENSE](LICENSE).
