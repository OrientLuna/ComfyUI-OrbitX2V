# ComfyUI-OrbitX2V（中文安装与使用指南 · `v0.6.0`）

[English](README.md) | **简体中文** · [更新说明](CHANGELOG.md) · [引擎 `v0.6.0` 说明](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/RELEASE_NOTES_v0.6.0_zh.md)

这是 **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)** 的官方 ComfyUI 原生节点插件，支持在 ComfyUI 画布中直接运行 **`MiniMini-H3`**（`FL2VA` / `Ref2VA v1.1` / `Regen2K`、**`pi-H3` 2/4 步 DWD**、**`Plato's Key` `Qwen3.5-9B/2B` INT8**）、**`FastH3-Omni`**、**`Sulphur-3`**、**`TriPrism`**、**`Wan2.2 A14B` / `VACE`**、**`HunyuanVideo 1.5`**、**`LTX-2.5 22B`（`16 GB` & `48 GB`）** 与 **`LingBot-Video-MoE`**，并内置 **`MAGI-2`** 容量规划与硬件探针节点。

---

## 一、安装方式

```bash
# 方式 A：通过 ComfyUI-Manager / Comfy CLI 安装
comfy node install comfyui-orbitx2v

# 方式 B：手动克隆安装（务必使用 ComfyUI 同一套 Python 安装 >=0.6.0 引擎）
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
pip install -U orbit-x2v

# 可选：为 10 GB 轻量编码器启用 NF4 / 为 LingBot-30B 安装 SDNQ：
pip install bitsandbytes
pip install git+https://github.com/Disty0/sdnq.git
```

- **Windows 便携版**（以 `python_embeded` 目录为例，安装后请完全重启 ComfyUI）：
  ```powershell
  .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
  .\python_embeded\python.exe -m pip install -U orbit-x2v -i https://pypi.tuna.tsinghua.edu.cn/simple
  ```
- **运行环境要求**：推荐 **`orbit-x2v >= 0.6.0`**（启用 `ownership_mode` 所有权路由、文件头单次完整权重加载旁路与 `schema_version = 3` 诊断，最低兼容下限保持 **`>= 0.5.4.1`**，并需 **`comfy-kitchen >= 0.2.42`**）。
  - 含 `w3a8_int8` 的 MiniMini-H3 权重需要 ComfyUI 支持该量化格式；10 GB 显卡建议保留 `keep_gpu_blocks = -1`（自动）。
  - 当前主运行时面向 **CUDA**；非 CUDA 加速卡（`ROCm` / `NPU` / `MPS` / `XPU`）**暂不可用**（仅保留抽象接口）。
  - 一站式双 UNET `Regen2K` 建议 **`>32 GB` 宿主内存**，`OrbitX2VLingBotSampler` 复用缓存建议 **`~30 GB` 内存**；`20–32 GB` 紧内存请拆分两段或改用 `orbit-x2v` CLI。

---

## 二、3 步快速上手（`v0.6.0` 所有权路由）

1. **放置权重**：按目录放入 `ComfyUI/models/{diffusion_models,text_encoders,vae,loras}/`（公开下载源与自动发现规则见第六节）。
2. **拖入工作流**：从 `example_workflows/ui/` 任选对应模型的画布 JSON 直接拖入 ComfyUI 浏览器窗口。
3. **选择 `ownership_mode` 并查看诊断**：
   - **`"auto"`**（默认）：在实例化权重前读取文件头预判，仅加载一次完整权重即可完成决策——显存充裕时交由 ComfyUI 原生 `ModelPatcher` / `aimdo` 托管，显存受限时启用 OrbitX2V 2-slot 异步块流式引擎。
   - **`"native"` / `"streamed"`**：可显式强制使用 ComfyUI 原生托管或 OrbitX2V 流式模式（也支持环境变量 `ORBIT_COMFY_OWNERSHIP_MODE`）。
   - 查看节点输出的 `model_info_json`（`schema_version = 3`）：`memory.residency_owner`（`comfy_model_patcher` / `comfy_aimdo` / `orbit_streamer`）、`memory.estimated_vram_peak_mib` 与 `memory.estimated_host_peak_mib`。

---

## 三、效果演示

为保持插件仓库轻量化，关键帧拼图与历史对比视频统一集中托管在 [`OrientLuna/OrbitX2V` 效果演示](https://github.com/OrientLuna/OrbitX2V#效果演示) 与 [`DEMO_ARCHIVE_zh.md`](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/DEMO_ARCHIVE_zh.md)，完整成片托管在公开模型卡：

- **Blackwell NVFP4 与稠密音视频系列**：[`MiniMini-H3-NVFP4`](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4) · [`MiniMini-H3-FL2VA`](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) · [`MiniMini-H3-Ref2VA`](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) · [`MiniMini-H3-Regen2K`](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K)
- **多家族 10–16 GB 实测**：`LTX-2.5 22B`（`1536×896` 两阶段 `x2`）、`HunyuanVideo 1.5 FP8`（`720p` 图生）、`Wan2.2 A14B FP8`（`480p` 文生双专家）、`LingBot-30B` 与 `MAGI-2-114B` —— 预览拼图见 [`OrbitX2V` 演示总览](https://github.com/OrientLuna/OrbitX2V#效果演示)。

---

## 四、内置工作流（`example_workflows/`）

- **`example_workflows/ui/`**：ComfyUI 画布工作流，直接拖入浏览器加载；
- **`example_workflows/api/`**：Headless API Prompt JSON，开启 Dev Mode 后通过 *Load (API Format)* 加载或脚本队列提交。

| 工作流文件 | 格式 | 用途 |
| :--- | :---: | :--- |
| [`example_workflows/ui/minimini_h3_fl2va_16g.json`](example_workflows/ui/minimini_h3_fl2va_16g.json) | UI 画布 | `MiniMini-H3-FL2VA v1.1` 文生 / 图生 / 首尾帧音画联合 |
| [`example_workflows/ui/minimini_h3_fidelity_native_lora.json`](example_workflows/ui/minimini_h3_fidelity_native_lora.json) | UI 画布 | `MiniMini-H3` 配合原生 `LoraLoaderModelOnly` 无损旁路与 `fidelity_32b` 编码 |
| [`example_workflows/ui/minimini_h3_tight_vram_pi_h3_dwd.json`](example_workflows/ui/minimini_h3_tight_vram_pi_h3_dwd.json) | UI 画布 | 紧张显存 `10 GB` `MiniMini-H3`（`Qwen3-VL-8B` NF4/INT8 轻量编码 + `pi-H3` 4 步 DWD 直出头） |
| [`example_workflows/ui/minimini_h3_platos_key_qwen35_9b_12g.json`](example_workflows/ui/minimini_h3_platos_key_qwen35_9b_12g.json) | UI 画布 | `12 GB+` `MiniMini-H3 FL2VA v1.1` + 自动发现 `Plato's Key`（`Qwen3.5-9B INT8`）+ `pi-H3` 4 步 DWD |
| [`example_workflows/ui/fasth3_omni_8step_16g.json`](example_workflows/ui/fasth3_omni_8step_16g.json) | UI 画布 | `MiniMini-H3-FastOmni`（`W4A8+SVDQ32`）8 步解耦音视频 sigma 调度（`16 GB+`；`12 GB*` 需 `Plato's Key`） |
| [`example_workflows/ui/minimini_h3_triprism_8step_16g.json`](example_workflows/ui/minimini_h3_triprism_8step_16g.json) | UI 画布 | `MiniMini-H3-TriPrism`（`Mixed-W6W4+SVDQ32`）8 步免 CFG 出图（`16 GB+`；`12 GB*` 需 `Plato's Key`） |
| [`example_workflows/ui/minimini_h3_nvfp4_blackwell_16g.json`](example_workflows/ui/minimini_h3_nvfp4_blackwell_16g.json) | UI 画布 | `MiniMini-H3-NVFP4` Blackwell `sm_120` 原生 20 步工作流（`16 GB`，FL2VA 配合 `Plato's Key` 支持 `12 GB*`） |
| [`example_workflows/ui/minimini_ltx25_22b_16g_2stage.json`](example_workflows/ui/minimini_ltx25_22b_16g_2stage.json) | UI 画布 | `MiniMini-LTX2.5-22B`（`Mixed-W6W4+SVDQ32` + `Gemma-4-12B INT8`）两阶段 `x2` `1024p` 工作流（`16 GB+`） |
| [`example_workflows/ui/wan22_tight_vram_zero_swap_stream.json`](example_workflows/ui/wan22_tight_vram_zero_swap_stream.json) | UI 画布 | `Wan2.2 14B` 零 Swap 紧内存/极低显存 2 槽流式模板 |
| [`example_workflows/ui/wan22_fun_vace_w4a8_16g.json`](example_workflows/ui/wan22_fun_vace_w4a8_16g.json) | UI 画布 | `Wan2.2-Fun-VACE-A14B` 双专家纯 W4A8 `16 GB` 工作流（`stepcache_auto`） |
| [`example_workflows/ui/minimini_h3_image_16g.json`](example_workflows/ui/minimini_h3_image_16g.json) | UI 画布 | `MiniMax-H3-Image` 生图工作流（对应 API 版 `minimini_h3_image_16g_api.json`） |
| [`example_workflows/ui/minimini_h3_ref2va_16g.json`](example_workflows/ui/minimini_h3_ref2va_16g.json) | UI 画布 | `MiniMini-H3-Ref2VA v1.1` 全宽 `50B` 多图 / 音视频参考生成 |
| [`example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json) | UI 画布 | `MiniMini-H3-Regen2K v1.1` `1080p` 精修 + Fast 24L VAE |
| [`example_workflows/ui/lingbot_30b_16g_t2v.json`](example_workflows/ui/lingbot_30b_16g_t2v.json) | UI 画布 | `LingBot-30B`（`16 GB` 显存运行 30B MoE） |
| `example_workflows/api/minimini_h3_*_api.json` | API Prompt | `MiniMini-H3` 视频与生图对应的 `/prompt` 接口预设 |

---

## 五、硬件分档

| 硬件档位 | 适用模型与任务 | 典型表现与实测亮点 |
| :--- | :--- | :--- |
| **10–16 GB 显存 + 20–32 GB 内存** | `MiniMini-H3`（`576p` / `pi-H3 DWD` / `1080p` 精修）、`LTX-2.5 22B`（`16 GB`）、`Wan2.2 A14B FP8`、`HunyuanVideo 1.5 FP8`、`LingBot-30B`（`12 GB*+`） | **物理 `10 GB`**：`MiniMini-H3 + pi-H3 DWD` 文生短片（`0.9s` 音画，`8.40 GiB` 自动 `9/50`）、`Wan2.2 A14B` `480p×33f` 双专家（Stage-2 `7.02 GiB`）、`HunyuanVideo 1.5` `480p×33f`（Stage-2 `6.33 GiB` / 总 `159.8s`）；**`12 GB*`**：`MiniMini-H3 576p`（`11.44 GiB`）、`LingBot-30B`（`10.0 GiB`）；**`16 GB`**：`576p` 5 秒 / 图生峰 `11.5–15.5 GiB`（`1.61×`）、`1080p` Stage-2 **`12.68 GiB`** |
| **20–48 GB 显存 + 32–64 GB 内存** | `MiniMini-H3`（含 `pi-H3 DWD` / `1080p/2K`）、`HunyuanVideo 1.5`、`Wan2.2 A14B`、`LTX-2.5 22B INT8`（`48G` 端到端）、`LingBot-30B`、`MAGI-2`（`48G`） | **`20 GB`**：`MiniMini-H3 576p×124f + pi-H3 DWD` Stage-1 自动释放 `32B` CLIP（`16.86 GiB`）+ Stage-2 自动重平衡（`26/50`，`15.52 GiB`）；**`24 GB*`**：官方 `MiniMax-H3`（`23.77 GiB`）；**`48 GB`**：`MiniMini-H3` **`2.18×`**（双卡 **`4.36×`**）、`LTX-2.5 22B` 音画端到端（`20.29 GiB`，`3.47 it/s`）、`UlyssesSP SP=2` **`1.671×`** |
| **128 GB+ 统一内存（UMA）** | 全量 `MiniMini-H3`（含无分块 `2K`）、零 Swap `LingBot-30B` | 自动激活 `uma_resident`，`576p` 提速 **`1.84×`**、无分块 `1080p`/`2K` 提速 **`1.10×`** |

\* 标有 `*` 的档位在物理 16 GB 显卡模拟显存上限条件下测得。其中 **`LTX-2.5 22B`（`16 GB` 两阶段 & `48 GB`）** 的 `mixed_w6_w4_svdq32` + 官方 `Gemma-4-12B INT8-ConvRot` 已在物理 **RTX 5060 Ti 16G** 完整闭环（`14.51 GiB` Base -> `x2` 超分 -> `13.95 GiB` `1536×1024×97` 精修 -> `4.35 GiB` 分块 VAE，全局 RSS 峰 `17.01 GiB`）。

---

## 六、配套公开权重、自动发现与国内离线要点

1. **零配置自动发现**：
   - 将底座放在 `ComfyUI/models/diffusion_models/`，编码器（`Qwen3.5-9B/` + `pk_lora_vision*.safetensors`、`Qwen3-VL-8B-Instruct/` + `mmh3-8b-ClipProj-v3.1-mlp.safetensors` 或 `qwen3vl_32b_*.safetensors`）放在 `text_encoders/`，VAE 放在 `vae/`，`pi-H3` 适配器（`pi_h3_1_5_4step_dwd_adapter/`）放在 `loras/`。
   - 保持 `OrbitX2VLoadTextEncoder` 的路径留空、`OrbitX2VApplyPiH3Adapter` 选 `auto`（或 `none`），节点会自动扫描发现对应权重；缺失时给出中英双语精确下载提示。
2. **全量公开权重下载源（无需额外私有权重）**：
   - **`MiniMini-H3`**（`FL2VA` / `Ref2VA` / `Regen2K` / `NVFP4` + `Fast 24L VAE`）：[HuggingFace `OrientLuna`](https://huggingface.co/OrientLuna) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **`pi-H3` 4 步 + DWD 适配器**：[`Lakonik/pi-H3`](https://huggingface.co/Lakonik/pi-H3)（国内镜像 `https://hf-mirror.com/Lakonik/pi-H3`）
   - **`10 GB` 文生短片轻量编码器**：[`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) + [`NicoLab28/ClipProj-MiniMax-H3`](https://huggingface.co/NicoLab28/ClipProj-MiniMax-H3)
   - **`Wan2.2 A14B FP8` VAE 搭配提醒**：`Wan2.2 14B` 必须搭配 16 通道 **`wan_2.1_vae.safetensors`**（切勿错配 48 通道仅用于 5B 的 `wan2.2_vae.safetensors`）；`OrbitX2VLoadDiT` 会自动提醒。
3. **`LingBot-30B` 国内镜像 / 离线路径**：在 `OrbitX2VLingBotLoader` 的 `hf_mirror` 选择 **`https://hf-mirror.com (China Mirror)`**，或在 `model_root` 填入本地权重目录路径。

---

## 七、包含节点（`OrbitX2V` 分类）

- **`OrbitX2VLoadH3UNET` / `OrbitX2VLoadDiT`**：支持显式 `ownership_mode`（`auto` / `native` / `streamed`）、基于文件头的单次完整权重加载旁路、ComfyUI 原生 `ModelPatcher`/`aimdo` 委托或 2-slot 分块流式管理、`Wan2.2-VACE` 提示缓存与 `schema_version = 3` 诊断输出。
- **`OrbitX2VLoadTextEncoder`**：双模式 Stage-1 编码器（`auto` / `fidelity_32b` / `lightweight_plato`；`unload_after_encode` 支持 `auto`/`stage_end`/`always`/`never`），并在 `text_encoders/` 自动递归发现 `Qwen3.5-9B/2B + pk_lora_vision` 与 `Qwen3-VL-8B + ClipProj`。
- **`OrbitX2VLoRALoader` / `OrbitX2VApplySVDQuantLoRA`**：量化底座零重打包 `LoRA / LoCon / LoHa / LoKr / DoRA` 动态挂载与混合旁路（同设备/同精度零拷贝 `.t()` + 融合 `addmm_`）。
- **`OrbitX2VApplyPiH3Adapter`**：接入 `pi-H3` 2/4 步及 `DWD` 像素直出头，支持 `loras/` 递归自动发现、实时 `comfy_kitchen` 探测与 `keep_gpu_blocks` 自动重平衡。
- **`OrbitX2VApplyFastH3Preset`**：配置 `FastH3` / `FastH3-Omni` 解耦音视频 shift 调度（`video_shift=12.0`、`audio_shift=3.0`、`CFG=1.0`）、自动判定 `omni_8step` / `preview_4step` 与 VSA 回退 `dense`。
- **`OrbitX2VLingBotLoader` / `OrbitX2VLingBotSampler`**：加载与采样 `LingBot-Video-MoE`（内置国内镜像与 `release_after` 清理）。
- **`OrbitX2VMagi2Planner`**：纯 CPU 规划 `MAGI-2` 单卡 / 双卡 `PP=2` 显存与内存槽位。
- **`OrbitX2VHardwareProbe`**：探测本机硬件拓扑、已注册插件、OOM 安全推荐策略与 `HF_ENDPOINT`。

---

## 八、常见报错自查（FAQ）

| 报错提示 / 现象 | 原因 | 解决办法 |
| :--- | :--- | :--- |
| 想确认当前生效的是 ComfyUI 原生管理还是 Orbit 流式 | `ownership_mode="auto"` 根据模型与可用显存自动决策 | 查看 `model_info_json` 中的 `memory.residency_owner`（`comfy_model_patcher` / `comfy_aimdo` / `orbit_streamer`），或显式指定 `ownership_mode` |
| `ValueError: Unsupported quantization format: w3a8_int8` 或 `codebook must have shape (16,), got (8,)` | 旧版 ComfyUI 或 `comfy-kitchen <= 0.2.40` 不支持 8 项 `w3a8_int8` | 升级支持 `w3a8_int8` 的 ComfyUI，并运行 `pip install -U "comfy-kitchen>=0.2.42"` |
| `≤20 GB` 显存运行长帧率在 Stage-3 `MiniMaxH3VideoVAE` OOM | 上游 ComfyUI `MiniMaxH3VideoVAE.decode_tiled` 暂未实际分块解码 | 建议改用 `OrbitX2VApplyPiH3Adapter` 开启 `pi-H3 DWD` 跳过 Video VAE，或适当降低帧数/分辨率 |
| `16–20 GB` 卡在原生 `CLIPLoader` + `MiniMaxH3ImageToVideo` 阶段 OOM | 原生 `CLIPLoader` 与 Video VAE 同时驻留超出显存 | 改用 `OrbitX2VLoadTextEncoder(unload_after_encode="auto")`，或启动 ComfyUI 加 `--reserve-vram 3.0`–`3.5` |
| `≤32G` 内存跑一站式 `minimini_h3_regen2k_1080p_balanced.json` 被杀进程 | 单进程同时滞留双阶段模型与编码器超出物理内存 | 拆为两段运行或改用 `orbit-x2v dense` CLI |
| 拖入 `api/` 下工作流无反应 | 导入了 API 格式 JSON | 请拖入 **`example_workflows/ui/`** 下的文件；API 格式需在 Dev Mode 点击 *Load (API Format)* |
| 下载模型卡死或 `ConnectTimeout` | 无法直连 `huggingface.co` | 将 `hf_mirror` 选为 `https://hf-mirror.com (China Mirror)` 或填写本地模型路径 |
| `Missing 'orbit-x2v>=0.5.4.1'` | 未安装核心引擎或版本过低 | 在 **ComfyUI 同一个 Python 环境** 下执行 `python -m pip install -U orbit-x2v` 拉取最新版并重启 ComfyUI（`0.5.4.1` 为最低兼容下限，`>=0.6.0` 启用全部 v0.6.0 特性） |
| 缺 `lingbot_video` 或 `sdnq` | 未安装 SDNQ 支持 | 运行 `pip install git+https://github.com/Disty0/sdnq.git` |
| 切换分辨率后显存报错 | 上次模型仍驻留显存 | 在 `Sampler` 勾选 `release_after = True` 或点击 ComfyUI 的 **Free** |

## 开源协议

Apache-2.0 — see [LICENSE](LICENSE).
