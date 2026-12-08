# ComfyUI-OrbitX2V（中文安装与使用指南 · `v0.4.3`）

[English](README.md) | **简体中文**

这是 **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)** 的官方 ComfyUI 原生节点仓库，支持在 ComfyUI 画布上用消费级显卡、工作站或统一内存设备直接运行 **与引擎联合定制的 `MiniMini-H3`（`FL2VA` / `Ref2VA` / `Regen2K`）**、同架构兼容的 **`MiniMax-H3` 系列** 与 **`LingBot-Video-MoE`**，并在画布内规划 **`MAGI-2`** 多卡/单卡显存槽位。

---

## 一、国内创作者常见设置（必看）

1. **HuggingFace + 魔搭 ModelScope 双平台权重托管（免代理高速下载 `MiniMini-H3`）**：
   - **`MiniMini-H3-FL2VA`**：[HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **`MiniMini-H3-Ref2VA`**：[HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)
   - **`MiniMini-H3-Regen2K`**：[HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)
2. **`LingBot-30B` 内置国内镜像切换**：
   - 在 `OrbitX2VLingBotLoader` 节点的 `hf_mirror` 下拉框选择 **`https://hf-mirror.com (China Mirror)`**（无需手动配终端环境变量），或提前将权重下载到本地目录直接把绝对路径填入 `model_root`。
3. **支持离线本地路径（零联网直开）**：
   - `MiniMini-H3-*` 下载后直接放入 `ComfyUI/models/diffusion_models/` 即可在 `OrbitX2VLoadH3UNET` 中选择使用。
4. **Windows 整合包（秋葉 / 绘世）专用安装命令**：
   - 请使用整合包自带的 Python 执行安装：
     ```powershell
     .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
     # 若需运行 LingBot-30B，请补充安装 sdnq：
     .\python_embeded\python.exe -m pip install git+https://github.com/Disty0/sdnq.git
     ```

---

## 二、硬件分档

| 显卡与宿主内存 | 推荐模型与任务 | 实测性能与说明 |
| :--- | :--- | :--- |
| **12G–16G 显存 + 20G–32G 内存** | **`MiniMini-H3` 全系列**（`FL2VA` / `Ref2VA` / `Regen2K`）与 **`LingBot-30B`** | `MiniMini-H3` `576p` 峰值 `11.5–15.5 GiB`；`SageFP8 + StepCache 0.08` 端到端提速 **`1.61×`（Stage-2 `1.70×`）**；`1080p` Stage-2 `keep=32` 在 `aimdo`（`is_dynamic=False`）下 NVML 峰值降至 **`12.68 GiB`**（`VAEDecode` CUDA 峰值直降 `-5.25 GiB`） |
| **24G–48G 显存 + 32–64G 内存** *（单卡 / 双卡）* | **`MiniMini-H3` 全常驻 + `1080p/2K` Regen2K**、**`LingBot-30B`** 与 **`MAGI-2 114B`**（`48G`） | `50` 块全常驻；`576p` 单卡 `80.1 s/条`、双卡 `DP=2` 达 **`89.64 videos/hr`（`4.36×`）**；冷尾裁剪后 `MAGI-2` 仅需 `13G` 锁页内存 |
| **128G+ 统一内存设备** | **全量 `MiniMini-H3`（含无分块原生 `2K` Regen2K）** 与 **零 Swap `LingBot-30B`** | 自动激活 `uma_resident`（热态 Stage-1 提速 `49×`、零重载；ComfyUI 默认 `DynamicVRAM` 下 FL2VA **`276.95 s`**；`576p` **`1.84×`**；`1080p`/`2K` **`1.10×` 端到端 / `1.20–1.23×` Attention**） |

---

## 三、标准安装与内置工作流

```bash
# 方式 A：通过 ComfyUI-Manager / Comfy CLI 安装
comfy node install comfyui-orbitx2v

# 方式 B：手动克隆安装
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
# 若需运行 LingBot-30B：
pip install git+https://github.com/Disty0/sdnq.git
```

### 内置工作流（`example_workflows/`）

- **`example_workflows/ui/`**：标准 **ComfyUI 画布工作流**（可直接拖入浏览器加载）；
- **`example_workflows/api/`**：Headless **API Prompt 格式**（需在 ComfyUI 开启 Dev Mode 后点 *Load (API Format)*，或用于脚本/后端队列提交）。

| 工作流文件 | 格式 | 对应模型与用途 |
| :--- | :---: | :--- |
| [`example_workflows/ui/minimini_h3_fl2va_16g.json`](example_workflows/ui/minimini_h3_fl2va_16g.json) | UI 画布 | `MiniMini-H3-FL2VA v1.0` 文生 / 图生 / 首尾帧音画联合（可直接拖入） |
| [`example_workflows/ui/minimini_h3_ref2va_16g.json`](example_workflows/ui/minimini_h3_ref2va_16g.json) | UI 画布 | `MiniMini-H3-Ref2VA v1.0` 多图 / 音视频全参考生成（可直接拖入） |
| [`example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json) | UI 画布 | `MiniMini-H3-Regen2K v1.0` `1080p` 精修 + Fast 24L VAE + 汉字保真调度（可直接拖入） |
| [`example_workflows/ui/lingbot_30b_16g_t2v.json`](example_workflows/ui/lingbot_30b_16g_t2v.json) | UI 画布 | `LingBot-30B`（`16 GB` 显卡跑 30B MoE，可直接拖入） |
| `example_workflows/api/minimini_h3_*_api.json` | API Prompt | 以上 3 条 `MiniMini-H3` 流水线对应的 `/prompt` 接口预设 |

### 运行环境要求（必读）

- 加载 `MiniMini-H3-Ref2VA v1.0`（含 128 层 8 项 codebook `w3a8_int8`）要求：**ComfyUI 已更新至支持 `w3a8_int8` 的版本**、**`comfy-kitchen >= 0.2.42`**（`pip install -U "comfy-kitchen>=0.2.42"`）及 **`orbit-x2v >= 0.4.3`**；
- 物理 `16 GB` 显卡若未启用 DynamicVRAM（`comfy_aimdo`）运行多图参考 Ref2VA，建议启动 ComfyUI 时加 `--reserve-vram 3.0`–`3.5` 为 32B Qwen3-VL 视觉塔预留足够编码显存；
- 一站式双 UNET 的 `minimini_h3_regen2k_1080p_balanced.json` 单图工作流在单进程内同时承载编码器与双阶段模型，建议 **`>32 GB` 宿主内存**（或开启 swap）；`≤32 GB` 或内存受限环境请先运行 Stage 1 保存潜空间，清理模型后再单独运行 Stage 2 `Regen2K` 工作流（或用 `orbit-x2v dense --preset configs/minimini_h3_regen2k_svdq_16g.json` 对已有底图做精修）。
- **LingBot 宿主机内存差异**：`OrbitX2VLingBotLoader` / `Sampler` 为支持画布连续出片会在 CPU 暂留编码器与 VAE（建议 `~30 GB` 内存）；`20–32 GB` 紧内存请改用三阶段完全隔离的 `orbit-x2v run` CLI。

---

## 四、包含节点（`OrbitX2V` 分类）

- **`OrbitX2VLoadH3UNET`**：基于权重张量结构动态识别加载异构剪枝、混合量化与 SVDQuant 旁路权重（`MiniMini-H3` 及社区 `MiniMax-H3` 衍生权重，零文件名/SHA256 绑定），支持机械硬盘自动顺序加载保护、流式模式下单键 GPU 打 LoRA（OOM 自动回退 CPU）与 `ModelPatcherDynamic` 克隆/sibling 共享权重备份还原、激活分块 `mlp_chunk_size`、惰性 2-slot `keep_gpu_blocks`（`-1` 自动或 `0..N` 最大 `64`；流式模式覆写 `is_dynamic=False` 确保 `VAEDecode` 前彻底释放 VBAR），以及 `sage_fp8_attention` / `step_cache_thresh` 与流式器叠加加速（支持 `uma_staged_resident`）。
- **`OrbitX2VLingBotLoader` / `OrbitX2VLingBotSampler`**：加载与推理 `LingBot-Video-MoE`（内置 `hf_mirror` 国内镜像切换、统一内存策略适配与单槽位显存清理缓存）。
- **`OrbitX2VMagi2Planner`**：纯 CPU 规划 `MAGI-2` 单卡 / 双卡 `PP=2` 显存与内存槽位。
- **`OrbitX2VHardwareProbe`**：输出跨生态插件探测 `hardware_snapshot`（单卡/同构多卡/异构多卡/UMA 拓扑与 `cgroup v2` 余量）、`registered_plugins`、解析公式给出的 OOM 安全 `recommended_plans`，以及既有兼容性字段与当前 `HF_ENDPOINT`。

---

## 五、常见报错自查（FAQ）

| 报错提示 / 现象 | 原因 | 解决办法 |
| :--- | :--- | :--- |
| `ValueError: Unsupported quantization format: w3a8_int8` 或 `codebook must have shape (16,), got (8,)` | 旧版 ComfyUI 或 `comfy-kitchen <= 0.2.40` 不支持 8 项 `w3a8_int8` codebook | 更新 ComfyUI 至支持 `w3a8_int8` 的版本，并执行 `pip install -U "comfy-kitchen>=0.2.42"`（整合包加 `.\python_embeded\python.exe -m`） |
| 物理 `16G` 卡在 `CLIPLoader` / `MiniMaxH3ReferenceToVideo` 多图参考阶段 OOM | 未开启 `comfy_aimdo` DynamicVRAM 时，Stage 1 32B Qwen3-VL 视觉编码预留显存不足 | 启动 ComfyUI 时添加 `--reserve-vram 3.0`–`3.5`（或 `--lowvram`）；命令行版 `orbit-x2v` 已对物理 16G 卡 Stage 1 自动预留 |
| `≤32G` 内存单进程跑一站式 `minimini_h3_regen2k_1080p_balanced.json` 被杀进程 | 单进程同时滞留 Qwen3-VL、VAE 与双阶段 UNET 超过 `20–32 GB` 物理内存阈值 | 拆分为 Stage 1 保存潜空间与 Stage 2 Regen2K 两段执行、开启适量 swap，或改用 `orbit-x2v dense` CLI |
| 拖入 `minimini_h3_*.json` 到画布没反应或报错 | 导入了 `api/` 目录的 API 格式 | 请拖拽 **`example_workflows/ui/`** 目录下的文件；若用 `api/` 请在 ComfyUI 开启 Dev Mode 后点 `Load (API Format)` |
| 下载模型卡死或 `ConnectTimeout` | 无法直连 `huggingface.co` | 节点中将 `hf_mirror` 选为 `https://hf-mirror.com (China Mirror)`，或填本地文件夹路径 |
| `Missing 'orbit-x2v>=0.4.3'` | 未安装核心加速库或版本低于 `0.4.3` | 确认在 **ComfyUI 同一个 Python** 下运行 `pip install -U "orbit-x2v>=0.4.3"` |
| 缺 `lingbot_video` 或 `sdnq` | 未安装 SDNQ 量化支持 | 运行 `pip install git+https://github.com/Disty0/sdnq.git` |
| 32G 电脑切分辨率后显存报错 | 上一个工作流未释放模型 | 在 `Sampler` 勾选 `release_after = True` 或点击 ComfyUI 的 **Free** 释放显存 |
