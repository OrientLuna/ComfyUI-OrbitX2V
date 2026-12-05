# ComfyUI-OrbitX2V（中文安装与使用指南 · `v0.4.0`）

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

| 显卡与宿主内存 | 推荐模型与任务 | 说明 |
| :--- | :--- | :--- |
| **12G–16G 显存 + 32G 内存**<br>*(RTX 4060 Ti 16G / 5060 Ti 16G)* | **`MiniMini-H3` 全系列**（`FL2VA` / `Ref2VA` / `Regen2K`）与 **`LingBot-30B`** | `MiniMini-H3` 常驻仅 `11.5–12.2 GiB`；`LingBot-30B` 在 `30 GiB / 0 swap` 宿主峰值仅 `20.24 GiB` |
| **单卡 24G 显存 + 32G 内存**<br>*(RTX 3090 / 4090 24G)* | **`MiniMini-H3` + `1080p` Regen2K** 与 **`LingBot-30B` 加速档** | 更多 MoE 专家常驻显存，且可全块常驻运行 `1080p` Regen2K |
| **单卡 / 双卡 48G 显存** | **`MAGI-2 114B` `540p` 音画一体** | `540p` + 44.1 kHz 立体声的实用门槛；冷尾裁剪后仅需 `13G` 锁页内存 |
| **128G 统一内存（DGX Spark GB10）** | **原生 `2K` Regen2K** 与 **零 Swap `LingBot-30B`** | 通过 `orbit-x2v` 自动开启 `uma_resident` 免拷贝策略 |

---

## 三、标准安装与内置工作流

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
# 若需运行 LingBot-30B：
pip install git+https://github.com/Disty0/sdnq.git
```

### 内置工作流（`example_workflows/`）

| 工作流文件 | 对应模型 | 用途 |
| :--- | :--- | :--- |
| [`example_workflows/minimini_h3_fl2va_16g.json`](example_workflows/minimini_h3_fl2va_16g.json) | `MiniMini-H3-FL2VA v1.0` | 文生 / 图生 / 首尾帧音画联合（API 格式） |
| [`example_workflows/minimini_h3_ref2va_16g.json`](example_workflows/minimini_h3_ref2va_16g.json) | `MiniMini-H3-Ref2VA v1.0` | 多图 / 图音全参考生成（`MiniMaxH3ReferenceToVideo`，API 格式） |
| [`example_workflows/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/minimini_h3_regen2k_1080p_balanced.json) | `MiniMini-H3-Regen2K v1.0` | `1080p` 二阶段精修，默认汉字保真调度 `sigmas = 0.5, 0.3, 0.12, 0.0` |
| [`example_workflows/lingbot_30b_16g_t2v.json`](example_workflows/lingbot_30b_16g_t2v.json) | `LingBot-30B` | UI 画布工作流（`16 GB` 显卡跑 30B MoE） |

---

## 四、包含节点（`OrbitX2V` 分类）

- **`OrbitX2VLoadH3UNET`**：加载异构剪枝、混合量化与 SVDQuant 旁路权重（`MiniMini-H3` 及同架构兼容 `MiniMax-H3` 模型），支持并行分片加载与可选分段激活分块（统一内存下自动跳过）。
- **`OrbitX2VLingBotLoader` / `OrbitX2VLingBotSampler`**：加载与推理 `LingBot-Video-MoE`（内置 `hf_mirror` 国内镜像切换、统一内存策略适配与单槽位显存清理缓存）。
- **`OrbitX2VMagi2Planner`**：纯 CPU 规划 `MAGI-2` 单卡 / 双卡 `PP=2` 显存与内存槽位。
- **`OrbitX2VHardwareProbe`**：探测本机 GPU 显存、宿主内存、`cgroup v2` 余量、统一内存（UMA）识别策略及当前 `HF_ENDPOINT`。

---

## 五、常见报错自查（FAQ）

| 报错提示 / 现象 | 原因 | 解决办法 |
| :--- | :--- | :--- |
| 下载模型卡死或 `ConnectTimeout` | 无法直连 `huggingface.co` | 节点中将 `hf_mirror` 选为 `https://hf-mirror.com (China Mirror)`，或填本地文件夹路径 |
| `Missing 'orbit-x2v'` | 未安装核心加速库 | 确认在 **ComfyUI 同一个 Python** 下运行 `pip install orbit-x2v` |
| 缺 `lingbot_video` 或 `sdnq` | 未安装 SDNQ 量化支持 | 运行 `pip install git+https://github.com/Disty0/sdnq.git` |
| 32G 电脑切分辨率后显存报错 | 上一个工作流未释放模型 | 在 `Sampler` 勾选 `release_after = True` 或点击 ComfyUI 的 **Free** 释放显存 |
