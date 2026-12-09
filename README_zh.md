# ComfyUI-OrbitX2V（中文安装与使用指南 · `v0.4.3`）

[English](README.md) | **简体中文**

这是 **[OrbitX2V](https://github.com/OrientLuna/OrbitX2V)** 的官方 ComfyUI 原生节点插件，支持在 ComfyUI 画布中直接运行 **`MiniMini-H3`（`FL2VA` / `Ref2VA` / `Regen2K`）**、同架构 **`MiniMax-H3` 衍生权重** 与 **`LingBot-Video-MoE`**，并内置 **`MAGI-2`** 容量规划与硬件探针节点。

---

## 一、国内与离线使用要点

1. **双平台下载 `MiniMini-H3` 权重**（放入 `ComfyUI/models/diffusion_models/` 即可离线选择）：
   - **`MiniMini-H3-FL2VA`**：[HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-FL2VA) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-FL2VA)
   - **`MiniMini-H3-Ref2VA`**：[HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Ref2VA)
   - **`MiniMini-H3-Regen2K`**：[HuggingFace](https://huggingface.co/OrientLuna/MiniMini-H3-Regen2K) · [魔搭 ModelScope](https://modelscope.cn/models/OrientLuna/MiniMini-H3-Regen2K)
2. **`LingBot-30B` 国内镜像 / 离线路径**：在 `OrbitX2VLingBotLoader` 的 `hf_mirror` 选择 **`https://hf-mirror.com (China Mirror)`**，或在 `model_root` 填入本地权重目录路径（受安全白名单校验保护）。
3. **Windows 整合包（秋葉 / 绘世）**：使用自带 Python 安装依赖：
   ```powershell
   .\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
   # 如需运行 LingBot-30B，补充安装 sdnq：
   .\python_embeded\python.exe -m pip install git+https://github.com/Disty0/sdnq.git
   ```

---

## 二、硬件分档

| 硬件档位 | 适用模型与任务 | 典型表现 |
| :--- | :--- | :--- |
| **12–16 GB 显存 + 20–32 GB 内存** | `MiniMini-H3` 全系列（`576p` 音画 / `1080p` 精修）、`LingBot-30B` | `16 GB` 下 `576p` 峰 `11.5–15.5 GiB`（`SageFP8 + StepCache` 提速 **`1.61×`**），`1080p` Stage-2 峰 **`12.68 GiB`**；`12 GB*` 流式 `9.02–11.44 GiB` |
| **24–48 GB 显存 + 32–64 GB 内存** | `MiniMini-H3`（含 `1080p/2K`）、`LingBot-30B`、`MAGI-2 114B`（`48G`） | `24 GB*` 跑官方 `19.5G INT8`（`23.77 GiB`）；`48 GB` `50` 块全常驻较 `v0.4.0` 提速 **`2.18×`**（双卡 `DP=2` **`4.36×`**） |
| **128 GB+ 统一内存（UMA）** | 全量 `MiniMini-H3`（含无分块 `2K`）、零 Swap `LingBot-30B` | 自动激活 `uma_resident`，`576p` 提速 **`1.84×`**、无分块 `1080p`/`2K` 提速 **`1.10×`** |

\* 模拟显存上限条件下测得。

---

## 三、安装与工作流

```bash
# 方式 A：通过 ComfyUI-Manager / Comfy CLI 安装
comfy node install comfyui-orbitx2v

# 方式 B：手动克隆安装
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
pip install -r requirements.txt
# 如需运行 LingBot-30B：
pip install git+https://github.com/Disty0/sdnq.git
```

### 内置工作流（`example_workflows/`）

- **`example_workflows/ui/`**：ComfyUI 画布工作流，直接拖入浏览器加载；
- **`example_workflows/api/`**：Headless API Prompt JSON，开启 Dev Mode 后通过 *Load (API Format)* 加载或脚本队列提交。

| 工作流文件 | 格式 | 用途 |
| :--- | :---: | :--- |
| [`example_workflows/ui/minimini_h3_fl2va_16g.json`](example_workflows/ui/minimini_h3_fl2va_16g.json) | UI 画布 | `MiniMini-H3-FL2VA v1.0` 文生 / 图生 / 首尾帧音画联合 |
| [`example_workflows/ui/minimini_h3_ref2va_16g.json`](example_workflows/ui/minimini_h3_ref2va_16g.json) | UI 画布 | `MiniMini-H3-Ref2VA v1.0` 多图 / 音视频参考生成 |
| [`example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json`](example_workflows/ui/minimini_h3_regen2k_1080p_balanced.json) | UI 画布 | `MiniMini-H3-Regen2K v1.0` `1080p` 精修 + Fast 24L VAE |
| [`example_workflows/ui/lingbot_30b_16g_t2v.json`](example_workflows/ui/lingbot_30b_16g_t2v.json) | UI 画布 | `LingBot-30B`（`16 GB` 显存运行 30B MoE） |
| `example_workflows/api/minimini_h3_*_api.json` | API Prompt | 上述 3 条 `MiniMini-H3` 对应的 `/prompt` 接口预设 |

### 运行环境提醒

- 加载 `MiniMini-H3-Ref2VA v1.0`（`w3a8_int8`）需搭配 **支持 `w3a8_int8` 的 ComfyUI**、**`comfy-kitchen >= 0.2.42`** 及 **`orbit-x2v >= 0.4.3`**。
- 物理 `16 GB` 显卡未开启 `comfy_aimdo` DynamicVRAM 运行多图参考 `Ref2VA` 时，启动 ComfyUI 建议加上 `--reserve-vram 3.0`–`3.5`。
- 一站式双 UNET `Regen2K` 工作流建议 **`>32 GB` 宿主内存**；`≤32 GB` 内存请先运行 Stage 1 保存潜空间、清理显存后再跑 Stage 2，或使用分段 CLI `orbit-x2v dense`。
- `OrbitX2VLingBotLoader` / `Sampler` 为复用管线会在 CPU 暂留编码器与 VAE（建议 `~30 GB` 内存）；`20–32 GB` 紧内存请改用 `orbit-x2v run` CLI。

---

## 四、包含节点（`OrbitX2V` 分类）

- **`OrbitX2VLoadH3UNET`**：动态识别加载 `MiniMini-H3` 与兼容 `MiniMax-H3` 衍生权重，支持流式块卸载（`keep_gpu_blocks`: `-1` 自动或 `0..64`）、机械盘顺序保护、动态 LoRA、分段 MLP，以及叠加 `SageFP8` 与 `StepCache` 加速。
- **`OrbitX2VLingBotLoader` / `OrbitX2VLingBotSampler`**：加载与采样 `LingBot-Video-MoE`（内置国内镜像与按需释放显存开关）。
- **`OrbitX2VMagi2Planner`**：纯 CPU 规划 `MAGI-2` 单卡 / 双卡 `PP=2` 显存与内存槽位。
- **`OrbitX2VHardwareProbe`**：探测本机硬件拓扑、已注册插件与 OOM 安全推荐策略，并输出当前 `HF_ENDPOINT`。

---

## 五、常见报错自查（FAQ）

| 报错提示 / 现象 | 原因 | 解决办法 |
| :--- | :--- | :--- |
| `ValueError: Unsupported quantization format: w3a8_int8` 或 `codebook must have shape (16,), got (8,)` | 旧版 ComfyUI 或 `comfy-kitchen <= 0.2.40` 不支持 8 项 `w3a8_int8` | 升级支持 `w3a8_int8` 的 ComfyUI，并运行 `pip install -U "comfy-kitchen>=0.2.42"` |
| 物理 `16G` 卡在 `CLIPLoader` / `MiniMaxH3ReferenceToVideo` 多图参考阶段 OOM | 未开 `comfy_aimdo` DynamicVRAM 时编码阶段预留显存不足 | 启动 ComfyUI 加 `--reserve-vram 3.0`–`3.5`（或 `--lowvram`） |
| `≤32G` 内存跑一站式 `minimini_h3_regen2k_1080p_balanced.json` 被杀进程 | 单进程同时滞留双阶段模型与编码器超出物理内存 | 拆为两段运行或改用 `orbit-x2v dense` CLI |
| 拖入 `api/` 下工作流无反应 | 导入了 API 格式 JSON | 请拖入 **`example_workflows/ui/`** 下的文件；API 格式需在 Dev Mode 点击 *Load (API Format)* |
| 下载模型卡死或 `ConnectTimeout` | 无法直连 `huggingface.co` | 将 `hf_mirror` 选为 `https://hf-mirror.com (China Mirror)` 或填写本地模型路径 |
| `Missing 'orbit-x2v>=0.4.3'` | 未安装核心引擎或版本过低 | 在 **ComfyUI 同一个 Python 环境** 下执行 `pip install -U "orbit-x2v>=0.4.3"` |
| 缺 `lingbot_video` 或 `sdnq` | 未安装 SDNQ 支持 | 运行 `pip install git+https://github.com/Disty0/sdnq.git` |
| 切换分辨率后显存报错 | 上次模型仍驻留显存 | 在 `Sampler` 勾选 `release_after = True` 或点击 ComfyUI 的 **Free** |
