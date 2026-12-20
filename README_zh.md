<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="360">
  </picture>

  <h2>OrbitX2V for ComfyUI</h2>

  <p><strong>在 ComfyUI 中生成视频或带声音的视频。</strong></p>

  <p>
    <a href="CHANGELOG.md">v0.9.0 (预发布)</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">安装</a>
    &nbsp;·&nbsp;
    <a href="example_workflows/ui/orbitx2v_fast_vae_dual_preview.json"><strong>查看示例工作流</strong></a>
    &nbsp;·&nbsp;
    <a href="README.md">English</a>
  </p>

  <a href="#benchmarks">
    <picture>
      <source media="(prefers-color-scheme: light)" srcset="assets/brand/comfy_hero_v090_light.png">
      <source media="(prefers-color-scheme: dark)" srcset="assets/brand/comfy_hero_v090_dark.png">
      <img src="assets/brand/comfy_hero_v090_dark.png"
           width="840"
           alt="ComfyUI-OrbitX2V v0.9.0 Sol-Attn DiT 仅采样耗时对比：RTX 5060 Ti 16 GB 249.89 s → 117.05 s，RTX 4090 D 24 GB 89.35 s → 42.82 s">
    </picture>
  </a>
</div>

- **在 10 GB 物理显存上运行 ComfyUI 工作流。** 保留默认的 `ownership_mode="auto"`，显存充足时由 ComfyUI 管理模型，显存紧张时自动按块加载。已在 10 GB 卡（CMP 90HX）上跑通 HunyuanVideo 1.5、Wan2.2 A14B 和 MiniMini-H3 FL2VA。
- **按显卡选量化权重。** RTX 30、40、50 系及统一内存设备可查硬件矩阵，选择对应配置支持的 W4A8、INT8 或 FP8 权重。RTX 50 系另有 Blackwell NVFP4 工作流，可启用 SageFP8 注意力。
- **音视频采样、稀疏注意力与 VAE 解码可分别调节。** 支持 `sparse_attention`（`Sol-Attn` / `SLA` / `VSA2`，注：稀疏注意力可能改变构图与轨迹）；用 `step_cache_thresh` 调节 AV StepCache 跳步阈值（FastH3-Omni 等受保护的 4–8 步蒸馏模型会自动限制跳步）；`OrbitX2VFastVAEDecode` 提供自适应 VAE 解码。

<a id="demos"></a>

## 效果演示

### RTX 5060 Ti 16 GB 上的 H3 音视频生成示例

| MiniMini-H3-FL2VA NVFP4（首尾帧音视频） | MiniMini-H3-Ref2VA NVFP4（角色参考 + 英文对话） |
| :---: | :---: |
| <img src="assets/gifs/v070_scene_d_v070.gif" width="400" alt="MiniMini-H3-FL2VA 晨曦海岸高架桥"> | <img src="assets/gifs/v070_scene_e_sunrise_terminal.gif" width="400" alt="MiniMini-H3-Ref2VA 旭日站台英文敬礼"> |
| **164.09 秒** · 832 × 480 · 124 帧 · 20 步 | **166.07 秒** · 英文对白与口型同步；音频保护阻止了 6 次跳步 |

| FastH3-Omni（8 步蒸馏） | MiniMini-H3-NVFP4 + 双 LoRA |
| :---: | :---: |
| <img src="assets/gifs/v070_fasth3_8step_dawn.gif" width="400" alt="FastH3-Omni 8 步输出"> | <img src="assets/gifs/v061_h3_nvfp4_2lora.gif" width="400" alt="NVFP4 双 LoRA 叠加"> |
| **109.11 秒** · 124 帧 · 已触发短步保护 | 双 LoRA 耗时 **255.46 秒**，稳态显存 12.03 GiB（无 LoRA 时为 246.37 秒） |

Regen2K 支持 1080p、3 步精修；MiniMini-H3 FL2VA 加载 pi-H3 DWD 后，在 10 GB 卡上生成 22 帧耗时 50.73 秒，采样峰值为 8.40 GiB。[对比原图与模型实测表 →](https://github.com/OrientLuna/OrbitX2V#demos)

<a id="quickstart"></a>

## 快速开始

### 1. 安装节点

通过 ComfyUI-Manager 安装 `comfyui-orbitx2v`，或手动克隆并使用运行 ComfyUI 的同一套 Python 环境安装：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/OrientLuna/ComfyUI-OrbitX2V.git
cd ComfyUI-OrbitX2V
python -m pip install -U orbit-x2v
python -m pip install -r requirements.txt
```

安装完成后重启 ComfyUI。

<details>
<summary>Windows 便携版：克隆节点后，在含 `python_embeded` 的根目录执行</summary>

```powershell
.\python_embeded\python.exe -m pip install -U orbit-x2v
.\python_embeded\python.exe -m pip install -r .\ComfyUI\custom_nodes\ComfyUI-OrbitX2V\requirements.txt
```

</details>

### 2. 放置权重

```text
ComfyUI/models/
├── diffusion_models/
├── text_encoders/
├── vae/
└── loras/
```

[浏览 OrientLuna 发布的权重](https://huggingface.co/OrientLuna) · [MiniMini-H3-NVFP4](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4)

### 3. 导入工作流

下载以下 JSON，拖入 ComfyUI 画布，选择对应权重后运行：

| 示例工作流 | 用途 |
| :--- | :--- |
| **[Fast VAE 双预览](example_workflows/ui/orbitx2v_fast_vae_dual_preview.json)** | 首次体验自适应解码 |
| [MiniMini-H3 FL2VA](example_workflows/ui/minimini_h3_fl2va_16g.json) | 16 GB 音视频生成 |
| [MiniMini-H3 NVFP4](example_workflows/ui/minimini_h3_nvfp4_blackwell_16g.json) | Blackwell 量化工作流 |

[浏览全部画布工作流 →](example_workflows/ui/)

首次使用建议保留默认参数；如想检查后端选择或回退细节，可在控制台日志搜索 `[orbit:perf]`。

<a id="hardware-weights"></a>

## 支持的模型与硬件

| 显存 | 已验证模型与配置 |
| :--- | :--- |
| 10 GB（物理卡 CMP 90HX） | HunyuanVideo 1.5（6.33 GiB）、Wan2.2 A14B（7.02 GiB）、MiniMini-H3 FL2VA 56 帧（7.46 GiB）/ +DWD 22 帧（8.40 GiB） |
| 12 GB*（16 GB 卡模拟限额） | MiniMini-H3 FL2VA（8.08 GiB）、NVFP4 FL2VA 完成 33/33 次测试 |
| 16 GB | MiniMini-H3、LTX-2.5 22B（1536 × 896 两阶段）、LingBot-30B |
| 24 GB（RTX 4090 D） | TriPrism 8 步 960 × 544（98.77 s）、LTX-2.5 22B 768 × 448（83.86 s） |

\* 标有 `*` 的档位在物理 16 GB 显卡模拟显存上限条件下测得；运行需要 CUDA。

[完整硬件矩阵 →](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/HARDWARE_MATRIX_zh.md)

<a id="benchmarks"></a>

## 实测性能

RTX 5060 Ti · 16 GB

### LoRA 挂载、DiT 采样与 VAE 解码

| 测试项 | 配置 A | 配置 B | 测量范围 |
| :--- | ---: | ---: | :--- |
| 4-bit 底模挂载 LoRA | 无 LoRA：246.37 s（12.11 GiB） | 双 LoRA：**255.46 s（12.03 GiB）** | 耗时 +3.7%，挂载时无需整体反量化 |
| MiniMini-H3 FL2VA NVFP4（124 帧，20 步） | 249.89 s（SDPA） | **197.02 s（SageFP8）** | 仅 DiT 采样阶段 |
| LTX-2.5 22B 分块 VAE 解码（1536×896，97 帧） | 39.93 s（14.77 GiB） | **28.40 s（8.63 GiB）** | 仅 VAE 解码（耗时 −28.9%，解码阶段显存 −41.6%） |

### MiniMini-H3 NVFP4 端到端耗时

| 测试项 | FP16 VAE 基线 | SageFP8 + AV StepCache + Comfy-Org INT8-ConvRot VAE | 备注 |
| :--- | ---: | ---: | :--- |
| Scene D（FL2VA，832×480，124 帧，20 步） | 278.27 s | **164.09 s** | 端到端 |
| Scene E（Ref2VA，832×480，124 帧，20 步） | 276.93 s | **166.07 s** | 端到端，音频保护阻止了 6 次跳步 |

*H3，90 帧，仅 VAE 解码*：FP16 VAE 为 13.85 秒、5.40 GiB；Comfy-Org INT8-ConvRot VAE 为 3.85 秒、2.47 GiB。

[完整低显存记录、紧主机内存与画质数据 →](https://github.com/OrientLuna/OrbitX2V#benchmarks)

## 文档

- [画布工作流](example_workflows/ui/) · [API 示例](example_workflows/api/)
- [OrbitX2V 推理引擎](https://github.com/OrientLuna/OrbitX2V)
- [版本更新](CHANGELOG.md)

<details>
<summary>常见问题</summary>

**怎样确认模型由谁管理？**

查看 `model_info_json` 中的 `memory.residency_owner`。

**为什么拖入工作流没有反应？**

请使用 `example_workflows/ui/` 下的画布 JSON。`api/` 下的文件用于 API 请求。

**为什么 FastH3-Omni 启用 AV StepCache 后没有跳步？**

4–8 步蒸馏工作流可能触发短步保护。查看 `[orbit:perf]` 日志确认本次运行的保护状态。请确认 `ComfyUI-OrbitX2V` 已更新至 `v0.8.0`、`orbit-x2v >= 0.8.0`，并重启 ComfyUI。

</details>
