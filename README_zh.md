<div align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/orbitx2v_logo_light.png">
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/orbitx2v_logo_dark.png">
    <img alt="OrbitX2V" src="assets/brand/orbitx2v_logo_dark.png" width="360">
  </picture>

  <h2>OrbitX2V for ComfyUI</h2>

  <p><strong>在 ComfyUI 画布中运行大型视频生成模型。</strong></p>

  <p>
    <a href="CHANGELOG.md">v0.6.1</a>
    &nbsp;·&nbsp;
    <a href="#quickstart">安装</a>
    &nbsp;·&nbsp;
    <a href="example_workflows/ui/orbitx2v_fast_vae_dual_preview.json"><strong>下载示例工作流</strong></a>
    &nbsp;·&nbsp;
    <a href="README.md">English</a>
  </p>
</div>

- **自动管理显存。** 保持 `ownership_mode="auto"`，显存充裕时交由 ComfyUI 原生托管，紧显存时自动切至流式加载（最低支持物理 10 GB 显卡）。
- **自适应防 OOM 解码。** 新增 `OrbitX2VFastVAEDecode` 节点，按实时显存优先全空间时间分块并在显存不足时安全退避。

<a id="demos"></a>

## 效果演示

### 量化模型直接叠加 2 个 LoRA（不爆显存、不掉速）

常规方案在 4-bit / NVFP4 模型上挂多个 LoRA 常需反量化回 BF16（导致显存暴涨甚至 OOM）或做离线权重合并；OrbitX2V 直接在量化层动态叠加双 LoRA，显存几乎不变，耗时仅增 **3.7%**（MiniMini-H3-NVFP4 · RTX 5060 Ti · 16 GB）。

| 原始底座 | 叠加 2 个 LoRA |
| :---: | :---: |
| <img src="assets/gifs/v061_h3_nvfp4_base.gif" width="400" alt="NVFP4 原始底座"> | <img src="assets/gifs/v061_h3_nvfp4_2lora.gif" width="400" alt="NVFP4 双 LoRA 叠加"> |
| 246.37 s · 12.11 GiB | **255.46 s · 12.03 GiB** |

[更多多家族视频与画质对比 →](https://github.com/OrientLuna/OrbitX2V#demos)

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
<summary>Windows 便携版安装命令</summary>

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

[获取 MiniMini-H3 权重](https://huggingface.co/OrientLuna) · [获取 NVFP4 权重](https://huggingface.co/OrientLuna/MiniMini-H3-NVFP4)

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

| 显存 | 已验证模型与下限示例 |
| :--- | :--- |
| 10 GB（物理卡） | HunyuanVideo 1.5（6.33 GiB）、Wan2.2 A14B（7.02 GiB）、MiniMini-H3 轻量配置（8.40 GiB） |
| 12 GB*（模拟压测） | MiniMini-H3 FL2VA（8.08 GiB）、NVFP4 FL2VA 端到端闭环（33/33 压测全通过） |
| 16 GB | MiniMini-H3、LTX-2.5 22B（1536 × 896 两阶段）、LingBot-30B |
| 20–48 GB | 更高分辨率及更多模型原生常驻配置 |

\* 标有 `*` 的档位在物理 16 GB 显卡模拟显存上限条件下测得；运行需要 CUDA。

[完整硬件矩阵 →](https://github.com/OrientLuna/OrbitX2V/blob/main/docs/HARDWARE_MATRIX_zh.md)

<a id="benchmarks"></a>

## 实测性能

RTX 5060 Ti · 16 GB

| 测试 | 基线 | 优化后 | 变化 |
| :--- | ---: | ---: | ---: |
| LTX-2.5 22B VAE 解码 | 39.93 s | 28.40 s | **耗时减少 28.9%（显存 −41.6%）** |
| MiniMax-H3 VAE 解码 | 13.85 s | 3.85 s | **3.60×（显存 −54.3%）** |
| 量化底座叠加 2 个 LoRA | 246.37 s | 255.46 s | **耗时仅增 3.7%（零反量化）** |

[完整低显存下限、紧内存与画质数据 →](https://github.com/OrientLuna/OrbitX2V#benchmarks)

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

**找不到 Fast VAE 节点？**

确认节点和核心引擎均已更新到配套的 `v0.6.1`（`orbit-x2v >= 0.6.1`），并重启 ComfyUI。

</details>

[Apache-2.0](LICENSE)
