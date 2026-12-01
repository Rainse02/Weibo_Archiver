# 本地可选修复模型目录 (`models/`)

本目录用于存放可选的局部高频纹理修复模型权重（`.pt` / `.onnx`），所有大体积权重文件默认已被 `.gitignore` 忽略，不会污染 Git 仓库。

## 1. 支持的预设模型与手动下载参考

当在控制台或配置文件开启 `model_inpaint.enabled = true` 时，系统会按以下顺序自动检索：
1. 用户显式指定的 `custom_model_path`（可以是任意磁盘位置的已有模型文件）；
2. 本目录 `models/` 下的标准文件名；
3. 若使用 `PyTorch` 且选择 `lama_pytorch`，还会自动检查本地 PyTorch 缓存 `~/.cache/torch/hub/checkpoints/big-lama.pt`（如果你本地装过 IOPaint / Lama-Cleaner，无需重复下载）。

| 模型 ID (`model_id`) | 适用运行时 | 标准保存文件名 | 体积 | 官方/社区公开获取链接 |
| :--- | :--- | :--- | :--- | :--- |
| `lama_pytorch`（推荐已有 PyTorch 环境） | `PyTorch` (`torch.jit`) | `big-lama.pt` | ~196 MB | `https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt` |
| `lama_onnx`（免 PyTorch 轻量版） | `ONNX Runtime` | `inpainting_lama_2025jan.onnx`（亦识别 `lama_fp32.onnx`） | ~92.6 MB | `https://huggingface.co/opencv/inpainting_lama/resolve/main/inpainting_lama_2025jan.onnx` |
| `lama_onnx_int8`（CPU 超轻量量化版） | `ONNX Runtime` | `lama_int8.onnx` | ~61.5 MB | `https://huggingface.co/g-ronimo/lama/resolve/main/lama_int8.onnx` |
| `migan_onnx`（移动端高速修复架构） | `ONNX Runtime` | `migan_512_places2.onnx` | ~30~80 MB | 需从官方仓库获取：`https://github.com/picsart-ai-research/mi-gan` |

## 2. 替换或接入其他自定义模型

- **零代码配置接入**：将任意单图修复 TorchScript (`.pt`) 或 ONNX (`.onnx`) 权重指定到 `custom_model_path`，将 `model_id` 设为 `custom`，并根据该模型的输入规范配置 `custom_input_size`（`0` 为动态尺寸，`512` 为固定分块）、`custom_input_range`（`0_1` / `minus1_1` / `0_255`）与 `custom_mask_invert`。
- **Python 插件级扩展**：在 `models/adapters/` 下新建 `.py` 文件继承 `weibo_archiver.ai_backends.BaseInpaintModelAdapter`（或配置 `custom_adapter = "my_script.py:MyAdapter"`），即可接入任意自定义 `nn.Module`（`.pth` / `.safetensors`）或扩散/Transformer 修复网络。
