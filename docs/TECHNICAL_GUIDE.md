# 技术与架构说明 (`TECHNICAL_GUIDE.md`)

## 1. 模块化解耦架构

`Weibo_Archiver` 采用规则配置、数据源适配、双图物理恢复、可选神经高频后端与交互界面五层解耦设计：

1. **配置与命名规则层 (`config/settings.json` + `config.py` + `naming.py`)**
   - 将多级目录开关与模板、按序重命名模板、同名防冲突策略、临时目录清理策略、原帖文本保存规则以及可选 AI 模型参数 (`ModelInpaintRules`) 集中于 `config/settings.json`。
   - `ConfigManager` 通过临时文件原子替换持久化默认配置；单次任务可通过 `merged_with()` 生成隔离副本而不污染全局默认设置。
2. **数据源与媒体分发层 (`providers/` + `processors/` + `workflow.py`)**
   - `ProviderRegistry` 统一管理平台链接识别、帖子元数据拉取与媒体流下载；`WeiboProvider` 内置 Base62 `bid <-> mid` 转换、图床 PID 离线解码、新浪访客系统免登 `SUB` 申请及双端接口容错 ([mikf/gallery-dl weibo.py](https://github.com/mikf/gallery-dl/blob/master/gallery_dl/extractor/weibo.py), [Sina Visitor System Guide](https://dev.to/sami_8858131362756585e4f4/how-to-scrape-weibo-wei-bo-data-with-python-in-2026-the-sina-visitor-system-and-how-to-handle-it-1j6g))。
   - `ProcessorRegistry` 根据 `MediaAsset.kind` 将已下载文件路由至对应处理器，静态图像交由 `DualImageWatermarkProcessor` 调用 `restorer.py` 完成无水印重建。
3. **可选 AI 模型与双运行时适配层 (`ai_backends.py`)**
   - **零强依赖运行时探测 (`probe_runtime_environment`)**：采用惰性模块探测（`importlib.util.find_spec`），优先检测并复用用户已有的 `PyTorch (torch)` 环境加载 TorchScript `.pt` 权重，完全不要求安装 `onnxruntime`；仅在当前解释器无 `PyTorch` 时回退检测轻量 `onnxruntime` 或给出补齐提示。
   - **三级模型路径发现 (`resolve_model_status`)**：依次检索用户显式指定的 `custom_model_path`、项目根目录下 `models/`（含 `models/inpaint/`）以及本地 `~/.cache/torch/hub/checkpoints/` 缓存。
   - **可扩展模型兼容协议 (`BaseInpaintModelAdapter` & `ModelRegistry`)**：内置 [LaMa](https://github.com/advimman/lama) (`big-lama.pt` / [OpenCV LaMa ONNX](https://huggingface.co/opencv/inpainting_lama) / [量化版 LaMa](https://huggingface.co/g-ronimo/lama)) 与 [MI-GAN](https://github.com/picsart-ai-research/mi-gan) 规格，并暴露统一的 `forward_tile(bgr_tile_u8, mask_tile_u8) -> bgr_f32` 抽象接口与 `custom_*` 张量配置，支持零代码接入第三方 `.pt/.onnx` 模型或通过 `custom_adapter="script.py:ClassName"` 挂载任意自定义网络。

## 2. 双图物理消影与频带解耦神经高频融合 (`restorer.py`)

1. **全图物理归一化检测与三层掩膜解耦**
   - 在与无水印参考图同尺度的 `INTER_AREA` 网格上完成亚像素相位配准与 USM 锐化增益对齐，提取白字正向透射率、暗部投影越界率、平滑色度残差与正交梯度残差，精准定位 `(outer_box, inner_box)`。
   - 局部精配准后解耦出三层区域：窄前景笔画核 `fg_mask`、仅向真实暗向投影侧微扩的内棱线高频重建区 `hf_mask`、以及向下自然包覆外投影柔光尾迹的 `tot_mask`。
2. **阴影守恒分解与多尺度谐波色差对齐**
   - 仅对 `hf_mask` 执行阴影比例预清零再做同尺度降采样—反投影，使外圈柔光阴影在 `H_clean = hr_no_stroke - L_hr_band` 中 100% 代数抵消，完整保留外围原生 4K 像素；同时用双尺度归一化高斯卷积平滑延拓掩膜外微色差得到 `L_target`。
3. **双后端高频重建（纯 OpenCV 各向异性条带拼合 vs 1:1 模型频带解耦）**
   - **纯算法模式（默认）**：根据周围干净纹理梯度各向异性自动调整控制网格长宽比，通过 8 向跨笔画锁相抽头与局部 RMS 能量补偿快速重建纹理。
   - **AI 混合高频模式 (`model_inpaint.enabled = true`, `fusion_mode = "hybrid_hf"`)**：在 `1:1` 原生分辨率下裁取包覆 `hf_mask` 的局部上下文窗口（掩膜外已消除投影、掩膜内以无水印 `L_target` 预填充）送入模型得到 `I_model`，再用完全相同的降采样—反投影算子分离出超频段纹理残差 $H_{\text{model}} = I_{\text{model}} - \text{IBP}(\text{Down}(I_{\text{model}}))$ 填入 `w_hf`，确保宏观色彩与结构严格忠于真实无水印参考图，同时在粗笔画内部接通连续锐利的周期性高频细节。
