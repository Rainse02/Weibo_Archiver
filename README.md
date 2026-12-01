# Weibo_Archiver

面向新浪微博高分原图的双图无水印恢复与结构化图集归档工具（版本 `1.0.0`），内置 **Weibo Archiver** 浏览器扩展、本地可视化 Web 控制台、终端交互菜单（TUI）、命令行批处理接口（CLI）以及**完全可选的轻量 AI 模型超频段纹理增强后端**。

当创作者启用图片水印后，微博图床会在 `/large/` 原图服务端合成文字水印与投影 ([weibo-crawler #196](https://github.com/dataabc/weibo-crawler/issues/196))，同时保留宽度缩至 `690px` 的无水印分支 `/oslarge/` ([GreasyFork Weibo Script](https://greasyfork.org/en/scripts/430877-download-weibo-images-videos-only-support-new-version-weibo-ui/code))。本项目配对拉取同源双图，全自动定位并消除水印，100% 保留非水印区域原生像素、ICC 色彩配置与 EXIF 信息。

## 功能概览

1. **全场景微博链接识别与按需选图（默认处理整帖全部图片）**
   - **支持浏览流点击看大图链接 (`?layerid=`)**：除标准桌面端/移动端单帖详情链接与图床直链外，原生支持在首页、个人主页或搜索页直接点击图片放大后地址栏显示的 `https://weibo.com/?layerid=<mid>` 链接。
   - **可选单张/部分图片提取（默认全部）**：无论是浏览器扩展、Web 控制台粘贴链接还是命令行 `-s`，默认均自动处理原帖全部图片；需要时可通过扩展看大图浮层的 **`+ 当前单图`**、弹窗内的序号胶囊、Web 控制台的 **“预览选图”** 缩略图网格，或序号语法（如 `2`、`1,3-5`）仅提取指定图片。
   - **真实原帖序号锁定**：仅提取部分图片时，输出文件名中的 `{index}` 始终保留其在原帖中的真实顺序位置（例如仅选第 3 张则输出为 `Image_03_...`），分批次提取同一帖子的不同单图绝不重名或错位。
2. **可选 AI 模型高频纹理补全与双运行时解耦 (`ai_backends.py` + `restorer.py`)**
   - **默认零额外依赖，按需一键开启**：默认采用纯 OpenCV 极速引擎；针对 4K/14MP 大倍率原图因 `690w` 缩略图混叠丢失周期性针织纹/网格细节的场景，可在 Web 控制台 **“AI 模型修复”** 标签页、TUI 或命令行 `--enable-model` 开启神经网络高频补全。
   - **优先复用本地 PyTorch（免装额外 Runtime）**：自动检测当前 Python 环境是否已安装 `PyTorch (torch)`，有则直接加载 `.pt` 模型（如 `big-lama.pt`）推理，**完全不需要安装 `onnxruntime`**；若当前环境无 `PyTorch`，则检测轻量 `onnxruntime` 或给出环境切换提示与一键补齐选项。
   - **双图低频锁死 + 模型仅补超频段细节（防 AI 幻觉）**：默认 `hybrid_hf` 融合模式仅在窄笔画核 `hf_mask` 内提取模型生成的超频段纹理残差 $H_{\text{model}} = I_{\text{model}} - \text{DownUp}(I_{\text{model}})$，宏观色彩与五官/衣物结构 100% 锁死在无水印参考图上，外围柔光投影区继续通过代数消影保留 100% 原生 4K 像素。
   - **本地路径自动检测、自动拉取与多模型兼容接口**：自动扫描自定义路径、`./models/` 目录与本地 PyTorch Hub 缓存；支持一键拉取免授权公开模型（如遇代理或授权限制自动回退并给出直链与放置路径），同时提供 `BaseInpaintModelAdapter` 与 `custom` 槽位以便无缝替换 [LaMa](https://github.com/advimman/lama)、[OpenCV LaMa ONNX](https://huggingface.co/opencv/inpainting_lama)、[MI-GAN](https://github.com/picsart-ai-research/mi-gan) 或任意自定义修复模型。
3. **浏览层级自动捕获与容量受控扩展 (`browser-extension/` · `Weibo Archiver`)**
   - **无需进入详情页**：浏览信息流或个人主页时自动捕获滚动经过的有图微博，卡片头部提供 **`+ 队列`** 按钮；点击看大图时浮层顶部直接提供 **`+ 当前单图 (#k/N)`** 与 **`+ 整帖全部 (N图)`** 双快捷按钮（按住 `Shift` 点击可立即启动处理）。
   - **严格防爆炸与按序号点选**：内置有界环形缓冲池（硬上限 30 条，切换页面自动清空），弹窗提供范围与条数上限（`8 / 15 / 25` 条）控制，点击任意帖子的图片数标签即可展开 `[1] [2] ... [N]` 序号点选器，并支持自动同步微博登录 `SUB` Cookie ([mikf/gallery-dl weibo.py](https://github.com/mikf/gallery-dl/blob/master/gallery_dl/extractor/weibo.py), [Sina Visitor System Guide](https://dev.to/sami_8858131362756585e4f4/how-to-scrape-weibo-wei-bo-data-with-python-in-2026-the-sina-visitor-system-and-how-to-handle-it-1j6g))。
4. **对称双栏 Studio 控制台与解耦规则配置 (`config/settings.json`)**
   - **可定制多级目录（默认尾置日期）**：默认按 `<输出根目录> / {author_id} / {tags}_{date}` 组织，一级目录与图集子目录均可独立开关或修改模板。
   - **有序带标签重命名与自动清理**：默认按 `Image_{index}_{author_id}_{tag}.jpg` 重命名并内置防冲突递增保护；全部修复校验完成后默认自动删除 `raw/` 与 `low_no_watermark/` 临时目录，并可按开关保存 `post_content.txt`。

## 项目目录结构

```text
Weibo_Archiver/
├── LICENSE                          # MIT 开源许可证
├── README.md                        # 使用指南与配置参考
├── docs/
│   └── TECHNICAL_GUIDE.md           # 架构设计、双图消影与模型兼容接口说明
├── models/                          # 本地可选修复模型权重存放目录 (默认 gitignore 忽略大文件)
│   ├── README.md                    # 预设模型直链与放置说明
│   └── adapters/                    # 第三方自定义模型 Python 适配器扩展模板
├── browser-extension/               # Chrome / Edge 扩展 (Weibo Archiver)
├── config/
│   └── settings.json                # 独立持久化的默认规则与可选模型配置
├── pyproject.toml                   # Python 打包配置 (1.0.0)
├── requirements.txt                 # 核心运行依赖清单（零重型框架强绑）
├── run.py                           # 统一启动入口（Web UI / TUI / CLI）
├── weibo_archiver/
│   ├── models.py                    # 通用帖子、媒体与选图范围模型
│   ├── config.py                    # 配置读写与校验管理
│   ├── naming.py                    # 目录渲染与防冲突重命名引擎
│   ├── ai_backends.py               # PyTorch/ONNX 环境探测、模型自动拉取与多模型适配器中心
│   ├── restorer.py                  # 双图物理消影 + 可选模型频带解耦恢复核心
│   ├── providers/                   # 平台数据源适配层
│   ├── processors/                  # 媒体后处理分发层
│   ├── workflow.py                  # 多任务并发与子集选图编排引擎
│   ├── cli.py                       # 命令行与终端交互菜单
│   └── web/                         # 本地 Web 服务、模型管理接口与对称工作台前端
└── tests/
    └── test_suite.py                # 自动化测试套件
```

## 安装与快速使用

### 1. 启动本地服务与 Web 控制台

```powershell
# 若你本机已有 PyTorch 虚拟环境，直接在该环境下安装基础依赖并启动即可（无需安装 onnxruntime）：
pip install -r requirements.txt
python run.py
```

启动后默认监听 `http://127.0.0.1:8765` 并自动打开对称双栏控制台：
- **左侧工作区**：管理扩展同步队列、粘贴单帖或 `?layerid=` 链接、切换 **“全部图片 (默认) / 选择部分序号”**，或点击 **“预览选图”** 直接在缩略图网格上勾选目标图片；
- **右侧工作台**：包含 **“目录层级 / 命名与释义 / AI 模型修复 / 高级设置”** 四个标签页，支持实时检测本地 `PyTorch` 环境、浏览选择本机已有 `.pt / .onnx` 模型或一键自动拉取权重至 `./models/`。

### 2. 命令行用法与模型管理参考（虚拟链接格式）

```powershell
# 检测当前 Python 环境的 PyTorch / ONNX Runtime 状态及本地 models/ 权重情况
python run.py --model-status

# 自动拉取适用于已有 PyTorch 环境的 Big-LaMa (.pt) 模型至 ./models/big-lama.pt（如遇代理限制会输出直链）
python run.py --download-model lama_pytorch
# 若需要通过本地代理拉取模型：
python run.py --download-model lama_pytorch --proxy "http://127.0.0.1:7890"

# 开启模型高频修复并保存为默认配置（也可通过 --model-path 指定本机其他目录已有的权重）
python run.py --enable-model --model-id lama_pytorch --save-defaults
python run.py --enable-model --model-path "D:/models/big-lama.pt" --save-defaults

# 若在无 PyTorch 的纯净环境运行，可按需一键补齐轻量级 ONNX Runtime 并拉取 ONNX 模型：
python run.py --install-runtime auto
python run.py --download-model lama_onnx

# 批量处理整帖全部图片或按序号只选部分图片
python run.py "https://weibo.com/<uid>/<bid>" "https://weibo.com/?layerid=<mid>"
python run.py "https://weibo.com/?layerid=<mid>" -s 2
```

## 命名字段参考

| 字段变量 | 含义说明 | 虚拟格式示例 |
| :--- | :--- | :--- |
| `{index}` | 图片在原帖中的真实顺序编号（即使仅选部分图片也保持原帖序号） | `01`, `02` |
| `{author_id}` / `{uid}` | 作者固定数字 UID | `1000000001` |
| `{author}` | 作者当前微博昵称 | `示例作者` |
| `{tag}` | 原帖第 1 个 `#话题#`（无话题时自动取正文短摘要） | `摄影` |
| `{tags}` | 原帖前 3 个 `#话题#` 用 `-` 拼接 | `摄影-日常` |
| `{slug}` | 剥离话题、表情与链接后的正文前 12 字摘要 | `示例图文内容摘要` |
| `{date}` / `{datetime}` | 原帖发布日期 (`YYYY-MM-DD`) / 精确时间戳 (`YYYYMMDD_HHMMSS`) | `2026-01-15` |
| `{year}` / `{month}` | 发布年份 / 年月（适合跨年分目录归档） | `2026` / `2026-01` |
| `{bid}` / `{mid}` | 原帖 Base62 短链标识 / 纯数字编号 | `AbCdEfGhI` / `5000000000000001` |
| `{pid}` | 图床原始图片文件名 | `001AbCdEgy1example00001j30u0190000` |

## 开源许可

本项目基于 [MIT License](LICENSE) 开源发布。
