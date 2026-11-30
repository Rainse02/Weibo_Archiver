# Weibo_Archiver

面向新浪微博高分原图的双图无水印恢复与结构化图集归档工具（版本 `1.0.0`），内置 **Weibo Archiver** 浏览器扩展、本地可视化 Web 控制台、终端交互菜单（TUI）与命令行批处理接口（CLI）。

当创作者启用图片水印后，微博图床会在 `/large/` 原图服务端合成文字水印与投影 ([weibo-crawler #196](https://github.com/dataabc/weibo-crawler/issues/196))，同时保留宽度缩至 `690px` 的无水印分支 `/oslarge/` ([GreasyFork Weibo Script](https://greasyfork.org/en/scripts/430877-download-weibo-images-videos-only-support-new-version-weibo-ui/code))。本项目配对拉取同源双图，全自动定位并消除水印，100% 保留非水印区域原生像素、ICC 色彩配置与 EXIF 信息。

## 功能概览

1. **全场景微博链接识别与按需选图（默认处理整帖全部图片）**
   - **支持浏览流点击看大图链接 (`?layerid=`)**：除标准桌面端/移动端单帖详情链接与图床直链外，原生支持在首页、个人主页或搜索页直接点击图片放大后地址栏显示的 `https://weibo.com/?layerid=<mid>` 链接。
   - **可选单张/部分图片提取（默认全部）**：无论是浏览器扩展、Web 控制台粘贴链接还是命令行 `-s`，默认均自动处理原帖全部图片；需要时可通过扩展看大图浮层的 **`+ 当前单图`**、弹窗内的序号胶囊、Web 控制台的 **“预览选图”** 缩略图网格，或序号语法（如 `2`、`1,3-5`）仅提取指定图片。
   - **真实原帖序号锁定**：仅提取部分图片时，输出文件名中的 `{index}` 始终保留其在原帖中的真实顺序位置（例如仅选第 3 张则输出为 `Image_03_...`），分批次提取同一帖子的不同单图绝不重名或错位。
2. **浏览层级自动捕获与容量受控扩展 (`browser-extension/` · `Weibo Archiver`)**
   - **无需进入详情页**：浏览信息流或个人主页时自动捕获滚动经过的有图微博，卡片头部提供 **`+ 队列`** 按钮；点击看大图时浮层顶部直接提供 **`+ 当前单图 (#k/N)`** 与 **`+ 整帖全部 (N图)`** 双快捷按钮（按住 `Shift` 点击可立即启动处理）。
   - **严格防爆炸与按序号点选**：内置有界环形缓冲池（硬上限 30 条，切换页面自动清空），弹窗提供范围与条数上限（`8 / 15 / 25` 条）控制，点击任意帖子的图片数标签即可展开 `[1] [2] ... [N]` 序号点选器，并支持自动同步微博登录 `SUB` Cookie ([mikf/gallery-dl weibo.py](https://github.com/mikf/gallery-dl/blob/master/gallery_dl/extractor/weibo.py), [Sina Visitor System Guide](https://dev.to/sami_8858131362756585e4f4/how-to-scrape-weibo-wei-bo-data-with-python-in-2026-the-sina-visitor-system-and-how-to-handle-it-1j6g))。
3. **对称双栏 Studio 控制台与解耦规则配置 (`config/settings.json`)**
   - **可定制多级目录（默认尾置日期）**：默认按 `<输出根目录> / {author_id} / {tags}_{date}` 组织，一级目录与图集子目录均可独立开关或修改模板。
   - **有序带标签重命名与自动清理**：默认按 `Image_{index}_{author_id}_{tag}.jpg` 重命名并内置防冲突递增保护；全部修复校验完成后默认自动删除 `raw/` 与 `low_no_watermark/` 临时目录，并可按开关保存 `post_content.txt`。

## 项目目录结构

```text
Weibo_Archiver/
├── README.md                        # 使用指南与配置参考
├── docs/
│   └── TECHNICAL_GUIDE.md           # 架构设计与双图去水印原理说明
├── browser-extension/               # Chrome / Edge 扩展 (Weibo Archiver)
│   ├── manifest.json
│   ├── page_hook.js                 # 瀑布流数据监听与虚拟列表实例解析
│   ├── content.js                   # 视口卡片扫描、看大图浮层快捷栏与有界缓冲
│   ├── background.js                # 本地服务队列推送、右键菜单与 Cookie 同步
│   ├── popup.html                   # 扩展多选、分图序号点选与上限控制弹窗
│   ├── popup.js
│   └── icons/
├── config/
│   └── settings.json                # 独立持久化的默认规则配置
├── pyproject.toml                   # Python 打包配置 (1.0.0)
├── requirements.txt                 # 运行依赖清单
├── run.py                           # 统一启动入口（Web UI / TUI / CLI）
├── weibo_archiver/
│   ├── models.py                    # 通用帖子、媒体与选图范围模型
│   ├── config.py                    # 配置读写与校验管理
│   ├── naming.py                    # 目录渲染与防冲突重命名引擎
│   ├── restorer.py                  # 零先验自标定双图去水印核心
│   ├── providers/                   # 平台数据源适配层
│   ├── processors/                  # 媒体后处理分发层
│   ├── workflow.py                  # 多任务并发与子集选图编排引擎
│   ├── cli.py                       # 命令行与终端交互菜单
│   └── web/                         # 本地 Web 服务、缩略图代理与对称工作台前端
└── tests/
    └── test_suite.py                # 自动化测试套件
```

## 默认输出目录示例

```text
output/
└── 1000000001/                             # 一级目录：{author_id}（可开关/可改模板）
    └── 摄影-日常_2026-01-15/                # 图集目录：{tags}_{date}（日期默认置于末尾）
        ├── post_content.txt                # 原帖完整正文与源链接映射清单（可开关/可改路径）
        ├── Image_01_1000000001_摄影.jpg     # 按原帖真实顺序重命名后的无水印原图
        ├── Image_02_1000000001_摄影.jpg
        ├── raw/                            # [默认校验完成后自动删除；可配置保留]
        └── low_no_watermark/               # [默认校验完成后自动删除；可配置保留]
```

## 安装与快速使用

### 1. 启动本地服务与 Web 控制台

```powershell
pip install -r requirements.txt
python run.py
```

启动后默认监听 `http://127.0.0.1:8765` 并自动打开对称双栏控制台：
- **左侧工作区**：管理扩展同步队列、粘贴单帖或 `?layerid=` 链接、切换 **“全部图片 (默认) / 选择部分序号”**，或点击 **“预览选图”** 直接在缩略图网格上勾选目标图片；
- **右侧工作台**：顶部实时预览落盘路径，下方通过 **“目录层级与清理 / 图片命名与字段释义 / 高级设置与说明”** 三个标签页管理所有规则并一键保存为默认配置。

### 2. 加载浏览器扩展 `Weibo Archiver`

1. 在 Chrome 打开 `chrome://extensions/`（或 Edge 打开 `edge://extensions/`），开启右上角 **“开发者模式”**；
2. 点击 **“加载已解压的扩展程序”**，选择项目内的 `browser-extension` 目录；
3. 在微博任意页面浏览：
   - **浏览流卡片**：点击卡片头部的 **`+ 队列`** 将整帖加入队列；
   - **点击查看大图 (`?layerid=`)**：大图浮层顶部自动出现 **`+ 当前单图 (#k/N)`** 与 **`+ 整帖全部 (N图)`**，一键即可只收当前单张或收齐整帖；
   - **工具栏弹窗**：点击扩展图标可批量勾选近期浏览帖子，点击帖子右侧的 **`全部 N 图 ▾`** 即可展开序号胶囊挑选指定几张图片。

### 3. 命令行与终端菜单用法（虚拟链接格式参考）

以下示例均为虚拟占位格式参考，实际使用时替换为真实链接：

```powershell
# 启动终端交互菜单 (TUI)
python run.py tui

# 批量处理整帖全部图片（默认）：支持单帖详情链接、?layerid= 看大图链接与图床直链
python run.py "https://weibo.com/<uid>/<bid>" "https://weibo.com/?layerid=<mid>"
python run.py "https://wx1.sinaimg.cn/large/<pid>.jpg"

# 可选只处理部分图片（-s 指定原帖 1-based 序号范围，或在链接后附带 #p=1,3-5）
python run.py "https://weibo.com/?layerid=<mid>" -s 2
python run.py "https://weibo.com/<uid>/<bid>" -s 1,3-5

# 从文件按行批量导入链接，并保留临时目录
python run.py -i links.txt --keep-temp

# 自定义目录与文件命名模板，并通过 --save-defaults 保存为新的默认配置
python run.py --parent-tpl "{author}_{author_id}" --album-tpl "{tags}_{date}" --file-tpl "Image_{index}_{author_id}_{tag}" --save-defaults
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
