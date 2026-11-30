# 技术与架构说明 (`TECHNICAL_GUIDE.md`)

## 1. 模块化解耦架构

`Weibo_Archiver` 采用规则配置、数据源适配、媒体处理核心与交互界面四层解耦设计：

1. **配置与命名规则层 (`config/settings.json` + `config.py` + `naming.py`)**
   - 将多级目录开关与模板、按序重命名模板、同名防冲突策略、临时目录清理策略与原帖文本保存规则集中于 `config/settings.json`。
   - `ConfigManager` 通过临时文件原子替换持久化默认配置；单次任务可通过 `merged_with()` 生成隔离副本而不污染全局默认设置。
2. **数据源与媒体分发层 (`providers/` + `processors/` + `workflow.py`)**
   - `ProviderRegistry` 统一管理平台链接识别、帖子元数据拉取与媒体流下载；`WeiboProvider` 内置 Base62 `bid <-> mid` 转换、图床 PID 离线解码、新浪访客系统免登 `SUB` 申请及双端接口容错 ([mikf/gallery-dl weibo.py](https://github.com/mikf/gallery-dl/blob/master/gallery_dl/extractor/weibo.py), [Sina Visitor System Guide](https://dev.to/sami_8858131362756585e4f4/how-to-scrape-weibo-wei-bo-data-with-python-in-2026-the-sina-visitor-system-and-how-to-handle-it-1j6g))。
   - `ProcessorRegistry` 根据 `MediaAsset.kind` 将已下载文件路由至对应处理器，静态图像统一交由 `DualImageWatermarkProcessor` 调用 `restorer.py` 完成无水印重建。
3. **浏览层扩展捕获机制 (`browser-extension/`)**
   - 微博网页端在个人主页与信息流中采用虚拟滚动列表（`vue-recycle-scroller`），滚动离开视口的 DOM 卡片会被实时销毁复用。
   - 扩展通过 `page_hook.js`（`MAIN` 世界只读监听瀑布流接口响应与已挂载节点组件状态）配合 `content.js`（视口位置判定 + 有界 LRU 环形缓冲池，硬顶 30 条并在路由切换时清空），在不进入单帖详情页的前提下精准捕获浏览流中的帖子链接，同时避免长距离滚动造成数据堆积。

## 2. 零先验自标定双图恢复核心 (`restorer.py`)

### 2.1 图床退化特征
- **原图水印实心烙印**：开启水印后，`/large/` 全尺寸原图上的亮白文字核心区不透明度接近实心（实测中位数约 `0.90`，99% 分位超过 `0.98`），外围伴随暗色投影描边，无法通过改链接直接取得无水印原尺寸文件 ([weibo-crawler #196](https://github.com/dataabc/weibo-crawler/issues/196))，且单纯逆混色公式会严重放大 JPEG 量化噪声。
- **`/oslarge/` 无水印参考图的 USM 振铃**：`/oslarge/` 分支虽无水印，但宽度固定缩放至 `690px` ([GreasyFork Weibo Script](https://greasyfork.org/en/scripts/430877-download-weibo-images-videos-only-support-new-version-weibo-ui/code))，且服务端在降采样后叠加了强 USM 锐化，在高频高反差边缘两侧产生一正一负的成对偶极子振铃。

### 2.2 两阶段恢复流程
1. **低分网格全图零先验定位 (`_locate_regions`)**
   - **误差门控相位配准**：仅当 `phaseCorrelate` 平移后全图 85% 分位残差实质下降时采纳对齐，防止网格/蕾丝等重复纹理产生伪位移。
   - **高斯低通净通量残差**：利用 USM 算子的零直流增益（Zero-DC-Gain）特性，在低分网格经 $\sigma = 2.0\text{ px}$ 低通积分后抵消正负振铃偶极子，同时保留水印单向净能量通量。
   - **非共线正交梯度残差**：计算高分降采样图梯度与低分图梯度射线 $\{c\,\mathbf{g}_l : c \in [0.60, 1.60]\}$ 的正交距离，吸收同向边缘锐化倍率差异，专门捕获纯白高光背景上的同亮度白字边缘。
2. **笔画半径 $r_{\text{stroke}}$ 自标定局部精修 (`_restore_region`)**
   - 在未模糊原图笔画差分核上计算欧氏距离变换脊线，自动测出当前水印的物理笔画半宽 $r_{\text{stroke}}$，闭环驱动阴影捕获邻域、高光闭运算核、抗锯齿包边与外侧 Smoothstep 羽化宽度，自适应兼容不同字号与位置的水印。
   - 在局部裁剪框内执行 2 轮迭代反投影（IBP）、`3 × 3` 极值钳制锐化与 YCrCb 平坦环带亮度颗粒匹配，并以 JPEG `quality=98, 4:4:4` 无损透传原图 ICC 色彩配置与 EXIF。
