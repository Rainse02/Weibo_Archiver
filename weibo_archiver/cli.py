# -*- coding: utf-8 -*-
"""
weibo_archiver/cli.py
命令行与终端交互菜单入口（支持 ?layerid= 链接、按序号选图、可选 AI 模型修复开关、环境探测与模型自动拉取）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

from .ai_backends import (
    DownloadProgress,
    default_model_registry,
    download_model_weights,
    install_onnx_runtime,
    probe_runtime_environment,
    resolve_model_status,
)
from .config import AppSettings, ConfigManager
from .models import parse_index_selection
from .naming import simulate_rule_preview
from .providers import extract_targets_from_text
from .restorer import restore_image
from .web.server import launch_web_ui
from .workflow import BatchJobResult, TaskRunner


def _print_model_and_runtime_report(settings: AppSettings) -> None:
    st = resolve_model_status(settings.model_inpaint)
    rt = st["runtime_probe"]
    print("\n==================== AI 模型与运行环境诊断 ====================")
    print(f" Python 解释器 : {rt['python_executable']}")
    print(
        f" PyTorch 环境  : {'已安装 (' + rt['torch_version'] + ' · ' + rt['torch_device_name'] + ')' if rt['torch_available'] else '未检测到 (若本机已有 PyTorch 环境可切换对应解释器，无需装 onnxruntime)'}"
    )
    print(
        f" ONNX Runtime  : {'已安装 (' + rt['ort_version'] + ' · ' + ', '.join(rt['ort_providers']) + ')' if rt['ort_available'] else '未安装 (使用 PyTorch 时无需安装；无 PyTorch 时可按需补齐)'}"
    )
    print(f" 模型修复开关  : {'开启' if settings.model_inpaint.enabled else '关闭（纯 OpenCV 极速模式）'}")
    print(f" 当前所选模型  : {st['selected_spec']['display_name']} [{settings.model_inpaint.model_id}]")
    print(f" 模型目录      : {st['models_dir']}")
    if st["model_found"]:
        print(f" 权重文件路径  : {st['resolved_model_path']} ({st['resolved_size_mb']} MB)")
    else:
        print(f" 权重文件路径  : 未检测到（预期存放位置: {st['target_save_path']}）")
        if st["selected_spec"]["download_urls"]:
            print(f" 公开下载直链  : {st['selected_spec']['download_urls'][0]}")
        elif st["selected_spec"]["project_url"]:
            print(f" 官方获取页面  : {st['selected_spec']['project_url']}")
    print(f" 综合诊断结论  : {st['status_hint']}")
    if rt["status_level"] in ("missing_runtime", "ort_cpu_only"):
        rec_v = rt.get("recommended_ort_variant", "cuda_bundled")
        print(f" 推荐安装命令  : {rt['install_commands'].get(rec_v, '')}")
    print("==============================================================\n")


def _run_cli_model_download(model_id: str, settings: AppSettings) -> int:
    spec = default_model_registry.get_spec(model_id)
    print(f"准备获取模型: {spec.display_name} -> {settings.model_inpaint.model_dir}")
    prog = DownloadProgress()
    res = download_model_weights(
        model_id=spec.model_id,
        model_dir_str=settings.model_inpaint.model_dir,
        proxy=settings.network.proxy,
        progress=prog,
    )
    print(f"\n[{res.status}] {res.message}")
    if res.status != "completed":
        if res.manual_urls:
            print("可直接复制以下链接在浏览器或下载工具中下载：")
            for u in res.manual_urls:
                print(f"  - {u}")
        if res.project_url:
            print(f"模型主页参考: {res.project_url}")
        print(f"下载完成后请保存至: {res.target_path}")
        return 1
    return 0


def _configure_ai_in_tui(settings: AppSettings) -> None:
    while True:
        _print_model_and_runtime_report(settings)
        mi = settings.model_inpaint
        print("  1) 切换模型修复总开关         [当前: " + ("开启" if mi.enabled else "关闭") + "]")
        print(f"  2) 选择模型预设/兼容槽位      [当前: {mi.model_id}]")
        print(f"  3) 选择推理后端与设备         [后端={mi.runtime}, 设备={mi.device}]")
        print(f"  4) 指定本机已有模型文件路径   [当前: {mi.custom_model_path or '自动扫描 ./models'}]")
        print(f"  5) 自动拉取当前所选模型权重至 {mi.model_dir}")
        print("  6) 一键补齐轻量 ONNX Runtime（仅在无 PyTorch 环境时需要）")
        print("  0) 返回上级主菜单")
        sub = input("\n请选择 AI 配置操作 [0-6]: ").strip()
        if sub == "0":
            return
        elif sub == "1":
            mi.enabled = not mi.enabled
        elif sub == "2":
            specs = default_model_registry.list_specs()
            for idx, sp in enumerate(specs, start=1):
                print(f"    {idx}) {sp.model_id:16s} - {sp.display_name}")
            pick = input("输入编号选择模型: ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(specs):
                mi.model_id = specs[int(pick) - 1].model_id
        elif sub == "3":
            rt_in = input(f"推理后端 (auto/pytorch/onnx, 回车保持 {mi.runtime}): ").strip().lower()
            if rt_in in ("auto", "pytorch", "onnx"):
                mi.runtime = rt_in
            dv_in = input(f"计算设备 (auto/cuda/mps/dml/cpu, 回车保持 {mi.device}): ").strip().lower()
            if dv_in in ("auto", "cuda", "mps", "dml", "cpu"):
                mi.device = dv_in
        elif sub == "4":
            p_in = input("输入本机已有 .pt / .onnx 完整路径（输入 clear 清空恢复自动扫描）: ").strip()
            if p_in.lower() == "clear":
                mi.custom_model_path = ""
            elif p_in:
                mi.custom_model_path = p_in.strip('"').strip("'")
        elif sub == "5":
            _run_cli_model_download(mi.model_id, settings)
        elif sub == "6":
            probe = probe_runtime_environment(use_subprocess_for_ort=True)
            if probe.torch_available:
                print(f"[提示] 当前环境已安装 PyTorch ({probe.torch_version})，可直接运行 .pt 模型，无需安装 onnxruntime。")
            print("\n可选 ONNX Runtime 规格（安装前会自动卸载互斥旧包防止冲突）：")
            print("  1) cuda_bundled - onnxruntime-gpu[cuda,cudnn] (NVIDIA 显卡推荐：自带 CUDA12+cuDNN9 动态库)")
            print("  2) cuda         - onnxruntime-gpu             (NVIDIA 显卡：复用本机已有系统 CUDA 12 或 PyTorch 库)")
            print("  3) directml     - onnxruntime-directml        (Windows AMD / Intel 显卡 DirectX 12 加速)")
            print("  4) cpu          - onnxruntime                 (纯 CPU 基础版，无显卡加速)")
            v_pick = input("请选择要安装的规格编号 [1-4，回车取消]: ").strip()
            v_map = {"1": "cuda_bundled", "2": "cuda", "3": "directml", "4": "cpu"}
            if v_pick not in v_map:
                continue
            ans = install_onnx_runtime(v_map[v_pick], proxy=settings.network.proxy)
            print(ans["message"])
            if ans["output_tail"]:
                print(ans["output_tail"])


def run_interactive_tui(cfg_manager: ConfigManager) -> int:
    settings = cfg_manager.load()
    while True:
        pv = simulate_rule_preview(settings)
        ms = resolve_model_status(settings.model_inpaint)
        ai_desc = (
            f"开启 ({settings.model_inpaint.model_id} · {'就绪' if ms['ready'] else '待配置权重/环境'})"
            if settings.model_inpaint.enabled
            else "关闭（纯 OpenCV 极速引擎）"
        )
        print("\n============================================================")
        print(" Weibo_Archiver · 终端交互菜单 (TUI)")
        print("============================================================")
        print(f" [目录预览] {pv['album_dir']}")
        print(f" [文件预览] {', '.join(pv['sample_files'])}")
        print(f" [原帖文本] {pv['text_file'] or '关闭'}")
        print(f" [临时清理] {'自动删除 raw/ 与 low_no_watermark/' if settings.cleanup.delete_temp_dirs else '保留'}")
        print(f" [模型修复] {ai_desc}")
        print("------------------------------------------------------------")
        print("  1) 粘贴多条链接执行归档（支持详情页 / ?layerid= 链接 / 可选图片序号）")
        print(f"  2) 修改输出根目录       [{settings.output_root}]")
        print(f"  3) 切换/修改一级目录    [开启={settings.hierarchy.use_parent_dir}, 模板={settings.hierarchy.parent_dir_template}]")
        print(f"  4) 切换/修改图集目录    [开启={settings.hierarchy.use_album_dir}, 模板={settings.hierarchy.album_dir_template}]")
        print(f"  5) 切换/修改图片重命名  [开启={settings.naming.rename_images}, 模板={settings.naming.file_template}]")
        print(f"  6) 切换删除临时目录开关 [当前自动删除={settings.cleanup.delete_temp_dirs}]")
        print(f"  7) 切换/修改原帖文本    [开启={settings.post_text.enabled}, 路径={settings.post_text.path_template}]")
        print(f"  8) AI 模型修复与环境管理 [{ai_desc}]")
        print("  9) 保存当前设置为默认规则")
        print(" 10) 打开浏览器控制台 (Web UI)")
        print("  0) 退出")
        choice = input("\n请输入选项编号 [0-10]: ").strip()

        if choice == "0":
            return 0
        elif choice == "1":
            print("\n请粘贴帖子链接 / ?layerid= 大图链接 / 图片直链 / 本地目录（空行结束）：")
            lines: List[str] = []
            while True:
                ln = input()
                if not ln.strip():
                    break
                lines.append(ln)
            raw_text = "\n".join(lines).strip()
            if not raw_text:
                continue
            sel_raw = input("可选图片序号范围（如 2 或 1,3-5；直接回车默认处理全部图片）: ").strip()
            sel_tuple = parse_index_selection(sel_raw) if sel_raw else None
            custom_dir = input("可选临时指定目录名（直接回车按规则生成）: ").strip() or None
            res = TaskRunner(settings=settings, custom_album_dir=custom_dir).run_from_text(
                raw_text, select_indices=sel_tuple
            )
            _print_batch_summary(res)
        elif choice == "2":
            val = input(f"输出根目录 (回车保持 {settings.output_root}): ").strip()
            if val:
                settings.output_root = val
        elif choice == "3":
            tog = input("启用一级目录? (y/n, 回车不变): ").strip().lower()
            if tog in ("y", "n"):
                settings.hierarchy.use_parent_dir = tog == "y"
            if settings.hierarchy.use_parent_dir:
                tpl = input(f"一级目录模板 (回车保持 {settings.hierarchy.parent_dir_template}): ").strip()
                if tpl:
                    settings.hierarchy.parent_dir_template = tpl
        elif choice == "4":
            tog = input("启用图集目录? (y/n, 回车不变): ").strip().lower()
            if tog in ("y", "n"):
                settings.hierarchy.use_album_dir = tog == "y"
            if settings.hierarchy.use_album_dir:
                tpl = input(f"图集目录模板 (回车保持 {settings.hierarchy.album_dir_template}): ").strip()
                if tpl:
                    settings.hierarchy.album_dir_template = tpl
        elif choice == "5":
            tog = input("启用图片重命名? (y/n, 回车不变): ").strip().lower()
            if tog in ("y", "n"):
                settings.naming.rename_images = tog == "y"
            if settings.naming.rename_images:
                tpl = input(f"命名模板 (回车保持 {settings.naming.file_template}): ").strip()
                if tpl:
                    settings.naming.file_template = tpl
        elif choice == "6":
            settings.cleanup.delete_temp_dirs = not settings.cleanup.delete_temp_dirs
        elif choice == "7":
            tog = input("保存原帖文本? (y/n, 回车不变): ").strip().lower()
            if tog in ("y", "n"):
                settings.post_text.enabled = tog == "y"
            if settings.post_text.enabled:
                tpl = input(f"文本路径模板 (回车保持 {settings.post_text.path_template}): ").strip()
                if tpl:
                    settings.post_text.path_template = tpl
        elif choice == "8":
            _configure_ai_in_tui(settings)
        elif choice == "9":
            print(f"[已保存默认规则] -> {cfg_manager.save(settings)}")
        elif choice == "10":
            launch_web_ui(config_path=str(cfg_manager.config_path))
            return 0


def _print_batch_summary(res: BatchJobResult) -> None:
    print(f"\n==================== 处理完成 ({res.status}) ====================")
    for t in res.targets:
        print(f"* 目标: {t.target_input}")
        if t.album_dir:
            print(f"  输出目录: {t.album_dir}")
        if t.text_file:
            print(f"  原帖文本: {t.text_file}")
        for im in t.images:
            if im.status == "restored":
                extra = f" | {im.message}" if im.message else ""
                print(
                    f"    - {im.output_file} [去水印完成 | 原帖#{im.index} | r={im.stroke_radii} | "
                    f"{im.modified_pixels:,} px | {im.elapsed_ms:.0f} ms{extra}]"
                )
            else:
                print(f"    - {im.output_file} [{im.status}] {im.message}")
        if t.error:
            print(f"  提示: {t.error}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weibo-archiver",
        description=(
            "Weibo_Archiver：微博原图无水印修复与归档工具（支持可选 PyTorch / ONNX 模型高频增强）\n"
            "虚拟示例格式参考：\n"
            "  python run.py                                                       # 启动本地 Web 控制台\n"
            "  python run.py --model-status                                        # 检测本地 PyTorch/Runtime 与模型状态\n"
            "  python run.py --download-model lama_pytorch                         # 自动拉取 Big-LaMa (.pt) 权重至 ./models\n"
            "  python run.py \"https://weibo.com/1000000001/AbCdEfGhI\" --enable-model  # 启用模型增强归档整帖\n"
            "  python run.py \"https://weibo.com/?layerid=5000000000000001\" -s 2    # 支持看大图链接并仅提取第 2 张"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("targets", nargs="*", help="子命令 (ui / tui) 或一条/多条帖子链接、?layerid= 链接、图片直链、本地目录")
    p.add_argument("--ui", action="store_true", help="启动本地浏览器控制台")
    p.add_argument("--tui", action="store_true", help="启动终端交互菜单")
    p.add_argument("--host", default="127.0.0.1", help="监听地址 (默认: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="监听端口 (默认: 8765)")
    p.add_argument("--no-browser", action="store_true", help="启动服务时不自动弹出浏览器")

    p.add_argument("-c", "--config", default=None, help="指定配置文件路径 (默认: config/settings.json)")
    p.add_argument("-i", "--input-file", help="从文本文件按行读取多条链接")
    p.add_argument(
        "-s",
        "--select-images",
        default=None,
        help="可选图片序号筛选（如 '2' 或 '1,3-5'；省略则默认处理全部图片）",
    )
    p.add_argument("-o", "--output-root", help="覆盖输出根目录")
    p.add_argument("--dir-override", help="单次临时指定子目录名或模板")

    p.add_argument("--parent-tpl", help="一级目录模板 (默认: '{author_id}')")
    p.add_argument("--no-parent-dir", action="store_true", help="关闭一级目录")
    p.add_argument("--album-tpl", help="图集目录模板 (默认: '{tags}_{date}')")
    p.add_argument("--no-album-dir", action="store_true", help="关闭图集目录")

    p.add_argument("--file-tpl", help="图片命名模板 (默认: 'Image_{index}_{author_id}_{tag}')")
    p.add_argument("--no-rename", action="store_true", help="关闭重命名，保留原始图床文件名")

    temp_grp = p.add_mutually_exclusive_group()
    temp_grp.add_argument("--keep-temp", action="store_true", help="保留 raw/ 与 low_no_watermark/ 目录")
    temp_grp.add_argument("--delete-temp", action="store_true", help="处理后自动删除临时目录（默认）")

    txt_grp = p.add_mutually_exclusive_group()
    txt_grp.add_argument("--save-text", action="store_true", help="保存原帖完整内容 .txt（默认）")
    txt_grp.add_argument("--no-save-text", action="store_true", help="不保存原帖 .txt")
    p.add_argument("--text-path", help="自定义原帖 .txt 路径模板")

    # 可选 AI 模型与运行时控制参数
    mdl_grp = p.add_mutually_exclusive_group()
    mdl_grp.add_argument("--enable-model", action="store_true", help="开启轻量 AI 模型高频细节补全")
    mdl_grp.add_argument("--disable-model", action="store_true", help="关闭 AI 模型修复，仅使用纯 OpenCV 算法")
    p.add_argument(
        "--model-id",
        help="选择模型预设 ID (lama_pytorch / lama_onnx / lama_onnx_int8 / migan_onnx / custom)",
    )
    p.add_argument("--model-runtime", choices=["auto", "pytorch", "onnx"], help="推理后端偏好 (默认: auto 优先复用 PyTorch)")
    p.add_argument("--model-device", choices=["auto", "cuda", "mps", "dml", "cpu"], help="推理设备偏好 (默认: auto)")
    p.add_argument("--model-dir", help="本地模型存放目录 (默认: ./models)")
    p.add_argument("--model-path", help="直接指定本机已有的 .pt 或 .onnx 模型文件路径")
    p.add_argument(
        "--fusion-mode",
        choices=["hybrid_hf", "direct_masked"],
        help="模型融合策略：hybrid_hf (默认双图低频锁死+模型仅补高频) 或 direct_masked",
    )
    p.add_argument("--strict-model", action="store_true", help="模型或运行时缺失时直接报错停止，不回退纯算法")
    p.add_argument("--model-status", action="store_true", help="检测并打印当前 PyTorch / ONNX Runtime 与本地模型状态")
    p.add_argument(
        "--download-model",
        nargs="?",
        const="__current__",
        help="自动拉取指定模型权重至 ./models（若需代理/授权则输出直链指引）",
    )
    p.add_argument(
        "--install-runtime",
        nargs="?",
        const="auto",
        choices=["auto", "cuda_bundled", "cuda", "directml", "cpu"],
        help="按需为无 PyTorch 环境一键补齐轻量 onnxruntime",
    )

    p.add_argument("-w", "--workers", type=int, help="多任务并发线程数")
    p.add_argument("-q", "--quality", type=int, help="JPEG 输出画质 (默认: 98)")
    p.add_argument("--cookie", help="微博登录 Cookie 字符串")
    p.add_argument("--cookie-file", help="微博 Cookie 文件路径")
    p.add_argument("--proxy", help="可选 HTTP/HTTPS 代理地址（如 http://127.0.0.1:7890，用于拉取模型或请求）")
    p.add_argument("--save-defaults", action="store_true", help="将当前命令行传入的规则保存为默认配置")

    p.add_argument("--raw-img", help="单图快捷模式：带水印原图路径")
    p.add_argument("--ref-img", help="单图快捷模式：无水印参考图路径")
    p.add_argument("--out-img", help="单图快捷模式：输出图片路径")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_manager = ConfigManager(args.config)
    base_settings = cfg_manager.load()

    overrides: Dict[str, Any] = {
        "hierarchy": {},
        "naming": {},
        "cleanup": {},
        "post_text": {},
        "execution": {},
        "network": {},
        "model_inpaint": {},
    }
    if args.output_root:
        overrides["output_root"] = args.output_root
    if args.no_parent_dir:
        overrides["hierarchy"]["use_parent_dir"] = False
    if args.parent_tpl:
        overrides["hierarchy"]["parent_dir_template"] = args.parent_tpl
    if args.no_album_dir:
        overrides["hierarchy"]["use_album_dir"] = False
    if args.album_tpl:
        overrides["hierarchy"]["album_dir_template"] = args.album_tpl
    if args.no_rename:
        overrides["naming"]["rename_images"] = False
    if args.file_tpl:
        overrides["naming"]["file_template"] = args.file_tpl
    if args.keep_temp:
        overrides["cleanup"]["delete_temp_dirs"] = False
    elif args.delete_temp:
        overrides["cleanup"]["delete_temp_dirs"] = True
    if args.no_save_text:
        overrides["post_text"]["enabled"] = False
    elif args.save_text:
        overrides["post_text"]["enabled"] = True
    if args.text_path:
        overrides["post_text"]["path_template"] = args.text_path
    if args.workers is not None:
        overrides["execution"]["max_workers"] = args.workers
    if args.quality is not None:
        overrides["execution"]["jpeg_quality"] = args.quality
    if args.cookie is not None:
        overrides["network"]["cookie"] = args.cookie
    if args.cookie_file is not None:
        overrides["network"]["cookie_file"] = args.cookie_file
    if args.proxy is not None:
        overrides["network"]["proxy"] = args.proxy

    if args.enable_model:
        overrides["model_inpaint"]["enabled"] = True
    elif args.disable_model:
        overrides["model_inpaint"]["enabled"] = False
    if args.model_id:
        overrides["model_inpaint"]["model_id"] = args.model_id
    if args.model_runtime:
        overrides["model_inpaint"]["runtime"] = args.model_runtime
    if args.model_device:
        overrides["model_inpaint"]["device"] = args.model_device
    if args.model_dir:
        overrides["model_inpaint"]["model_dir"] = args.model_dir
    if args.model_path is not None:
        overrides["model_inpaint"]["custom_model_path"] = args.model_path
    if args.fusion_mode:
        overrides["model_inpaint"]["fusion_mode"] = args.fusion_mode
    if args.strict_model:
        overrides["model_inpaint"]["fallback_to_traditional"] = False

    effective: AppSettings = base_settings.merged_with(overrides)

    if args.install_runtime:
        ans = install_onnx_runtime(args.install_runtime, proxy=effective.network.proxy)
        print(ans["message"])
        if ans["output_tail"]:
            print(ans["output_tail"])
        return 0 if ans["ok"] else 1

    if args.download_model:
        target_mid = effective.model_inpaint.model_id if args.download_model == "__current__" else args.download_model
        return _run_cli_model_download(target_mid, effective)

    if args.model_status:
        _print_model_and_runtime_report(effective)
        return 0

    if args.raw_img and args.ref_img and args.out_img:
        st = restore_image(
            args.raw_img,
            args.ref_img,
            args.out_img,
            jpeg_quality=effective.execution.jpeg_quality,
            model_inpaint=effective.model_inpaint,
        )
        radii = [r.stroke_radius for r in st.regions]
        notice_sfx = f" | 提示: {st.notice}" if st.notice else ""
        print(
            f"[完成] {args.out_img} | 引擎={st.engine_used} | 缩放 {st.scale}x | r={radii} | "
            f"修改 {st.modified_pixels:,} px | {st.elapsed_ms:.1f} ms{notice_sfx}"
        )
        return 0

    raw_targets = list(args.targets or [])
    if args.tui or (len(raw_targets) == 1 and raw_targets[0].lower() == "tui"):
        return run_interactive_tui(cfg_manager)

    is_ui_cmd = args.ui or (len(raw_targets) == 1 and raw_targets[0].lower() == "ui")
    has_batch_inputs = bool(raw_targets and not is_ui_cmd) or bool(args.input_file)

    if args.save_defaults:
        saved_p = cfg_manager.save(effective)
        print(f"[默认规则已更新] {saved_p}")
        if not has_batch_inputs and not is_ui_cmd:
            return 0

    if is_ui_cmd or not has_batch_inputs:
        launch_web_ui(
            host=args.host,
            port=args.port,
            open_browser=not args.no_browser,
            config_path=str(cfg_manager.config_path),
        )
        return 0

    chunks: List[str] = list(raw_targets)
    if args.input_file:
        chunks.append(Path(args.input_file).read_text(encoding="utf-8"))

    parsed_list = extract_targets_from_text("\n".join(chunks), select_spec=args.select_images)
    runner = TaskRunner(settings=effective, custom_album_dir=args.dir_override)
    res = runner.run_targets(parsed_list)
    _print_batch_summary(res)
    return 0 if res.status != "failed" else 1
