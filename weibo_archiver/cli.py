# -*- coding: utf-8 -*-
"""
weibo_archiver/cli.py
命令行与终端交互菜单入口（支持 ?layerid= 链接及 -s/--select-images 部分图片选择）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import AppSettings, ConfigManager
from .models import parse_index_selection
from .naming import simulate_rule_preview
from .providers import extract_targets_from_text
from .restorer import restore_image
from .web.server import launch_web_ui
from .workflow import BatchJobResult, TaskRunner


def run_interactive_tui(cfg_manager: ConfigManager) -> int:
    settings = cfg_manager.load()
    while True:
        pv = simulate_rule_preview(settings)
        print("\n============================================================")
        print(" Weibo_Archiver · 终端交互菜单 (TUI)")
        print("============================================================")
        print(f" [目录预览] {pv['album_dir']}")
        print(f" [文件预览] {', '.join(pv['sample_files'])}")
        print(f" [原帖文本] {pv['text_file'] or '关闭'}")
        print(f" [临时清理] {'自动删除 raw/ 与 low_no_watermark/' if settings.cleanup.delete_temp_dirs else '保留'}")
        print("------------------------------------------------------------")
        print("  1) 粘贴多条链接执行归档（支持详情页 / ?layerid= 链接 / 可选图片序号）")
        print(f"  2) 修改输出根目录       [{settings.output_root}]")
        print(f"  3) 切换/修改一级目录    [开启={settings.hierarchy.use_parent_dir}, 模板={settings.hierarchy.parent_dir_template}]")
        print(f"  4) 切换/修改图集目录    [开启={settings.hierarchy.use_album_dir}, 模板={settings.hierarchy.album_dir_template}]")
        print(f"  5) 切换/修改图片重命名  [开启={settings.naming.rename_images}, 模板={settings.naming.file_template}]")
        print(f"  6) 切换删除临时目录开关 [当前自动删除={settings.cleanup.delete_temp_dirs}]")
        print(f"  7) 切换/修改原帖文本    [开启={settings.post_text.enabled}, 路径={settings.post_text.path_template}]")
        print("  8) 保存当前设置为默认规则")
        print("  9) 打开浏览器控制台 (Web UI)")
        print("  0) 退出")
        choice = input("\n请输入选项编号 [0-9]: ").strip()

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
            print(f"[已保存默认规则] -> {cfg_manager.save(settings)}")
        elif choice == "9":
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
                print(
                    f"    - {im.output_file} [去水印完成 | 原帖#{im.index} | r={im.stroke_radii} | "
                    f"{im.modified_pixels:,} px | {im.elapsed_ms:.0f} ms]"
                )
            else:
                print(f"    - {im.output_file} [{im.status}] {im.message}")
        if t.error:
            print(f"  提示: {t.error}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="weibo-archiver",
        description=(
            "Weibo_Archiver：微博原图无水印修复与归档工具\n"
            "虚拟示例格式参考：\n"
            "  python run.py                                                       # 启动本地 Web 控制台\n"
            "  python run.py \"https://weibo.com/1000000001/AbCdEfGhI\"              # 归档整帖全部图片（默认）\n"
            "  python run.py \"https://weibo.com/?layerid=5000000000000001\" -s 2    # 支持看大图链接并仅提取第 2 张\n"
            "  python run.py \"https://weibo.com/1000000001/AbCdEfGhI\" -s 1,3-5     # 仅提取指定序号图片"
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

    p.add_argument("-w", "--workers", type=int, help="多任务并发线程数")
    p.add_argument("-q", "--quality", type=int, help="JPEG 输出画质 (默认: 98)")
    p.add_argument("--cookie", help="微博登录 Cookie 字符串")
    p.add_argument("--cookie-file", help="微博 Cookie 文件路径")
    p.add_argument("--save-defaults", action="store_true", help="将当前命令行传入的规则保存为默认配置")

    p.add_argument("--raw-img", help="单图快捷模式：带水印原图路径")
    p.add_argument("--ref-img", help="单图快捷模式：无水印参考图路径")
    p.add_argument("--out-img", help="单图快捷模式：输出图片路径")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg_manager = ConfigManager(args.config)

    if args.raw_img and args.ref_img and args.out_img:
        st = restore_image(args.raw_img, args.ref_img, args.out_img, jpeg_quality=args.quality or 98)
        radii = [r.stroke_radius for r in st.regions]
        print(
            f"[完成] {args.out_img} | 缩放 {st.scale}x | r={radii} | "
            f"修改 {st.modified_pixels:,} px | {st.elapsed_ms:.1f} ms"
        )
        return 0

    raw_targets = list(args.targets or [])
    if args.tui or (len(raw_targets) == 1 and raw_targets[0].lower() == "tui"):
        return run_interactive_tui(cfg_manager)

    is_ui_cmd = args.ui or (len(raw_targets) == 1 and raw_targets[0].lower() == "ui")
    has_batch_inputs = bool(raw_targets and not is_ui_cmd) or bool(args.input_file)

    base_settings = cfg_manager.load()
    overrides: Dict[str, Any] = {
        "hierarchy": {},
        "naming": {},
        "cleanup": {},
        "post_text": {},
        "execution": {},
        "network": {},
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

    effective: AppSettings = base_settings.merged_with(overrides)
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
