# -*- coding: utf-8 -*-
"""
weibo_archiver/naming.py
规则驱动的多级目录构建、按原帖顺序防重名重命名及原帖文本排版引擎（使用虚拟示例数据进行规则预览）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from .config import AppSettings
from .models import MediaAsset, MediaKind, PostEntity

ILLEGAL_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
WHITESPACE_RE = re.compile(r"\s+")
HASHTAG_RE = re.compile(r"#([^#\r\n]{1,40})#")
WIN_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class _SafeDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def sanitize_segment(text: str, max_len: int = 64) -> str:
    s = ILLEGAL_CHARS_RE.sub("", text or "")
    s = WHITESPACE_RE.sub("_", s)
    s = re.sub(r"_{2,}", "_", s).strip(" ._-")
    if len(s) > max_len:
        s = s[:max_len].rstrip(" ._-")
    if s.upper() in WIN_RESERVED:
        s = f"_{s}"
    return s or "untitled"


def _extract_slug(text_full: str, max_len: int = 12) -> str:
    s = HASHTAG_RE.sub("", text_full or "")
    s = re.sub(r"https?://\S+", "", s)
    s = re.sub(r"\[[^\]]{1,12}\]", "", s)
    seg = sanitize_segment(s, max_len=max_len)
    return "" if seg == "untitled" else seg


def build_token_map(entity: PostEntity, index: int = 1, asset_id: str = "", index_digits: int = 2) -> _SafeDict:
    clean_tags = [sanitize_segment(t, 20) for t in entity.tags[:3] if t.strip()]
    slug = _extract_slug(entity.text_full, max_len=12)
    primary_tag = clean_tags[0] if clean_tags else (slug or sanitize_segment(entity.short_id, 16))
    joined_tags = "-".join(clean_tags) if clean_tags else (slug or sanitize_segment(entity.short_id, 16))

    return _SafeDict(
        index=str(index).zfill(max(1, index_digits)),
        author_id=sanitize_segment(entity.author_id, 24),
        uid=sanitize_segment(entity.author_id, 24),
        author=sanitize_segment(entity.author, 32),
        tag=sanitize_segment(primary_tag, 28),
        tags=sanitize_segment(joined_tags, 48),
        slug=slug or sanitize_segment(entity.short_id, 16),
        date=sanitize_segment(entity.date, 16),
        datetime=sanitize_segment(entity.datetime_compact, 20),
        year=entity.date[:4],
        month=entity.date[:7],
        bid=sanitize_segment(entity.short_id, 16),
        mid=sanitize_segment(entity.post_id, 22),
        pid=sanitize_segment(asset_id, 40) if asset_id else "media",
    )


def _render_rel_segments(template: str, tokens: _SafeDict) -> List[str]:
    rendered = (template or "").strip().format_map(tokens)
    out: List[str] = []
    for raw_seg in re.split(r"[\\/]+", rendered):
        cleaned = re.sub(r"_{2,}", "_", raw_seg).strip(" _-")
        if cleaned:
            out.append(sanitize_segment(cleaned, max_len=96))
    return out


def resolve_album_directory(
    entity: PostEntity,
    settings: AppSettings,
    custom_album_dir: Optional[str] = None,
) -> Path:
    root = Path(settings.output_root).expanduser().resolve()
    tokens = build_token_map(entity)

    if custom_album_dir and custom_album_dir.strip():
        segs = _render_rel_segments(custom_album_dir, tokens)
        return root.joinpath(*segs) if segs else root

    segments: List[str] = []
    if settings.hierarchy.use_parent_dir:
        segments.extend(_render_rel_segments(settings.hierarchy.parent_dir_template, tokens))
    if settings.hierarchy.use_album_dir:
        segments.extend(_render_rel_segments(settings.hierarchy.album_dir_template, tokens))

    return root.joinpath(*segments) if segments else root


def format_ordered_filename(
    entity: PostEntity,
    index: int,
    asset: MediaAsset,
    settings: AppSettings,
    allocated_lower: Set[str],
    target_dir: Path,
) -> str:
    ext = (asset.ext or "jpg").lower().lstrip(".")
    tokens = build_token_map(entity, index=index, asset_id=asset.asset_id, index_digits=settings.naming.index_digits)

    if settings.naming.rename_images:
        raw_stem = (settings.naming.file_template or "Image_{index}_{author_id}_{tag}").format_map(tokens)
        stem = sanitize_segment(raw_stem, max_len=110)
    else:
        stem = sanitize_segment(asset.asset_id, max_len=64)

    candidate = f"{stem}.{ext}"
    strategy = settings.naming.collision_strategy

    if strategy == "overwrite":
        allocated_lower.add(candidate.lower())
        return candidate

    def _conflicts(name: str) -> bool:
        return name.lower() in allocated_lower or (target_dir / name).exists()

    if not _conflicts(candidate):
        allocated_lower.add(candidate.lower())
        return candidate

    if strategy == "append_bid":
        cand_bid = f"{stem}_{sanitize_segment(entity.short_id, 16)}.{ext}"
        if not _conflicts(cand_bid):
            allocated_lower.add(cand_bid.lower())
            return cand_bid

    seq = 2
    while True:
        cand_seq = f"{stem}_{seq}.{ext}"
        if not _conflicts(cand_seq):
            allocated_lower.add(cand_seq.lower())
            return cand_seq
        seq += 1


def resolve_post_text_path(
    album_dir: Path,
    entity: PostEntity,
    settings: AppSettings,
) -> Optional[Path]:
    if not settings.post_text.enabled:
        return None
    tpl = (settings.post_text.path_template or "post_content.txt").strip()
    tokens = build_token_map(entity)
    rendered = tpl.format_map(tokens)
    p = Path(rendered)
    if rendered.endswith(("/", "\\")) or (p.is_absolute() and p.is_dir()):
        base = p if p.is_absolute() else (album_dir / p)
        return base / "post_content.txt"
    return p if p.is_absolute() else (album_dir / p)


def render_post_text_content(entity: PostEntity, final_filenames: List[str]) -> str:
    lines: List[str] = [
        f"原帖链接: {entity.web_url}",
        f"移动链接: {entity.mobile_url}",
        f"帖子编号: bid={entity.short_id} | mid={entity.post_id}",
        f"作者信息: {entity.author} (ID: {entity.author_id})",
        f"发布时间: {entity.created_at_str}",
    ]
    if entity.region_name or entity.source:
        src_note = " | ".join(x for x in [entity.region_name, f"来自 {entity.source}" if entity.source else ""] if x)
        lines.append(f"发布来源: {src_note}")
    if entity.tags:
        lines.append("话题标签: " + " ".join(f"#{t}#" for t in entity.tags))
    if any((entity.reposts_count, entity.comments_count, entity.likes_count)):
        lines.append(f"互动统计: 转发 {entity.reposts_count} | 评论 {entity.comments_count} | 点赞 {entity.likes_count}")

    lines.extend(["", "==================== 原帖完整正文 ====================", entity.text_full or "(无正文内容)"])

    if entity.reposted is not None:
        rt = entity.reposted
        lines.extend([
            "",
            "-------------------- 转发原帖内容 --------------------",
            f"原帖作者: @{rt.author} (ID: {rt.author_id})",
            f"原帖链接: {rt.web_url}",
            f"原帖时间: {rt.created_at_str}",
            "",
            rt.text_full or "(无正文内容)",
        ])

    if entity.media_items:
        lines.extend(["", f"==================== 媒体重命名与源链接清单 ({len(entity.media_items)} 项) ===================="])
        for idx, item in enumerate(entity.media_items, start=1):
            fname = final_filenames[idx - 1] if idx - 1 < len(final_filenames) else f"{item.asset_id}.{item.ext}"
            dim = f" ({item.width_hint}x{item.height_hint})" if item.width_hint and item.height_hint else ""
            lines.append(f"[{idx:02d}] 输出文件: {fname}{dim}")
            lines.append(f"     原始标识: {item.asset_id}")
            lines.append(f"     主源链接: {item.primary_url}")
            if item.reference_url:
                lines.append(f"     参考链接: {item.reference_url}")

    return "\n".join(lines) + "\n"


def simulate_rule_preview(settings: AppSettings, custom_album_dir: Optional[str] = None) -> Dict[str, Any]:
    """使用纯虚拟示例数据渲染目录与命名规则的实时预览。"""
    sample = PostEntity(
        platform="weibo",
        post_id="5000000000000001",
        short_id="AbCdEfGhI",
        author="示例作者",
        author_id="1000000001",
        date="2026-01-15",
        datetime_compact="20260115_200000",
        created_at_str="2026-01-15 20:00:00 +0800",
        text_full="#摄影# #日常# 示例图文内容摘要",
        web_url="https://weibo.com/1000000001/AbCdEfGhI",
        mobile_url="https://m.weibo.cn/detail/5000000000000001",
        tags=["摄影", "日常"],
        media_items=[
            MediaAsset("001AbCdEgy1example00001j30u0190000", "jpg", MediaKind.STATIC_IMAGE),
            MediaAsset("001AbCdEgy1example00002j30u0190000", "jpg", MediaKind.STATIC_IMAGE),
        ],
    )
    album_dir = resolve_album_directory(sample, settings, custom_album_dir=custom_album_dir)
    alloc: Set[str] = set()
    f1 = format_ordered_filename(sample, 1, sample.media_items[0], settings, alloc, Path("/nonexistent_preview"))
    f2 = format_ordered_filename(sample, 2, sample.media_items[1], settings, alloc, Path("/nonexistent_preview"))
    txt_p = resolve_post_text_path(album_dir, sample, settings)
    return {
        "album_dir": str(album_dir),
        "sample_files": [f1, f2],
        "text_file": str(txt_p) if txt_p else None,
        "temp_dirs": (
            [str(album_dir / settings.cleanup.raw_dir_name), str(album_dir / settings.cleanup.low_dir_name)]
            if not settings.cleanup.delete_temp_dirs
            else []
        ),
    }
