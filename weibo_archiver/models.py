# -*- coding: utf-8 -*-
"""
weibo_archiver/models.py
通用内容与媒体数据模型（支持按原帖序号子集筛选图片，默认处理全部）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class MediaKind(str, Enum):
    STATIC_IMAGE = "static_image"
    ANIMATED_IMAGE = "animated_image"
    LIVE_PHOTO = "live_photo"
    VIDEO = "video"


def parse_index_selection(spec: Optional[str | List[int] | Tuple[int, ...]]) -> Optional[Tuple[int, ...]]:
    """
    解析 1-based 图片序号选择表达式（如 '2'、'1,3-5' 或 [1, 3]）：
    为空、None 或 'all'/'全部' 时返回 None，代表默认选择全部图片。
    """
    if spec is None:
        return None
    if isinstance(spec, (list, tuple)):
        nums = sorted({int(x) for x in spec if str(x).strip().isdigit() and int(x) >= 1})
        return tuple(nums) if nums else None

    s = str(spec).strip().lower()
    if not s or s in ("all", "*", "全部"):
        return None
    s = s.replace("，", ",").replace("、", ",").replace(" ", "")
    chosen = set()
    for part in s.split(","):
        if not part:
            continue
        m_range = re.fullmatch(r"(\d+)-(\d+)", part)
        if m_range:
            a, b = int(m_range.group(1)), int(m_range.group(2))
            lo, hi = min(a, b), min(max(a, b), 200)
            for idx in range(max(1, lo), hi + 1):
                chosen.add(idx)
        elif part.isdigit():
            val = int(part)
            if val >= 1:
                chosen.add(val)
        else:
            raise ValueError(f"无效的图片序号表达式: {spec!r}（示例: 2 或 1,3-5）")
    return tuple(sorted(chosen)) if chosen else None


def format_index_selection(indices: Optional[Tuple[int, ...] | List[int]]) -> str:
    if not indices:
        return ""
    return ",".join(str(i) for i in indices)


@dataclass(frozen=True)
class MediaAsset:
    asset_id: str
    ext: str
    kind: MediaKind = MediaKind.STATIC_IMAGE
    primary_url: str = ""
    reference_url: str = ""
    thumb_url: str = ""
    companion_url: str = ""
    author_id_hint: Optional[str] = None
    width_hint: Optional[int] = None
    height_hint: Optional[int] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InputTarget:
    platform: str  # e.g. "weibo" | "local"
    kind: str  # "post" | "media" | "local_dir"
    raw_input: str
    post_id: Optional[str] = None
    author_id_hint: Optional[str] = None
    media: Optional[MediaAsset] = None
    selected_indices: Optional[Tuple[int, ...]] = None  # None 表示默认处理全部图片


@dataclass
class PostEntity:
    platform: str
    post_id: str
    short_id: str
    author: str
    author_id: str
    date: str  # YYYY-MM-DD
    datetime_compact: str  # YYYYMMDD_HHMMSS
    created_at_str: str
    text_full: str
    web_url: str = ""
    mobile_url: str = ""
    tags: List[str] = field(default_factory=list)
    source: str = ""
    region_name: str = ""
    reposts_count: int = 0
    comments_count: int = 0
    likes_count: int = 0
    media_items: List[MediaAsset] = field(default_factory=list)
    reposted: Optional["PostEntity"] = None
