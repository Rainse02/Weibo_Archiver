# -*- coding: utf-8 -*-
"""
weibo_archiver/providers/__init__.py
平台注册表与多源输入统一提取入口（支持同一帖子选图序号合并与全局默认选图过滤）。
"""

from __future__ import annotations

import os
from dataclasses import replace
from typing import Dict, List, Optional, Tuple, Type

from ..config import AppSettings
from ..models import InputTarget, parse_index_selection
from .base import BasePlatformProvider, ProviderError
from .weibo import (
    WeiboProvider,
    attach_selection_to_url,
    bid_to_mid,
    decode_sina_pid,
    extract_layerid_from_url,
    mid_to_bid,
    status_json_to_entity,
)


class ProviderRegistry:
    def __init__(self) -> None:
        self._classes: Dict[str, Type[BasePlatformProvider]] = {}

    def register(self, provider_cls: Type[BasePlatformProvider]) -> None:
        self._classes[provider_cls.platform_name] = provider_cls

    def create(self, platform_name: str, settings: AppSettings) -> BasePlatformProvider:
        if platform_name not in self._classes:
            raise KeyError(f"未注册的平台适配器: {platform_name!r}")
        return self._classes[platform_name](settings)

    def extract_targets(
        self,
        raw_text: str,
        default_selection: Optional[Tuple[int, ...]] = None,
    ) -> List[InputTarget]:
        targets: List[InputTarget] = []
        key_to_idx: Dict[str, int] = {}

        def _push(t: InputTarget) -> None:
            if default_selection and t.selected_indices is None and t.kind in ("post", "local_dir"):
                t = replace(t, selected_indices=default_selection)

            key = (
                f"{t.platform}:post:{t.post_id}"
                if t.kind == "post"
                else f"{t.platform}:media:{t.media.asset_id}"
                if (t.kind == "media" and t.media)
                else f"local:{os.path.abspath(t.raw_input)}"
            )
            if key not in key_to_idx:
                key_to_idx[key] = len(targets)
                targets.append(t)
            else:
                # 若同一条微博分多次带不同序号传入（如 #p=1 与 #p=3），自动合并序号集合；若任一为 None 则代表全部
                pos = key_to_idx[key]
                prev = targets[pos]
                if prev.selected_indices is None or t.selected_indices is None:
                    merged_sel = None
                else:
                    merged_sel = tuple(sorted(set(prev.selected_indices) | set(t.selected_indices)))
                targets[pos] = replace(prev, selected_indices=merged_sel)

        for raw_line in (raw_text or "").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            clean_local = line.strip("\"'")
            if os.path.exists(clean_local):
                _push(InputTarget(platform="local", kind="local_dir", raw_input=clean_local))
                continue

            matched = False
            for cls in self._classes.values():
                if cls.can_handle(line):
                    for t in cls.parse_targets(line):
                        _push(t)
                    matched = True
                    break
            if not matched:
                raise ValueError(f"无法识别的目标链接或本地目录: {line!r}")

        return targets


default_provider_registry = ProviderRegistry()
default_provider_registry.register(WeiboProvider)


def extract_targets_from_text(
    raw_text: str,
    select_spec: Optional[str | List[int] | Tuple[int, ...]] = None,
) -> List[InputTarget]:
    default_sel = parse_index_selection(select_spec)
    return default_provider_registry.extract_targets(raw_text, default_selection=default_sel)


__all__ = [
    "BasePlatformProvider",
    "ProviderError",
    "ProviderRegistry",
    "WeiboProvider",
    "attach_selection_to_url",
    "bid_to_mid",
    "decode_sina_pid",
    "default_provider_registry",
    "extract_layerid_from_url",
    "extract_targets_from_text",
    "mid_to_bid",
    "status_json_to_entity",
]
