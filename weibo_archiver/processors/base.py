# -*- coding: utf-8 -*-
"""
weibo_archiver/processors/base.py
媒体处理器抽象接口，按 MediaKind 解耦不同媒体类型的后处理流程。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from ..config import AppSettings
from ..models import MediaAsset, MediaKind


@dataclass
class MediaProcessResult:
    status: str  # "restored" | "copied" | "failed"
    stroke_radii: List[float] = field(default_factory=list)
    modified_pixels: int = 0
    elapsed_ms: float = 0.0
    message: str = ""


class BaseMediaProcessor(ABC):
    supported_kinds: Tuple[MediaKind, ...] = ()

    @abstractmethod
    def process(
        self,
        asset: MediaAsset,
        primary_file: Path,
        reference_file: Optional[Path],
        output_file: Path,
        settings: AppSettings,
    ) -> MediaProcessResult:
        """对已下载到本地临时层的媒体文件执行处理并输出至最终目标路径。"""
