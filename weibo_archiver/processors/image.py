# -*- coding: utf-8 -*-
"""
weibo_archiver/processors/image.py
静态图像双图去水印处理器（支持纯 OpenCV 极速引擎与可选 PyTorch/ONNX 轻量模型混合高频引擎）。
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

from ..config import AppSettings
from ..models import MediaAsset, MediaKind
from ..restorer import restore_image
from .base import BaseMediaProcessor, MediaProcessResult


class DualImageWatermarkProcessor(BaseMediaProcessor):
    supported_kinds = (MediaKind.STATIC_IMAGE,)

    def process(
        self,
        asset: MediaAsset,
        primary_file: Path,
        reference_file: Optional[Path],
        output_file: Path,
        settings: AppSettings,
    ) -> MediaProcessResult:
        if reference_file is None or not reference_file.is_file():
            shutil.copy2(primary_file, output_file)
            return MediaProcessResult(status="copied", message="无对照参考图，已原样保留")

        stats = restore_image(
            str(primary_file),
            str(reference_file),
            str(output_file),
            jpeg_quality=settings.execution.jpeg_quality,
            model_inpaint=settings.model_inpaint,
        )
        msg_parts = [f"引擎={stats.engine_used}"]
        if stats.notice:
            msg_parts.append(stats.notice)
        return MediaProcessResult(
            status="restored",
            stroke_radii=[r.stroke_radius for r in stats.regions],
            modified_pixels=stats.modified_pixels,
            elapsed_ms=stats.elapsed_ms,
            message=" | ".join(msg_parts),
        )


class PassthroughMediaProcessor(BaseMediaProcessor):
    """预留非静态媒体直通处理槽位，后续可按需独立替换为专用处理器。"""

    supported_kinds = (
        MediaKind.ANIMATED_IMAGE,
        MediaKind.LIVE_PHOTO,
        MediaKind.VIDEO,
    )

    def process(
        self,
        asset: MediaAsset,
        primary_file: Path,
        reference_file: Optional[Path],
        output_file: Path,
        settings: AppSettings,
    ) -> MediaProcessResult:
        shutil.copy2(primary_file, output_file)
        return MediaProcessResult(status="copied")
