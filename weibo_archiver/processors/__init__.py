# -*- coding: utf-8 -*-
"""
weibo_archiver/processors/__init__.py
媒体类型处理器注册表。
"""

from __future__ import annotations

from typing import Dict

from ..models import MediaKind
from .base import BaseMediaProcessor, MediaProcessResult
from .image import DualImageWatermarkProcessor, PassthroughMediaProcessor


class ProcessorRegistry:
    def __init__(self) -> None:
        self._handlers: Dict[MediaKind, BaseMediaProcessor] = {}

    def register(self, processor: BaseMediaProcessor) -> None:
        for k in processor.supported_kinds:
            self._handlers[k] = processor

    def get(self, kind: MediaKind) -> BaseMediaProcessor:
        if kind not in self._handlers:
            raise KeyError(f"未注册对应的媒体处理器: {kind}")
        return self._handlers[kind]


default_processor_registry = ProcessorRegistry()
default_processor_registry.register(DualImageWatermarkProcessor())
default_processor_registry.register(PassthroughMediaProcessor())

__all__ = [
    "BaseMediaProcessor",
    "DualImageWatermarkProcessor",
    "MediaProcessResult",
    "PassthroughMediaProcessor",
    "ProcessorRegistry",
    "default_processor_registry",
]
