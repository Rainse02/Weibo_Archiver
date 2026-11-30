# -*- coding: utf-8 -*-
"""
Weibo_Archiver: 微博原图双图去水印与结构化归档工具。
"""

from .config import AppSettings, ConfigManager
from .models import MediaAsset, MediaKind, PostEntity
from .restorer import RestoreStats, restore_array, restore_image
from .workflow import BatchJobResult, TaskRunner

__version__ = "1.0.0"
__all__ = [
    "__version__",
    "AppSettings",
    "BatchJobResult",
    "ConfigManager",
    "MediaAsset",
    "MediaKind",
    "PostEntity",
    "RestoreStats",
    "TaskRunner",
    "restore_array",
    "restore_image",
]
