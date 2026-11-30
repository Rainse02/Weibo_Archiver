# -*- coding: utf-8 -*-
"""
weibo_archiver/providers/base.py
平台数据源抽象接口，预留跨平台扩展接入能力。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..config import AppSettings
from ..models import InputTarget, PostEntity


class ProviderError(RuntimeError):
    """平台接口解析或媒体下载异常。"""


class BasePlatformProvider(ABC):
    platform_name: str = "base"

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings

    @classmethod
    @abstractmethod
    def can_handle(cls, text: str) -> bool:
        """判断输入字符串是否属于当前平台。"""

    @classmethod
    @abstractmethod
    def parse_targets(cls, text: str) -> List[InputTarget]:
        """从单行文本中提取属于当前平台的目标项。"""

    @abstractmethod
    def fetch_post_entity(self, post_id: str) -> PostEntity:
        """拉取单条帖子元数据与媒体列表。"""

    @abstractmethod
    def download_file(self, url: str, dest_path: str) -> str:
        """下载媒体源文件至本地路径。"""
