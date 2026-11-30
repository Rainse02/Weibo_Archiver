# -*- coding: utf-8 -*-
"""
weibo_archiver/config.py
独立配置与规则管理中心。
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "settings.json"


@dataclass
class HierarchyRules:
    use_parent_dir: bool = True
    parent_dir_template: str = "{author_id}"
    use_album_dir: bool = True
    album_dir_template: str = "{tags}_{date}"


@dataclass
class NamingRules:
    rename_images: bool = True
    file_template: str = "Image_{index}_{author_id}_{tag}"
    index_digits: int = 2
    collision_strategy: str = "append_seq"


@dataclass
class CleanupRules:
    delete_temp_dirs: bool = True
    raw_dir_name: str = "raw"
    low_dir_name: str = "low_no_watermark"


@dataclass
class PostTextRules:
    enabled: bool = True
    path_template: str = "post_content.txt"


@dataclass
class ExecutionRules:
    max_workers: int = 2
    include_retweet: bool = False
    jpeg_quality: int = 98


@dataclass
class NetworkRules:
    cookie: str = ""
    cookie_file: str = ""
    timeout: int = 20


@dataclass
class AppSettings:
    output_root: str = "./output"
    hierarchy: HierarchyRules = field(default_factory=HierarchyRules)
    naming: NamingRules = field(default_factory=NamingRules)
    cleanup: CleanupRules = field(default_factory=CleanupRules)
    post_text: PostTextRules = field(default_factory=PostTextRules)
    execution: ExecutionRules = field(default_factory=ExecutionRules)
    network: NetworkRules = field(default_factory=NetworkRules)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AppSettings":
        base = cls()
        if not isinstance(data, dict):
            return base
        if data.get("output_root"):
            base.output_root = str(data["output_root"])

        for section_name, sub_cls in (
            ("hierarchy", HierarchyRules),
            ("naming", NamingRules),
            ("cleanup", CleanupRules),
            ("post_text", PostTextRules),
            ("execution", ExecutionRules),
            ("network", NetworkRules),
        ):
            sec = data.get(section_name)
            if isinstance(sec, dict):
                current_sub = getattr(base, section_name)
                valid_keys = {f.name for f in sub_cls.__dataclass_fields__.values()}
                for k, v in sec.items():
                    if k in valid_keys and v is not None:
                        setattr(current_sub, k, v)
        base.validate()
        return base

    def merged_with(self, overrides: Optional[Dict[str, Any]]) -> "AppSettings":
        if not overrides:
            return copy.deepcopy(self)
        merged = self.to_dict()
        for k, v in overrides.items():
            if v is None:
                continue
            if isinstance(v, dict) and isinstance(merged.get(k), dict):
                for sk, sv in v.items():
                    if sv is not None:
                        merged[k][sk] = sv
            else:
                merged[k] = v
        return AppSettings.from_dict(merged)

    def validate(self) -> None:
        self.naming.index_digits = max(1, min(6, int(self.naming.index_digits)))
        if self.naming.collision_strategy not in ("append_seq", "append_bid", "overwrite"):
            self.naming.collision_strategy = "append_seq"
        self.execution.max_workers = max(1, min(16, int(self.execution.max_workers)))
        self.execution.jpeg_quality = max(60, min(100, int(self.execution.jpeg_quality)))
        self.network.timeout = max(5, min(120, int(self.network.timeout)))


class ConfigManager:
    def __init__(self, config_path: Optional[str | Path] = None) -> None:
        self.config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH

    def load(self) -> AppSettings:
        if not self.config_path.is_file():
            settings = AppSettings()
            self.save(settings)
            return settings
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
            return AppSettings.from_dict(raw)
        except Exception:
            return AppSettings()

    def save(self, settings: AppSettings) -> Path:
        settings.validate()
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.config_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(settings.to_dict(), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.config_path)
        return self.config_path

    def reset_to_factory(self) -> AppSettings:
        fresh = AppSettings()
        self.save(fresh)
        return fresh
