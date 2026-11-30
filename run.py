#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Weibo_Archiver 统一启动入口：
- 运行 `python run.py`      -> 启动本地 Web 控制台与插件监听服务
- 运行 `python run.py tui`  -> 启动原生命令行交互菜单
- 运行 `python run.py <URL>` -> 命令行批量处理模式
"""

import sys
from weibo_archiver.cli import main

if __name__ == "__main__":
    sys.exit(main())
