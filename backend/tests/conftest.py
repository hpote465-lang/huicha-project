# -*- coding: utf-8 -*-
"""pytest 公共路径设置：让测试可直接 import server / huicha。"""
import os
import sys

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)
