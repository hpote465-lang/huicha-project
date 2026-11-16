# -*- coding: utf-8 -*-
"""
expression.py —— 几何表情识别

★ 核心思路：用面部关键点的几何量代替表情分类网络。
  原因：课堂场景的表情标注极贵（需人工逐帧打分），而 FER2013 这类
  摆拍数据集与课堂真实分布（俯视、遮挡、低分辨率）差距大，
  迁移后明显掉点。几何法几乎零标注成本，且每条判断都能追溯到具体量。

四个几何量（全部除以脸宽做归一化，消除尺度影响）：
    嘴部张开比  mouth_ratio  = (y66 - y62) / face_width
    眼部睁开比  eye_ratio    = 四点眼部差值均值 / face_width
    头部倾斜斜率 head_slope   = (y42 - y39) / (x42 - x39)
    嘴角比例    mouth_corner = 嘴角中点相对唇缘的位置

判定规则：
    嘴张开 且 嘴角比例高        → 愉悦
    嘴张开 且 嘴角比例低        → 惊讶
    嘴未张开 且 |斜率| 大      → 困惑
    其余                        → 自然
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..common.types import GeomFeature

# 表情编号
EXPR_NATURE, EXPR_HAPPY, EXPR_CONFUSED, EXPR_AMAZING = 0, 1, 2, 3
EXPR_NAMES = ['自然', '愉悦', '困惑', '惊讶']


def extract_geom(face_pts68: np.ndarray) -> Optional[GeomFeature]:
    """
    从 68 个面部关键点（dlib 顺序）提取四个几何量。

    关键点下标含义：
        0–16   下颌轮廓     17–26 双眉      27–35 鼻部
        36–41  图像左眼    42–47 图像右眼   48–59 外唇
        60–67  内唇
    常用：14 右下颌 / 0 左下颌（脸宽）；62,66 内唇上下缘；
          37,38,40,41 左眼四点；39,42 右眼两点；
          48,54 嘴角；50,51,52 一侧唇缘；56,57,58 另一侧唇缘。

    ★ 唇部点序在不同实现里有两种排法（50-52 在上 / 在下），
      所以这里全部按「图像 y 值大小」自动判别上下，
      并对张嘴比取绝对值 —— 否则真实 dlib 关键点一旦顺序相反，
      嘴会被永远判成「未张开」，愉悦/惊讶两个表情就再也出不来。

    :param face_pts68: [68, 2]
    :return: GeomFeature 或 None（点数不足时）
    """
    pts = np.asarray(face_pts68, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 68:
        return None

    face_width = float(abs(pts[14][0] - pts[0][0]))
    if abs(face_width) < 1e-6:
        return None

    # ① 嘴部张开比：内唇上下缘的纵向间距（取绝对值，消除点序歧义）
    mouth_ratio = float(abs(pts[66][1] - pts[62][1]) / face_width)

    # ② 眼部睁开比：两眼各取上下眼睑两点，共四点
    eye_sum = (abs(pts[41][1] - pts[37][1]) + abs(pts[40][1] - pts[38][1])
               + abs(pts[47][1] - pts[43][1]) + abs(pts[46][1] - pts[44][1]))
    eye_ratio = float(eye_sum / 4.0 / face_width)

    # ③ 头部倾斜斜率：图像右眼 42 与图像左眼 39 的连线斜率
    dx = float(pts[42][0] - pts[39][0])
    head_slope = float((pts[42][1] - pts[39][1]) / dx) if abs(dx) > 1e-6 else 0.0

    # ④ 嘴角上翘度：嘴角中点在上下唇之间的相对位置
    #   0   = 嘴角与下唇缘齐平（嘴角下垂）
    #   0.5 = 上下唇居中（中性）
    #   1   = 嘴角上提接近上唇缘（微笑）
    #   ★ 定义成「越大越像在笑」，这样 mouth_corner_high 才能直接当愉悦的判据。
    #     历史实现写成了 (center - 上缘) / (下缘 - 上缘)，
    #     数值越大反而表示嘴角越低，与「嘴角比例高 → 愉悦」的用法正好相反。
    #   两组唇缘点谁在上、谁在下由 y 值自动判定，不写死点序。
    center_point = float((pts[54][1] + pts[48][1]) / 2.0)
    grp_a = float((pts[50][1] + pts[51][1] + pts[52][1]) / 3.0)
    grp_b = float((pts[56][1] + pts[57][1] + pts[58][1]) / 3.0)
    lip_top = min(grp_a, grp_b)      # 图像上更靠上的一组唇缘（y 更小）
    lip_bottom = max(grp_a, grp_b)
    denom = lip_bottom - lip_top
    mouth_corner = (float((lip_bottom - center_point) / denom)
                     if abs(denom) > 1e-6 else 0.5)

    return GeomFeature(
        mouth_ratio=mouth_ratio,
        eye_ratio=eye_ratio,
        head_slope=head_slope,
        mouth_corner=mouth_corner,
    )


def classify_expression(geom: GeomFeature,
                        mouth_open: float = 0.04,
                        mouth_corner_high: float = 0.55,
                        head_slope_abs: float = 0.3) -> int:
    """
    按几何规则判定表情。

    :param geom: 几何量
    :param mouth_open:       嘴张开比阈值
    :param mouth_corner_high:嘴角比例阈值
    :param head_slope_abs:   头部倾斜阈值
    :return: 表情编号 0自然 1愉悦 2困惑 3惊讶
    """
    if geom.mouth_ratio >= mouth_open:
        # 张嘴了 —— 可能是开心，也可能是惊讶，靠嘴角区分
        return EXPR_HAPPY if geom.mouth_corner >= mouth_corner_high else EXPR_AMAZING
    # 没张嘴 —— 靠头部倾斜区分正常与困惑
    return EXPR_CONFUSED if abs(geom.head_slope) >= head_slope_abs else EXPR_NATURE


def expression_name(expr_id: int) -> str:
    return EXPR_NAMES[expr_id] if 0 <= expr_id < len(EXPR_NAMES) else '未知'
