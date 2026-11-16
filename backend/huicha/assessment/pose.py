# -*- coding: utf-8 -*-
"""
pose.py —— 头部姿态解算

包装 common/geometry.solve_head_pose，负责：
  · 从 136 点里取出面部 68 点
  · 注入标定得到的深度修正系数
  · 返回统一结构的 PoseResult
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..common.config import get as cfg_get
from ..common.geometry import solve_head_pose
from ..common.types import KP_FACE, PoseResult


class PoseEstimator:
    """头部姿态解算器"""

    def __init__(self, depth_correction: Optional[float] = None):
        if depth_correction is None:
            depth_correction = float(cfg_get('calib', 'depth_correction', 1.0))
        self.depth_correction = float(depth_correction)

    # ------------------------------------------------------------ 内部
    @staticmethod
    def extract_face68(kp136: np.ndarray) -> Optional[np.ndarray]:
        """
        从 136 点里取面部 68 点（索引 59–126，dlib 顺序）。

        :param kp136: [136, 2] 或 [136, 3]
        """
        kp = np.asarray(kp136, dtype=np.float32)
        if kp.ndim != 2 or kp.shape[0] < KP_FACE + 68:
            return None
        return kp[KP_FACE:KP_FACE + 68, :2]

    # ------------------------------------------------------------ 对外
    def solve(self, kp136: np.ndarray, width: int, height: int) -> Optional[PoseResult]:
        """
        解算头部姿态。

        :param kp136:  [136, 2|3] 关键点
        :param width:  图像宽（像素）
        :param height: 图像高（像素）
        """
        face68 = self.extract_face68(kp136)
        if face68 is None:
            return None
        r = solve_head_pose(face68, width, height, self.depth_correction)
        if r is None:
            return None
        return PoseResult(
            yaw_deg=r['yaw'],
            pitch_deg=r['pitch'],
            roll_deg=r['roll'],
            translation=r['translation'],
        )

    def solve_gaze(self, kp136: np.ndarray, width: int, height: int) -> Optional[dict]:
        """
        解算并额外返回透视修正后的**视线偏转角** gaze_yaw。

        这是注意力分散第一路判定用的量 —— 它回答的是
        「头相对身体转了多少」与「人相对镜头偏了多少」的合成，
        而不是单纯的 PnP 欧拉角。
        """
        face68 = self.extract_face68(kp136)
        if face68 is None:
            return None
        r = solve_head_pose(face68, width, height, self.depth_correction)
        if r is None:
            return None
        return r
