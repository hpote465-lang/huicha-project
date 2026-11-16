# -*- coding: utf-8 -*-
"""
attention.py —— 专注度评估

流程：
    面部 68 点 → 四个几何量 → 表情规则 → 模糊综合评价 → 表情得分
                                              ↘
                            头部俯仰角 → 分段线性打分 → 角度得分
                                              ↘
                                    按 0.5/0.5 融合 → 0~1 分数 → 四档等级
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from ..common.config import get as cfg_get
from ..common.geometry import clamp, piecewise_linear
from ..common.types import AttentionResult, GeomFeature
from .expression import classify_expression, extract_geom
from .fuzzy import FuzzyEvaluator


class AttentionScorer:
    """专注度评估器。参数全部来自 configs/attention.yaml，代码里无魔法值。"""

    def __init__(self, config_name: str = 'attention'):
        membership = cfg_get(config_name, 'membership')
        if membership is None:
            raise ValueError('attention.yaml 缺少 membership 矩阵')
        self.membership = np.asarray(membership, dtype=np.float64)
        self.fuzzy = FuzzyEvaluator(
            self.membership,
            cfg_get(config_name, 'fuzzy_operators'))

        g = cfg_get(config_name, 'geom', {}) or {}
        self.mouth_open = float(g.get('mouth_open', 0.04))
        self.mouth_corner_high = float(g.get('mouth_corner_high', 0.55))
        self.head_slope_abs = float(g.get('head_slope_abs', 0.3))

        pts = cfg_get(config_name, 'angle_points') or [
            [0.0, 1.0], [20.0, 0.80], [40.0, 0.55], [60.0, 0.25], [90.0, 0.05]]
        self.angle_points = [(float(a), float(b)) for a, b in pts]

        fus = cfg_get(config_name, 'fusion', {}) or {}
        self.w_expr = float(fus.get('expression', 0.5))
        self.w_angle = float(fus.get('angle', 0.5))

        lv = cfg_get(config_name, 'level_thresholds') or [
            [0.72, 0], [0.45, 1], [0.28, 2], [0.0, 3]]
        self.level_thresholds = [(float(a), int(b)) for a, b in lv]

    # ------------------------------------------------------------ 内部
    def _angle_score(self, pitch_deg: float) -> float:
        """
        俯仰角 → 角度得分。
        0~20° 几乎不影响专注度；40° 以上快速掉分（人已明显偏离讲台）。
        """
        a = abs(float(pitch_deg))
        return clamp(piecewise_linear(a, self.angle_points), 0.0, 1.0)

    def _grade(self, score: float) -> int:
        for thr, lvl in self.level_thresholds:
            if score >= thr:
                return lvl
        return 3

    # ------------------------------------------------------------ 对外
    def score_geom(self, geom: GeomFeature, pitch_deg: float) -> AttentionResult:
        """
        用已知几何量直接评分（避免重复提取）。

        :param geom:      面部几何量
        :param pitch_deg: 头部俯仰角（度）
        """
        expr = classify_expression(
            geom, self.mouth_open, self.mouth_corner_high, self.head_slope_abs)
        # ★ 用几何量算出的**软权重**，而不是硬分类结果的 one-hot。
        #   one-hot 会让四种模糊算子退化成同一个输出，
        #   「按方差自动择优」就永远选第一个，创新点空转。
        weights = self.fuzzy.weights_from_geom(
            geom, self.mouth_open, self.mouth_corner_high, self.head_slope_abs)
        expr_scores, op_name = self.fuzzy.evaluate(expr, weights=weights)
        grades = (1.0, 0.9, 0.8, 0.6)
        expr_score = float(np.dot(expr_scores, np.asarray(grades, dtype=np.float64)))

        angle_score = self._angle_score(pitch_deg)
        total = clamp(self.w_expr * expr_score + self.w_angle * angle_score, 0.0, 1.0)

        return AttentionResult(
            score=total,
            level=self._grade(total),
            expression=expr,
            geom=geom,
            pitch_deg=float(pitch_deg),
            operator=op_name,
        )

    def score(self, face_pts68: np.ndarray, pitch_deg: float) -> Optional[AttentionResult]:
        """
        从面部关键点直接得到专注度评分。

        :param face_pts68: [68, 2] 面部关键点
        :param pitch_deg:  头部俯仰角（度）
        """
        geom = extract_geom(face_pts68)
        if geom is None:
            return None
        return self.score_geom(geom, pitch_deg)


#: 模块级默认实例（供 pipeline 复用）
_default: Optional[AttentionScorer] = None


def get_scorer() -> AttentionScorer:
    global _default
    if _default is None:
        _default = AttentionScorer()
    return _default
