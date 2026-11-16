# -*- coding: utf-8 -*-
"""
fuzzy.py —— 模糊综合评价

★ 解决什么问题：表情只有 4 个离散值，但专注度要连续分数和 4 个等级。
  硬阈值分档会在边界处抖动；模糊数学用隶属度把离散映射到连续。

★ 核心创新点「模糊算子自动选择」：
  四种合成算子各有适用场景，通常靠经验选。本实现把它们全算一遍，
  归一化后比较方差，取**结果最分明（方差最大）**的那个 ——
  把「选算子」这个主观问题交给数据决定。
"""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

Operator = Callable[[np.ndarray, np.ndarray], np.ndarray]

OPERATOR_NAMES: Dict[str, str] = {
    'min_max': 'M(Λ,V) 主因素突出型',
    'min_add': 'M(Λ,+) 取小求和',
    'mul_max': 'M(*,V) 加权平均型',
    'mul_add': 'M(*,+) 乘求和',
}


def _normalize_rows(m: np.ndarray) -> np.ndarray:
    """把每一行归一化到和为 1（模糊关系的行和应为 1）"""
    m = np.asarray(m, dtype=np.float64)
    s = m.sum(axis=1, keepdims=True)
    s[s < 1e-12] = 1.0
    return m / s


# ---------------------------------------------------------------- 四种算子
def min_max_operator(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    M(Λ,V) 主因素突出型：对每列先取各行 min，再在 min 结果中取 max。
    特点：突出主导因子，结果往往偏极端。
    """
    w = np.asarray(w, dtype=np.float64).ravel()
    r = np.asarray(r, dtype=np.float64)
    return np.max(np.minimum(w[:, None], r), axis=0)


def min_add_operator(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    M(Λ,+)：对每列先取各行 min，再求和。
    特点：比 M(Λ,V) 平滑，但会低估高分。
    """
    w = np.asarray(w, dtype=np.float64).ravel()
    r = np.asarray(r, dtype=np.float64)
    return np.sum(np.minimum(w[:, None], r), axis=0)


def mul_max_operator(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    M(*,V)：对每列按权重重构后取最大。
    特点：权重影响大，结果非负。
    """
    w = np.asarray(w, dtype=np.float64).ravel()
    r = np.asarray(r, dtype=np.float64)
    return np.max(w[:, None] * r, axis=0)


def mul_add_operator(w: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    M(*,+) 经典加权平均：w 与 r 的矩阵乘。
    特点：最常用、最稳定，本实现把它作为兜底。
    """
    w = np.asarray(w, dtype=np.float64).ravel()
    r = np.asarray(r, dtype=np.float64)
    return w @ r


OPERATORS: Dict[str, Operator] = {
    'min_max': min_max_operator,
    'min_add': min_add_operator,
    'mul_max': mul_max_operator,
    'mul_add': mul_add_operator,
}


class FuzzyEvaluator:
    """
    模糊综合评价器。

    用法：
        ev = FuzzyEvaluator(membership)          # membership: [4,4]
        w = ev.weights_from_geom(geom)           # 由几何量算出软权重
        scores, op_name = ev.evaluate(expr_id, weights=w)
    """

    def __init__(self, membership: np.ndarray, operators: List[str] | None = None):
        m = np.asarray(membership, dtype=np.float64)
        if m.ndim != 2 or m.shape[0] != 4 or m.shape[1] != 4:
            raise ValueError(f'隶属度矩阵必须是 4×4，实际 {m.shape}')
        self.membership = m
        names = operators or list(OPERATORS.keys())
        self.operator_names = [n for n in names if n in OPERATORS] or list(OPERATORS.keys())

    # ------------------------------------------------------------ 内部
    def _weight_vector(self, expr_id: int) -> np.ndarray:
        """表情 → 权重向量（one-hot）"""
        w = np.zeros(4, dtype=np.float64)
        w[int(expr_id)] = 1.0
        return w

    @staticmethod
    def _clip01(v: float) -> float:
        return max(0.0, min(1.0, float(v)))

    def weights_from_geom(self, geom, mouth_open: float = 0.04,
                          mouth_corner_high: float = 0.55,
                          head_slope_abs: float = 0.3,
                          temperature: float = 0.25) -> np.ndarray:
        """
        由四个几何量算出四个表情的**软权重**（和为 1）。

        ★★★ 这是让「模糊算子自动选择」真正成立的关键：
          权重如果是 one-hot（硬分类结果），四种算子会退化成**完全相同**的输出 ——
              M(Λ,V) = max_i min(w_i, r_i) = r_expr
              M(Λ,+) = Σ_i min(w_i, r_i) = r_expr
              M(*,V) = max_i w_i·r_i   = r_expr
              M(*,+) = Σ_i w_i·r_i     = r_expr
          四个方差完全相等 → 「取方差最大者」永远返回第一个，
          算子择优就成了摆设，项目最核心的创新点等于空转。

          改成软权重之后，四种算子才会给出真正不同的结果，
          方差比较才有意义。

        ★ 为什么还要再过一层 softmax：
          即便用「各表情的支持度」当权重，只要某个表情的支持度是 0
          （比如嘴没张开 → 愉悦/惊讶的支持度就是 0），
          权重照样会退化成 one-hot，算子还是不会分叉。
          softmax 带温度地软化，保证每个表情都留一点权重，
          四个算子才真的给出不同结果。

        四个几何量怎么投票：
          · 嘴张开比   → 支持「愉悦」「惊讶」（张嘴了）
          · 嘴角上翘度 → 区分「愉悦」（上翘）与「惊讶」（平直）
          · 头部斜率   → 支持「困惑」（歪头）
          · 眼部睁开比 → 支持「自然」（睁大眼睛说明在看）

        :param geom:        GeomFeature
        :param temperature: softmax 温度，越小权重越尖锐（默认 0.25）
        :return: [4] float64，和为 1
        """
        # 张嘴程度：mouth_ratio ≤ mouth_open 记 0，达到 2 倍门限记 1
        m_open = self._clip01(float(geom.mouth_ratio) / max(mouth_open, 1e-6) - 1.0)
        m_close = 1.0 - m_open
        # 嘴角上翘度：0.5 为中性
        s_smile = self._clip01((float(geom.mouth_corner) - 0.5) / 0.15 + 0.5)
        s_flat = 1.0 - s_smile
        # 头部歪斜程度
        s_slope = self._clip01(abs(float(geom.head_slope))
                               / max(2.0 * head_slope_abs, 1e-6))
        # 睁眼比：正常约 0.09~0.13，超过 0.10 视为「在认真看」
        s_eye = self._clip01(float(geom.eye_ratio) / 0.10)

        supports = np.array([
            m_close * (1.0 - s_slope) * (0.5 + 0.5 * s_eye),   # 自然
            m_open * s_smile,                                   # 愉悦
            s_slope * m_close,                                  # 困惑
            m_open * s_flat,                                    # 惊讶
        ], dtype=np.float64)

        # softmax 软化：保证没有任何一个表情的支持度被硬压成 0
        t = max(1e-3, float(temperature))
        z = supports / t
        z = z - z.max()
        e = np.exp(z)
        total = float(e.sum())
        if total < 1e-9:
            return self._weight_vector(0)
        return e / total

    def _candidates(self, w: np.ndarray, r: np.ndarray) -> List[Tuple[str, np.ndarray]]:
        out = []
        for name in self.operator_names:
            op = OPERATORS[name]
            s = _normalize_rows(op(w, r).reshape(1, -1)).ravel()
            out.append((name, s))
        return out

    # ------------------------------------------------------------ 对外
    def evaluate(self, expr_id: int,
                 weights: Optional[np.ndarray] = None) -> Tuple[np.ndarray, str]:
        """
        计算某表情对四个等级的隶属度。

        :param expr_id: 表情编号 0自然 1愉悦 2困惑 3惊讶
        :param weights: 软权重向量[4]（由 weights_from_geom 得到）。
                        不传则用 one-hot —— 注意 one-hot 下四种算子
                        结果完全相同，择优逻辑不会生效。
        :return: (隶属度向量[4], 实际选中的算子名)
        """
        if weights is None:
            w = self._weight_vector(expr_id)
        else:
            w = np.asarray(weights, dtype=np.float64).ravel()
            if w.size != 4:
                raise ValueError(f'权重向量必须是 4 维，实际 {w.size}')
            s = float(w.sum())
            w = w / s if s > 1e-9 else self._weight_vector(expr_id)
        r = self.membership
        cands = self._candidates(w, r)
        # ★ 选方差最大的：结果越分明说明该算子在这个数据上越有效
        best_name, best = max(cands, key=lambda item: float(np.var(item[1])))
        return best, OPERATOR_NAMES.get(best_name, best_name)

    def evaluate_all(self) -> Dict[str, np.ndarray]:
        """返回四种表情各自的隶属度（调试/可视化用）"""
        return {name: self.evaluate(i)[0] for i, name in enumerate(
            ['nature', 'happy', 'confused', 'amazing'])}

    def score(self, expr_id: int, grades: Tuple[float, float, float, float] =
              (1.0, 0.9, 0.8, 0.6)) -> float:
        """
        把四档隶属度压成一个标量分（0~1）。

        :param grades: 四档对应的分值权重，默认 优1.0 良0.9 中0.8 差0.6
        """
        s, _ = self.evaluate(expr_id)
        return float(np.dot(s, np.asarray(grades, dtype=np.float64)))
