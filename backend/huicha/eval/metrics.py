# -*- coding: utf-8 -*-
"""
metrics.py —— 评测指标

对应申请表的六条技术目标，全部在这里实现，口径唯一：
    专注度等级一致率 κ / 评分相关系数
    15 类行为 Top-1 准确率与关键类召回
    注意力分散事件级 P/R/F1 与人·分钟误报率
    人脸识别准确率与翻拍拒绝率
    帧率
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- 专注度
def pearson(a: Sequence[float], b: Sequence[float]) -> float:
    """皮尔逊相关系数"""
    x = np.asarray(a, dtype=np.float64)
    y = np.asarray(b, dtype=np.float64)
    n = min(len(x), len(y))
    if n < 2:
        return 0.0
    x, y = x[:n], y[:n]
    xm, ym = x - x.mean(), y - y.mean()
    d = math.sqrt(float((xm ** 2).sum()) * float((ym ** 2).sum()))
    return float((xm * ym).sum() / d) if d > 1e-12 else 0.0


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """斯皮尔曼秩相关系数（对非单调关系更稳健）"""
    def rank(v):
        arr = np.asarray(v, dtype=np.float64)
        order = arr.argsort()
        r = np.empty(len(arr), dtype=np.float64)
        r[order] = np.arange(len(arr), dtype=np.float64)
        return r
    return pearson(rank(a), rank(b))


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int],
                     n_classes: int) -> np.ndarray:
    """混淆矩阵 [n, n]，行=真值 列=预测"""
    m = np.zeros((n_classes, n_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            m[t, p] += 1
    return m


def cohens_kappa(y_true: Sequence[int], y_pred: Sequence[int],
                 n_classes: Optional[int] = None,
                 weights: Optional[str] = None) -> float:
    """
    Cohen's κ（一致性系数）。

    类别完全一致时 κ=1；仅随机一致时 κ=0。
    申请表的验收线是 κ ≥ 0.55。

    :param weights: None=不加权；'linear' 或 'quadratic' 加权
    """
    if n_classes is None:
        n_classes = int(max(list(y_true) + list(y_pred))) + 1 if len(y_true) else 1
    m = confusion_matrix(y_true, y_pred, n_classes).astype(np.float64)
    total = m.sum()
    if total <= 0:
        return 0.0

    observed = m / total
    expected = np.outer(m.sum(axis=1), m.sum(axis=0)) / (total ** 2)
    if weights in ('linear', 'quadratic'):
        w = np.zeros((n_classes, n_classes), dtype=np.float64)
        for i in range(n_classes):
            for j in range(n_classes):
                d = abs(i - j) / max(1, n_classes - 1)
                w[i, j] = d if weights == 'linear' else d ** 2
        denom = float((w * expected).sum())
        if denom < 1e-12:
            return 0.0
        return float(1.0 - (w * observed).sum() / denom)

    po = float(np.trace(observed))
    pe = float(np.trace(expected))
    return float((po - pe) / (1 - pe)) if abs(1 - pe) > 1e-12 else 0.0


def classification_report(y_true: Sequence[int], y_pred: Sequence[int],
                          class_names: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """每类的 precision / recall / F1 / 支持数"""
    n = len(class_names)
    cm = confusion_matrix(y_true, y_pred, n)
    out: Dict[str, Dict[str, float]] = {}
    for i, name in enumerate(class_names):
        tp = float(cm[i, i])
        fp = float(cm[:, i].sum() - tp)
        fn = float(cm[i, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f = 2 * p * r / (p + r) if p + r > 0 else 0.0
        out[name] = {'precision': p, 'recall': r, 'f1': f, 'support': tp + fn}
    return out


def top1_accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    n = min(len(y_true), len(y_pred))
    if n == 0:
        return 0.0
    return float(sum(1 for t, p in zip(y_true[:n], y_pred[:n]) if t == p) / n)


# ---------------------------------------------------------------- 事件
def event_prf(pred_events: Sequence[dict], gt_events: Sequence[dict],
              window_s: float = 3.0,
              key: str = 'track_id') -> Dict[str, float]:
    """
    事件级 P / R / F1。

    事件匹配规则：同一 track_id 且时间差在 window_s 内即视为命中。
    （视频是 15fps 逐帧推算，时间戳取事件触发时刻）
    """
    if not gt_events:
        return {'precision': 0.0, 'recall': 0.0, 'f1': 0.0, 'tp': 0, 'fp': len(pred_events), 'fn': 0}
    used = set()
    tp = 0
    for p in pred_events:
        best, best_dt = -1, None
        for i, g in enumerate(gt_events):
            if i in used:
                continue
            if str(p.get(key)) != str(g.get(key)):
                continue
            dt = abs(float(p.get('ts', 0)) - float(g.get('ts', 0)))
            if dt <= window_s and (best_dt is None or dt < best_dt):
                best, best_dt = i, dt
        if best >= 0:
            used.add(best)
            tp += 1
    fp = len(pred_events) - tp
    fn = len(gt_events) - tp
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if p + r > 0 else 0.0
    return {'precision': p, 'recall': r, 'f1': f,
            'tp': tp, 'fp': fp, 'fn': fn}


def false_alarm_rate(events: Sequence[dict], people: int,
                     duration_s: float) -> float:
    """
    误报率（人·分钟口径）。

    申请表的验收线：≤ 10%。

    :param events:     预测出的注意力分散事件
    :param people:     画面内人数
    :param duration_s: 视频时长（秒）
    """
    person_minutes = max(1e-9, people * duration_s / 60.0)
    return float(len(events) / person_minutes)


# ---------------------------------------------------------------- 汇总
def summarize_attention(pred_scores: Sequence[float], gt_scores: Sequence[float],
                         pred_levels: Sequence[int], gt_levels: Sequence[int],
                         n_levels: int = 4) -> Dict[str, float]:
    """专注度评测汇总"""
    return {
        'pearson': pearson(pred_scores, gt_scores),
        'spearman': spearman(pred_scores, gt_scores),
        'kappa': cohens_kappa(gt_levels, pred_levels, n_classes=n_levels),
        'n': float(min(len(pred_scores), len(gt_scores))),
    }


def summarize_behavior(y_true: Sequence[int], y_pred: Sequence[int],
                       class_names: Sequence[str],
                       key_classes: Sequence[int] = (1, 13, 5)) -> Dict[str, Any]:
    """行为识别评测汇总（含关键类召回）"""
    rep = classification_report(y_true, y_pred, class_names)
    key_recall = float(np.mean([rep[class_names[k]]['recall']
                                for k in key_classes if k < len(class_names)]))
    return {
        'top1': top1_accuracy(y_true, y_pred),
        'key_class_recall': key_recall,
        'per_class': rep,
        'confusion': confusion_matrix(y_true, y_pred, len(class_names)).tolist(),
    }
