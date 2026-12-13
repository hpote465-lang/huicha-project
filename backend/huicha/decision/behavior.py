# -*- coding: utf-8 -*-
"""
behavior.py —— 15 类课堂行为识别

特征构造（★ 少标注的关键）：
    从 136 点中去掉 21 个面部点，只保留 28 个躯干与手部点
    → 按检测框做 bbox 归一化
    → 展平为 56 维向量

为什么要去掉面部点：面部点带表情信息，会让分类器去学表情而不是动作，
    反而降低姿态判别的可分性。

为什么要归一化：见 common/geometry.normalize_kp 的说明。

分类器用逻辑回归而非神经网络：56 维稠密特征已足够表达，
    权重可逐维查看（判据可解释），且推理端不依赖 sklearn，
    方便在边缘设备上与多路判定逻辑共存。
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

from ..common.config import get as cfg_get
from ..common.geometry import bbox_from_kp, normalize_kp
from ..common.types import (BEHAVIORS, KP_BODY, NUM_BEHAVIORS,
                            BehaviorResult)

FEATURE_DIM = len(KP_BODY) * 2      # 28 点 × 2 = 56 维


def extract_features(kp136: np.ndarray) -> np.ndarray:
    """
    从关键点构造 56 维特征。

    ★ bbox 由这 28 个身体点自身的 xy 求出，**不接收外部传入的 bbox**。
      原因：训练端（scripts/train_behavior.py）与推理端必须用同一种 bbox，
      否则特征错位、模型准确率会低到无法解释。
      历史实现从外部接收 bbox，管线传的是「全部 136 点的外接框」，
      而训练脚本按约定文档用「28 点的外接框」——两边不一致，
      训练出来的模型在推理端必然掉点。现在把 bbox 收进函数内部，
      唯一真源就是 KP_BODY 这 28 个点。

    :param kp136: [136, 2|3]
    :return:      [56] float32
    """
    kp = np.asarray(kp136, dtype=np.float32)
    body = kp[KP_BODY, :2]
    bbox = bbox_from_kp(body)
    norm = normalize_kp(body, bbox)
    return norm.reshape(-1).astype(np.float32)


class BehaviorClassifier:
    """
    逻辑回归行为分类器（纯 numpy 推理）。

    权重由 scripts/train_behavior.py 训练 sklearn 模型后导出为
    behavior.npz：W[56,15]、b[15]、scaler_mean[56]、scaler_scale[56]。
    """

    def __init__(self, weights_path: Optional[str] = None):
        if weights_path is None:
            weights_path = cfg_get('behavior', 'weights',
                                   'weights/behavior.npz')
        self.weights_path = weights_path
        self.ready = False
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.mean: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None
        self.classes = list(BEHAVIORS)
        #: 列索引 → 真实类别 ID 的映射。默认恒等（0..14），与历史行为一致；
        #: 只有权重文件带 class_ids（如 12 类实验模型，列 0..11 对应
        #: ID 0/2/3/.../14）时才非恒等，保证 beh_count/平滑器/前端槽位语义不变。
        self.class_ids = list(range(NUM_BEHAVIORS))
        self._load()

    def _load(self) -> None:
        path = self.weights_path
        if not os.path.isabs(path):
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            path = os.path.join(root, path)
        if not os.path.exists(path):
            return
        try:
            z = np.load(path, allow_pickle=False)
        except Exception:
            return
        if 'W' not in z or 'b' not in z:
            return
        self.W = np.asarray(z['W'], dtype=np.float32)
        self.b = np.asarray(z['b'], dtype=np.float32)
        self.mean = (np.asarray(z['scaler_mean'], dtype=np.float32)
                     if 'scaler_mean' in z else np.zeros(FEATURE_DIM, np.float32))
        self.scale = (np.asarray(z['scaler_scale'], dtype=np.float32)
                      if 'scaler_scale' in z else np.ones(FEATURE_DIM, np.float32))
        if 'classes' in z:
            self.classes = [str(c) for c in z['classes']]
        if 'class_ids' in z:
            ids = [int(v) for v in z['class_ids']]
            n_cols = int(self.W.shape[1])
            if (len(ids) == n_cols
                    and all(0 <= v < NUM_BEHAVIORS for v in ids)
                    and len(set(ids)) == n_cols):
                self.class_ids = ids
                # 标签名以全表为准，避免权重内名称与槽位语义漂移
                self.classes = [BEHAVIORS[v] for v in ids]
        self.ready = True

    # ------------------------------------------------------------ 对外
    def logits(self, feat: np.ndarray) -> np.ndarray:
        """线性部分（未过 softmax）"""
        if not self.ready:
            return np.zeros(NUM_BEHAVIORS, dtype=np.float32)
        x = (np.asarray(feat, dtype=np.float32) - self.mean) / self.scale
        return self.W.T @ x + self.b

    def predict(self, kp136: np.ndarray) -> BehaviorResult:
        """
        预测行为类别。

        权重未就绪时返回「正常坐姿」并把 prob 置 0，
        保证管线在没有模型时也能跑通（联调阶段用）。
        """
        if not self.ready:
            return BehaviorResult(label_id=0, label=BEHAVIORS[0], prob=0.0)
        feat = extract_features(kp136)
        z = self.logits(feat)
        z = z - z.max()
        p = np.exp(z)
        p = p / max(float(p.sum()), 1e-8)
        idx = int(np.argmax(p))
        label = self.classes[idx] if idx < len(self.classes) else BEHAVIORS[idx]
        # 列索引 → 真实类别 ID（默认恒等；实验模型按 class_ids 映射）
        label_id = self.class_ids[idx] if idx < len(self.class_ids) else idx
        return BehaviorResult(label_id=label_id, label=label, prob=float(p[idx]))

    def predict_proba(self, kp136: np.ndarray) -> np.ndarray:
        """完整概率分布（评测与可视化用）"""
        if not self.ready:
            out = np.zeros(NUM_BEHAVIORS, dtype=np.float32)
            out[0] = 1.0
            return out
        z = self.logits(extract_features(kp136))
        z = z - z.max()
        p = np.exp(z)
        return p / max(float(p.sum()), 1e-8)


_default: Optional[BehaviorClassifier] = None


def get_classifier() -> BehaviorClassifier:
    global _default
    if _default is None:
        _default = BehaviorClassifier()
    return _default
