# -*- coding: utf-8 -*-
"""
tracker.py —— 多目标跟踪与 track_id 分配

课堂场景要跟踪 ID 是因为注意力分散判定需要跨帧状态：
「他连续 8 秒都在转头」和「他转了一次头」是两回事，
没有稳定的 track_id 就无法累计。

实现：IoU 贪心匹配 + 轨迹保持（容忍短暂丢失）。
真实部署建议换成 ByteTrack / BoT-SORT（见总方案的部署层），
本实现保证接口一致，替换时只需换类。
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..common.geometry import bbox_from_kp


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """两个框的交并比"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


class Track:
    __slots__ = ('track_id', 'box', 'missed', 'index', 'hit_streak')

    def __init__(self, track_id: int, box: np.ndarray, index: int):
        self.track_id = track_id
        self.box = box
        self.missed = 0
        self.index = index
        self.hit_streak = 1


class Tracker:
    """
    轻量 IoU 跟踪器。

    用法：
        tracker = Tracker()
        ids = tracker.update(kp136_batch)      # -> [N] track_id 数组
    """

    def __init__(self, iou_threshold: float = 0.3, max_missed: int = 10):
        self.iou_threshold = float(iou_threshold)
        self.max_missed = int(max_missed)
        self.tracks: List[Track] = []
        self._next_id = 1

    # ------------------------------------------------------------ 内部
    @staticmethod
    def _boxes_from_kp(kp_batch: np.ndarray) -> List[np.ndarray]:
        if kp_batch is None or len(kp_batch) == 0:
            return []
        return [bbox_from_kp(k) for k in kp_batch]

    # ------------------------------------------------------------ 对外
    def update(self, kp_batch: np.ndarray) -> np.ndarray:
        """
        输入本帧所有人的关键点，输出对应的 track_id。

        :param kp_batch: [N, 136, 3]
        :return:         [N] track_id 数组
        """
        boxes = self._boxes_from_kp(kp_batch)
        n = len(boxes)
        if n == 0:
            for t in self.tracks:
                t.missed += 1
            self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
            return np.zeros(0, dtype=np.int64)

        # 1) 计算所有配对的 IoU
        ious = np.zeros((len(self.tracks), n), dtype=np.float32)
        for i, t in enumerate(self.tracks):
            for j, b in enumerate(boxes):
                ious[i, j] = iou(t.box, b)

        # 2) 贪心匹配（从大到小）
        n_tracks = len(self.tracks)
        assigned_det = [False] * n
        assigned_trk = [False] * n_tracks
        pairs = []
        for i in range(n_tracks):
            for j in range(n):
                if ious[i, j] >= self.iou_threshold:
                    pairs.append((float(ious[i, j]), i, j))
        pairs.sort(reverse=True)

        out_ids = np.zeros(n, dtype=np.int64)
        for score, i, j in pairs:
            if assigned_det[j] or assigned_trk[i]:
                continue
            assigned_det[j] = True
            assigned_trk[i] = True
            t = self.tracks[i]
            t.box = boxes[j]
            t.missed = 0
            t.index = j
            t.hit_streak += 1
            out_ids[j] = t.track_id

        # 3) 未匹配的检测 → 新轨迹
        for j in range(n):
            if assigned_det[j]:
                continue
            t = Track(self._next_id, boxes[j], j)
            self._next_id += 1
            self.tracks.append(t)
            out_ids[j] = t.track_id

        # 4) 未匹配的**原有**轨迹 → 标记丢失
        #    ★ 只遍历前 n_tracks 条，第 3 步新加的轨迹不算丢失
        for i in range(n_tracks):
            if not assigned_trk[i] and self.tracks[i].missed == 0:
                self.tracks[i].missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return out_ids

    def reset(self) -> None:
        self.tracks = []
        self._next_id = 1
