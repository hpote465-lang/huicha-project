# -*- coding: utf-8 -*-
"""
temporal.py —— 逐轨迹行为时序平滑

用途
    抑制逐帧分类在「低头写字 / 起立」等相邻姿态之间来回跳变，
    让实时看板和课堂动态更适合展示。

方法
    每条匿名轨迹维护一个固定长度的滑动窗口，取多数行为；
    只有候选行为达到最小票数、且距上次切换超过最小驻留帧数时才切换。

参考
    滑动窗口多数表决思路参考 bilalahmedsiddiqui348-cmyk/Classroom-Behavior-Detection
    的 multi_person_PERFECT_VERSION.py（MIT License）。
    本实现额外加入最小票数、切换驻留与轨迹过期清理；未使用其写死的画面区域规则。

边界
    平滑只降低标签振荡，不会纠正持续性的误分类；不是经过真值验证的准确率提升。
"""
from __future__ import annotations

from collections import Counter, deque
from typing import Dict


class BehaviorSmoother:
    """按 track_id 独立保存行为窗口。"""

    def __init__(self, window: int = 5, min_votes: int = 3,
                 min_dwell: int = 3) -> None:
        self.window = max(1, int(window))
        self.min_votes = max(1, min(int(min_votes), self.window))
        self.min_dwell = max(0, int(min_dwell))
        self._history: Dict[str, deque] = {}
        self._stable: Dict[str, int] = {}
        self._since_change: Dict[str, int] = {}

    def update(self, track_id: str, label_id: int) -> int:
        label = int(label_id)
        if self.window <= 1:
            return label
        history = self._history.get(track_id)
        if history is None:
            history = deque(maxlen=self.window)
            self._history[track_id] = history
        history.append(label)

        if track_id not in self._stable:
            self._stable[track_id] = label
            self._since_change[track_id] = 0
            return label

        self._since_change[track_id] += 1
        current = self._stable[track_id]
        counts = Counter(history)
        # 票数相同时选择窗口中更晚出现的类，减少旧标签长期占位。
        candidate = max(counts, key=lambda c: (
            counts[c], -list(history)[::-1].index(c)))
        if (candidate != current and counts[candidate] >= self.min_votes
                and self._since_change[track_id] >= self.min_dwell):
            self._stable[track_id] = candidate
            self._since_change[track_id] = 0
            return candidate
        return current

    def expire(self, alive_ids) -> None:
        """清理已经离开的轨迹，避免长时间运行时窗口无限增长。"""
        alive = set(alive_ids)
        for mapping in (self._history, self._stable, self._since_change):
            for track_id in list(mapping):
                if track_id not in alive:
                    mapping.pop(track_id, None)

    def reset(self) -> None:
        self._history.clear()
        self._stable.clear()
        self._since_change.clear()
