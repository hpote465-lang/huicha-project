# -*- coding: utf-8 -*-
"""
state.py —— 按跟踪 ID 维护的跨帧状态机

三个机制，缺一不可：

1) 指数平滑（smooth_set）
   累计量不能直接累加，否则单帧误检会让「已走神 30 秒」瞬间跳到 30。
   滑动平均让状态平滑。

2) 单次限幅（limit）
   即使平滑了，单帧的最大增量仍然可能很大。
   限幅把单帧变化强制压在 limit 以内，是抑制瞬时误报的关键。

3) ID 超时清零（expire）
   人被前排挡住时跟踪 ID 会丢。如果不清理，重新出现的同一个人会
   **继承上一个 ID 的历史累计量**，导致凭空判定为注意力分散。
   超时即清空，是最保守也最正确的做法。
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional

from ..common.config import get as cfg_get


@dataclass
class PersonState:
    """一个人的跨帧状态"""
    track_id: str = ''
    last_seen: float = 0.0
    low_seconds: float = 0.0        # 持续低专注度累计秒数
    gaze_seconds: float = 0.0       # 持续视线偏移累计秒数
    frame_count: int = 0            # 被识别到的帧数
    last_attention: float = 0.0
    last_gaze: float = 0.0
    extras: Dict[str, float] = field(default_factory=dict)

    def reset(self) -> None:
        """清空累计量（超时或重新出现时调用）"""
        self.low_seconds = 0.0
        self.gaze_seconds = 0.0
        self.frame_count = 0
        self.extras.clear()


class StateHub:
    """
    状态中心：按 track_id 索引。

    用法：
        hub = StateHub()
        st = hub.get('ID-01')                       # 取状态（不存在则新建）
        hub.smooth_set('ID-01', 'low_seconds', v)   # 平滑写入
        hub.expire(alive_ids)                        # 清理超时 ID
    """

    def __init__(self, reid_timeout: Optional[float] = None,
                 smooth_alpha: Optional[float] = None,
                 max_increment: Optional[float] = None):
        if reid_timeout is None:
            reid_timeout = float(cfg_get('calib', 'state.reid_timeout', 5.0))
        if smooth_alpha is None:
            smooth_alpha = float(cfg_get('calib', 'state.smooth_alpha', 0.5))
        if max_increment is None:
            max_increment = float(cfg_get('calib', 'state.max_increment', 1.0))
        self.reid_timeout = float(reid_timeout)
        self.smooth_alpha = float(smooth_alpha)
        self.max_increment = float(max_increment)
        self.states: Dict[str, PersonState] = {}

    # ------------------------------------------------------------ 取用
    def get(self, track_id: str, now: Optional[float] = None) -> PersonState:
        """取某人的状态（不存在则新建）"""
        now = time.time() if now is None else now
        st = self.states.get(track_id)
        if st is None:
            st = PersonState(track_id=track_id, last_seen=now)
            self.states[track_id] = st
        return st

    def get_field(self, track_id: str, field: str, default: float = 0.0,
                  now: Optional[float] = None) -> float:
        """取某人的某个累计量"""
        return getattr(self.get(track_id, now), field, default)

    # ------------------------------------------------------------ 写入
    def smooth_set(self, track_id: str, field: str, new_value: float,
                   alpha: Optional[float] = None,
                   limit: Optional[float] = None) -> float:
        """
        指数平滑写入，并可选单次限幅。

        :param track_id:   跟踪 ID
        :param field:      累计量字段名
        :param new_value:  本帧的新值
        :param alpha:      平滑系数（默认取配置）
        :param limit:      单次最大变化量（默认取配置；<=0 表示不限幅）
        :return:           平滑后的值
        """
        a = self.smooth_alpha if alpha is None else float(alpha)
        lim = self.max_increment if limit is None else float(limit)
        st = self.get(track_id)
        old = float(getattr(st, field, 0.0))
        v = float(new_value)
        if lim > 0:
            v = max(min(v, old + lim), old - lim)
        smoothed = a * v + (1.0 - a) * old
        setattr(st, field, smoothed)
        return smoothed

    def add_seconds(self, track_id: str, field: str, dt: float) -> float:
        """
        累加一段时长并做限幅（用于「持续低专注度秒数」这类累计量）。

        :param dt: 本帧经过的秒数
        """
        st = self.get(track_id)
        old = float(getattr(st, field, 0.0))
        v = old + max(0.0, float(dt))
        if self.max_increment > 0:
            v = min(v, old + self.max_increment)
        setattr(st, field, v)
        return v

    def decay_seconds(self, track_id: str, field: str, dt: float,
                      half_life: float = 2.0) -> float:
        """
        累计量在「判定条件不再满足」时按指数回落。

        ★ 为什么必须有回落：
          历史实现里条件不满足时只是把累计量原样再平滑一次
          （smooth_set(字段, 当前值) → 结果还是当前值），
          累计量**只涨不落**。后果是：某个学生只要有一次低专注度
          攒够了 low_duration 秒，之后**永远**被判定为注意力分散，
          哪怕他已经完全专注了。这是能直接把演示效果做废的 bug。
          现在按半衰期回落：状态回到正常后，累计量会自然衰减掉。

        :param dt:        本帧经过的秒数
        :param half_life: 半衰期（秒），经过这么久累计量减半
        :return:           回落后的值
        """
        st = self.get(track_id)
        old = float(getattr(st, field, 0.0))
        if old <= 1e-9:
            return 0.0
        k = 0.5 ** (max(0.0, float(dt)) / max(1e-6, float(half_life)))
        v = old * k
        setattr(st, field, v)
        return v

    def touch(self, track_id: str, now: Optional[float] = None) -> None:
        """标记该 ID 刚刚出现过"""
        self.get(track_id, now).last_seen = time.time() if now is None else now

    def bump(self, track_id: str, now: Optional[float] = None) -> None:
        """被识别到一帧，计数 +1"""
        st = self.get(track_id, now)
        st.frame_count += 1
        st.last_seen = time.time() if now is None else now

    # ------------------------------------------------------------ 清理
    def expire(self, alive_ids: Iterable[str], now: Optional[float] = None) -> List[str]:
        """
        清理超时未出现的 ID（返回被清理的 ID 列表）。

        :param alive_ids: 本帧实际出现的 track_id 集合
        """
        now = time.time() if now is None else now
        alive = set(alive_ids)
        removed = []
        for tid in list(self.states.keys()):
            if tid in alive:
                continue
            st = self.states[tid]
            if (now - st.last_seen) > self.reid_timeout:
                # ★ 超时即清空累计量，防止重新出现时继承旧 ID 的历史
                del self.states[tid]
                removed.append(tid)
        return removed

    def attendance(self) -> Dict[str, int]:
        """按人统计被识别到的帧数（动态点名用）"""
        return {tid: st.frame_count for tid, st in self.states.items()
                if st.frame_count > 0}
