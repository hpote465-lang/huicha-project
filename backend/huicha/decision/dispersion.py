# -*- coding: utf-8 -*-
"""
dispersion.py —— 注意力分散判定（两路独立证据）

两路证据：
    第一路「视线偏移」  |gaze_yaw| > gaze_gate
        gaze_yaw 是做了透视修正的真实视线方向，不是 PnP 原始欧拉角。

    第二路「持续低专注度」  attention.score < attention_gate
                             连续累计超过 low_duration 秒
        ★ 这里用的是**专注度综合分**，不是原始俯仰角。
          同一份「低头」信息如果在这里再判一次，就会出现
          「专注度说认真、注意力判定说走神」的矛盾结论。
          复用综合分 = 跨模块去重。

两路取或得到候选事件，再经状态机（指数平滑 + 单次限幅 + 超时清零）
抑制瞬时误报。
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

from ..common.config import get as cfg_get
from ..common.types import DispersionEvent
from .state import StateHub


class DispersionDetector:
    """注意力分散判定器"""

    def __init__(self, state: Optional[StateHub] = None,
                 gaze_gate: Optional[float] = None,
                 attention_gate: Optional[float] = None,
                 low_duration: Optional[float] = None):
        self.state = state or StateHub()
        if gaze_gate is None:
            gaze_gate = float(cfg_get('calib', 'gaze_gate', 38.2))
        if attention_gate is None:
            attention_gate = float(cfg_get('calib', 'attention_gate', 0.45))
        if low_duration is None:
            low_duration = float(cfg_get('calib', 'low_duration', 6))
        self.gaze_gate = float(gaze_gate)
        self.attention_gate = float(attention_gate)
        self.low_duration = float(low_duration)
        #: 累计量的回落半衰期（秒）
        #: 条件不再满足时，累计量每过这么久减半。
        #: ★ 没有回落，累计量就只涨不落 —— 学生一旦触发过一次，
        #:   之后永远被判为注意力分散。
        self.decay_half_life = float(cfg_get('calib', 'state.decay_half_life', 2.0))
        self._event_seq = 0
        # 每个 ID 的上一次触发时刻，用于计算持续时长
        self._last_fire: Dict[str, float] = {}

    # ------------------------------------------------------------ 内部
    @staticmethod
    def _fmt_ts(ts: float) -> str:
        total = int(ts)
        return '%02d:%02d:%02d' % (total // 3600, (total % 3600) // 60, total % 60)

    def _make_event(self, track_id: str, name: str, source: str, label: str,
                    value: str, evidence: Dict[str, float],
                    duration_s: float, now: Optional[float] = None) -> DispersionEvent:
        self._event_seq += 1
        # t 是本地钟点，不是视频秒数，也不能把 Unix 总秒数当“时分秒”格式化。
        stamp = time.time() if now is None else now
        return DispersionEvent(
            event_id=self._event_seq,
            track_id=track_id,
            t=time.strftime('%H:%M:%S', time.localtime(stamp)),
            name=name,
            source=source,
            label=label,
            value=value,
            evidence=evidence,
            duration_s=duration_s,
        )

    # ------------------------------------------------------------ 对外
    def detect(self, track_id: str, name: str,
               attention_score: Optional[float],
               gaze_yaw: Optional[float],
               dt: float = 0.0,
               now: Optional[float] = None) -> Optional[DispersionEvent]:
        """
        对一个人做一次判定。

        :param track_id:        跟踪 ID
        :param name:            姓名（未知时用 ID）
        :param attention_score: 专注度综合分 0~1（None 表示本帧未评估）
        :param gaze_yaw:        视线偏转角（度，None 表示本帧未解算）
        :param dt:              距上一帧的秒数
        :param now:             当前时间戳
        :return:                命中则返回事件，否则 None
        """
        now = time.time() if now is None else now
        self.state.bump(track_id, now)

        # ---- 第一路：视线偏移 ----
        #   视线偏移是瞬时量，用「连续多久」而不是单帧来抑制噪声
        gaze_hit = False
        if gaze_yaw is not None and abs(float(gaze_yaw)) > self.gaze_gate:
            gaze_hit = True
            self.state.smooth_set(track_id, 'gaze_seconds',
                                  self.state.get_field(track_id, 'gaze_seconds') + dt)
        else:
            # 视线回正 → 累计量按半衰期回落
            self.state.decay_seconds(track_id, 'gaze_seconds', dt,
                                     self.decay_half_life)

        # ---- 第二路：持续低专注度 ----
        low_hit = False
        if attention_score is not None and float(attention_score) < self.attention_gate:
            # ★ 复用专注度综合分，不重新看俯仰角
            secs = self.state.add_seconds(track_id, 'low_seconds', dt)
            low_hit = secs >= self.low_duration
        else:
            # 专注度回升 → 累计量按半衰期回落
            self.state.decay_seconds(track_id, 'low_seconds', dt,
                                     self.decay_half_life)

        # ---- 取或 ----
        if not (gaze_hit or low_hit):
            return None

        # 视线偏移要求连续超过 1 秒才算，降低瞬时误报
        if gaze_hit and not low_hit:
            if self.state.get_field(track_id, 'gaze_seconds') < 1.0:
                return None

        # 两路同时命中时优先报「视线偏移」——它是更直接的现场证据；
        # 但持续时长取两路里更长的那个。
        if gaze_hit:
            source, label = 'gaze', '视线偏移'
            value = f'{abs(float(gaze_yaw)):.1f}°'
            evidence = {'gaze_yaw': round(float(gaze_yaw), 2)}
            duration = self.state.get_field(track_id, 'gaze_seconds')
        else:
            source, label = 'low', '持续低专注度'
            value = f'{float(attention_score):.2f}'
            evidence = {'attention': round(float(attention_score), 3),
                        'low_seconds': round(
                            self.state.get_field(track_id, 'low_seconds'), 2)}
            duration = self.state.get_field(track_id, 'low_seconds')

        self._last_fire[track_id] = now
        return self._make_event(track_id, name, source, label, value,
                                evidence, duration, now=now)

    def expire(self, alive_ids, now: Optional[float] = None) -> List[str]:
        """清理超时的跟踪 ID 状态"""
        return self.state.expire(alive_ids, now)
