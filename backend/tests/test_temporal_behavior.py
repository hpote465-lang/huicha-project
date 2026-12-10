# -*- coding: utf-8 -*-
"""行为时序平滑与真实事件时间的回归测试。"""
import time

from huicha.decision.dispersion import DispersionDetector
from huicha.decision.temporal import BehaviorSmoother


def test_isolated_behavior_spike_does_not_change_stable_label():
    smooth = BehaviorSmoother(window=5, min_votes=3, min_dwell=3)
    raw = [1, 1, 1, 7, 1, 1, 1]
    assert [smooth.update('ID-01', x) for x in raw] == [1] * len(raw)


def test_sustained_new_behavior_switches_and_dwells():
    smooth = BehaviorSmoother(window=5, min_votes=3, min_dwell=3)
    # 前两个起立样本还不够 3 票；第三个起立样本才允许切换。
    raw = [1, 1, 7, 7, 7, 1, 7, 7]
    out = [smooth.update('ID-01', x) for x in raw]
    assert out[:4] == [1, 1, 1, 1]
    assert out[4] == 7
    # 刚切换后不允许因为一帧旧行为立刻跳回。
    assert out[5] == 7


def test_tracks_are_independent_and_expire():
    smooth = BehaviorSmoother(window=5, min_votes=2, min_dwell=0)
    smooth.update('ID-01', 1)
    smooth.update('ID-02', 7)
    assert smooth.update('ID-01', 1) == 1
    assert smooth.update('ID-02', 7) == 7
    smooth.expire(['ID-01'])
    assert 'ID-02' not in smooth._history
    assert 'ID-01' in smooth._history


def test_window_one_disables_smoothing():
    smooth = BehaviorSmoother(window=1)
    assert [smooth.update('ID-01', x) for x in (1, 7, 8, 1)] == [1, 7, 8, 1]


def test_equal_votes_prefer_most_recent_behavior():
    smooth = BehaviorSmoother(window=4, min_votes=2, min_dwell=0)
    for label in (1, 7, 1):
        smooth.update('ID-01', label)
    # 窗口 [1, 7, 1, 7] 平票，最新行为是起立。
    assert smooth.update('ID-01', 7) == 7


def test_dispersion_event_uses_local_clock_not_epoch_duration():
    detector = DispersionDetector(gaze_gate=30, attention_gate=0.1,
                                  low_duration=6)
    now = 1796909088.0
    # 事件自身也有指数平滑状态机，需要连续命中才触发。
    detector.detect('ID-01', '匿名', attention_score=0.8,
                    gaze_yaw=40, dt=1.2, now=now - 1.2)
    event = detector.detect('ID-01', '匿名', attention_score=0.8,
                            gaze_yaw=40, dt=1.2, now=now)
    assert event is not None
    assert event.t == time.strftime('%H:%M:%S', time.localtime(now))
    assert len(event.t.split(':')) == 3
    assert int(event.t.split(':')[0]) < 24
    assert 'name' not in event.to_dict()
