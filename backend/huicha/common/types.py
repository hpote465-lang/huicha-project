# -*- coding: utf-8 -*-
"""
types.py —— 全部数据结构定义

★ 本文件是前后端的数据契约唯一真源：
  - 后端 pipeline 产出的 FrameResult
  - 前端 src/data/store.js 消费的 people/history/behCount/events
  两者字段必须完全一致，改这里必须同步改前端。

Halpe-136 关键点索引约定（全局唯一，三处一致）：
    0–16     躯干 17 点（COCO 顺序）
    17–37    左手 21 点
    38–58    右手 21 点
    59–126   面部 68 点（dlib 顺序）
    127–135  扩展点
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

import numpy as np

# ---------------------------------------------------------------- 索引常量
KP_NOSE = 0
KP_L_EYE, KP_R_EYE, KP_L_EAR, KP_R_EAR = 1, 2, 3, 4
KP_L_SH, KP_R_SH, KP_L_EL, KP_R_EL = 5, 6, 7, 8
KP_L_WR, KP_R_WR = 9, 10
KP_L_HIP, KP_R_HIP, KP_L_KN, KP_R_KN, KP_L_ANK, KP_R_ANK = 11, 12, 13, 14, 15, 16
KP_LHAND = 17
KP_RHAND = 38
KP_FACE = 59
KP_TOTAL = 136

#: 肢体连线（索引对）
LIMB_PAIRS = [
    (KP_L_SH, KP_R_SH), (KP_L_SH, KP_L_EL), (KP_L_EL, KP_L_WR),
    (KP_R_SH, KP_R_EL), (KP_R_EL, KP_R_WR),
    (KP_L_SH, KP_L_HIP), (KP_R_SH, KP_R_HIP), (KP_L_HIP, KP_R_HIP),
    (KP_L_HIP, KP_L_KN), (KP_L_KN, KP_L_ANK),
    (KP_R_HIP, KP_R_KN), (KP_R_KN, KP_R_ANK),
]

#: 行为分类用的身体点（去掉 21 个面部点，保留 28 点）→ 56 维特征
#:
#: ★ 与 scripts/_CONVENTIONS.md 第 4 节的 KP_56_INDICES 严格一致。
#:   训练端（scripts/train_behavior.py）与推理端（decision/behavior.py）
#:   必须用同一份点表，否则特征错位、模型准确率会低到无法解释。
#:   —— 历史上这里只列了 14 个点（28 维），与 behavior.yaml 的 dim: 56
#:   和 behavior.py 的 FEATURE_DIM 说明自相矛盾，已按约定统一为 28 点。
KP_BODY = (
    list(range(0, 17))      # 0-16   躯干 17 点（含踝）
    + list(range(17, 22))   # 17-21  左手腕 + 4 指根
    + list(range(38, 43))   # 38-42  右手腕 + 4 指根
    + [127]                 # 127    头顶
)   # 共 17 + 5 + 5 + 1 = 28 点 → 56 维

#: 15 类课堂行为（顺序即训练标签号）
BEHAVIORS = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]
NUM_BEHAVIORS = len(BEHAVIORS)

#: 专注度四档
LEVELS = ['优', '良', '中', '差']

#: 四种表情（几何规则判定）
EXPRESSIONS = ['自然', '愉悦', '困惑', '惊讶']


# ---------------------------------------------------------------- 内部结构
@dataclass
class GeomFeature:
    """面部几何量（专注度评估的原始依据，全部可追溯）"""
    mouth_ratio: float = 0.0      # 嘴部张开比
    eye_ratio: float = 0.0        # 眼部睁开比
    head_slope: float = 0.0       # 头部倾斜斜率
    mouth_corner: float = 0.0     # 嘴角比例


@dataclass
class AttentionResult:
    score: float = 0.0            # 专注度 0~1
    level: int = 0                # 0优 1良 2中 3差
    expression: int = 0           # 0自然 1愉悦 2困惑 3惊讶
    geom: GeomFeature = field(default_factory=GeomFeature)
    pitch_deg: float = 0.0        # 头部俯仰角
    operator: str = ''            # 实际选中的模糊算子


@dataclass
class PoseResult:
    yaw_deg: float = 0.0          # 视线偏转角（已做透视修正）
    pitch_deg: float = 0.0
    roll_deg: float = 0.0
    translation: List[float] = field(default_factory=list)


@dataclass
class BehaviorResult:
    label_id: int = 0
    label: str = '正常坐姿'
    prob: float = 0.0


@dataclass
class Person:
    """一个人在一帧中的全部信息 —— 与前端 people[] 元素同构"""
    idx: int = 0
    track_id: str = ''
    name: str = ''
    kp136: List[List[float]] = field(default_factory=list)   # [136,3]
    attention: float = 0.0
    pitch: float = 0.0
    gaze: float = 0.0
    expression: int = 0
    behavior: int = 0
    #: 12 类实验模型的平滑后类别 ID；None = 实验模型关闭或未就绪。
    #: 与 behavior（3 类主模型）并行输出，互不覆盖。
    behavior_exp: Optional[int] = None
    present: bool = True
    bbox: List[float] = field(default_factory=list)  # detector xyxy, anonymous numeric target only

    def to_dict(self) -> Dict[str, Any]:
        return {
            'idx': self.idx,
            'track_id': self.track_id,
            'kp136': self.kp136,
            'attention': round(float(self.attention), 4),
            'pitch': round(float(self.pitch), 2),
            'gaze': round(float(self.gaze), 2),
            'expression': int(self.expression),
            'behavior': int(self.behavior),
            'behavior_exp': (None if self.behavior_exp is None
                             else int(self.behavior_exp)),
            'present': bool(self.present),
            'bbox': [round(float(v), 2) for v in self.bbox],
        }


@dataclass
class DispersionEvent:
    """注意力分散事件"""
    event_id: int = 0
    track_id: str = ''
    t: str = '00:00:00'
    name: str = ''
    source: str = 'gaze'          # 'gaze' 视线偏移 | 'low' 持续低专注度
    label: str = '视线偏移'
    value: str = ''
    evidence: Dict[str, float] = field(default_factory=dict)
    duration_s: float = 0.0
    snapshot_path: str = ''

    def to_dict(self) -> Dict[str, Any]:
        return {
            'event_id': self.event_id,
            'track_id': self.track_id,
            't': self.t,
            'source': self.source,
            'label': self.label,
            'value': self.value,
            'duration_s': round(self.duration_s, 2),
        }


@dataclass
class FrameResult:
    """一帧的完整结果 —— WebSocket 推送的载荷"""
    frame_id: int = 0
    ts: float = 0.0
    fps: float = 0.0
    present: int = 0
    people: List[Person] = field(default_factory=list)
    history: List[Dict[str, float]] = field(default_factory=list)
    behCount: List[int] = field(default_factory=list)
    #: 12 类实验模型累计计数（15 槽按真实 ID）；实验关闭时为 None。
    behCountExp: Optional[List[int]] = None
    events: List[DispersionEvent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """序列化成前端直接可用的 dict（字段名与前端 store 完全一致）"""
        return {
            'frame_id': self.frame_id,
            'ts': round(self.ts, 3),
            'fps': round(self.fps, 2),
            'present': self.present,
            'people': [p.to_dict() for p in self.people],
            'history': self.history,
            'behCount': self.behCount,
            'behCountExp': self.behCountExp,
            'events': [e.to_dict() for e in self.events],
        }


@dataclass
class InferenceResult:
    """一段视频跑完后的汇总"""
    frames: List[FrameResult] = field(default_factory=list)
    fps: float = 0.0
    attendance: Dict[str, int] = field(default_factory=dict)
    summary: Dict[str, float] = field(default_factory=dict)
