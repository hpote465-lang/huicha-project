# -*- coding: utf-8 -*-
"""
pipeline.py —— 端到端管线

一帧的处理顺序（顺序不能乱）：

    读帧
      ↓
    关键点推理            perception/keypoint.py
      ↓
    跟踪 + track_id        perception/tracker.py
      ↓
    ├─ 姿态解算            assessment/pose.py        （隔 interval.assessment 帧）
    │     ↓
    │   专注度评分          assessment/attention.py
    │     ↓
    ├─ 行为分类            decision/behavior.py
    │
    ├─ 注意力分散判定      decision/dispersion.py  ← 复用上面的专注度分（跨模块去重）
    │
    └─ 人脸识别            perception/face.py       （隔 interval.identity 帧）
      ↓
    汇总成 FrameResult → 推给前端
"""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

from .assessment.attention import AttentionScorer
from .assessment.pose import PoseEstimator
from .common.config import get as cfg_get
from .common.types import (BEHAVIORS, FrameResult, Person, DispersionEvent)
from .decision.behavior import BehaviorClassifier
from .decision.dispersion import DispersionDetector
from .decision.seatmask import SeatMasker
from .decision.state import StateHub
from .decision.temporal import BehaviorSmoother
from .perception.face import FaceIdentifier
from .perception.keypoint import KeypointBackend, create_backend
from .perception.tracker import Tracker


class Pipeline:
    """慧察端到端管线"""

    def __init__(self, backend: Optional[KeypointBackend] = None,
                 source: str = 'mock'):
        self.source = source
        self.backend = backend or create_backend()
        self.tracker = Tracker()
        self.pose = PoseEstimator()
        self.attention = AttentionScorer()
        self.behavior = BehaviorClassifier()
        # ★ 12 类实验模型：启动即加载（缺失则 ready=False 静默降级），
        #   开关只控制是否推理/输出，避免运行中重载权重的线程竞态。
        self.exp_enabled = bool(cfg_get('behavior', 'experiment12_enabled', True))
        self.behavior_exp = BehaviorClassifier(
            cfg_get('behavior_experiment12', 'weights',
                    'weights/behavior_experiment12.npz'))
        self.state = StateHub()
        self.dispersion = DispersionDetector(state=self.state)
        self.behavior_smoother = BehaviorSmoother(
            window=int(cfg_get('default', 'behavior_smooth_window', 5)),
            min_votes=int(cfg_get('default', 'behavior_smooth_min_votes', 3)),
            min_dwell=int(cfg_get('default', 'behavior_smooth_min_dwell', 3)))
        # 实验路独立平滑器：与主路互不干扰
        self.behavior_exp_smoother = BehaviorSmoother(
            window=int(cfg_get('default', 'behavior_smooth_window', 5)),
            min_votes=int(cfg_get('default', 'behavior_smooth_min_votes', 3)),
            min_dwell=int(cfg_get('default', 'behavior_smooth_min_dwell', 3)))
        self.anonymous = bool(cfg_get('privacy', 'anonymous', True))
        self.face = None if self.anonymous else FaceIdentifier()
        self.seatmask = SeatMasker(
            cfg_get('seatmask', 'map', 'configs/seatmap.png'),
            bool(cfg_get('seatmask', 'enabled', False)))

        self.interval = cfg_get('default', 'interval', {}) or {}
        self.int_keypoint = int(self.interval.get('keypoint', 1))
        self.int_assess = int(self.interval.get('assessment', 2))
        self.int_identity = int(self.interval.get('identity', 5))

        # 跨帧状态
        self.frame_id = 0
        self.t0 = time.time()
        self.prev_ts = time.time()
        self.history: List[Dict[str, float]] = []
        self.beh_count: List[int] = [0] * len(BEHAVIORS)
        self.beh_count_exp: List[int] = [0] * len(BEHAVIORS)
        self.events: List[DispersionEvent] = []
        # ★ 出勤一律以 track_id 为键（不是姓名）。
        #   历史 bug：写的时候用 attendance[name]，读的时候用 attendance.get(tid)，
        #   键是姓名、查的是 track_id，永远查不到 → 非识别帧姓名全变 unknown，
        #   且 len(attendance) 统计的是「识别成功过的人数」而不是「在座人数」。
        #   现在改为：
        #     attendance[track_id]        → 被观测到的帧数
        #     attendance_names[track_id]  → 该 ID 最近一次识别出的姓名
        #     attendance_att[track_id]    → 该 ID 的专注度累计（用于算均值）
        self.attendance: Dict[str, int] = {}
        self.attendance_names: Dict[str, str] = {}
        self.attendance_att: Dict[str, float] = {}
        self._assess_cache: Dict[str, tuple] = {}
        self.stream_time = 0.0
        self.last_frame = None
        # ★ 固定帧间隔：处理离线视频时必须用视频的帧间隔，
        #   不能用处理耗时 —— 否则「持续 6 秒」的判定永远攒不够。
        #   实时摄像头场景下置 None，走真实墙钟。
        self._fixed_dt: Optional[float] = None

    # ------------------------------------------------------------ 内部
    def _tick_interval(self, interval: int) -> bool:
        """是否本帧执行该环节（interval<=1 表示每帧都做）"""
        if interval <= 1:
            return True
        return (self.frame_id % interval) == 0

    # ------------------------------------------------------------ 对外
    def process_frame(self, frame: np.ndarray) -> FrameResult:
        """
        处理一帧，返回结构化结果。

        :param frame: BGR 图像 [H, W, 3]
        """
        ts = time.time()
        if self._fixed_dt is not None:
            dt = self._fixed_dt
        else:
            dt = max(0.0, ts - self.prev_ts)
        self.prev_ts = ts
        self.stream_time += dt
        self.frame_id += 1

        h, w = frame.shape[:2] if frame is not None else (720, 1280)

        # ① 关键点
        kp_batch = self.backend.infer(frame)

        # ② 跟踪（检测框保留在真实后端，用于前端原图叠加）
        track_ids = self.tracker.update(kp_batch)
        det_bboxes = getattr(self.backend, 'last_bboxes', [])

        people: List[Person] = []
        alive_ids: List[str] = []

        for i in range(len(kp_batch)):
            kp = kp_batch[i]
            tid = f'ID-{int(track_ids[i]):02d}' if i < len(track_ids) else f'ID-{i + 1:02d}'
            alive_ids.append(tid)

            # 匿名模式完全跳过身份识别；track_id 只用于当前视频的临时跟踪。
            name = '匿名'
            if not self.anonymous and self._tick_interval(self.int_identity):
                name, _ = self.face.identify(kp, track_id=tid, track_index=i)
            elif not self.anonymous:
                name = self.attendance_names.get(tid, 'unknown')

            bbox = (np.asarray(det_bboxes[i], dtype=float).tolist()
                    if i < len(det_bboxes) else self._bbox(kp))

            p = Person(
                idx=i, track_id=tid, name=name,
                kp136=np.asarray(kp, dtype=float).tolist(),
                attention=0.0, pitch=0.0, gaze=0.0,
                expression=0, behavior=0, present=True, bbox=bbox,
            )

            # ③ 姿态 + 专注度（隔帧；未计算的帧沿用同一匿名轨迹的上次值）
            if self._tick_interval(self.int_assess):
                gaze_info = self.pose.solve_gaze(kp, w, h)
                if gaze_info:
                    p.pitch = float(gaze_info['pitch'])
                    p.gaze = float(gaze_info['gaze_yaw'])
                    face68 = self.pose.extract_face68(kp)
                    if face68 is not None:
                        att = self.attention.score(face68, p.pitch)
                        if att:
                            p.attention = float(att.score)
                            p.expression = int(att.expression)
                self._assess_cache[tid] = (p.attention, p.pitch, p.gaze, p.expression)
            elif tid in self._assess_cache:
                p.attention, p.pitch, p.gaze, p.expression = self._assess_cache[tid]

            # ④ 行为分类 + 逐轨迹时序平滑（只抑制抖动，不改变模型权重）
            br = self.behavior.predict(kp)
            p.behavior = self.behavior_smoother.update(tid, int(br.label_id))
            self.beh_count[p.behavior] += 1

            # ④' 12 类实验模型并行输出（开关开且权重就绪时）；
            #     独立平滑与计数，不覆盖主路 behavior。
            if self.exp_enabled and self.behavior_exp.ready:
                bre = self.behavior_exp.predict(kp)
                p.behavior_exp = self.behavior_exp_smoother.update(
                    tid, int(bre.label_id))
                self.beh_count_exp[p.behavior_exp] += 1

            # ⑤ 注意力分散判定（复用 p.attention，不重新看俯仰角）
            ev = self.dispersion.detect(tid, name, p.attention, p.gaze, dt)
            if ev:
                self.events.insert(0, ev)
                if len(self.events) > 50:
                    self.events = self.events[:50]

            # 出勤统计：以 track_id 为主键
            self.attendance[tid] = self.attendance.get(tid, 0) + 1
            if not self.anonymous and name != 'unknown':
                self.attendance_names[tid] = name
            self.attendance_att[tid] = self.attendance_att.get(tid, 0.0) + p.attention

            people.append(p)

        # ⑥ 状态清理（超时 ID）
        self.dispersion.expire(alive_ids)
        self.behavior_smoother.expire(alive_ids)
        self.behavior_exp_smoother.expire(alive_ids)

        # ⑦ 曲线
        if people:
            avg = sum(p.attention for p in people) / len(people)
        else:
            avg = 0.0
        self.history.append({'t': round(self.stream_time, 2), 'v': round(avg, 4)})
        if len(self.history) > 120:
            self.history = self.history[-120:]

        elapsed = max(1e-6, ts - self.t0)
        fps = self.frame_id / elapsed

        return FrameResult(
            frame_id=self.frame_id,
            ts=ts,
            fps=fps,
            present=len(people),
            people=people,
            history=list(self.history),
            behCount=list(self.beh_count),
            behCountExp=(list(self.beh_count_exp) if self.exp_enabled else None),
            events=list(self.events[:14]),
        )

    @staticmethod
    def _bbox(kp: np.ndarray):
        """人体外接框（调试用；行为特征自带 bbox，不依赖这个）"""
        from .common.geometry import bbox_from_kp
        return bbox_from_kp(kp)

    # ------------------------------------------------------------ 视频
    def set_fixed_dt(self, dt: Optional[float]) -> None:
        """
        固定帧间隔（秒）。None = 用真实墙钟。

        ★ 为什么必须能固定：
          「持续低专注度超过 N 秒」这类判定完全依赖 dt。
          如果 dt 取的是**处理耗时**（本机仿真一帧只要 3.6ms），
          那么「6 秒」要攒 1600 多帧才够 —— 判定等于永远不触发。
          离线视频用视频自身的帧率，仿真演示用约定的 15fps，
          实时摄像头才用真实墙钟。
        """
        self._fixed_dt = None if dt is None else float(dt)

    def run_video(self, path: str, max_frames: int = 0,
                  frame_stride: int = 1) -> Iterator[FrameResult]:
        """
        逐帧处理视频，产出结果流。

        :param path:       视频路径
        :param max_frames: 最多处理多少帧（0 = 全部采样帧）
        :param frame_stride: 视频抽帧间隔；时间轴仍按原视频真实时长推进
        """
        import cv2
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f'无法打开视频: {path}')
        # ★ 用视频自身的帧率作为帧间隔
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if fps <= 0 or fps > 240:
            fps = 25.0
        prev_dt = self._fixed_dt
        self._fixed_dt = frame_stride / fps
        n = 0
        source_index = 0
        frame_stride = max(1, int(frame_stride))
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if source_index % frame_stride:
                    source_index += 1
                    continue
                source_index += 1
                self.last_frame = frame
                yield self.process_frame(frame)
                n += 1
                if max_frames and n >= max_frames:
                    break
        finally:
            cap.release()
            self._fixed_dt = prev_dt

    # ------------------------------------------------------------ 状态
    def reset(self) -> None:
        """复位（切换数据源时调用）"""
        self.tracker.reset()
        self.state = StateHub()
        self.dispersion = DispersionDetector(state=self.state)
        self.behavior_smoother.reset()
        self.behavior_exp_smoother.reset()
        self.frame_id = 0
        self.t0 = time.time()
        self.prev_ts = time.time()
        self.history = []
        self.beh_count = [0] * len(BEHAVIORS)
        self.beh_count_exp = [0] * len(BEHAVIORS)
        self.events = []
        self.attendance = {}
        self.attendance_names = {}
        self.attendance_att = {}
        self._assess_cache = {}
        self.stream_time = 0.0
        self._fixed_dt = None

    def attendance_rows(self) -> List[Dict[str, Any]]:
        """匿名出勤明细：临时轨迹、观测帧数和未标定专注度，不输出姓名。"""
        rows: List[Dict[str, Any]] = []
        for tid, frames in self.attendance.items():
            att_sum = self.attendance_att.get(tid, 0.0)
            rows.append({
                'track_id': tid,
                'frames': int(frames),
                'attention_avg': round(att_sum / max(1, frames), 4),
                'present': True,
            })
        rows.sort(key=lambda r: (-r['frames'], r['track_id']))
        return rows

    def set_experiment12(self, enabled: bool) -> None:
        """
        切换 12 类实验模型开关（即时生效，无需重启）。

        切换时清空实验路的平滑状态与累计计数，避免新旧会话数据混在一起；
        主路（3 类）的计数与平滑不受影响。持久化由调用方（server）负责。
        """
        self.exp_enabled = bool(enabled)
        self.behavior_exp_smoother.reset()
        self.beh_count_exp = [0] * len(BEHAVIORS)

    def snapshot(self) -> Dict[str, Any]:
        """当前状态快照（给 /api/health 等接口用）"""
        return {
            'frame_id': self.frame_id,
            'fps': round(self.frame_id / max(1e-6, time.time() - self.t0), 2),
            'present': len(self.attendance),
            'backend': self.backend.name,
            'behavior_ready': self.behavior.ready,
            'experiment12_enabled': self.exp_enabled,
            'behavior_exp_ready': self.behavior_exp.ready,
            'liveness_enabled': bool(self.face and self.face.liveness_enabled),
            'face_mode': 'disabled' if self.anonymous else self.face.mode,
            'face_bank_error': '' if self.anonymous else self.face.bank_error,
            'events': len(self.events),
        }
