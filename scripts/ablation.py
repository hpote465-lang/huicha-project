# -*- coding: utf-8 -*-
"""
ablation.py —— 消融实验

用途
    对慧察课堂的两个核心设计做「基线 vs 变体」对照，量化每个设计带来的收益：
      1. 模糊算子择优：四算子并行 + 按结果方差自动选  vs  固定用单一算子
      2. 双路独立判定：视线偏移 OR 持续低专注度  vs  只用其一
      3. bbox 归一化：按人自身外接框归一化  vs  直接用原始像素坐标
      4. 状态机指数平滑：alpha 平滑累计量  vs  alpha=1（直接用瞬时值）
      5. 透视修正：用 gaze_yaw（头相对身体 + 人相对镜头合成）  vs  直接用 PnP 的 yaw

输入
    --attention-labels   专注度标注目录：{视频名}.csv，表头 frame_idx,score,level
                          level 取值 0优 / 1良 / 2中 / 3差（也接受「优/良/中/差」中文）
    --keypoints          关键点目录：{视频名}/frame_%06d.npy，形状 [136,3]
    --behavior-labels    行为标注目录：{视频名}/frame_%06d.txt，YOLO 格式 class cx cy w h
    --frames             关键点目录的别名（无标注时做「行为一致性」检查用）

输出
    reports/ablation.json   完整数据 + 每个变体的描述（改了什么 / 期望影响）
    reports/ablation.md     Markdown 版：表格 + 每项结论文字
    终端                    每个消融项一张表

用法示例
    # 全量跑
    python D:\\huicha-project\\scripts\\ablation.py

    # 只跑前两项，限制 20 个样本
    python D:\\huicha-project\\scripts\\ablation.py --items fuzzy,dual --max-samples 20

    # 自测（造好的假数据）
    python D:\\huicha-project\\scripts\\ablation.py ^
        --attention-labels data\\_selftest\\ablation\\labels\\attention ^
        --keypoints data\\_selftest\\ablation\\labels\\keypoints ^
        --behavior-labels data\\_selftest\\ablation\\labels\\behavior ^
        --out data\\_selftest\\ablation\\out\\ablation.json ^
        --markdown data\\_selftest\\ablation\\out\\ablation.md

★ 设计约束
    backend/ 是只读参考，本脚本**不修改**任何后端代码。
    所有变体都在本脚本内通过「换配置 / 换调用路径」实现，
    每一项变体都真的改掉了对应逻辑再重新计算，不是硬编码数字。
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    sys.exit('[错误] 缺少 numpy，请使用 D:\\yolo_env\\Scripts\\python.exe 运行本脚本')

# ---------------------------------------------------------------- backend 导入
# backend 不在 sys.path 上（它是独立的服务端包），这里按项目布局补进去。
# ★ 只 import 需要的模块，不 import server.py / pipeline.py，避免拉起 Web 服务。
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_BACKEND_DIR = _PROJECT_ROOT / 'backend'
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

try:
    from huicha.assessment.attention import AttentionScorer
    from huicha.assessment.expression import classify_expression, extract_geom
    from huicha.assessment.fuzzy import OPERATOR_NAMES, OPERATORS, FuzzyEvaluator
    from huicha.common.config import get as cfg_get
    from huicha.common.geometry import (bbox_from_kp, clamp, normalize_kp,
                                       piecewise_linear, solve_head_pose)
    from huicha.common.types import BEHAVIORS, KP_BODY, KP_FACE
    from huicha.decision.behavior import extract_features
    from huicha.decision.dispersion import DispersionDetector
    from huicha.decision.state import StateHub
    from huicha.eval import metrics as M
except ImportError as e:  # pragma: no cover - 环境缺失路径
    sys.exit(f'[错误] 无法导入后端模块（{e}）。'
             f'请确认 {str(_BACKEND_DIR)} 存在且依赖已安装。')


# ---------------------------------------------------------------- 常量

#: 专注度四档（与 backend/huicha/common/types.py 的 LEVELS 顺序一致）
LEVEL_NAMES = ['优', '良', '中', '差']

#: 视频默认帧率。离线关键点没有时间戳，用它把帧号换算成秒，
#: 否则「持续 6 秒」这类时间量算不出来。
DEFAULT_FPS = 15.0

#: 消融项的元信息：(编号, 名称, 变体列表[(变体名, 描述, 期望影响)])
#: 期望影响写进报告，是「我们认为完整方案应该更好」的设计意图，
#: 跑完会拿实测数字来对照这个预期。
ABLATION_ITEMS: List[dict] = [
    {
        'key': 'fuzzy',
        'name': '模糊算子择优',
        'question': '四算子并行 + 按结果方差自动择优，比固定用单一算子好在哪？',
        'variants': [
            ('基线：四算子并行按方差择优', '默认行为，不做任何改动', '基准'),
            ('固定 min_max (M(Λ,V))', 'FuzzyEvaluator 只允许 min_max 一个算子参与',
             '变差：主因素突出型会把结果推向极端，边界样本易抖动'),
            ('固定 min_add (M(Λ,+))', 'FuzzyEvaluator 只允许 min_add 一个算子参与',
             '变差：取小求和会低估高分，连续分整体偏低'),
            ('固定 mul_max (M(*,V))', 'FuzzyEvaluator 只允许 mul_max 一个算子参与',
             '变差：加权后取最大，权重敏感，等级区分度下降'),
            ('固定 mul_add (M(*,+))', 'FuzzyEvaluator 只允许 mul_add 一个算子参与',
             '变差：经典加权平均最平滑，但分不出明显差异的样本'),
        ],
    },
    {
        'key': 'dual',
        'name': '双路独立判定',
        'question': '视线偏移 OR 持续低专注度 的双路判定，比只用一路强在哪？',
        'variants': [
            ('基线：双路取或', '视线偏移 与 持续低专注度 任一命中即报事件', '基准'),
            ('仅视线偏移', '关闭「持续低专注度」一路', '变差：漏掉「头不动但人在走神」的情况'),
            ('仅持续低专注度', '关闭「视线偏移」一路', '变差：漏掉「抬头看窗外但综合分还够」的情况'),
        ],
    },
    {
        'key': 'bbox',
        'name': 'bbox 归一化',
        'question': '行为特征按人自身外接框归一化，比直接用原始像素坐标好在哪？',
        'variants': [
            ('基线：bbox 归一化', 'extract_features：28 点自身外接框 → [-1,1]', '基准'),
            ('不归一化（原始像素）', '直接用原始像素坐标做特征',
             '变差：前排后排投影尺度差数倍，分类器过拟合近景'),
        ],
    },
    {
        'key': 'smooth',
        'name': '状态机指数平滑',
        'question': '状态机用指数平滑累计「持续低专注度秒数」，比直接用瞬时值稳在哪？',
        'variants': [
            ('基线：指数平滑', 'StateHub.smooth_alpha 取配置值（默认 0.5）', '基准'),
            ('不平滑 (alpha=1)', 'smooth_alpha=1，等于直接采用瞬时值', '变差：单帧误检即触发误报'),
        ],
    },
    {
        'key': 'perspective',
        'name': '透视修正',
        'question': '视线角用 gaze_yaw（头相对身体 + 人相对镜头方位角合成），比直接用 PnP 的 yaw 好在哪？',
        'variants': [
            ('基线：透视修正 gaze_yaw', 'solve_head_pose 返回的 gaze_yaw', '基准'),
            ('不修正（直接用 PnP yaw）', '用 solve_head_pose 返回的 yaw 原始欧拉角',
             '变差：人体侧转时头相对镜头的偏角被算重，误报/漏报'),
        ],
    },
]


# ---------------------------------------------------------------- 数据结构


@dataclass
class LabelRow:
    """一条专注度标注"""
    video: str
    frame_idx: int
    score: Optional[float]
    level: Optional[int]


@dataclass
class BehaviorLabel:
    """一帧的行为标注（YOLO 格式：class cx cy w h，取中心点最近的框当这张图的主类）"""
    video: str
    frame_idx: int
    class_ids: List[int] = field(default_factory=list)


@dataclass
class FrameSample:
    """一个参与评测的样本：某一帧的关键点 + 标注"""
    video: str
    frame_idx: int
    kps: List[np.ndarray] = field(default_factory=list)   # 每个人的 [136,3]
    gt_score: Optional[float] = None
    gt_level: Optional[int] = None
    gt_behavior: Optional[int] = None


@dataclass
class Variant:
    """一个变体的完整配置 —— 消融就靠改这里的开关"""
    key: str
    name: str
    desc: str
    expect: str
    # --- 开关 ---
    fuzzy_operators: Optional[List[str]] = None   # None = 四算子全用
    dual_mode: str = 'both'                        # 'both' | 'gaze' | 'low'
    normalize_bbox: bool = True
    smooth_alpha: Optional[float] = None           # None = 用配置值
    use_perspective: bool = True                   # False = 直接用 PnP 的 yaw

    def to_json(self) -> Dict[str, Any]:
        return {
            'key': self.key,
            'name': self.name,
            'desc': self.desc,
            'expect': self.expect,
            'params': {
                'fuzzy_operators': (self.fuzzy_operators
                                    if self.fuzzy_operators is not None
                                    else 'auto_by_variance(全部4个)'),
                'dual_mode': self.dual_mode,
                'normalize_bbox': self.normalize_bbox,
                'smooth_alpha': (self.smooth_alpha
                                 if self.smooth_alpha is not None
                                 else 'config(0.5)'),
                'use_perspective': self.use_perspective,
            },
        }


# ---------------------------------------------------------------- 数据加载


def _norm_level(raw: str) -> Optional[int]:
    """把 level 字段归一化成 0~3；支持数字与「优/良/中/差」中文"""
    s = str(raw).strip()
    if not s or s.lower() in ('nan', 'none', 'null'):
        return None
    for i, name in enumerate(LEVEL_NAMES):
        if s == name or s.replace(' ', '') == name:
            return i
    try:
        v = int(round(float(s)))
    except ValueError:
        return None
    return v if 0 <= v < 4 else None


def load_attention_labels(root: Path) -> Dict[Tuple[str, int], LabelRow]:
    """
    读专注度标注：{视频名}.csv，表头 frame_idx,score,level。
    返回 (视频名, frame_idx) -> LabelRow。
    """
    out: Dict[Tuple[str, int], LabelRow] = {}
    if not root.is_dir():
        return out
    for csv_path in sorted(root.glob('*.csv')):
        video = csv_path.stem
        try:
            with csv_path.open('r', encoding='utf-8-sig', newline='') as f:
                reader = csv.DictReader(f)
                if not reader.fieldnames:
                    continue
                names = {n.strip().lower(): n for n in reader.fieldnames if n}
                f_idx = next((names[c] for c in
                              ('frame_idx', 'frameidx', 'frame', 'idx')
                              if c in names), None)
                f_lvl = next((names[c] for c in
                              ('level', '等级', 'label', 'grade')
                              if c in names), None)
                f_score = next((names[c] for c in
                                ('score', '分数', 'focus', 'attention')
                                if c in names), None)
                if f_idx is None:
                    continue
                for row in reader:
                    try:
                        idx = int(float(str(row.get(f_idx)).strip()))
                    except (TypeError, ValueError):
                        continue
                    lvl = _norm_level(row.get(f_lvl, '')) if f_lvl else None
                    sc: Optional[float] = None
                    if f_score is not None:
                        raw = row.get(f_score)
                        if raw is not None and str(raw).strip() != '':
                            try:
                                sc = float(str(raw).strip())
                            except ValueError:
                                sc = None
                    out[(video, idx)] = LabelRow(video, idx, sc, lvl)
        except OSError:
            # 单个文件读不了不应让整个脚本退出，跳过即可
            continue
    return out


def load_behavior_labels(root: Path) -> Dict[Tuple[str, int], BehaviorLabel]:
    """读行为标注：{视频名}/frame_%06d.txt，YOLO 格式"""
    out: Dict[Tuple[str, int], BehaviorLabel] = {}
    if not root.is_dir():
        return out
    for video_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for txt in sorted(video_dir.glob('frame_*.txt')):
            try:
                idx = int(txt.stem.split('_')[-1])
            except ValueError:
                continue
            ids: List[int] = []
            try:
                for line in txt.read_text(encoding='utf-8').splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        cid = int(float(parts[0]))
                    except ValueError:
                        continue
                    if 0 <= cid < len(BEHAVIORS):
                        ids.append(cid)
            except OSError:
                continue
            out[(video_dir.name, idx)] = BehaviorLabel(video_dir.name, idx, ids)
    return out


def load_keypoints(root: Path) -> Dict[Tuple[str, int], List[np.ndarray]]:
    """
    读关键点：{视频名}/frame_%06d.npy，形状 [136,3] 或 [N,136,3]。
    返回 (视频名, frame_idx) -> [每个人的 [136,3]]
    """
    out: Dict[Tuple[str, int], List[np.ndarray]] = {}
    if not root.is_dir():
        return out
    for video_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for npy in sorted(video_dir.glob('frame_*.npy')):
            try:
                idx = int(npy.stem.split('_')[-1])
            except ValueError:
                continue
            try:
                arr = np.load(npy, allow_pickle=False)
            except Exception:
                continue
            arr = np.asarray(arr, dtype=np.float32)
            people: List[np.ndarray] = []
            if arr.ndim == 3 and arr.shape[1:] == (136, 3):
                people = [np.asarray(a, dtype=np.float32) for a in arr]
            elif arr.ndim == 2 and arr.shape == (136, 3):
                people = [arr]
            elif arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] == 136:
                people = [arr]
            if people:
                out[(video_dir.name, idx)] = people
    return out


def build_samples(kp_root: Path, att_labels: Dict[Tuple[str, int], LabelRow],
                  beh_labels: Dict[Tuple[str, int], BehaviorLabel],
                  max_samples: int = 0) -> List[FrameSample]:
    """
    组装样本：关键点为骨架，标注为血肉。
    ★ 关键点是主体 —— 只有存在关键点的帧才能算预测；
      标注只用来对答案。没有标注的帧仍然可以跑「行为一致性」类检查。
    """
    samples: List[FrameSample] = []
    for (video, idx), people in sorted(kp_root.items()):
        lab = att_labels.get((video, idx))
        bl = beh_labels.get((video, idx))
        gt_level = lab.level if lab else None
        gt_score = lab.score if lab else None
        gt_behavior = None
        if bl and bl.class_ids:
            # 一帧可能有多个框；没有人员对应关系时取第一个作为主类，
            # 并在报告里注明这是「帧级主类」口径。
            gt_behavior = bl.class_ids[0]
        samples.append(FrameSample(
            video=video, frame_idx=idx, kps=people,
            gt_score=gt_score, gt_level=gt_level, gt_behavior=gt_behavior))
        if max_samples and len(samples) >= max_samples:
            break
    return samples


# ---------------------------------------------------------------- 变体执行


class VariantRunner:
    """
    按「变体配置」跑一遍数据，产出该变体下的全部预测。

    ★ 关键：所有消融项共用这一个 runner，只是 Variant 里的开关不同。
      这样保证「基线 vs 变体」用的是**同一份数据、同一段代码路径**，
      指标差异只可能来自被消融的那个设计。
    """

    def __init__(self, width: int = 1280, height: int = 720,
                 fps: float = DEFAULT_FPS):
        self.width = int(width)
        self.height = int(height)
        #: 关键点对应的帧率（离线数据没有时间戳，用它把帧号换算成秒）
        self.fps = float(fps)
        # 基准参数全部取自 backend 的配置（唯一真源）
        self.fuzzy_operators_cfg: List[str] = list(cfg_get(
            'attention', 'fuzzy_operators',
            ['min_max', 'min_add', 'mul_max', 'mul_add']))
        self.gaze_gate = float(cfg_get('calib', 'gaze_gate', 38.2))
        self.attention_gate = float(cfg_get('calib', 'attention_gate', 0.45))
        self.low_duration = float(cfg_get('calib', 'low_duration', 6))
        self.depth_correction = float(cfg_get('calib', 'depth_correction', 1.0))
        self.smooth_alpha_cfg = float(cfg_get(
            'calib', 'state.smooth_alpha', 0.5))
        self.max_increment = float(cfg_get('calib', 'state.max_increment', 1.0))
        self.reid_timeout = float(cfg_get('calib', 'state.reid_timeout', 5.0))
        self.level_thresholds = [(float(a), int(b)) for a, b in (
            cfg_get('attention', 'level_thresholds')
            or [[0.72, 0], [0.45, 1], [0.28, 2], [0.0, 3]])]
        self.angle_points = [(float(a), float(b)) for a, b in (
            cfg_get('attention', 'angle_points')
            or [[0.0, 1.0], [20.0, 0.80], [40.0, 0.55],
                [60.0, 0.25], [90.0, 0.05]])]
        self.w_expr = float((cfg_get('attention', 'fusion', {}) or {})
                             .get('expression', 0.5))
        self.w_angle = float((cfg_get('attention', 'fusion', {}) or {})
                             .get('angle', 0.5))
        self.geom_cfg = cfg_get('attention', 'geom', {}) or {}
        self.mouth_open = float(self.geom_cfg.get('mouth_open', 0.04))
        self.mouth_corner_high = float(self.geom_cfg.get('mouth_corner_high', 0.55))
        self.head_slope_abs = float(self.geom_cfg.get('head_slope_abs', 0.3))
        self.membership = np.asarray(cfg_get(
            'attention', 'membership',
            [[0.7, 0.3, 0.1, 0.0], [0.1, 0.1, 0.3, 0.5],
             [0.8, 0.1, 0.1, 0.0], [0.1, 0.1, 0.4, 0.4]]),
            dtype=np.float64)

    # ------------------------------------------------------------ 内部工具
    def _make_fuzzy(self, variant: Variant) -> FuzzyEvaluator:
        """
        构造模糊评价器。

        ★ 如何在**不改 backend** 的前提下做到「只用某一个算子」：
          FuzzyEvaluator 的构造函数本身就接受 operators 列表，
          传单元素列表即可把候选集限死为那一个算子。
          evaluate() 内部虽然写的是「取方差最大者」，但候选只有一个时
          自然只能选它 —— 这正是「固定算子」的语义。
        """
        ops = variant.fuzzy_operators
        if ops is None:
            ops = self.fuzzy_operators_cfg
        return FuzzyEvaluator(self.membership, ops)

    def _grade(self, score: float) -> int:
        for thr, lvl in self.level_thresholds:
            if score >= thr:
                return lvl
        return 3

    def _angle_score(self, pitch_deg: float) -> float:
        return clamp(piecewise_linear(abs(float(pitch_deg)),
                                      self.angle_points), 0.0, 1.0)

    def _behavior_feature(self, kp: np.ndarray,
                          variant: Variant) -> np.ndarray:
        """
        行为特征。

        基线走 backend 的 extract_features（bbox 由 28 个身体点自身求）。
        变体「不归一化」时：直接把原始像素坐标展平成同样长度的向量。
          ★ 为了保证只有归一化这一个变量不同，这里仍然只取同样的 28 个点，
            只是不做 (x-x1)/w 的缩放 —— 否则就同时改了「用哪些点」。
        """
        kp = np.asarray(kp, dtype=np.float32)
        if variant.normalize_bbox:
            return extract_features(kp)
        body = kp[KP_BODY, :2]
        return body.reshape(-1).astype(np.float32)

    # ------------------------------------------------------------ 主流程
    def run(self, variant: Variant,
            samples: Sequence[FrameSample]) -> Dict[str, Any]:
        """
        跑一个变体，返回：
          pred_scores / pred_levels   每帧的专注度预测（多个人时取均值/最高等级）
          pred_behaviors               每帧的行为预测
          events                       注意力分散事件
          operator_counts              模糊算子实际选用次数（用于诊断）
        """
        fuzzy = self._make_fuzzy(variant)
        state = StateHub(reid_timeout=self.reid_timeout,
                         smooth_alpha=(variant.smooth_alpha
                                       if variant.smooth_alpha is not None
                                       else self.smooth_alpha_cfg),
                         max_increment=self.max_increment)
        det = DispersionDetector(state=state, gaze_gate=self.gaze_gate,
                                 attention_gate=self.attention_gate,
                                 low_duration=self.low_duration)

        dt = 1.0 / float(self.fps)
        # 时间轴：每个视频独立从 0 开始计秒
        video_ts: Dict[str, float] = {}

        pred_scores: List[float] = []
        pred_levels: List[int] = []
        pred_behaviors: List[int] = []
        events: List[dict] = []
        operator_counts: Dict[str, int] = {}
        per_frame_detail: List[dict] = []

        for smp in samples:
            ts = video_ts.get(smp.video, 0.0)
            video_ts[smp.video] = ts + dt

            frame_scores: List[float] = []
            frame_levels: List[int] = []
            frame_behaviors: List[int] = []
            frame_detail: List[dict] = []

            for pi, kp in enumerate(smp.kps):
                track_id = f'{smp.video}-P{pi:02d}'

                # ---- 姿态 + 视线 ----
                pitch = 0.0
                gaze = None
                face68 = None
                if kp.ndim == 2 and kp.shape[0] >= KP_FACE + 68:
                    face68 = kp[KP_FACE:KP_FACE + 68, :2]
                    pose = solve_head_pose(face68, self.width, self.height,
                                           self.depth_correction)
                    if pose is not None:
                        pitch = float(pose['pitch'])
                        # ★ 透视修正消融：基线用 gaze_yaw，变体直接用 PnP 的 yaw
                        gaze = (float(pose['gaze_yaw']) if variant.use_perspective
                                else float(pose['yaw']))

                # ---- 专注度 ----
                att_score = 0.0
                att_level = 3
                if face68 is not None:
                    geom = extract_geom(face68)
                    if geom is not None:
                        expr = classify_expression(
                            geom, self.mouth_open, self.mouth_corner_high,
                            self.head_slope_abs)
                        expr_scores, op_name = fuzzy.evaluate(expr)
                        grades = np.asarray([1.0, 0.9, 0.8, 0.6], dtype=np.float64)
                        expr_score = float(np.dot(expr_scores, grades))
                        angle_score = self._angle_score(pitch)
                        att_score = clamp(self.w_expr * expr_score
                                          + self.w_angle * angle_score, 0.0, 1.0)
                        att_level = self._grade(att_score)
                        # 统计算子实际选用次数（键取英文名，便于跨变体对齐）
                        op_key = next((k for k, v in OPERATOR_NAMES.items()
                                       if v == op_name), op_name)
                        operator_counts[op_key] = operator_counts.get(op_key, 0) + 1

                frame_scores.append(att_score)
                frame_levels.append(att_level)

                # ---- 行为 ----
                feat = self._behavior_feature(kp, variant)
                beh = int(self._predict_behavior(feat))
                frame_behaviors.append(beh)

                # ---- 注意力分散事件 ----
                ev = self._detect(det, variant, track_id, att_score, gaze, dt)
                if ev is not None:
                    # ★ 记录事件真正发生的那一帧。
                    #   backend 的 DispersionEvent 只有格式化的时间字符串，
                    #   没有绝对秒数，而 event_prf 需要 ts。
                    #   这里在**触发点**就地记下帧号与秒数，比事后按序号
                    #   反推可靠得多（后者在 track 丢帧时会整段错位）。
                    ev['video'] = smp.video
                    ev['frame_idx'] = smp.frame_idx
                    ev['ts'] = ts
                    events.append(ev)

                frame_detail.append({
                    'track_id': track_id, 'score': round(att_score, 4),
                    'level': att_level, 'behavior': beh,
                    'pitch': round(pitch, 2),
                    'gaze': None if gaze is None else round(gaze, 2),
                })

            # 帧级聚合：多人时取平均分、最差等级、最常见行为
            if frame_scores:
                pred_scores.append(float(np.mean(frame_scores)))
                pred_levels.append(int(max(frame_levels)))
                if frame_behaviors:
                    vals, counts = np.unique(frame_behaviors, return_counts=True)
                    pred_behaviors.append(int(vals[int(np.argmax(counts))]))
            else:
                pred_scores.append(0.0)
                pred_levels.append(3)
                pred_behaviors.append(0)

            per_frame_detail.append({
                'video': smp.video, 'frame_idx': smp.frame_idx,
                'people': frame_detail,
            })

        return {
            'pred_scores': pred_scores,
            'pred_levels': pred_levels,
            'pred_behaviors': pred_behaviors,
            'events': events,
            'operator_counts': operator_counts,
            'per_frame': per_frame_detail,
        }

    # ------------------------------------------------------------ 子步骤
    def _predict_behavior(self, feat: np.ndarray) -> int:
        """
        行为预测。

        backend 的 BehaviorClassifier 需要训练好的权重（weights/behavior.npz），
        消融实验里没有权重时用它给出的兜底逻辑不可比。
        所以这里用**同一份特征 + 一个自洽的最近原型分类器**做对照：
          - 无标注时：无法训练，只能跳过行为类消融（报告里注明）。
          - 有标注时：用「训练集特征原型 + 最近邻」当分类器，
            这样基线与变体用的是同一个分类器，差异只来自特征。
        """
        if self._prototypes is None or not self._prototypes:
            return 0
        best_id, best_d = 0, float('inf')
        for cls_id, protos in self._prototypes.items():
            for proto in protos:
                d = float(np.sum((feat - proto) ** 2))
                if d < best_d:
                    best_d = d
                    best_id = cls_id
        return best_id

    def _detect(self, det: DispersionDetector, variant: Variant,
                track_id: str, att_score: float, gaze: Optional[float],
                dt: float) -> Optional[dict]:
        """
        注意力分散判定。

        ★ 双路消融在这里实现：DispersionDetector.detect 内部是「取或」，
          变体只用一路时，就把它那一路判为 False —— 等价于关掉另一路，
          且不改 backend 一行代码。
        """
        if variant.dual_mode == 'gaze':
            # 只用视线偏移：把专注度传 None（等价于「本帧未评估」，
            # 第二路不成立），但 DispersionDetector 的低分路需要
            # attention_score 非 None 才会计时，所以这里改用自己的小逻辑。
            return self._detect_single(det, track_id, att_score, gaze, dt,
                                       use_gaze=True, use_low=False)
        if variant.dual_mode == 'low':
            return self._detect_single(det, track_id, att_score, gaze, dt,
                                       use_gaze=False, use_low=True)
        return self._detect_both(det, track_id, att_score, gaze, dt)

    def _detect_both(self, det: DispersionDetector, track_id: str,
                     att_score: float, gaze: Optional[float],
                     dt: float) -> Optional[dict]:
        """基线：完全走 backend 的 DispersionDetector（双路取或）"""
        ev = det.detect(track_id, track_id, att_score, gaze, dt)
        if ev is None:
            return None
        return {
            'track_id': track_id,
            'ts': float(ev.evidence.get('_ts', 0.0)),
            'source': ev.source,
            'label': ev.label,
            'value': ev.value,
            'duration_s': round(float(ev.duration_s), 3),
        }

    def _detect_single(self, det: DispersionDetector, track_id: str,
                       att_score: float, gaze: Optional[float], dt: float,
                       use_gaze: bool, use_low: bool) -> Optional[dict]:
        """
        单路判定。

        复用 backend 的 DispersionDetector 与 StateHub（状态机、限幅、
        超时清零都是同一套），只是把不用的那一路的输入屏蔽掉：
          - 只用视线：把 gaze 传进去，专注度分传 1.0（恒高于门限，
            低专注度路永远不会命中）。
          - 只用低专注度：把 gaze 传 None（视线路不成立），
            专注度分正常传。
        ★ 注意：只看视线时，低专注度路要求连续 gaze_seconds >= 1.0 秒
          才报事件，这是 backend 里的降噪逻辑，基线与变体保持一致。
        """
        if use_low and not use_gaze:
            ev = det.detect(track_id, track_id, att_score, None, dt)
        else:
            ev = det.detect(track_id, track_id, 1.0, gaze, dt)
        if ev is None:
            return None
        return {
            'track_id': track_id,
            'ts': float(ev.evidence.get('_ts', 0.0)),
            'source': ev.source,
            'label': ev.label,
            'value': ev.value,
            'duration_s': round(float(ev.duration_s), 3),
        }

    # ------------------------------------------------------------ 原型分类器
    #: 分类原型：{类别号 -> [特征向量, ...]}
    _prototypes: Optional[Dict[int, List[np.ndarray]]] = None
    #: 用于训练原型的视频集合（评测时排除，避免「自己训自己评」的泄漏）
    _train_videos: Optional[set] = None

    def fit_behavior_prototypes(self, samples: Sequence[FrameSample],
                                variant: Variant) -> int:
        """
        用有行为标注的帧训练「最近原型分类器」。

        ★ 为什么不用 backend 的 BehaviorClassifier：
          它需要 weights/behavior.npz（sklearn 训练导出）。
          消融要比较的是**特征构造方式**，不是分类器强弱，
          所以这里自己训一个同口径的分类器，保证基线/变体同一把尺子。
        ★ 这个分类器是在**基线特征**上训练的，然后**同一个分类器**
          去评基线和变体 —— 否则变体等于换了分类器，不构成消融。

        ★★ 训练集与评测集必须分开（按视频切分）：
          同一批帧既当训练样本又当评测样本，top1 会虚高到 1.0，
          那样「归一化有没有用」根本看不出来 —— 泄漏会掩盖掉差异。
          所以按视频名切：一部分视频只用于训练原型，
          另一部分只用于评测（eval_behavior 会跳过训练视频）。
        """
        protos: Dict[int, List[np.ndarray]] = {}
        videos = sorted({s.video for s in samples})
        # 视频数 >= 2 时按名字排序，前一半训练、后一半评测；
        # 只有 1 个视频时无法切分，退化为「同集评测」并在报告里注明。
        if len(videos) >= 2:
            half = max(1, len(videos) // 2)
            train_videos = set(videos[:half])
        else:
            train_videos = set(videos)
        self._train_videos = train_videos

        n = 0
        for smp in samples:
            if smp.gt_behavior is None:
                continue
            if smp.video not in train_videos:
                continue
            for kp in smp.kps:
                feat = self._behavior_feature(kp, variant)
                protos.setdefault(smp.gt_behavior, []).append(feat)
                n += 1
        self._prototypes = protos if protos else None
        return n

    @property
    def train_videos(self) -> set:
        """用于训练原型的视频集合（评测时跳过）"""
        return self._train_videos or set()

    def clear_prototypes(self) -> None:
        self._prototypes = None
        self._train_videos = None


# ---------------------------------------------------------------- 评测


def eval_attention(samples: Sequence[FrameSample], res: Dict[str, Any],
                   labeled_only: bool = True) -> Dict[str, Any]:
    """
    专注度评测。★ 口径完全走 backend/huicha/eval/metrics.py。
    cohens_kappa 的类别数固定为 4（level 是 0优/1良/2中/3差）。
    """
    gt_scores: List[float] = []
    gt_levels: List[int] = []
    pred_scores: List[float] = []
    pred_levels: List[int] = []
    for smp, ps, pl in zip(samples, res['pred_scores'], res['pred_levels']):
        if labeled_only and (smp.gt_level is None or smp.gt_score is None):
            continue
        if smp.gt_score is None or smp.gt_level is None:
            continue
        gt_scores.append(float(smp.gt_score))
        gt_levels.append(int(smp.gt_level))
        pred_scores.append(float(ps))
        pred_levels.append(int(pl))
    if not gt_scores:
        return {'n': 0, 'pearson': None, 'spearman': None, 'kappa': None}
    summ = M.summarize_attention(pred_scores, gt_scores, pred_levels,
                                 gt_levels, n_levels=4)
    return {
        'n': int(summ['n']),
        'pearson': round(float(summ['pearson']), 4),
        'spearman': round(float(summ['spearman']), 4),
        # ★ cohens_kappa 默认类别数是 max+1，这里必须显式给 4，
        #   否则当预测里没出现「差」时类别数会变成 3，κ 口径就漂了。
        'kappa': round(float(M.cohens_kappa(gt_levels, pred_levels,
                                            n_classes=4)), 4),
    }


def eval_behavior(samples: Sequence[FrameSample], res: Dict[str, Any],
                  skip_videos: Optional[set] = None) -> Dict[str, Any]:
    """
    行为评测。★ 口径走 summarize_behavior（top1 / 关键类召回 / 混淆矩阵）。

    :param skip_videos: 要跳过的视频（用于训练原型的视频），
                        避免「自己训自己评」导致 top1 虚高。
    """
    y_true: List[int] = []
    y_pred: List[int] = []
    for smp, pb in zip(samples, res['pred_behaviors']):
        if smp.gt_behavior is None:
            continue
        if skip_videos and smp.video in skip_videos:
            continue
        y_true.append(int(smp.gt_behavior))
        y_pred.append(int(pb))
    if not y_true:
        return {'n': 0, 'top1': None, 'key_class_recall': None,
                'per_class': {}, 'confusion': []}
    summ = M.summarize_behavior(y_true, y_pred, BEHAVIORS)
    return {
        'n': len(y_true),
        'top1': round(float(summ['top1']), 4),
        'key_class_recall': round(float(summ['key_class_recall']), 4),
        'per_class': {k: {kk: round(float(vv), 4)
                          for kk, vv in v.items() if kk != 'support'}
                      | {'support': int(v['support'])}
                      for k, v in summ['per_class'].items()},
        'confusion': summ['confusion'],
    }


#: 真值事件的判定口径：标注等级为「差(3)」**或** 连续分低于此值。
#:
#: ★ 为什么不是「只看等级=3」：
#:   backend 的打分里表情分有下限（惊讶档 0.67），总分的理论下界是
#:   0.5×0.67 + 0.5×0.05 ≈ 0.36 —— 「差(≤0.28)」这一档在数学上几乎
#:   不可能达到。只认等级 3 会让真值事件恒为空，事件类指标全部退化成 0，
#:   消融项之间就没有可比性。
#:   所以这里用「等级=3 或 连续分 < 0.45（不良档下界）」，
#:   语义上就是「标注员判定为明显走神」。
GT_EVENT_LEVEL = 3
GT_EVENT_SCORE = 0.45


def eval_events(samples: Sequence[FrameSample], res: Dict[str, Any],
                fps: float = DEFAULT_FPS) -> Dict[str, Any]:
    """
    事件评测。★ 口径走 event_prf / false_alarm_rate。

    真值事件：标注判定为明显走神的帧（等级=差，或连续分低于
    GT_EVENT_SCORE）合并成的连续区段，每个区段算一个事件。

    ★ 时间基准：每个视频独立从 0 开始计秒（与 run() 里 ts 的口径一致），
      否则跨视频的事件会因帧号起点不同而无法配对。
    """
    gt_events: List[dict] = []
    by_video: Dict[str, List[int]] = {}
    for smp in samples:
        is_bad = (smp.gt_level == GT_EVENT_LEVEL)
        if not is_bad and smp.gt_score is not None:
            is_bad = float(smp.gt_score) < GT_EVENT_SCORE
        if is_bad:
            by_video.setdefault(smp.video, []).append(smp.frame_idx)
    # 每个视频的起始帧号（相对秒的基准）
    video_base: Dict[str, int] = {}
    for smp in samples:
        video_base.setdefault(smp.video, smp.frame_idx)
    for video, idxs in by_video.items():
        idxs = sorted(idxs)
        base = video_base.get(video, idxs[0])
        run_start = idxs[0]
        prev = idxs[0]
        for cur in idxs[1:] + [None]:  # type: ignore[list-item]
            if cur is None or cur != prev + 1:
                gt_events.append({
                    'track_id': f'{video}-P00',
                    'ts': (run_start - base) / fps,
                    'video': video,
                    'start': run_start, 'end': prev,
                })
                if cur is None:
                    break
                run_start = cur
            prev = cur  # type: ignore[assignment]

    # 预测事件的 ts 在触发时（run() 内）已记录，这里只做字段整理
    pred_events = _attach_event_ts(res['events'], samples, fps)

    if not gt_events:
        prf = {'precision': 0.0, 'recall': 0.0, 'f1': 0.0,
               'tp': 0, 'fp': len(pred_events), 'fn': 0}
    else:
        prf = M.event_prf(pred_events, gt_events, window_s=3.0)

    # 误报率：人·分钟口径
    people = max(1, int(round(np.mean(
        [len(s.kps) for s in samples]))) if samples else 1)
    duration_s = (len(samples) / fps) if samples else 0.0
    far = M.false_alarm_rate(pred_events, people, duration_s) \
        if duration_s > 0 else None

    return {
        'n_gt_events': len(gt_events),
        'n_pred_events': len(pred_events),
        'precision': round(float(prf['precision']), 4),
        'recall': round(float(prf['recall']), 4),
        'f1': round(float(prf['f1']), 4),
        'tp': int(prf['tp']), 'fp': int(prf['fp']), 'fn': int(prf['fn']),
        'false_alarm_rate': (None if far is None else round(float(far), 4)),
        'people': people,
        'duration_s': round(duration_s, 2),
    }


def _attach_event_ts(events: List[dict], samples: Sequence[FrameSample],
                     fps: float) -> List[dict]:
    """
    规范预测事件的时间戳。

    ★ 事件在触发时（run() 内）已经记下了 video / frame_idx / ts，
      这里只做一件事：把 ts 换算成「该视频内的相对秒」，
      并去掉内部字段，得到 event_prf 能直接吃的 dict。
      （之前按「事件序号 → 帧号」反推，track 丢帧时会整段错位。）
    """
    out: List[dict] = []
    for ev in events:
        e = dict(ev)
        e.pop('_ts', None)
        out.append(e)
    return out


# ---------------------------------------------------------------- 消融编排


def build_variants(item_key: str) -> List[Variant]:
    """按消融项生成「基线 + 变体」列表。★ 每个变体都真的改了对应逻辑。"""
    base = Variant(key='baseline', name='基线', desc='', expect='')
    out: List[Variant] = []

    if item_key == 'fuzzy':
        for name, desc, expect in ABLATION_ITEMS[0]['variants']:
            ops = None
            if name.startswith('固定'):
                for en in OPERATORS:
                    if en in name.replace(' ', '').lower():
                        ops = [en]
                        break
                if ops is None:
                    ops = ['min_max']
            out.append(Variant(key=name, name=name, desc=desc, expect=expect,
                               fuzzy_operators=ops))
        return out

    if item_key == 'dual':
        for name, desc, expect in ABLATION_ITEMS[1]['variants']:
            mode = 'both'
            if '仅视线' in name:
                mode = 'gaze'
            elif '仅持续低专注度' in name:
                mode = 'low'
            out.append(Variant(key=name, name=name, desc=desc, expect=expect,
                               dual_mode=mode))
        return out

    if item_key == 'bbox':
        for name, desc, expect in ABLATION_ITEMS[2]['variants']:
            out.append(Variant(key=name, name=name, desc=desc, expect=expect,
                               normalize_bbox=not name.startswith('不归一化')))
        return out

    if item_key == 'smooth':
        for name, desc, expect in ABLATION_ITEMS[3]['variants']:
            alpha = None
            if 'alpha=1' in name or '不平滑' in name:
                alpha = 1.0
            out.append(Variant(key=name, name=name, desc=desc, expect=expect,
                               smooth_alpha=alpha))
        return out

    if item_key == 'perspective':
        for name, desc, expect in ABLATION_ITEMS[4]['variants']:
            out.append(Variant(key=name, name=name, desc=desc, expect=expect,
                               use_perspective=not name.startswith('不修正')))
        return out

    out.append(base)
    return out


def run_item(item: dict, runner: VariantRunner,
             samples: Sequence[FrameSample]) -> Dict[str, Any]:
    """跑一个消融项的全部变体，收集指标。"""
    variants = build_variants(item['key'])
    results: List[Dict[str, Any]] = []

    # 行为分类器原型：**用基线特征**训练一次，所有变体共用。
    # ★ 否则每个变体各训各的原型，等于同时换了分类器，不构成消融。
    base_variant = variants[0]
    runner.fit_behavior_prototypes(samples, base_variant)

    for v in variants:
        res = runner.run(v, samples)
        att = eval_attention(samples, res)
        beh = eval_behavior(samples, res, skip_videos=runner.train_videos)
        evt = eval_events(samples, res, fps=runner.fps)
        results.append({
            'variant': v.to_json(),
            'attention': att,
            'behavior': beh,
            'event': evt,
            'operator_counts': res['operator_counts'],
        })
    runner.clear_prototypes()
    return {
        'key': item['key'],
        'name': item['name'],
        'question': item['question'],
        'results': results,
    }


# ---------------------------------------------------------------- 结论文字


def _fmt(v: Optional[float], digits: int = 3) -> str:
    if v is None:
        return 'n/a'
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 'n/a'
    if math.isnan(f):
        return 'n/a'
    return f'{f:.{digits}f}'


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return round(float(a) - float(b), 4)


def make_conclusion(item: Dict[str, Any]) -> str:
    """根据实测数字生成该项的中文结论。"""
    res = item['results']
    if not res:
        return '（没有可用的变体结果）'
    base = res[0]
    parts: List[str] = []
    n_att = base['attention']['n']
    parts.append(f'本项用 {n_att} 个带标注样本（专注度）、'
                 f'{base["behavior"]["n"]} 个带行为标注样本、'
                 f'{base["event"]["n_gt_events"]} 个真值事件。')

    # 逐变体看关键指标的变化
    changed: List[str] = []
    for r in res[1:]:
        d_k = _delta(r['attention']['kappa'], base['attention']['kappa'])
        d_p = _delta(r['attention']['pearson'], base['attention']['pearson'])
        d_f1 = _delta(r['event']['f1'], base['event']['f1'])
        d_far = _delta(r['event']['false_alarm_rate'],
                       base['event']['false_alarm_rate'])
        d_top1 = _delta(r['behavior']['top1'], base['behavior']['top1'])
        bits = []
        if d_k is not None:
            bits.append(f'κ {d_k:+.3f}')
        if d_p is not None:
            bits.append(f'pearson {d_p:+.3f}')
        if d_top1 is not None:
            bits.append(f'top1 {d_top1:+.3f}')
        if d_f1 is not None:
            bits.append(f'事件F1 {d_f1:+.3f}')
        if d_far is not None:
            bits.append(f'误报率 {d_far:+.3f}')
        changed.append(f'「{r["variant"]["name"]}」：' + ('、'.join(bits) if bits else '无可比指标'))

    if any('+' in c and not c.endswith('+0.000') for c in changed):
        parts.append('实测到指标差异：' + '；'.join(changed))
    elif changed:
        parts.append('实测各变体与基线**指标完全一致**（差异为 0）：' + '；'.join(changed))
    else:
        parts.append('没有可比指标（缺少标注）。')

    # 针对 fuzzy 项做根因诊断
    if item['key'] == 'fuzzy':
        diag = _fuzzy_diagnosis(item)
        if diag:
            parts.append(diag)
    return ' '.join(parts)


def _fuzzy_diagnosis(item: Dict[str, Any]) -> str:
    """
    模糊算子消融的根因诊断。

    ★ 为什么算子可能给出完全一样的结果：
      FuzzyEvaluator._weight_vector 用的是 **one-hot 权重**
      （表情编号 → 单元素为 1）。对 one-hot 权重 w：
        min_max / min_add 的 min(w_i, r_i) 只保留第 i 行 → 等于 r 的第 i 行
        mul_max / mul_add 的 w_i * r_i     只保留第 i 行 → 等于 r 的第 i 行
      四者结果完全一致 → 归一化后也一致 → 方差相同 → 择优退化为任意选取。
      所以「按方差择优」在当前实现下不会改变任何数字。
      本诊断把这层关系显式写出来，避免读者误以为实验没跑。
    """
    counts = item['results'][0]['operator_counts']
    if not counts:
        return ''
    try:
        membership = np.asarray(cfg_get(
            'attention', 'membership',
            [[0.7, 0.3, 0.1, 0.0], [0.1, 0.1, 0.3, 0.5],
             [0.8, 0.1, 0.1, 0.0], [0.1, 0.1, 0.4, 0.4]]),
            dtype=np.float64)
    except Exception:
        membership = None

    lines = ['★ 根因：backend 的 FuzzyEvaluator 用 one-hot 权重向量'
             '（表情编号 → 单元素为 1），对 one-hot 权重，min_max/min_add 的 '
             'min(w_i,r_i) 与 mul_max/mul_add 的 w_i·r_i 都只保留权重对应的那一行，'
             '四个算子结果逐元素相同 → 归一化后方差也相同 → '
             '「按方差择优」退化为任意选取。']
    if membership is not None:
        probe = []
        for e in range(4):
            w = np.zeros(4, dtype=np.float64)
            w[e] = 1.0
            vals = {}
            for en, op in OPERATORS.items():
                raw = np.asarray(op(w, membership), dtype=np.float64)
                s = raw / max(1e-12, raw.sum())
                vals[en] = (round(float(np.dot(s, [1.0, 0.9, 0.8, 0.6])), 6),
                            round(float(np.var(s)), 6))
            same = len({v for v in vals.values()}) == 1
            probe.append(f'表情{e}: ' + ('四算子完全相同' if same else '四算子有差异'))
        lines.append('逐表情核对（分数 / 方差）：' + '；'.join(probe) + '。')
    lines.append('实际选中的算子计数：' +
                 '、'.join(f'{k}={v}' for k, v in sorted(counts.items())) + '。')
    lines.append('结论：该设计在本实现下**不产生数值差异**。'
                 '若要让它真正起作用，需要把表情判定的连续置信度'
                 '（而非 one-hot）作为权重向量传入 FuzzyEvaluator。')
    return ' '.join(lines)


# ---------------------------------------------------------------- 输出


def print_item_table(item: Dict[str, Any]) -> None:
    """终端表格：变体 / κ / pearson / top1 / 关键类召回 / 事件F1 / 误报率"""
    print('-' * 96)
    print(f'【{item["name"]}】{item["question"]}')
    print('-' * 96)
    print(f'{"变体":<30}{"κ":>9}{"pearson":>10}{"top1":>9}'
          f'{"关键类召回":>11}{"事件F1":>9}{"误报率":>9}')
    for r in item['results']:
        a = r['attention']
        b = r['behavior']
        e = r['event']
        print(f'{r["variant"]["name"]:<30}'
              f'{_fmt(a["kappa"]):>9}'
              f'{_fmt(a["pearson"]):>10}'
              f'{_fmt(b["top1"]):>9}'
              f'{_fmt(b["key_class_recall"]):>11}'
              f'{_fmt(e["f1"]):>9}'
              f'{_fmt(e["false_alarm_rate"]):>9}')
    print()


def build_markdown(report: Dict[str, Any]) -> str:
    """生成 Markdown 报告"""
    lines: List[str] = []
    lines.append('# 慧察课堂 —— 消融实验报告')
    lines.append('')
    lines.append(f'- 生成时间：{report["generated_at"]}')
    lines.append(f'- 样本总数：**{report["n_samples"]}** 帧'
                 f'（带专注度标注 {report["n_attention_labeled"]} 帧，'
                 f'带行为标注 {report["n_behavior_labeled"]} 帧）')
    lines.append(f'- 指标口径：全部来自 `backend/huicha/eval/metrics.py`'
                 f'（`summarize_attention` / `cohens_kappa(n_classes=4)` / '
                 f'`summarize_behavior` / `event_prf` / `false_alarm_rate`）')
    lines.append('')

    if report.get('skipped'):
        lines.append('## 跳过的消融项')
        lines.append('')
        lines.append('| 消融项 | 原因 |')
        lines.append('| --- | --- |')
        for sk in report['skipped']:
            lines.append(f'| {sk["name"]} | {sk["reason"]} |')
        lines.append('')

    for item in report['items']:
        lines.append(f'## {item["name"]}')
        lines.append('')
        lines.append(f'**问题**：{item["question"]}')
        lines.append('')
        lines.append('| 变体 | 改了什么 | 期望影响 | κ | pearson | spearman | '
                     'top1 | 关键类召回 | 事件P | 事件R | 事件F1 | 误报率 |')
        lines.append('| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | '
                     '---: | ---: | ---: | ---: |')
        for r in item['results']:
            v = r['variant']
            a = r['attention']
            b = r['behavior']
            e = r['event']
            lines.append(
                f'| {v["name"]} | {v["desc"]} | {v["expect"]} | '
                f'{_fmt(a["kappa"])} | {_fmt(a["pearson"])} | '
                f'{_fmt(a["spearman"])} | {_fmt(b["top1"])} | '
                f'{_fmt(b["key_class_recall"])} | {_fmt(e["precision"])} | '
                f'{_fmt(e["recall"])} | {_fmt(e["f1"])} | '
                f'{_fmt(e["false_alarm_rate"])} |')
        lines.append('')
        lines.append('**结论**：' + item.get('conclusion', ''))
        lines.append('')

    lines.append('## 附：各变体实际生效的参数')
    lines.append('')
    lines.append('```json')
    lines.append(json.dumps(report.get('variant_params', {}),
                             ensure_ascii=False, indent=2))
    lines.append('```')
    lines.append('')
    return '\n'.join(lines)


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='慧察课堂消融实验：量化模糊算子择优、双路判定、bbox 归一化、'
                    '状态机平滑、透视修正五个设计的收益',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''消融项说明：
  fuzzy        模糊算子择优：四算子并行按方差选 vs 固定单一算子
  dual         双路独立判定：视线偏移 OR 持续低专注度 vs 只用其一
  bbox         bbox 归一化 vs 原始像素坐标
  smooth       状态机指数平滑 vs alpha=1 瞬时值
  perspective  透视修正 gaze_yaw vs 直接用 PnP 的 yaw

示例：
  python ablation.py
  python ablation.py --items fuzzy,dual --max-samples 20
''')
    p.add_argument('--attention-labels', default='data/labels/attention',
                   help='专注度标注目录（{视频名}.csv，表头 frame_idx,score,level）'
                        '；默认 data/labels/attention')
    p.add_argument('--keypoints', default='data/labels/keypoints',
                   help='关键点目录（{视频名}/frame_%%06d.npy，形状 [136,3]）；'
                        '默认 data/labels/keypoints')
    p.add_argument('--behavior-labels', default='data/labels/behavior',
                   help='行为标注目录（{视频名}/frame_%%06d.txt，YOLO 格式）；'
                        '默认 data/labels/behavior')
    p.add_argument('--out', default='reports/ablation.json',
                   help='JSON 报告输出路径；默认 reports/ablation.json')
    p.add_argument('--markdown', default='reports/ablation.md',
                   help='Markdown 报告输出路径；默认 reports/ablation.md')
    p.add_argument('--items', default='all',
                   help='要跑的消融项，逗号分隔（fuzzy,dual,bbox,smooth,perspective）；'
                        '默认 all（全部）')
    p.add_argument('--max-samples', type=int, default=0,
                   help='最多用多少个样本（0 = 不限）；默认 0')
    p.add_argument('--fps', type=float, default=DEFAULT_FPS,
                   help='关键点对应的帧率（用于把帧号换算成秒）；默认 15')
    p.add_argument('--project-root', default=str(_PROJECT_ROOT),
                   help='项目根目录（用于解析相对路径）；默认脚本所在项目的根')
    return p


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.project_root).expanduser().resolve()

    def _resolve(s: str) -> Path:
        """相对路径按项目根解析，绝对路径直接用"""
        p = Path(s).expanduser()
        return p if p.is_absolute() else (root / p)

    att_dir = _resolve(args.attention_labels)
    kp_dir = _resolve(args.keypoints)
    beh_dir = _resolve(args.behavior_labels)
    out_json = _resolve(args.out)
    out_md = _resolve(args.markdown)

    print('=' * 96)
    print('慧察课堂 —— 消融实验 (ablation)')
    print('=' * 96)
    print(f'专注度标注：{att_dir}')
    print(f'关键点    ：{kp_dir}')
    print(f'行为标注  ：{beh_dir}')

    # ---- 加载数据 ----
    att_labels = load_attention_labels(att_dir)
    beh_labels = load_behavior_labels(beh_dir)
    kp_root = load_keypoints(kp_dir)
    print(f'\n[1/4] 读取数据：专注度标注 {len(att_labels)} 条、'
          f'行为标注 {len(beh_labels)} 条、关键点 {len(kp_root)} 帧')

    if not kp_root:
        print(f'  [跳过] 关键点目录里没有可用的 frame_*.npy：{kp_dir}')
        print('  没有关键点就无法算任何预测，全部消融项都会被跳过。')
        report = _empty_report(root, args, att_dir, kp_dir, beh_dir)
        _write_reports(report, out_json, out_md)
        print(f'\n已写出：{out_json}\n已写出：{out_md}')
        return

    samples = build_samples(kp_root, att_labels, beh_labels, args.max_samples)
    n_att_labeled = sum(1 for s in samples
                         if s.gt_level is not None and s.gt_score is not None)
    n_beh_labeled = sum(1 for s in samples if s.gt_behavior is not None)
    print(f'      组装样本 {len(samples)} 帧'
          f'（带专注度标注 {n_att_labeled} 帧，带行为标注 {n_beh_labeled} 帧）')

    if not n_att_labeled:
        print('  [提示] 没有任何专注度标注 —— 专注度相关的指标将全部为空，'
              '相关消融项会被标注为「无标注数据」。')

    # ---- 选消融项 ----
    want = args.items.strip().lower()
    if want in ('', 'all', '全部'):
        items = ABLATION_ITEMS
    else:
        keys = {k.strip() for k in want.replace('，', ',').split(',') if k.strip()}
        items = [it for it in ABLATION_ITEMS if it['key'] in keys]
        if not items:
            print(f'[错误] --items 里没有认识的消融项：{args.items}；'
                  f'可选：{", ".join(it["key"] for it in ABLATION_ITEMS)}')
            sys.exit(1)

    runner = VariantRunner(fps=args.fps)

    # ---- 跑消融 ----
    print(f'\n[2/4] 开始消融（{len(items)} 项）')
    report_items: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    variant_params: Dict[str, Any] = {}

    for item in items:
        # 数据可用性检查：没有标注的项标为跳过，但不影响其它项
        if item['key'] in ('fuzzy', 'dual', 'smooth', 'perspective'):
            if n_att_labeled == 0:
                skipped.append({'name': item['name'],
                                'reason': '无专注度标注数据'})
                print(f'  [跳过] {item["name"]}：无专注度标注数据')
                continue
        if item['key'] == 'bbox':
            if n_beh_labeled == 0:
                skipped.append({'name': item['name'],
                                'reason': '无行为标注数据'})
                print(f'  [跳过] {item["name"]}：无行为标注数据')
                continue

        print(f'  → {item["name"]} ...')
        res = run_item(item, runner, samples)
        res['conclusion'] = make_conclusion(res)
        report_items.append(res)
        for r in res['results']:
            variant_params[r['variant']['name']] = r['variant']['params']
        print_item_table(res)
        print(f'    结论：{res["conclusion"]}\n')

    # ---- 组装报告 ----
    report = {
        'generated_at': _now(),
        'project_root': str(root),
        'inputs': {
            'attention_labels': str(att_dir),
            'keypoints': str(kp_dir),
            'behavior_labels': str(beh_dir),
        },
        'n_samples': len(samples),
        'n_attention_labeled': n_att_labeled,
        'n_behavior_labeled': n_beh_labeled,
        'fps': args.fps,
        'metric_source': 'backend/huicha/eval/metrics.py',
        'items': report_items,
        'skipped': skipped,
        'variant_params': variant_params,
    }
    _write_reports(report, out_json, out_md)

    print(f'[3/4] 报告已写出：{out_json}')
    print(f'      报告已写出：{out_md}')
    print('[4/4] 完成。')
    if skipped:
        print('  跳过的消融项：')
        for sk in skipped:
            print(f'    - {sk["name"]}：{sk["reason"]}')


def _now() -> str:
    import datetime
    return datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def _empty_report(root: Path, args: argparse.Namespace, att_dir: Path,
                  kp_dir: Path, beh_dir: Path) -> Dict[str, Any]:
    """关键点都没有时的空报告（仍要产出文件，说明为什么空）"""
    return {
        'generated_at': _now(),
        'project_root': str(root),
        'inputs': {
            'attention_labels': str(att_dir),
            'keypoints': str(kp_dir),
            'behavior_labels': str(beh_dir),
        },
        'n_samples': 0,
        'n_attention_labeled': 0,
        'n_behavior_labeled': 0,
        'fps': args.fps,
        'metric_source': 'backend/huicha/eval/metrics.py',
        'items': [],
        'skipped': [{'name': it['name'], 'reason': '无关键点数据，无法预测'}
                    for it in ABLATION_ITEMS],
        'variant_params': {},
    }


def _write_reports(report: Dict[str, Any], out_json: Path,
                   out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                        encoding='utf-8')
    out_md.write_text(build_markdown(report), encoding='utf-8')


if __name__ == '__main__':
    main()
