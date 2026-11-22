# -*- coding: utf-8 -*-
"""
造消融实验的自测假数据（临时脚本，验完可删）。

产出：
  data/_selftest/ablation/labels/attention/{视频名}.csv
  data/_selftest/ablation/labels/keypoints/{视频名}/frame_%06d.npy
  data/_selftest/ablation/labels/behavior/{视频名}/frame_%06d.txt

★ 关键点用 backend 的 MockKeypointBackend 取真实的 136 点仿真骨架，
  这样 PnP 能解出自洽的姿态角，消融实验跑出来的数字才有意义
  （而不是拿随机数糊弄）。
★ 专注度标注按「人 perceived 的专注度」来造：
  真实标注员看的就是俯仰角（低头）、视线（转头）这些几何量，
  所以这里用 pitch 与 gaze 合成一个真值再叠标注噪声。
  ★ 如果标注跟模型的几何量完全无关（纯随机），
    各变体的 κ/pearson 会全部贴近 0，消融就跑不出任何差异。
★ 关键点里刻意制造「长时间连续走神」的片段：
  状态机的指数平滑 + gaze_seconds >= 1.0 秒门槛需要连续命中才能出事件，
  没有连续段就永远不出事件，事件类消融项会全是 0。
"""
from __future__ import annotations

import csv
import math
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'D:\huicha-project')
sys.path.insert(0, str(ROOT / 'backend'))

from huicha.assessment.expression import (classify_expression,  # noqa: E402
                                          extract_geom)
from huicha.assessment.fuzzy import FuzzyEvaluator        # noqa: E402
from huicha.common.config import get as cfg_get            # noqa: E402
from huicha.common.geometry import (piecewise_linear,      # noqa: E402
                                    solve_head_pose)
from huicha.common.types import KP_FACE                    # noqa: E402
from huicha.perception.keypoint import MockKeypointBackend  # noqa: E402

#: 与 backend 配置同源（唯一真源）
_MEMBERSHIP = np.asarray(cfg_get('attention', 'membership'), dtype=np.float64)
_FUZZY = FuzzyEvaluator(_MEMBERSHIP, list(cfg_get(
    'attention', 'fuzzy_operators', ['min_max', 'min_add', 'mul_max', 'mul_add'])))
ANGLE_POINTS = [(float(a), float(b)) for a, b in cfg_get('attention', 'angle_points')]

OUT = ROOT / 'data' / '_selftest' / 'ablation'
ATT_DIR = OUT / 'labels' / 'attention'
KP_DIR = OUT / 'labels' / 'keypoints'
BEH_DIR = OUT / 'labels' / 'behavior'

random.seed(20261116)
np.random.seed(20261116)

#: 两个「视频」，帧数不同（≥2 个视频才能做行为分类器的训练/评测切分）
VIDEOS = {'vidA': 90, 'vidB': 60}

#: 15 类行为里挑几个当标注用
BEH_CLASSES = [0, 1, 13, 5, 11, 12]

#: 每人每个视频的「走神片段」安排：[起始帧, 持续帧数]
#: 用来制造连续的低专注度 / 视线偏移区间
DISTRACT_SPANS = [(20, 30), (55, 25)]


def _face_pose(kp: np.ndarray):
    """从 136 点里解出姿态（与 runner 用的是同一套 geometry 代码）"""
    face68 = kp[KP_FACE:KP_FACE + 68, :2]
    return solve_head_pose(face68, 1280, 720, 1.0)


#: 每个人在视频里的「行为剧本」：(起始帧, 持续帧数, 目标类别)
#: ★ 每个人被固定成一种行为一段时间（而不是每帧乱跳），
#:   这样姿态特征与标签是稳定对应的，分类器才学得到东西。
PERSON_SCRIPTS = [
    # 人物 0：正常 → 低头写字 → 正常 → 上课睡觉
    [(1, 30, 0), (31, 30, 1), (61, 20, 0), (81, 20, 13)],
    # 人物 1：正常 → 严重低头 → 正常
    [(1, 25, 0), (26, 30, 14), (56, 20, 0), (76, 20, 1)],
    # 人物 2：正常 → 右转头 → 正常 → 左转头
    [(1, 20, 0), (21, 25, 11), (46, 20, 0), (66, 25, 12)],
]

#: 目标类别 → (pitch, yaw, mouth_open) 目标姿态
#:   0 正常坐姿 / 1 低头写字 / 11 右转头 / 12 左转头 / 13 上课睡觉 / 14 严重低头
#:
#: ★ mouth_open 的取值很关键：
#:   0.0 → 嘴闭着 → 表情判为「自然」（expression.py：mouth_ratio < 0.04 且
#:         |head_slope| < 0.3）→ 隶属度行 [0.7,0.3,0.1,0.0]，得分 0.95。
#:   >0   → 嘴微张 → 表情判为「惊讶」→ 隶属度行 [0.1,0.1,0.4,0.4]，得分 0.67。
#:   若所有人的嘴都微张，表情分恒为 0.67，专注度分会被压缩到很窄的区间，
#:   各消融变体之间就看不出差别。所以让「正常坐姿」闭嘴、
#:   「上课睡觉」张嘴，把表情这一维也拉开。
POSE_TARGETS = {
    0:  (-6.0,   0.0, 0.00),
    1:  (-26.0,  4.0, 0.00),
    11: (-8.0,  42.0, 0.00),
    12: (-8.0, -42.0, 0.00),
    13: (-50.0,  0.0, 1.60),
    14: (-38.0,  0.0, 0.00),
}


def _target_behavior(person_idx: int, frame_no: int) -> int:
    """这个人在这一帧该做什么（按剧本查）"""
    for start, span, cid in PERSON_SCRIPTS[person_idx % len(PERSON_SCRIPTS)]:
        if start <= frame_no < start + span:
            return cid
    return 0


for vidx, (vid, n_frames) in enumerate(VIDEOS.items()):
    kp_dir = KP_DIR / vid
    kp_dir.mkdir(parents=True, exist_ok=True)
    beh_dir = BEH_DIR / vid
    beh_dir.mkdir(parents=True, exist_ok=True)

    backend = MockKeypointBackend(n_people=3, seed=1000 + vidx,
                                  frame_size=(720, 1280))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    rows = []
    for i in range(1, n_frames + 1):
        # ---- 先把每个人摆到该帧该有的姿态，再 infer ----
        #   ★ 顺序很重要：必须在 infer 之前改 _people，
        #     否则生成的骨架与标注对不上。
        for pi, p in enumerate(backend._people):
            cid = _target_behavior(pi, i)
            tp, ty, tm = POSE_TARGETS[cid]
            p['pitch'] = float(tp + random.gauss(0, 1.5))
            p['yaw'] = float(ty + random.gauss(0, 2.0))
            p['mouth_open'] = float(max(0.0, tm + random.gauss(0, 0.05)))

        # ---- 在「走神片段」里再压低头+转头，制造连续走神 ----
        #   （与行为剧本叠加，让专注度标签出现连续的低分段）
        #   ★ 以「低头」为主：低头是标注员看得最清楚的走神信号，
        #     而且不受透视修正干扰（gaze_yaw 会被 body_azimuth 抵消，
        #     画面边缘的人尤其明显）。
        #   ★ 转头幅度不宜过大：yaw 太大时 PnP 解算接近奇异，
        #     视线角反而不稳定。
        #   ★★ 必须在 infer **之前**改：infer() 会用 _people 里的
        #     pitch/yaw 生成骨架，改晚了这一帧就用不到新姿态。
        in_span = any(start <= i <= start + span
                      for start, span in DISTRACT_SPANS)
        if in_span:
            for p in backend._people:
                p['pitch'] = float(np.clip(p['pitch'] - 40.0, -55, 8))
                p['yaw'] = float(np.clip(p['yaw'] + 18.0, -55, 55))

        kp_batch = backend.infer(frame)          # [N, 136, 3]

        np.save(kp_dir / f'frame_{i:06d}.npy',
                kp_batch.astype(np.float32))

        # ---- 行为标注：按「这个人的实际姿态」定类 ----
        #  ★ 必须与几何量相关，否则任何分类器都只能靠猜，
        #    「bbox 归一化有没有用」就无从体现。
        #  ★ 用 PnP 从**生成出来的关键点**反解姿态来定类，
        #    而不是直接用 mock 的内部字段 —— 标注必须与
        #    分类器能看到的特征同源，否则学不到东西。
        lines = []
        for pi, kp in enumerate(kp_batch):
            pose = _face_pose(kp)
            if pose is None:
                continue
            pitch = float(pose['pitch'])
            yaw = float(pose['yaw'])
            # 嘴张开度：内唇上下缘的距离（与 expression.py 同一口径）
            face68 = kp[KP_FACE:KP_FACE + 68, :2]
            mouth = abs(float(face68[66][1] - face68[62][1]))
            if pitch < -42.0 and mouth > 3.0:
                cid = 13      # 上课睡觉：头低 + 嘴张
            elif pitch < -32.0:
                cid = 14      # 严重低头
            elif pitch < -20.0:
                cid = 1       # 低头写字
            elif yaw > 28.0:
                cid = 11      # 右转头
            elif yaw < -28.0:
                cid = 12      # 左转头
            else:
                cid = 0       # 正常坐姿
            p = backend._people[pi]
            cx = round(float(p['px']) / 1280.0, 6)
            cy = round(float(p['py']) / 720.0, 6)
            w = round(float(p['torso_px']) / 1280.0 * 2.0, 6)
            h = round(float(p['torso_px']) / 720.0 * 2.2, 6)
            lines.append(f'{cid} {cx} {cy} {w} {h}')
        (beh_dir / f'frame_{i:06d}.txt').write_text(
            ('\n'.join(lines) + '\n') if lines else '', encoding='utf-8')

        # ---- 专注度标注 ----
        #  ★ 标注员看到的就是「低头多少 / 表情像不像走神」，
        #    所以真值用**同一套几何量**合成，再叠标注噪声（主观性）。
        #  ★ 分数口径必须与模型输出**同一量纲**（都是 0~1 的专注度分），
        #    否则 pearson 会因为尺度/偏移不同而失去意义。
        #    这里直接复用 backend 的两个分项：
        #      角度分 = piecewise_linear(|pitch|)   （低头越深分越低）
        #      表情分 = 由几何表情判定的隶属度加权
        #    然后按 0.5/0.5 融合 —— 与 backend 的打分公式一致，
        #    但**先融合再加噪声**，保证噪声落在标签上而不是几何量上。
        per_person = []
        for kp in kp_batch:
            pose = _face_pose(kp)
            if pose is None:
                per_person.append(0.6)
                continue
            pitch = abs(float(pose['pitch']))
            face68 = kp[KP_FACE:KP_FACE + 68, :2]
            geom = extract_geom(face68)
            expr = classify_expression(geom) if geom is not None else 0
            expr_scores = np.asarray(_FUZZY.evaluate(expr)[0], dtype=np.float64)
            expr_s = float(np.dot(expr_scores, np.asarray([1.0, 0.9, 0.8, 0.6])))
            angle_s = float(np.clip(piecewise_linear(
                pitch, ANGLE_POINTS), 0.0, 1.0))
            per_person.append(0.5 * expr_s + 0.5 * angle_s)
        base = float(np.mean(per_person)) if per_person else 0.6
        # 标注噪声：真实标注员有主观性，标准差 0.05
        score = float(np.clip(base + random.gauss(0, 0.05), 0.05, 0.98))
        if score >= 0.72:
            level = 0
        elif score >= 0.45:
            level = 1
        elif score >= 0.28:
            level = 2
        else:
            level = 3
        rows.append((i, round(score, 4), level))

    ATT_DIR.mkdir(parents=True, exist_ok=True)
    with (ATT_DIR / f'{vid}.csv').open('w', encoding='utf-8-sig',
                                       newline='') as f:
        w = csv.writer(f)
        w.writerow(['frame_idx', 'score', 'level'])
        for r in rows:
            w.writerow(list(r))

    print(f'{vid}: {n_frames} frames written')

print('done:', OUT)
