# -*- coding: utf-8 -*-
"""
keypoint.py —— 关键点推理后端

两种实现，共用同一接口：
    MockKeypointBackend   —— 生成仿真关键点，无需任何权重，用于联调与压测
    MMPoseKeypointBackend —— 真实模型（RTMPose + Halpe-136），需先下权重

统一输出：[N, 136, 3]，每点为 (x, y, score)，索引见 common/types.py。
"""
from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from ..common.config import get as cfg_get
from ..common.geometry import bbox_from_kp, normalize_kp, visibility
from ..common.types import KP_FACE, KP_LHAND, KP_RHAND, KP_TOTAL


# ---------------------------------------------------------------- 通用后端
class KeypointBackend:
    """关键点推理后端接口"""

    name = 'base'

    def infer(self, frame: np.ndarray) -> np.ndarray:
        """
        :param frame: BGR 图像 [H, W, 3]
        :return:      [N, 136, 3]
        """
        raise NotImplementedError

    def warmup(self, n: int = 5) -> None:
        """预热，排除首次推理的初始化耗时"""
        for _ in range(n):
            try:
                self.infer(np.zeros((720, 1280, 3), dtype=np.uint8))
            except Exception:
                return

    @property
    def available(self) -> bool:
        return True


# ---------------------------------------------------------------- 仿真后端
#: dlib 68 点的 3D 标准坐标（**相机坐标系**：x 向右 / y 向下 / z 朝场景深处）
#:
#: ★ 与 common/geometry.py 的 _MODEL_POINTS_6 严格对齐 ——
#:   30 鼻尖       (  0.0,   0.0,   0.0)
#:    8 下巴       (  0.0,  73.3,  14.4)
#:   36 图像左眼外角 (-50.0, -37.8,  30.0)
#:   42 图像右眼外角 ( 50.0, -37.8,  30.0)
#:   48 左嘴角     (-33.3,  33.3,  27.8)
#:   54 右嘴角     ( 33.3,  33.3,  27.8)
#:
#: 为什么要 3D：只有把脸当成刚体做旋转 + 透视投影，
#:   solvePnP 才能反解出真实姿态角。
#: 历史实现直接用 2D 拼脸，人体比例还是错的（身高跨了 5000 像素），
#:   PnP 解出 ±165° 的俯仰角 —— 这种数据没法用来验证任何算法。
#:
#: ★ 唇部点序必须满足 assessment/expression.py 的假设：
#:   50/51/52 = 下唇缘（图像 y 大）、56/57/58 = 上唇缘（图像 y 小）、
#:   62 = 内唇上缘、66 = 内唇下缘。expression.py 已改成对点序不敏感，
#:   这里仍按这个约定摆放，两边互为验证。
_CANONICAL_FACE: List[Tuple[float, float, float]] = [
    # 0-16 下颌轮廓（8 = 下巴，是 PnP 锚点；0 = 图像左下颌，16 = 图像右下颌）
    (-62.0, 20.0, 25.0), (-58.0, 37.0, 22.0), (-50.0, 52.0, 19.5),
    (-38.0, 63.0, 17.5), (-24.0, 70.0, 15.8), (-12.0, 72.8, 14.9),
    (-5.0, 73.3, 14.5), (-2.0, 73.3, 14.4), (0.0, 73.3, 14.4),
    (2.0, 73.3, 14.4), (5.0, 73.3, 14.5), (12.0, 72.8, 14.9),
    (24.0, 70.0, 15.8), (38.0, 63.0, 17.5), (50.0, 52.0, 19.5),
    (58.0, 37.0, 22.0), (62.0, 20.0, 25.0),
    # 17-21 右眉（图像左侧）
    (-52.0, -55.0, 26.0), (-44.0, -57.5, 25.5), (-36.0, -58.5, 25.0),
    (-28.0, -57.5, 25.0), (-20.0, -55.0, 25.5),
    # 22-26 左眉（图像右侧）
    (20.0, -55.0, 25.5), (28.0, -57.5, 25.0), (36.0, -58.5, 25.0),
    (44.0, -57.5, 25.5), (52.0, -55.0, 26.0),
    # 27-30 鼻梁（30 = 鼻尖 = 锚点）
    (0.0, -42.0, 12.0), (0.0, -28.0, 6.0), (0.0, -14.0, 2.0), (0.0, 0.0, 0.0),
    # 31-35 鼻孔
    (-14.0, 7.0, 12.0), (-6.0, 9.0, 13.0), (-8.0, 17.0, 14.0),
    (8.0, 17.0, 14.0), (14.0, 7.0, 12.0),
    # 36-41 右眼（图像左侧，36 = 外角 = 锚点）
    (-50.0, -37.8, 30.0), (-45.0, -43.0, 28.0), (-36.0, -44.0, 28.0),
    (-32.0, -37.8, 28.0), (-36.0, -31.5, 28.0), (-45.0, -31.5, 28.0),
    # 42-47 左眼（图像右侧，42 = 外角 = 锚点）
    (50.0, -37.8, 30.0), (45.0, -43.0, 28.0), (36.0, -44.0, 28.0),
    (32.0, -37.8, 28.0), (36.0, -31.5, 28.0), (45.0, -31.5, 28.0),
    # 48-59 外唇（48 = 左嘴角 = 锚点，54 = 右嘴角 = 锚点）
    (-33.3, 33.3, 27.8), (-26.0, 37.0, 26.0), (-14.0, 39.5, 25.0),
    (0.0, 40.0, 25.0), (14.0, 39.5, 25.0), (26.0, 37.0, 26.0),
    (33.3, 33.3, 27.8), (26.0, 29.0, 26.0), (14.0, 27.0, 25.0),
    (0.0, 26.5, 25.0), (-14.0, 27.0, 25.0), (-26.0, 29.0, 26.0),
    # 60-67 内唇（62 = 上缘，66 = 下缘）
    #   ★ 闭合时上下缘只差 3.0 个模型单位 → mouth_ratio = 3.0/112 = 0.027，
    #     小于 attention.yaml 的 mouth_open 门限 0.04 → 判为「没张嘴」。
    #     差值再大就会被判成一直张着嘴，表情全变惊讶。
    (-24.0, 32.0, 28.0), (-13.0, 30.5, 28.0), (0.0, 30.0, 28.0),
    (13.0, 30.5, 28.0), (24.0, 32.0, 28.0), (13.0, 32.5, 28.0),
    (0.0, 33.0, 28.0), (-13.0, 32.5, 28.0),
]

#: PnP 锚点在 _CANONICAL_FACE 中的下标（必须与 geometry.py 的点表一致）
_FACE_ANCHORS = (30, 8, 36, 42, 48, 54)

#: 手部 21 点在「腕」坐标系下的局部偏移（世界单位，y 向下 / z 朝镜头为负）
#: 顺序：0 腕，1-4 拇指，5-8 食指，9-12 中指，13-16 无名指，17-20 小指
_HAND_TEMPLATE: List[Tuple[float, float, float]] = [
    (0.0, 0.0, 0.0),
    # 拇指
    (6.0, 2.0, -2.0), (10.0, 8.0, -2.0), (13.0, 14.0, -1.0), (15.0, 20.0, 0.0),
    # 食指
    (4.0, 16.0, -2.0), (4.0, 24.0, -2.0), (4.0, 31.0, -1.0), (4.0, 37.0, 0.0),
    # 中指
    (0.0, 17.0, -2.0), (0.0, 26.0, -2.0), (0.0, 34.0, -1.0), (0.0, 40.0, 0.0),
    # 无名指
    (-4.0, 16.0, -2.0), (-4.0, 24.0, -2.0), (-4.0, 31.0, -1.0), (-4.0, 37.0, 0.0),
    # 小指
    (-8.0, 14.0, -2.0), (-8.0, 21.0, -2.0), (-8.0, 27.0, -1.0), (-8.0, 32.0, 0.0),
]


class MockKeypointBackend(KeypointBackend):
    """
    仿真关键点生成器。

    ★ 用途：没有真实权重时，把整条管线（姿态 → 专注度 → 行为 → 判定 → 推送）
      完整跑通。生成的骨架**几何自洽**：人体比例正确、脸是刚体、
      经过针孔相机透视投影，因此 solvePnP 能反解出真实的俯仰/偏转角，
      专注度与行为判定拿到的都是有效量，而不是随机数。

    场景：三排座位，每排 4/4/3 人，坐姿为主，姿态随时间缓慢变化。
    """

    name = 'mock'

    #: 躯干长（世界单位）。所有人一样大，差别只来自景深。
    TORSO_WORLD = 100.0
    #: 一个模型单位折合多少世界单位（由「头高 ≈ 0.46 躯干」推出）
    MODEL_TO_WORLD = 0.317

    def __init__(self, n_people: int = 11, seed: int = 20261027,
                 frame_size: Tuple[int, int] = (720, 1280)):
        self.n_people = n_people
        self.rng = np.random.RandomState(seed)
        self.frame_size = frame_size
        self._t = 0.0
        self._people = self._build_people()

    # ------------------------------------------------------------ 造人
    def _latin_hypercube(self, n: int, dims: int, rng) -> List[List[float]]:
        """
        拉丁超立方采样：在每个维度上把 [0,1) 均分成 n 段，
        每人一段，段内再随机取点。

        ★ 为什么不用独立均匀随机：
          11 个人各自独立抽 6 个脸型参数，按生日问题必然有两三个靠得很近，
          人脸识别必然把她们合并成同一个人。
          拉丁超立方保证每个维度都均匀铺开，两两最小距离显著变大。
        """
        out = [[0.0] * dims for _ in range(n)]
        for d in range(dims):
            perm = rng.permutation(n)
            for i in range(n):
                u = rng.rand()
                out[i][d] = (perm[i] + u) / n
        return out

    def _build_people(self) -> List[dict]:
        # (人数, 投影躯干长 px, 臀部在画面中的高度比例, 横向张开系数)
        rows = [(4, 95, 0.32, 0.94), (4, 115, 0.51, 1.00), (3, 135, 0.71, 1.06)]
        # 脸型参数的取值范围（顺序：脸宽/脸高/眼大小/嘴宽/眉高/鼻大小）
        face_ranges = [(0.84, 1.18), (0.88, 1.14), (0.74, 1.30),
                       (0.80, 1.26), (-9.0, 9.0), (0.86, 1.16)]
        lhs = self._latin_hypercube(self.n_people, len(face_ranges), self.rng)

        people = []
        idx = 0
        for row_i, (count, torso_px, hip_ratio, x_spread) in enumerate(rows):
            for c in range(count):
                if idx >= self.n_people:
                    break
                h, w = self.frame_size
                # 画面横向：四列等距，近排更散
                col_ratio = 0.16 + c * 0.215
                px = w * (0.5 + (col_ratio - 0.5) * x_spread) + self.rng.uniform(-12, 12)
                py = h * (hip_ratio + self.rng.uniform(-0.012, 0.012))
                face = {}
                for d, (lo, hi) in enumerate(face_ranges):
                    face[['w', 'h', 'eye', 'mouth', 'brow', 'nose'][d]] = \
                        float(lo + (hi - lo) * lhs[idx][d])
                people.append({
                    'idx': idx,
                    'px': px, 'py': py,
                    'torso_px': float(torso_px),
                    'row': row_i,
                    # 头部姿态（与 PnP 欧拉角同约定）：
                    #   pitch < 0 表示低头（下巴下压），yaw > 0 表示转向画面右侧
                    'pitch': float(self.rng.uniform(-46, 4)),
                    'yaw': float(self.rng.uniform(-42, 42)),
                    'roll': float(self.rng.uniform(-9, 9)),
                    'phase': float(self.rng.uniform(0, math.tau)),
                    'present': bool(self.rng.rand() > 0.08),
                    'behavior': 1 if self.rng.rand() < 0.6 else int(self.rng.choice([0, 11, 12, 2])),
                    'attn': float(self.rng.uniform(0.45, 0.9)),
                    # ★ 每人一张不同的脸（只变非锚点，锚点保持精确，
                    #   这样 PnP 解出的姿态角不含脸型带来的系统偏差）。
                    'face': face,
                    'mouth_open': float(self.rng.uniform(0.0, 1.6)),
                    'blink': float(self.rng.uniform(0.0, 1.0)),
                })
                idx += 1
        return people

    # ------------------------------------------------------------ 几何
    @staticmethod
    def _rot_matrix(pitch_deg: float, yaw_deg: float, roll_deg: float) -> np.ndarray:
        """
        头部姿态旋转矩阵 Rz(roll) · Ry(yaw) · Rx(pitch)（相机坐标系下）。

        约定（与 geometry.solve_head_pose 的欧拉角定义完全一致）：
            pitch 绕 x 轴，为正 = 抬头（下巴抬起）、为负 = 低头
            yaw   绕 y 轴，为正 = 转向画面右侧
            roll  绕 z 轴
        """
        p = math.radians(pitch_deg)
        y = math.radians(yaw_deg)
        r = math.radians(roll_deg)
        rx = np.array([[1, 0, 0],
                       [0, math.cos(p), -math.sin(p)],
                       [0, math.sin(p), math.cos(p)]], dtype=np.float64)
        ry = np.array([[math.cos(y), 0, math.sin(y)],
                       [0, 1, 0],
                       [-math.sin(y), 0, math.cos(y)]], dtype=np.float64)
        rz = np.array([[math.cos(r), -math.sin(r), 0],
                       [math.sin(r), math.cos(r), 0],
                       [0, 0, 1]], dtype=np.float64)
        return rz @ ry @ rx

    def _face_3d(self, p: dict) -> np.ndarray:
        """
        生成这个人的 68 点三维脸（模型单位，相机坐标系）。

        只对非锚点做形状变化（脸宽/脸高/眼大小/嘴宽/眉高/鼻大小），
        锚点 30/8/36/42/48/54 保持精确 —— 否则 PnP 会把脸型差异
        误当成姿态差异，解出几十度的假偏转角。
        """
        fs = p['face']
        pts = [list(q) for q in _CANONICAL_FACE]
        fw, fh = fs['w'], fs['h']
        eye, mw = fs['eye'], fs['mouth']

        def scale_range(i0: int, i1: int, sx: float = 1.0, sy: float = 1.0,
                        sz: float = 1.0) -> None:
            """以原点为中心缩放一段点（锚点自动跳过）"""
            for i in range(i0, i1 + 1):
                if i in _FACE_ANCHORS:
                    continue
                pts[i][0] *= sx
                pts[i][1] *= sy
                pts[i][2] *= sz

        # 下颌两端与颧部：脸宽
        scale_range(0, 7, sx=fw)
        scale_range(9, 16, sx=fw)
        # 眉毛：脸宽 + 眉高
        scale_range(17, 21, sx=fw, sy=fh)
        scale_range(22, 26, sx=fw, sy=fh)
        for i in range(17, 27):
            pts[i][1] += fs['brow']
        # 鼻梁与鼻孔：鼻大小
        scale_range(27, 35, sy=fh, sz=fs['nose'])
        # 眼睛：眼大小（围绕各自的外角锚点缩放）
        for base in (36, 42):
            ox, oy, oz = _CANONICAL_FACE[base]
            for k in range(1, 6):
                i = base + k
                pts[i][0] = ox + (pts[i][0] - ox) * eye
                pts[i][1] = oy + (pts[i][1] - oy) * eye
                pts[i][2] = oz + (pts[i][2] - oz) * eye
        # 外唇：嘴宽
        scale_range(49, 53, sx=mw)
        scale_range(55, 59, sx=mw)
        scale_range(60, 67, sx=mw)
        # 内唇：嘴张开程度（睡觉/惊讶的人嘴是张开的）
        #   62 是上缘、66 是下缘，张嘴 = 下缘下移
        mo = p.get('mouth_open', 0.0)
        if mo > 0:
            for i in range(60, 68):
                w = 1.0 - abs(i - 66.0) / 6.5
                pts[i][1] += mo * 7.0 * max(0.0, w)
        # 眨眼：上下眼睑靠拢
        bl = p.get('blink', 0.0)
        if bl > 0:
            for base in (36, 42):
                for k in (1, 2, 4, 5):   # 上/下眼睑点
                    i = base + k
                    pts[i][1] += (-1.0 if k in (1, 2) else 1.0) * bl * 5.5
        return np.asarray(pts, dtype=np.float64)

    def _project(self, world: np.ndarray, f: float,
                 cx_img: float, cy_img: float) -> np.ndarray:
        """
        世界坐标 → 图像坐标（针孔模型，与 geometry.make_camera_matrix 一致）。

        世界系 = 相机系：x 向右、y 向下、z 朝场景深处。
        图像系：u 向右、v 向下，与世界系同向，不需要翻转。
        """
        z = np.maximum(world[:, 2], 1e-3)
        u = f * world[:, 0] / z + cx_img
        v = f * world[:, 1] / z + cy_img
        return np.stack([u, v], axis=1)

    def _person_points(self, p: dict, t: float,
                       f: float, cx_img: float, cy_img: float) -> np.ndarray:
        """
        生成一个人的 136 个关键点。

        :param f:      焦距（像素）= 画面宽，与 make_camera_matrix 一致
        :param cx_img: 主点 x
        :param cy_img: 主点 y
        """
        # ---- 景深：由「希望投影出的躯干长」反推世界深度 ----
        z0 = f * self.TORSO_WORLD / max(1e-3, p['torso_px'])
        # 鼻尖在画面上的目标位置 → 世界坐标
        #   鼻尖比臀部高 1.06 个躯干长（图像上 y 更小）
        nose_img_y = p['py'] - 1.06 * p['torso_px']
        nose_img_x = p['px']
        wx0 = (nose_img_x - cx_img) * z0 / f
        wy0 = (nose_img_y - cy_img) * z0 / f
        wz0 = z0

        # ---- 头部：脸绕鼻尖旋转 ----
        rot = self._rot_matrix(p['pitch'], p['yaw'], p['roll'])
        face3d = self._face_3d(p)                      # 模型单位
        face_world = (rot @ face3d.T).T * self.MODEL_TO_WORLD
        face_world[:, 0] += wx0
        face_world[:, 1] += wy0
        face_world[:, 2] += wz0

        # ---- 身体：相对鼻尖的局部偏移（世界单位，y 向下 / z 朝深处为正）----
        #   鼻尖 y=0；肩 +100；肘 +148；腕 +195；髋 +206；膝 +261；踝 +341
        #   z：肩 +8；髋 +14；膝 -8；踝 -14
        S = self.TORSO_WORLD
        body_local = [
            (0.0, 0.0, 0.0),                              # 0 鼻（= 面部 30 号点）
            (-9.0, -9.8, 7.8), (9.0, -9.8, 7.8),          # 1/2 眼
            (-36.0, -3.4, 8.0), (36.0, -3.4, 8.0),        # 3/4 耳
            (40.0, 100.0, 8.0), (-40.0, 100.0, 8.0),      # 5/6 肩（5=图像右）
            (48.0, 148.0, 6.0), (-48.0, 148.0, 6.0),      # 7/8 肘
            (46.0, 195.0, 2.0), (-46.0, 195.0, 2.0),      # 9/10 腕
            (30.0, 206.0, 14.0), (-30.0, 206.0, 14.0),    # 11/12 髋
            (33.0, 261.0, -8.0), (-33.0, 261.0, -8.0),    # 13/14 膝
            (35.0, 341.0, -14.0), (-35.0, 341.0, -14.0),  # 15/16 踝
        ]
        body_world = np.asarray(
            [[wx0 + dx * S / 100.0, wy0 + dy * S / 100.0, wz0 + dz * S / 100.0]
             for dx, dy, dz in body_local], dtype=np.float64)

        # ---- 手：挂在腕上，朝前下方 ----
        def hand_world(side: int) -> np.ndarray:
            """side=+1 图像右手（x>0），-1 图像左手"""
            wx = 46.0 * side
            out = []
            for dx, dy, dz in _HAND_TEMPLATE:
                out.append((wx0 + (wx + dx * side) * S / 100.0,
                            wy0 + (195.0 + dy) * S / 100.0,
                            wz0 + (2.0 + dz) * S / 100.0))
            return np.asarray(out, dtype=np.float64)

        # ---- 扩展点 127-135 ----
        #   头顶：沿「鼻尖→颅顶」方向（相机系下方向是 -y）
        up = rot @ np.array([0.0, -145.0, 0.0]) * self.MODEL_TO_WORLD
        ht = (wx0 + up[0], wy0 + up[1], wz0 + up[2])
        extra_local = [
            ht,                                        # 127 头顶
            (wx0, wy0 + 0.30 * S, wz0 + 0.10 * S),      # 128 颈
            (wx0, wy0 + 0.55 * S, wz0 + 0.12 * S),      # 129 胸
            (wx0, wy0 + 0.85 * S, wz0 + 0.14 * S),      # 130 腹
            (wx0 - 55.0 * S / 100.0, wy0 + 0.92 * S, wz0 - 0.60 * S),   # 131 课桌左
            (wx0 + 55.0 * S / 100.0, wy0 + 0.92 * S, wz0 - 0.60 * S),   # 132 课桌右
            (wx0 - 33.0 * S / 100.0, wy0 + 1.61 * S, wz0 + 0.08 * S),   # 133 左膝
            (wx0 + 33.0 * S / 100.0, wy0 + 1.61 * S, wz0 + 0.08 * S),   # 134 右膝
            (wx0, wy0 + 1.36 * S, wz0 + 0.02 * S),      # 135 头心
        ]
        extra_world = np.asarray(extra_local, dtype=np.float64)

        # ---- 投影 ----
        body_img = self._project(body_world, f, cx_img, cy_img)
        face_img = self._project(face_world, f, cx_img, cy_img)
        lh_img = self._project(hand_world(-1), f, cx_img, cy_img)
        rh_img = self._project(hand_world(+1), f, cx_img, cy_img)
        ex_img = self._project(extra_world, f, cx_img, cy_img)

        kp: List[List[float]] = []
        kp.extend([[float(q[0]), float(q[1]), 0.97] for q in body_img])
        kp.extend([[float(q[0]), float(q[1]), 0.93] for q in lh_img])
        kp.extend([[float(q[0]), float(q[1]), 0.93] for q in rh_img])
        kp.extend([[float(q[0]), float(q[1]), 0.88] for q in face_img])
        kp.extend([[float(q[0]), float(q[1]), 0.85] for q in ex_img])
        while len(kp) < KP_TOTAL:
            kp.append([float(cx_img), float(cy_img), 0.0])
        return np.asarray(kp[:KP_TOTAL], dtype=np.float32)

    # ------------------------------------------------------------ 推理
    def infer(self, frame: np.ndarray) -> np.ndarray:
        self._t += 1.0 / 15.0
        h, w = (frame.shape[:2] if frame is not None
                else (self.frame_size[1], self.frame_size[0]))
        f = float(w)                      # 与 make_camera_matrix 一致：焦距 = 宽
        cx_img, cy_img = w / 2.0, h / 2.0

        out = []
        for p in self._people:
            if not p['present']:
                continue
            # 姿态随时间缓慢变化（低头、转头、眨眼、说话）
            p['pitch'] = float(np.clip(
                p['pitch'] - np.sin(self._t * 0.6 + p['phase']) * 0.35, -52, 8))
            p['yaw'] = float(np.clip(
                p['yaw'] + np.sin(self._t * 0.4 + p['phase']) * 0.9, -55, 55))
            p['blink'] = float(np.clip(
                abs(math.sin(self._t * 1.7 + p['phase'])) * 2.0 - 1.6, 0.0, 1.0))
            p['mouth_open'] = float(np.clip(
                p['mouth_open'] + (np.random.rand() - 0.5) * 0.25
                - (0.12 if p['behavior'] == 13 else 0.0), 0.0, 1.8))
            p['attn'] = float(np.clip(
                p['attn'] + (np.random.rand() - 0.5) * 0.03
                - (0.01 if p['behavior'] == 13 else 0), 0.10, 0.97))
            out.append(self._person_points(p, self._t, f, cx_img, cy_img))
        if not out:
            return np.zeros((0, KP_TOTAL, 3), dtype=np.float32)
        return np.stack(out)


# ---------------------------------------------------------------- 真实后端
class MMPoseKeypointBackend(KeypointBackend):
    """
    RTMPose + Halpe-136 真实推理。

    需要：
        pip install mmengine mmcv mmdet
        并把 Halpe-136 权重放到 weights/ 下（见 configs/default.yaml）

    ★ 权重转格式时的坑：关键点顺序必须逐点核对。
      错位会导致面部几何量公式全部失效，且不报错、只是结果离谱。
      所以 M0 阶段必须写单元测试：对同一张已知人脸图，
      比较转换前后的 68 个面部点坐标差值应小于 1 像素。
    """

    name = 'mmpose'

    def __init__(self, weights: Optional[str] = None, device: str = 'cuda',
                 model_config: Optional[str] = None):
        self.weights = weights or cfg_get('keypoint', 'weights',
                                          'weights/rtmpose-m_136.pth')
        self.model_config = model_config or cfg_get(
            'keypoint', 'model_config',
            'configs/rtmpose/halpe136/rtmpose-m_8xb256-420e_coco-256x192.py')
        self.device = device
        self.model = None
        self.load_error = ''
        self._load()

    def _load(self) -> None:
        try:
            import torch  # noqa: F401
        except Exception as e:
            self.load_error = f'未安装 PyTorch: {e}'
            return
        path = self.weights
        if not os.path.isabs(path):
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            path = os.path.join(root, path)
        if not os.path.exists(path):
            self.load_error = f'权重不存在: {path}'
            return

        cfg_path = self.model_config
        if not os.path.isabs(cfg_path):
            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            cfg_path = os.path.join(root, cfg_path)
        if not os.path.exists(cfg_path):
            self.load_error = f'模型配置文件不存在: {cfg_path}'
            return

        try:
            # mmpose 1.x 的正确用法是 init_model(config) 建模型，
            # inference_topdown(model, img) 只负责推理。
            # ★ 历史 bug：把 config 字符串直接传给 inference_topdown，
            #   第一个参数要的是「模型对象」，不是配置文件路径；
            #   而且异常被 except Exception 吞掉 → self.model=None，
            #   于是「接了 RTMPose」其实从未生效过，还静默回落 Mock。
            #   现在：先建模型，建模型失败时把原因记在 load_error 里，
            #   由 create_backend 打出来，不让错误无声消失。
            from mmpose.registry import init_default_scope
            init_default_scope('mmpose')
            try:
                from mmpose.utils import register_all_modules
                register_all_modules()
            except Exception:
                # 1.0 之后 register_all_modules 已并入 init_model，缺了不算错
                pass
            from mmpose.apis import init_model
            self.model = init_model(cfg_path, checkpoint=path, device=self.device)
            self.load_error = ''
        except Exception as e:
            self.model = None
            self.load_error = f'RTMPose 加载失败: {e!r}'

    @property
    def available(self) -> bool:
        return self.model is not None

    def infer(self, frame: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError(
                'MMPoseKeypointBackend 未就绪：请检查 mmengine/mmcv/mmdet 是否安装、'
                f'权重是否存在（{self.weights}）')
        from mmpose.apis import inference_topdown
        preds = inference_topdown(self.model, frame)
        if not preds:
            return np.zeros((0, KP_TOTAL, 3), dtype=np.float32)
        out = []
        for pr in preds:
            kp = np.asarray(pr.keypoints, dtype=np.float32)
            score = np.asarray(pr.keypoint_scores, dtype=np.float32)
            if kp.shape[0] < KP_TOTAL:
                kp = np.vstack([kp, np.zeros((KP_TOTAL - kp.shape[0], 2), np.float32)])
                score = np.concatenate([score, np.zeros(KP_TOTAL - score.shape[0], np.float32)])
            out.append(np.concatenate([kp[:KP_TOTAL], score[:KP_TOTAL, None]], axis=1))
        return np.stack(out) if out else np.zeros((0, KP_TOTAL, 3), dtype=np.float32)


# ---------------------------------------------------------------- 工厂
def create_backend(kind: Optional[str] = None) -> KeypointBackend:
    """
    按配置创建后端。

    配置项 keypoint.model：rtmpose-m / rtmpose-l / mediapipe / mock
    若真实后端不可用（没权重/没装 mmcv），自动回落到 mock，
    保证管线永远能跑通。

    ★ 回落时必须把「为什么失败」原样打出来：
      历史实现里 except Exception 吞掉了加载异常，
      用户看到的只是「界面有数据」，完全不知道跑的是仿真。
    """
    kind = kind or cfg_get('keypoint', 'model', 'mock')
    if kind == 'mock':
        return MockKeypointBackend()
    if kind == 'rtmw_onnx':
        from .rtmw import RTMWKeypointBackend
        return RTMWKeypointBackend({
            'device': cfg_get('keypoint', 'device', 'cpu'),
            'min_kp_score': cfg_get('keypoint', 'min_kp_score', 0.25),
            'rtmw': cfg_get('keypoint', 'rtmw', {}),
        })
    backend = MMPoseKeypointBackend()
    if backend.available:
        return backend
    import warnings
    warnings.warn(
        f'关键点后端 {kind} 不可用，已回落到 Mock 仿真后端。'
        f'原因：{backend.load_error or "未知"}。'
        '当前输出为仿真数据，不可用于实验结论。')
    return MockKeypointBackend()
