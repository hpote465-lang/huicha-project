# -*- coding: utf-8 -*-
"""
geometry.py —— 几何计算工具

本项目几乎所有下游方法都建立在三个几何量之上：
    1) bbox 归一化   —— 让特征只含姿态形状，不含位置与尺度
    2) 余弦相似度     —— 判肢体之间的相对方向（伸手 / 举手）
    3) PnP 位姿解算   —— 得到头部俯仰与视线偏转角
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------- 归一化
def normalize_kp(kp: np.ndarray, bbox: Sequence[float]) -> np.ndarray:
    """
    按检测框做相对归一化，再映射到 [-1, 1]。

    为什么要归一化：教室前排后排的人，投影尺度差 3~5 倍。
    不归一化的话，同样是「低头写字」，前排和后排的特征向量相距甚远，
    分类器必然过拟合前排。归一化后模型只看姿态形状。

    :param kp:    [N, 2] 或 [N, 3] 关键点坐标
    :param bbox:  [x1, y1, x2, y2] 检测框（像素）
    :return:      [N, 2] 归一化坐标
    """
    kp = np.asarray(kp, dtype=np.float32)
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    w = max(x2 - x1, 1e-6)
    h = max(y2 - y1, 1e-6)
    out = kp[:, :2].copy()
    out[:, 0] = (out[:, 0] - x1) / w
    out[:, 1] = (out[:, 1] - y1) / h
    return (out - 0.5) / 0.5


def bbox_from_kp(kp: np.ndarray) -> Tuple[float, float, float, float]:
    """由关键点反推外接框（xyxy）"""
    kp = np.asarray(kp, dtype=np.float32)
    if len(kp) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    xy = kp[:, :2]
    return (float(xy[:, 0].min()), float(xy[:, 1].min()),
            float(xy[:, 0].max()), float(xy[:, 1].max()))


# ---------------------------------------------------------------- 可见性
def visibility(kp: np.ndarray, all_boxes: np.ndarray, self_index: int) -> np.ndarray:
    """
    遮挡判断：关键点落在别人检测框内 → 判为被遮挡，不参与下游统计。

    课堂场景遮挡极常见（前排挡住后排的手）。不做这一步，
    被挡住的手腕位置会被模型乱猜，直接污染「举手」判定和手臂几何。

    :param kp:         [N, 2] 关键点
    :param all_boxes:  [M, 4] 画面内所有人的框
    :param self_index: 这个人自己在 all_boxes 里的下标
    :return:           [N] bool，True 表示可见
    """
    kp = np.asarray(kp, dtype=np.float32)
    n = len(kp)
    if len(all_boxes) == 0:
        return np.ones(n, dtype=bool)
    vis = np.ones(n, dtype=bool)
    boxes = np.asarray(all_boxes, dtype=np.float32).reshape(-1, 4)
    for i in range(n):
        px, py = kp[i, 0], kp[i, 1]
        for j in range(len(boxes)):
            if j == self_index:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            if bx1 <= px <= bx2 and by1 <= py <= by2:
                vis[i] = False
                break
    return vis


# ---------------------------------------------------------------- 向量
def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量的余弦相似度（对零向量做保护）"""
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32).ravel()
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


# ---------------------------------------------------------------- PnP 姿态
#: dlib 68 点人脸三维模型（选 6 个做 PnP 用）
#:
#: ★★ 坐标系必须是**相机系**：x 向右、y 向下、z 朝场景深处。
#:   （历史上流传的 6 点模型是「y 向上」的，直接喂给 OpenCV 会让
#:   解出的俯仰角带上约 180° 的翻转。实测标定后改成相机系，
#:   正面人脸的欧拉角恢复为 0，误差为零。）
#:
#: ★ 点表还必须是「解剖对称」的：鼻尖、下巴、**两只眼的外角**、两只嘴角。
#:   历史实现用的是 [30, 8, 36, 45, 48, 54] —— 36 是图像左眼的外角，
#:   45 却是图像右眼的**内角**，两者不对称而三维模型对称，
#:   于是对称模型去拟合非对称观测，解出的偏转角带系统偏差。
#:   改成两只眼都取外角（36 / 42）后模型与观测自洽。
_MODEL_POINTS_6 = np.array([
    (0.0, 0.0, 0.0),          # 鼻尖
    (0.0, 330.0, 65.0),       # 下巴（图像更下方）
    (-225.0, -170.0, 135.0),  # 图像左眼外角
    (225.0, -170.0, 135.0),   # 图像右眼外角
    (-150.0, 150.0, 125.0),   # 左嘴角
    (150.0, 150.0, 125.0),    # 右嘴角
], dtype=np.float32) / 4.5


def make_camera_matrix(width: int, height: int) -> np.ndarray:
    """
    针孔相机内参（假定焦距=图像宽、主点=图像中心、忽略畸变）。

    ★ 这是本项目唯一依赖机位精度的近似，误差影响已在总方案中说明。
      固定机位场景下可控；畸变明显的广角镜头需先做去畸变。
    """
    focal = float(width)
    cx, cy = width / 2.0, height / 2.0
    return np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], dtype=np.float64)


def solve_head_pose(face_pts68: np.ndarray,
                    width: int, height: int,
                    depth_correction: float = 1.0) -> Optional[dict]:
    """
    由 68 个面部关键点解算头部姿态，并做透视修正得到真实视线方向。

    透视修正的必要性：solvePnP 给出的是「头相对身体」的旋转角，
    但人整个身体侧转时，头相对镜头也会偏。修正方法是用平移向量 tvec
    构造「人体相对镜头的方位角」，再与头部转角按符号合成。

    :param face_pts68:      [68, 2] 面部关键点
    :param width, height:   图像尺寸
    :param depth_correction: 深度修正系数（★需自行标定，见 scripts/calibrate.py）
                              1.0 = 几何精确值，此时 body_azimuth = atan(|x|/z)
    :return: {'yaw','pitch','roll','translation','gaze_yaw'} 或 None
    """
    import cv2

    pts = np.asarray(face_pts68, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 6:
        return None

    # dlib 68 点中用于 PnP 的下标：
    #   30 鼻尖、8 下巴、36 图像左眼外角、42 图像右眼外角、48 左嘴角、54 右嘴角
    idx = [30, 8, 36, 42, 48, 54]
    if pts.shape[0] < 55:
        return None
    img_pts = pts[idx].reshape(6, 1, 2).astype(np.float64)

    cam = make_camera_matrix(width, height)
    dist = np.zeros((4, 1))

    try:
        ok, rvec, tvec = cv2.solvePnP(_MODEL_POINTS_6, img_pts, cam, dist,
                                      flags=cv2.SOLVEPNP_ITERATIVE)
    except cv2.error:
        return None
    if not ok:
        return None

    # 欧拉角
    # ★ cv2.decomposeProjectionMatrix 返回的 euler 形状是 (3, 1)，
    #   直接 float(euler[0]) 在 numpy 2.x 下会抛
    #   "only 0-dimensional arrays can be converted to Python scalars"，
    #   第一帧就崩。这里统一 ravel 成 1 维，两个 numpy 版本都能跑。
    rmat = cv2.Rodrigues(rvec)[0]
    proj = np.hstack((rmat, tvec))
    euler = np.asarray(cv2.decomposeProjectionMatrix(proj)[6],
                       dtype=np.float64).ravel()
    pitch, yaw, roll = float(euler[0]), float(euler[1]), float(euler[2])

    # 透视修正：人体相对镜头的方位角
    x = float(tvec[0][0])
    depth = float(tvec[2][0]) * float(depth_correction)
    if depth < 0:
        depth, x = -depth, -x
    if abs(depth) < 1e-8 and abs(x) < 1e-8:
        body_azimuth = 0.0
    else:
        body_azimuth = math.degrees(math.acos(
            max(-1.0, min(1.0, depth / math.sqrt(x * x + depth * depth)))))
    gaze_yaw = (yaw - body_azimuth) if x < 0 else (yaw + body_azimuth)

    return {
        'yaw': yaw, 'pitch': pitch, 'roll': roll,
        'gaze_yaw': gaze_yaw,
        'translation': [float(tvec[0][0]), float(tvec[1][0]), float(tvec[2][0])],
    }


# ---------------------------------------------------------------- 工具
def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def piecewise_linear(x: float, points: Sequence[Tuple[float, float]]) -> float:
    """
    分段线性插值打分。

    :param points: [(x0, y0), (x1, y1), ...] 按 x 升序，x0 为起点
    """
    pts = list(points)
    if not pts:
        return 0.0
    if x <= pts[0][0]:
        return float(pts[0][1])
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        if x0 <= x <= x1:
            if abs(x1 - x0) < 1e-9:
                return float(y1)
            r = (x - x0) / (x1 - x0)
            return float(y0 + r * (y1 - y0))
    return float(pts[-1][1])
