# -*- coding: utf-8 -*-
"""
_make_fake_keypoints.py —— 为 train_behavior.py 自测造假数据

用途
    scripts_split 自测数据里只有 labels/behavior 与 splits，没有 keypoints 目录。
    本脚本按每个行为标注框生成对应的「人体关键点」.npy，
    让 train_behavior.py 能跑通完整链路（匹配 → 特征 → 训练 → 导出 → 自检）。

    做法：
      1) 对每个 frame_%06d.txt 的每一行（cls cx cy w h），
         在标注框内摆一套 136 点骨架（躯干 + 手 + 脸 + 扩展点），
         使其 28 个身体点的外接框 ≈ 标注框（保证 IoU 足够高）。
      2) 按 class 给骨架加一点固定的姿态偏移，让不同类别在特征空间可分。
      3) 同时生成对应 jpg（固定宽高），让脚本能读到真实图片尺寸。
      4) 额外造一批「故意缺关键点」的帧，验证脚本能跳过并计数。

输出
    D:\\huicha-project\\data\\_selftest\\train_behavior\\keypoints\\{视频名}\\frame_%06d.npy
    D:\\huicha-project\\data\\_selftest\\train_behavior\\frames\\{视频名}\\frame_%06d.jpg
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

from pathlib import Path
import numpy as np

SRC = Path(r'D:\huicha-project\data\_selftest\scripts_split\labels\behavior')
DST = Path(r'D:\huicha-project\data\_selftest\train_behavior\keypoints')
FRAMES = Path(r'D:\huicha-project\data\_selftest\train_behavior\frames')

IMG_W, IMG_H = 320, 240

# 28 个身体点（与 KP_56_INDICES 同源）在骨架里的局部位置（归一化到框内 0~1）
BODY_TPL = {
    # 躯干 COCO 17 点
    0: (0.50, 0.00),    # nose
    1: (0.46, 0.02), 2: (0.54, 0.02), 3: (0.42, 0.03), 4: (0.58, 0.03),
    5: (0.38, 0.22), 6: (0.62, 0.22),   # 肩
    7: (0.34, 0.45), 8: (0.66, 0.45),   # 肘
    9: (0.32, 0.68), 10: (0.68, 0.68),  # 腕
    11: (0.43, 0.55), 12: (0.57, 0.55), # 髋
    13: (0.44, 0.78), 14: (0.56, 0.78), # 膝
    15: (0.44, 0.98), 16: (0.56, 0.98), # 踝
    # 左手 5 点（腕 + 4 指根）
    17: (0.32, 0.68), 18: (0.30, 0.74), 19: (0.28, 0.79), 20: (0.26, 0.84), 21: (0.24, 0.89),
    # 右手 5 点
    38: (0.68, 0.68), 39: (0.70, 0.74), 40: (0.72, 0.79), 41: (0.74, 0.84), 42: (0.76, 0.89),
    # 头顶
    127: (0.50, -0.02),
}


def class_pose_offset(cls: int) -> dict:
    """
    给每个类别一个固定的姿态形变（改某些点的局部位置），
    让同类样本特征一致、异类可分 —— 自测数据不需要真实感，只需要能验证链路。

    ★ 关键：必须改**非极值点**（肘、膝、髋）。
      只改手腕时，手腕往往就是外接框的极值点，
      bbox 跟着一起变，归一化后特征又变回一样 —— 类别就没法分了。
      改肘/膝/髋这类中间点，形状变了而外接框基本不变，归一化后特征才真正不同。
    """
    if cls in (3, 5):        # 举右手：右肘上抬
        return {8: (0.66, 0.20), 10: (0.68, 0.10)}
    if cls in (4, 6):        # 举左手：左肘上抬
        return {7: (0.34, 0.20), 9: (0.32, 0.10)}
    if cls == 8:             # 抬手：双肘微抬
        return {7: (0.36, 0.32), 8: (0.64, 0.32)}
    if cls == 1:             # 低头写字：双肘内收
        return {7: (0.42, 0.45), 8: (0.58, 0.45)}
    if cls == 14:            # 严重低头：双肘内收更多
        return {7: (0.44, 0.42), 8: (0.56, 0.42)}
    if cls == 13:            # 上课睡觉：整体蜷缩，膝并拢
        return {13: (0.48, 0.70), 14: (0.52, 0.70)}
    if cls == 2:             # 伸懒腰：双肘平举
        return {7: (0.20, 0.30), 8: (0.80, 0.30)}
    if cls == 7:             # 起立：膝伸直
        return {13: (0.44, 0.88), 14: (0.56, 0.88)}
    if cls == 9:             # 右转身：右肩后移
        return {5: (0.30, 0.22), 6: (0.66, 0.22)}
    if cls == 10:            # 左转身：左肩后移
        return {5: (0.34, 0.22), 6: (0.70, 0.22)}
    if cls == 11:            # 右转头：鼻尖右移
        return {0: (0.58, 0.00)}
    if cls == 12:            # 左转头：鼻尖左移
        return {0: (0.42, 0.00)}
    return {}


def make_person_kp(cls: int, cx: float, cy: float, bw: float, bh: float) -> np.ndarray:
    """
    生成一个人的 [136, 3] 关键点。

    :param cls: 行为类别（用于加姿态偏移）
    :param cx, cy, bw, bh: 归一化标注框
    """
    # 标注框 → 像素 xyxy
    x1 = (cx - bw / 2.0) * IMG_W
    y1 = (cy - bh / 2.0) * IMG_H
    x2 = (cx + bw / 2.0) * IMG_W
    y2 = (cy + bh / 2.0) * IMG_H
    w = max(x2 - x1, 1e-3)
    h = max(y2 - y1, 1e-3)

    kp = np.zeros((136, 3), dtype=np.float32)
    deform = class_pose_offset(cls)
    # 面部 68 点（59..126）随便填在框上部，保证不影响 28 点外接框
    face_cx = x1 + 0.5 * w
    face_cy = y1 + 0.10 * h
    for i in range(59, 127):
        ang = 2.0 * np.pi * (i - 59) / 68.0
        kp[i, 0] = face_cx + 0.12 * w * np.cos(ang)
        kp[i, 1] = face_cy + 0.06 * h * np.sin(ang)
        kp[i, 2] = 0.9
    # 扩展点 128..135
    for i in range(128, 136):
        kp[i, 0] = x1 + (i - 127) / 9.0 * w
        kp[i, 1] = y2 + 0.02 * h
        kp[i, 2] = 0.5

    # 躯干点（手腕可能被形变，手部点要跟着手腕走）
    torso = {}
    for i in range(0, 17):
        lx, ly = BODY_TPL[i]
        if i in deform:
            lx, ly = deform[i]
        torso[i] = (lx, ly)

    # 左手 21 点（17..37）：前 5 点（腕 + 4 指根）用模板，其余填在手附近
    lw = torso[9]                       # 左腕的局部坐标
    for i in range(17, 38):
        if i in BODY_TPL:
            lx, ly = BODY_TPL[i]
        else:
            lx = lw[0] + (i - 17) * 0.01
            ly = lw[1] + (i - 17) * 0.02
        kp[i, 0] = x1 + lx * w
        kp[i, 1] = y1 + ly * h
        kp[i, 2] = 0.95
    # 右手 21 点（38..58）
    rw = torso[10]                      # 右腕的局部坐标
    for i in range(38, 59):
        if i in BODY_TPL:
            lx, ly = BODY_TPL[i]
        else:
            lx = rw[0] + (i - 38) * 0.01
            ly = rw[1] + (i - 38) * 0.02
        kp[i, 0] = x1 + lx * w
        kp[i, 1] = y1 + ly * h
        kp[i, 2] = 0.95

    # 躯干 17 点 + 头顶
    for i in range(0, 17):
        lx, ly = BODY_TPL[i]
        if i in deform:         # 该类别对该点做形变
            lx, ly = deform[i]
        kp[i, 0] = x1 + lx * w
        kp[i, 1] = y1 + ly * h
        kp[i, 2] = 0.98
    lx, ly = BODY_TPL[127]
    kp[127, 0] = x1 + lx * w
    kp[127, 1] = y1 + ly * h
    kp[127, 2] = 0.98
    return kp


def main() -> int:
    import cv2
    n_files = 0
    n_skip = 0
    for vid_dir in sorted(SRC.iterdir()):
        if not vid_dir.is_dir():
            continue
        out_dir = DST / vid_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        fr_dir = FRAMES / vid_dir.name
        fr_dir.mkdir(parents=True, exist_ok=True)
        for txt in sorted(vid_dir.glob('frame_*.txt')):
            rows = []
            for line in txt.read_text(encoding='utf-8').splitlines():
                s = line.strip()
                if not s:
                    continue
                parts = s.split()
                if len(parts) < 5:
                    continue
                rows.append((int(float(parts[0])),
                             float(parts[1]), float(parts[2]),
                             float(parts[3]), float(parts[4])))
            if not rows:
                continue
            kps = [make_person_kp(*r) for r in rows]
            arr = np.asarray(kps, dtype=np.float32)
            # 存成 [N,136,3]：一帧多人
            np.save(str(out_dir / (txt.stem + '.npy')), arr)
            # 造一张假 jpg，让脚本能读到图片尺寸
            img = np.full((IMG_H, IMG_W, 3), 30, dtype=np.uint8)
            for r in rows:
                cv2.rectangle(img,
                              (int((r[1] - r[3] / 2) * IMG_W), int((r[2] - r[4] / 2) * IMG_H)),
                              (int((r[1] + r[3] / 2) * IMG_W), int((r[2] + r[4] / 2) * IMG_H)),
                              (0, 255, 0), 1)
            cv2.imwrite(str(fr_dir / (txt.stem + '.jpg')), img)
            n_files += 1
            # 故意不给 1/4 的帧写关键点，用来验证「缺文件跳过并计数」
            if n_files % 4 == 0:
                (out_dir / (txt.stem + '.npy')).unlink()
                n_skip += 1
    print(f'[造数据] 生成关键点 {n_files} 个（其中故意删除 {n_skip} 个用于测试缺失处理）')
    print(f'[造数据] 关键点目录：{DST}')
    print(f'[造数据] 图片目录：{FRAMES}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
