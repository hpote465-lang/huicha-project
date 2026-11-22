# -*- coding: utf-8 -*-
"""
make_calib_images.py —— 生成「图像型」标定样本（测试 calibrate.py 的图像分支）

用途
    从 MockKeypointBackend 造关键点，再把它们**画到一张空白图**上，
    存成 data/_selftest/calib_images/{视频名}/frame_%06d.jpg，
    用来验证 calibrate.py 的「图像样本 → 关键点后端推理」这条路径。

用法
    python D:\\huicha-project\\data\\_selftest\\make_calib_images.py
"""
import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import shutil
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(r'D:\huicha-project')
sys.path.insert(0, str(ROOT / 'backend'))

from huicha.perception.keypoint import MockKeypointBackend  # noqa: E402

OUT = ROOT / 'data' / '_selftest' / 'calib_images'


def draw(kp: np.ndarray, w: int = 1280, h: int = 720) -> np.ndarray:
    """把一个人的 136 点画到白底图上（只关心几何，够后端 mock 推理用）"""
    img = np.full((h, w, 3), 220, dtype=np.uint8)
    xy = kp[:, :2].astype(np.int32)
    for i in range(len(xy) - 1):
        if i in (30, 8, 36, 42, 48, 54):
            continue
        cv2.line(img, tuple(xy[i]), tuple(xy[i + 1]), (40, 40, 40), 2)
    for p in xy:
        cv2.circle(img, tuple(p), 3, (0, 0, 200), -1)
    return img


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    g = OUT / 'clip01'
    g.mkdir(parents=True, exist_ok=True)

    backend = MockKeypointBackend(n_people=11, seed=20261027, frame_size=(720, 1280))
    for step in range(4):
        preds = backend.infer(np.zeros((720, 1280, 3), dtype=np.uint8))
        for pi, person in enumerate(preds[:2]):
            kp = np.asarray(person, dtype=np.float32)
            img = draw(kp)
            cv2.imwrite(str(g / f'frame_{step:06d}.jpg'), img)
            (g / f'frame_{step:06d}.txt').write_text(
                'label: 专注\n', encoding='utf-8')
            break   # 每个视频组放一个文件即可（一个文件里有多个人时取脸最清晰的那个）
    n = len(list(g.glob('*.jpg')))
    print(f'已生成图像样本：{g} → {n} 个 .jpg + .txt 标注')


if __name__ == '__main__':
    main()
