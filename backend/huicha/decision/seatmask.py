# -*- coding: utf-8 -*-
"""
seatmask.py —— 座位区域遮罩

用途：把「人不在座位上」这类情况区分开。
  课间学生在过道上走动、起身去接水，不应该被算成注意力分散。

实现方式（刻意用最简单的土办法，通用且零依赖）：
  准备一张**颜色编码的教室俯视图**（PNG）：
      黑色 (0,0,0)     → 过道区域
      白色 (255,255,255) → 座位区域
      红色 (255,0,0)   → 天花板区域（用于排除框溢出的情况）
  运行时把人脸框的中心点与顶部点在图上查色即可判断人在哪。

★ 这张图要按自己教室的实际座位布局画一次，一劳永逸。
"""
from __future__ import annotations

import os
from typing import Optional, Sequence, Tuple

import numpy as np

COLOR_AISLE = (0, 0, 0)
COLOR_SEAT = (255, 255, 255)
COLOR_CEILING = (255, 0, 0)

INDEX_AISLE, INDEX_SEAT, INDEX_CEILING = 0, 1, 2
COLOR2INDEX = {
    COLOR_AISLE: INDEX_AISLE,
    COLOR_SEAT: INDEX_SEAT,
    COLOR_CEILING: INDEX_CEILING,
}


class SeatMasker:
    """教室座位区域查询"""

    def __init__(self, map_path: Optional[str] = None, enabled: bool = False):
        self.enabled = enabled
        self.map = None
        self.color2index = dict(COLOR2INDEX)
        if not map_path:
            return
        if not os.path.exists(map_path):
            return
        try:
            import cv2
            img = cv2.imread(map_path, cv2.IMREAD_COLOR)
            if img is None:
                return
            # OpenCV 读进来是 BGR，转成 RGB 与配置里的颜色一致
            self.map = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            self.enabled = True
        except Exception:
            self.map = None

    # ------------------------------------------------------------ 查询
    def _lookup(self, x: int, y: int) -> int:
        if self.map is None:
            return INDEX_SEAT
        h, w = self.map.shape[:2]
        if x < 0 or y < 0 or x >= w or y >= h:
            return INDEX_SEAT
        bgr = self.map[y, x]
        rgb = (int(bgr[2]), int(bgr[1]), int(bgr[0]))
        return self.color2index.get(rgb, INDEX_SEAT)

    def is_in_seat(self, boxes: Sequence[Sequence[float]]) -> np.ndarray:
        """
        判断每个人的框中心是否落在座位区域内。

        :param boxes: [N, 4] 人脸框 xyxy
        :return:      [N] bool，True 表示在座位上
        """
        n = len(boxes)
        if not self.enabled or self.map is None:
            return np.ones(n, dtype=bool)
        out = np.zeros(n, dtype=bool)
        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = [float(v) for v in b[:4]]
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            idx = self._lookup(cx, cy)
            out[i] = (idx == INDEX_SEAT)
        return out

    def region_of(self, box: Sequence[float]) -> int:
        """返回某人所在区域编号（AISLE / SEAT / CEILING）"""
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        return self._lookup(int((x1 + x2) / 2), int((y1 + y2) / 2))
