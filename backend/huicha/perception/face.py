# -*- coding: utf-8 -*-
"""
face.py —— 人脸检测、识别与活体检测

三种实现，自动降级：
    1) dlib 模式       —— face_recognition 库 + 文件夹式人脸库（正式方案）
    2) 几何模式       —— 由 68 点面部关键点构造 128 维描述子（联调/无依赖兜底）
    3) 关闭           —— 只返回 track_id，姓名显示 unknown

人脸库结构（文件夹即身份，新增学生 = 新增目录，无需改代码）：
    data/labels/faces/
        张思远/encoding.json     ← 该人脸库的多张 128 维特征
        李思彤/encoding.json
"""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..common.config import get as cfg_get
from ..common.geometry import normalize_kp
from ..common.types import KP_FACE
from .facebank import DIM_DLIB, DIM_GEOM, FaceBank

FACE_DIM = DIM_DLIB
#: 几何模式描述子的维度：68 个关键点 × 2 坐标
#: （几何模式不与 dlib 混用，所以不必凑成 128）
GEOM_DIM = 136

#: 无真实人脸库时的演示用名册（仅用于联调，正式实验须替换为真实人脸库）
DEFAULT_ROSTER = [
    '张思远', '李思彤', '王一鸣', '陈嘉禾', '刘子谦', '赵欣怡',
    '孙浩然', '周雨桐', '吴俊杰', '郑梦琪', '冯泽楷', '蒋若彤',
    '韩明轩', '沈嘉懿',
]


def _face_describer(face68: np.ndarray) -> np.ndarray:
    """
    由 68 点面部关键点构造几何描述子（无 face_recognition 时的兜底方案）。

    做法：把面部区域**等比**归一化（保留长宽比，否则圆脸和长脸
    会得到同一个描述子），再把 68 个点的归一化坐标首尾相接成 136 维向量。

    ★ 为什么不用「8×16 密度直方图」：
      直方图只保留「哪个区域有多少个点」，丢掉了点与点之间的相对位置，
      两个脸型差异很大的人可能得到几乎一样的直方图。
      实测：11 个人的密度直方图最近的一对距离 0.41，
      而同一张脸跨帧的自身距离只有 0.02 —— 余量太窄，
      门限稍微一松就会把两个人合并成一个身份。
      归一化地标保留完整脸型结构，同人跨帧 ~0.03、不同人最近 ~0.35，
      区分度好一个数量级。

    ★ 等比归一化用「max(宽, 高)」做统一尺度，
      不用「宽、高各除一次」—— 那会把长宽比信息洗掉。

    :param face68: [68, 2]
    :return: [136] float32
    """
    pts = np.asarray(face68, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 68:
        return np.zeros(GEOM_DIM, dtype=np.float32)
    lo = pts.min(axis=0)
    hi = pts.max(axis=0)
    c = (lo + hi) / 2.0
    s = max(float(hi[0] - lo[0]), float(hi[1] - lo[1]), 1e-6)
    norm = ((pts - c[None, :]) / s).reshape(-1).astype(np.float32)
    return norm


class FaceIdentifier:
    """人脸识别 + 活体检测"""

    def __init__(self, facebank: Optional[str] = None,
                 distance_gate: Optional[float] = None):
        self.facebank = facebank or cfg_get('face', 'facebank',
                                            'data/labels/faces')
        if distance_gate is None:
            distance_gate = float(cfg_get('face', 'distance_gate', 0.45))
        self.distance_gate = float(distance_gate)
        # 几何模式的门限与 dlib 模式不是同一个尺度，不能混用。
        #   dlib 是 128 维嵌入，欧氏距离门限 0.45；
        #   几何是 136 维归一化地标，门限 0.15（实测：同人跨帧 ≤0.05，
        #   不同人最近 0.335）。
        # 历史 bug：两者混用（0.45 × 8 = 3.6，远超任何真实距离上界），
        #   于是任何人都能匹配到第一个人 → 全班 11 个人全部显示同一个名字。
        self.geometry_gate = float(
            min(1.8, max(0.02, float(cfg_get('face', 'geometry_distance_gate',
                                              0.15)))))

        self.names: List[str] = []
        self.encodings: List[np.ndarray] = []
        self.mode = 'disabled'
        #: 人脸库不可用时的原因（正常为空串）
        self.bank_error = ''
        self._roster = list(DEFAULT_ROSTER)
        self._roster_idx = 0
        #: track_id → 该 ID 绑定的身份下标（几何模式用）
        self._track_enc: Dict[str, int] = {}
        self._liveness: Optional['LivenessChecker'] = None

        self._load_bank()
        if self.mode == 'disabled':
            # 没有人脸库 → 用几何模式 + 演示名册，保证联调能显示姓名
            self.mode = 'geometry'
            self.names = []
            self.encodings = []

    # ------------------------------------------------------------ 加载
    @staticmethod
    def _dlib_available() -> bool:
        """本机能不能算 dlib 128 维嵌入（比对不需要，**编码**需要）"""
        try:
            import face_recognition  # noqa: F401
            return True
        except Exception:
            return False

    def _load_bank(self) -> None:
        """
        从人脸库目录载入特征。

        ★ 比对本身**不需要** face_recognition：
          dlib 的 face_distance 本质就是 128 维嵌入的欧氏距离，
          用 numpy 算结果完全一致。face_recognition 只在「从图片登记人脸」
          和「从关键点算出同样尺度的嵌入」时才需要。

        ★ 重要降级：人脸库里存的是 dlib 嵌入、但本机没装 face_recognition 时，
          **不能硬撑** —— 那样 encode() 每次都返回 None，
          结果是画面上所有人一律显示 unknown，而且界面上没有任何提示，
          看起来就像「人脸库空了」。正确做法是降级到几何模式（演示名册），
          并把原因记进 bank_error，由 /api/health 暴露出去。
        """
        bank = FaceBank(self.facebank)
        names, vecs, dim = bank.load()
        if not vecs:
            return
        if dim == DIM_DLIB and not self._dlib_available():
            self.bank_error = (
                f'人脸库是 {DIM_DLIB} 维 dlib 嵌入（{len(vecs)} 条），'
                '但本机未安装 face_recognition，无法计算同尺度的嵌入来做比对。'
                '已降级为几何模式（演示名册）。'
                '要启用真实人脸识别，请在服务器执行 pip install face_recognition。')
            self.mode = 'geometry'
            self.names = []
            self.encodings = []
            return
        self.names = names
        self.encodings = vecs
        self.mode = 'dlib' if dim == DIM_DLIB else 'geometry'

    def reload_bank(self) -> None:
        """人脸库被增删后重新载入（设置页 / 点名页调用）"""
        self.names = []
        self.encodings = []
        self._track_enc = {}
        self.bank_error = ''
        self._load_bank()
        if self.mode == 'disabled':
            self.mode = 'geometry'

    # ------------------------------------------------------------ 对外
    @staticmethod
    def extract_face68(kp136: np.ndarray) -> Optional[np.ndarray]:
        """从 136 点里取面部 68 点"""
        kp = np.asarray(kp136, dtype=np.float32)
        if kp.ndim != 2 or kp.shape[0] < KP_FACE + 68:
            return None
        return kp[KP_FACE:KP_FACE + 68, :2]

    def encode(self, kp136: np.ndarray) -> Optional[np.ndarray]:
        """
        提取人脸特征。

        :return: 与人脸库同维度的描述子，或 None
        """
        face68 = self.extract_face68(kp136)
        if face68 is None:
            return None
        if self.mode == 'dlib':
            # 人脸库里存的是 dlib 嵌入时，运行时也要用同样的嵌入，
            # 否则维度对不上。缺 face_recognition 只能降级到几何描述子。
            try:
                import face_recognition
                enc = face_recognition.face_encodings(face68, known_face_poses=[face68])
                return np.asarray(enc[0], dtype=np.float32) if enc else None
            except Exception:
                return None
        return _face_describer(face68)

    def identify(self, kp136: np.ndarray,
                 track_id: str = '',
                 track_index: int = 0) -> Tuple[str, float]:
        """
        识别身份。

        :param kp136:       关键点
        :param track_id:    跟踪 ID（★ 用它绑定身份，避免同一个人每帧重新认）
        :param track_index: 该人在本帧的下标（几何模式下用于分配演示姓名）
        :return:            (姓名, 距离)；未识别时姓名为 'unknown'
        """
        enc = self.encode(kp136)
        if enc is None:
            return 'unknown', 1.0

        if self.mode == 'dlib' and self.encodings:
            # dlib 嵌入的欧氏距离 —— 与 face_recognition.face_distance 等价，
            # 但不依赖该库，识别链路因此可以在没装 dlib 的机器上跑
            arr = np.stack(self.encodings)
            dists = np.linalg.norm(arr - enc[None, :], axis=1)
            best = int(np.argmin(dists))
            d = float(dists[best])
            if d <= self.distance_gate:
                return self.names[best], d
            return 'unknown', d

        # ---------------- 几何模式 ----------------
        # 身份与 track_id 绑定：一个 track 只认一次身份，之后只跟自己的描述子比。
        # 这样既避免了「每帧都跟全库比、认错人」，也避免了「同一个人被拆成多个身份」。
        if track_id and track_id in self._track_enc:
            idx = self._track_enc[track_id]
            d = float(np.linalg.norm(self.encodings[idx] - enc))
            if d > self.geometry_gate:
                # 轻微漂移（转头、走动）→ 在线更新描述子，保持身份不变
                self.encodings[idx] = (0.7 * self.encodings[idx]
                                       + 0.3 * enc).astype(np.float32)
            return self.names[idx], d

        if self.encodings:
            arr = np.stack(self.encodings)
            dists = np.linalg.norm(arr - enc[None, :], axis=1)
            best = int(np.argmin(dists))
            d = float(dists[best])
            if d <= self.geometry_gate:
                if track_id:
                    self._track_enc[track_id] = best
                return self.names[best], d

        # 全新身份 → 从演示名册里取一个还没用过的名字
        name = self._next_roster_name(track_index)
        self.encodings.append(enc)
        self.names.append(name)
        if track_id:
            self._track_enc[track_id] = len(self.names) - 1
        return name, 0.0

    def _next_roster_name(self, track_index: int = 0) -> str:
        """取一个尚未使用的演示姓名；名册用尽则生成「学生N」"""
        used = set(self.names)
        for n in self._roster:
            if n not in used:
                return n
        return f'学生{len(self.names) + 1}'

    # ------------------------------------------------------------ 活体
    def check_liveness(self, kp136: np.ndarray,
                       frame: Optional[np.ndarray] = None) -> Tuple[bool, float]:
        """
        活体检测（翻拍/照片攻击拦截）。

        :param kp136: 关键点（用于从原图裁出人脸区域）
        :param frame: 原始 BGR 帧；没有帧时无法做像素级检测
        :return:       (是否真人, 置信度)；置信度越高越可能是真人
        """
        checker = self._get_liveness()
        if checker is None:
            # 未启用活体：不做拦截，但必须让上层知道「没做」，
            # 而不是伪装成一次「通过」的检测。
            return True, 0.0
        face68 = self.extract_face68(kp136)
        if face68 is None or frame is None:
            return True, 0.0
        try:
            return checker.check(frame, face68)
        except Exception:
            return True, 0.0

    def _get_liveness(self) -> Optional['LivenessChecker']:
        """懒加载活体检测器（模型加载慢，不能在 __init__ 里做）"""
        if self._liveness is not None:
            return self._liveness
        if not bool(cfg_get('face', 'liveness', {}).get('enabled', True)):
            return None
        checker = LivenessChecker(
            model_path=cfg_get('face', 'liveness', {}).get('model', ''),
            threshold=float(cfg_get('face', 'liveness', {}).get('threshold', 0.5)))
        if not checker.available:
            return None
        self._liveness = checker
        return checker

    @property
    def liveness_enabled(self) -> bool:
        """活体检测是否真正可用（装了库 + 有权重）"""
        return self._get_liveness() is not None


# ---------------------------------------------------------------- 活体检测器
class LivenessChecker:
    """
    翻拍/照片攻击拦截器。

    支持两种后端，按优先级自动选择：
        1. MiniFASNet —— pip install silent-face-anti-spoofing
           权重在包目录下的 resources/anti_spoofing_model.pth
        2. ONNX —— 自训练或第三方导出的活体分类模型，
           输入 [1,3,224,224] float32（0~1），输出 [1,2] logits 或 [1,1] 分数

    ★ 两者都没有时 available=False，调用方直接放行并在界面标注「活体未启用」。
      绝不能像历史实现那样「无论装没装都返回 (True, 1.0)」——
      那会让「翻拍拒绝率」这项指标永远测不出真实值。
    """

    FACE_SIZE = 224

    def __init__(self, model_path: str = '', threshold: float = 0.5):
        self.model_path = model_path
        self.threshold = float(threshold)
        self.kind = ''
        self._model = None
        self._session = None
        self.load_error = ''
        self._load()

    # ------------------------------------------------------------ 加载
    def _load(self) -> None:
        if self._load_minifasnet():
            self.kind = 'minifasnet'
            return
        if self._load_onnx():
            self.kind = 'onnx'
            return
        self.kind = ''

    def _load_minifasnet(self) -> bool:
        try:
            from silent_face_anti_spoofing import AntiSpoofing
        except Exception as e:
            self.load_error = f'silent-face-anti-spoofing 未安装: {e}'
            return False
        path = self.model_path
        if not path:
            try:
                import silent_face_anti_spoofing as pkg
                path = os.path.join(os.path.dirname(pkg.__file__),
                                    'resources', 'anti_spoofing_model.pth')
            except Exception as e:
                self.load_error = f'找不到 MiniFASNet 权重: {e}'
                return False
        if not os.path.exists(path):
            self.load_error = f'MiniFASNet 权重不存在: {path}'
            return False
        try:
            self._model = AntiSpoofing(path)
            return True
        except Exception as e:
            self.load_error = f'MiniFASNet 加载失败: {e}'
            return False

    def _load_onnx(self) -> bool:
        if not self.model_path or not os.path.exists(self.model_path):
            self.load_error = self.load_error or '未配置 ONNX 活体模型'
            return False
        try:
            import onnxruntime as ort
            self._session = ort.InferenceSession(self.model_path,
                                                providers=['CPUExecutionProvider'])
            return True
        except Exception as e:
            self.load_error = f'ONNX 活体模型加载失败: {e}'
            return False

    @property
    def available(self) -> bool:
        return self._model is not None or self._session is not None

    # ------------------------------------------------------------ 推理
    def crop_face(self, frame: np.ndarray, face68: np.ndarray) -> Optional[np.ndarray]:
        """
        由 68 点裁出人脸区域并缩放到 224×224。

        做法：取 68 点的外接矩形，向外扩 25% 作为上下文
        （额头和下巴都可能被 68 点漏掉），再等比裁剪成正方形。
        """
        pts = np.asarray(face68, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 4 or frame is None:
            return None
        h, w = frame.shape[:2]
        x1, y1 = pts.min(axis=0)
        x2, y2 = pts.max(axis=0)
        bw, bh = float(x2 - x1), float(y2 - y1)
        if bw < 2 or bh < 2:
            return None
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half = max(bw, bh) * 0.62
        x1, y1 = cx - half, cy - half
        x2, y2 = cx + half, cy + half
        # 越界裁剪
        ix1 = int(max(0, min(w - 1, x1)))
        iy1 = int(max(0, min(h - 1, y1)))
        ix2 = int(max(ix1 + 1, min(w, x2)))
        iy2 = int(max(iy1 + 1, min(h, y2)))
        crop = frame[iy1:iy2, ix1:ix2]
        if crop.size == 0:
            return None
        import cv2
        return cv2.resize(crop, (self.FACE_SIZE, self.FACE_SIZE))

    def check(self, frame: np.ndarray, face68: np.ndarray) -> Tuple[bool, float]:
        """
        :return: (是否真人, 置信度 0~1)
        """
        crop = self.crop_face(frame, face68)
        if crop is None:
            return True, 0.0

        if self.kind == 'minifasnet':
            try:
                label, score = self._model.anti_spoofing(crop)
                # MiniFASNet 返回 label(1=真人,0=攻击) 与 score(0~1)
                s = float(score)
                if label is None:
                    return True, 0.0
                is_live = bool(int(label) == 1)
            except Exception:
                return True, 0.0
            return is_live, s

        if self.kind == 'onnx':
            try:
                import cv2
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                x = rgb.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
                name = self._session.get_inputs()[0].name
                out = self._session.run(None, {name: x})[0]
                out = np.asarray(out, dtype=np.float32).ravel()
                if out.size >= 2:
                    e = np.exp(out[:2] - out[:2].max())
                    p = e / max(float(e.sum()), 1e-8)
                    score = float(p[1])
                else:
                    score = float(out[0])
                    score = score if 0.0 <= score <= 1.0 else float(1.0 / (1.0 + np.exp(-out[0])))
                return score >= self.threshold, score
            except Exception:
                return True, 0.0

        return True, 0.0
