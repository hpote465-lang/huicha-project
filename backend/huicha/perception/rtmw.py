# -*- coding: utf-8 -*-
"""Real top-down person detection + RTMW-133 pose inference.

The project uses a custom 136-point layout, not standard Halpe-136:
17 body + 21 left hand + 21 right hand + 68 face + 9 extensions.
"""
from __future__ import annotations
import time
import numpy as np


DEFAULT_DETECTOR = ('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/'
                    'onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip')
DEFAULT_POSE = ('https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/'
                'rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip')


def rtmw133_to_huicha136(kp: np.ndarray, score: np.ndarray,
                         bbox_xyxy: np.ndarray) -> np.ndarray:
    out = np.zeros((136, 3), dtype=np.float32)
    out[:17, :2], out[:17, 2] = kp[:17], score[:17]
    out[17:38, :2], out[17:38, 2] = kp[91:112], score[91:112]
    out[38:59, :2], out[38:59, 2] = kp[112:133], score[112:133]
    out[59:127, :2], out[59:127, 2] = kp[23:91], score[23:91]

    def midpoint(indices, fallback=0):
        valid = score[indices] >= 0.2
        if np.any(valid):
            ids = np.asarray(indices)[valid]
            return kp[ids].mean(axis=0), float(score[ids].mean())
        return kp[fallback].copy(), float(score[fallback])

    neck, neck_s = midpoint([5, 6])
    hip, hip_s = midpoint([11, 12])
    chest = neck * 0.5 + hip * 0.5
    nose = kp[0]
    head_top = np.array([nose[0], bbox_xyxy[1]], dtype=np.float32)
    extras = [head_top, neck, chest, hip, np.zeros(2), np.zeros(2),
              kp[13], kp[14], nose]
    scores = [min(float(score[0]), 0.5), neck_s, (neck_s + hip_s) / 2,
              hip_s, 0.0, 0.0, float(score[13]), float(score[14]),
              float(score[0])]
    out[127:136, :2] = np.asarray(extras, dtype=np.float32)
    out[127:136, 2] = scores
    return out


class RTMWKeypointBackend:
    """YOLOX person detector + RTMW pose, both executed by ONNX Runtime."""
    name = 'rtmw_onnx'

    def __init__(self, cfg):
        self.cfg = cfg
        self.min_score = float(cfg.get('min_kp_score', 0.25))
        self.last_bboxes = np.empty((0, 4), dtype=np.float32)
        self.last_detection_scores = []
        self.last_inference_ms = 0.0
        self._detector = None
        self._pose = None

    def _build(self):
        if self._pose is not None:
            return
        try:
            from rtmlib import YOLOX, RTMPose
        except ImportError as e:
            raise RuntimeError(
                'RTMW backend requires rtmlib and onnxruntime; '
                'refusing to fall back to MockKeypointBackend') from e
        rc = self.cfg.get('rtmw', {})
        device = str(self.cfg.get('device', 'cpu'))
        if device != 'cpu':
            device = 'cpu'
        self._detector = YOLOX(
            rc.get('detector_model', DEFAULT_DETECTOR),
            model_input_size=tuple(rc.get('det_input_size', [416, 416])),
            score_thr=float(rc.get('det_score_thr', 0.4)),
            backend='onnxruntime', device=device)
        self._pose = RTMPose(
            rc.get('pose_model', DEFAULT_POSE),
            model_input_size=tuple(rc.get('pose_input_size', [192, 256])),
            backend='onnxruntime', device=device)

    def infer(self, frame: np.ndarray) -> np.ndarray:
        self._build()
        started = time.perf_counter()
        height, width = frame.shape[:2]
        rc = self.cfg.get('rtmw', {})
        detections = self._detector(frame)
        if detections is None or len(detections) == 0:
            self.last_bboxes = np.empty((0, 4), dtype=np.float32)
            self.last_detection_scores = []
            self.last_inference_ms = (time.perf_counter() - started) * 1000
            return np.empty((0, 136, 3), dtype=np.float32)

        # rtmlib's human-mode YOLOX returns filtered xyxy boxes only;
        # confidence filtering is performed by YOLOX itself via score_thr.
        boxes = np.asarray(detections, dtype=np.float32).reshape(-1, 4).copy()
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, width - 1)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, height - 1)
        valid = (boxes[:, 2] - boxes[:, 0] >= 12) & (boxes[:, 3] - boxes[:, 1] >= 20)
        boxes = boxes[valid]
        max_persons = int(rc.get('max_persons', 12))
        if len(boxes) > max_persons:
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(areas)[::-1][:max_persons]]
        self.last_bboxes = boxes
        self.last_detection_scores = []
        if len(boxes) == 0:
            self.last_inference_ms = (time.perf_counter() - started) * 1000
            return np.empty((0, 136, 3), dtype=np.float32)

        keypoints, scores = self._pose(frame, boxes.tolist())
        people = np.stack([
            rtmw133_to_huicha136(k, s, box)
            for k, s, box in zip(keypoints, scores, boxes)
        ]).astype(np.float32)
        low = people[:, :, 2] < self.min_score
        people[low, :2] = 0.0
        people[:, :, 2][low] = 0.0
        self.last_inference_ms = (time.perf_counter() - started) * 1000
        return people
