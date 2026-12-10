# -*- coding: utf-8 -*-
"""Run the complete real-video chain and save an annotated anonymous replay."""
from __future__ import annotations
import argparse, json, sys, time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from huicha.pipeline import Pipeline  # noqa: E402
from huicha.perception.keypoint import create_backend  # noqa: E402
from huicha.common.types import BEHAVIORS  # noqa: E402

EN = {0: 'SIT', 1: 'WRITE', 7: 'STAND', 8: 'RAISE HAND'}
BONES = [(0, 5), (0, 6), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
         (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def draw(frame, people):
    out = frame.copy()
    for p in people:
        color = (76, 222, 128) if p.behavior in (1, 7, 8) else (251, 191, 36)
        if len(p.bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in p.bbox]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f'{p.track_id}  {EN.get(p.behavior, "OTHER")}'
            cv2.rectangle(out, (x1, max(0, y1 - 30)),
                          (min(out.shape[1], x1 + 250), y1), (15, 23, 42), -1)
            cv2.putText(out, label, (x1 + 6, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2, cv2.LINE_AA)
        kp = np.asarray(p.kp136, dtype=np.float32)
        for a, b in BONES:
            if kp[a, 2] >= 0.3 and kp[b, 2] >= 0.3:
                cv2.line(out, tuple(kp[a, :2].astype(int)),
                         tuple(kp[b, :2].astype(int)), (56, 189, 248), 2)
        for j in [0, 5, 6, 7, 8, 9, 10, 11, 12]:
            if kp[j, 2] >= 0.3:
                cv2.circle(out, tuple(kp[j, :2].astype(int)), 3, (255, 255, 255), -1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', type=Path, default=ROOT / 'data/raw_videos/classroom_cn.mp4')
    ap.add_argument('--output', type=Path, default=ROOT / 'reports/domestic_classroom_annotated.mp4')
    ap.add_argument('--report', type=Path, default=ROOT / 'reports/domestic_video_e2e.json')
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--max-frames', type=int, default=0)
    args = ap.parse_args()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f'Cannot open {args.video}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'),
                             fps / args.stride, (width, height))
    pipeline = Pipeline(create_backend('rtmw_onnx'), 'real-video')
    behavior_counts = Counter()
    present_counts, inference_times = [], []
    tracks = set()
    attention_values = []
    started = time.perf_counter()
    try:
        for res in pipeline.run_video(str(args.video), max_frames=args.max_frames,
                                      frame_stride=args.stride):
            tick = time.perf_counter()
            rendered = draw(pipeline.last_frame, res.people)
            writer.write(rendered)
            if res.frame_id == 1:
                cv2.imwrite(str(args.output.with_suffix('.jpg')), rendered)
            present_counts.append(res.present)
            inference_times.append(float(getattr(pipeline.backend, 'last_inference_ms', 0)))
            attention_values.extend(p.attention for p in res.people if p.attention > 0)
            for p in res.people:
                tracks.add(p.track_id)
                behavior_counts[p.behavior] += 1
            if res.frame_id % 5 == 0:
                print(f'processed={res.frame_id} video_t={pipeline.stream_time:.1f}s '
                      f'present={res.present} elapsed={time.perf_counter()-started:.1f}s', flush=True)
            # Keep a small amount of render overhead out of the model timing field.
            _ = tick
    finally:
        writer.release()
    wall = time.perf_counter() - started
    report = {
        'source_video': str(args.video),
        'source_reference': 'https://github.com/intel-iot-devkit/sample-videos/blob/master/classroom.mp4',
        'source_frames': source_frames,
        'source_fps': fps,
        'source_duration_s': round(source_frames / fps, 3),
        'resolution': [width, height],
        'frame_stride': args.stride,
        'processed_frames': len(present_counts),
        'backend': getattr(pipeline.backend, 'name', 'unknown'),
        'detector': 'YOLOX-tiny HumanArt ONNX',
        'pose': 'RTMW-DW-L-M Cocktail14 ONNX',
        'keypoint_layout': 'HuiCha custom 136-point order',
        'behavior_weight': str(ROOT / 'backend/weights/behavior.npz'),
        'behavior_ready': pipeline.behavior.ready,
        'anonymous': True,
        'present_min': int(min(present_counts)) if present_counts else 0,
        'present_median': float(np.median(present_counts)) if present_counts else 0,
        'present_max': int(max(present_counts)) if present_counts else 0,
        'unique_track_ids': len(tracks),
        'behavior_counts': {BEHAVIORS[k]: int(v) for k, v in sorted(behavior_counts.items())},
        'mean_model_inference_ms': round(float(np.mean(inference_times)), 2) if inference_times else 0,
        'median_model_inference_ms': round(float(np.median(inference_times)), 2) if inference_times else 0,
        'wall_seconds': round(wall, 3),
        'processed_fps': round(len(present_counts) / wall, 3) if wall else 0,
        'realtime_factor': round((source_frames / fps) / wall, 3) if wall else 0,
        'attention_uncalibrated': True,
        'attention_nonzero_values': len(attention_values),
        'accuracy_claim': False,
        'limitation': 'No per-person behavior ground truth for this video. Results validate execution and data flow, not recognition accuracy or calibrated attention.'
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
