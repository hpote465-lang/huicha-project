# -*- coding: utf-8 -*-
"""Prepare ClaBehavior COCO boxes + real RTMW-133 keypoints for HuiCha.

Only unambiguous labels are mapped: write->1, stand->7, raise_hand->8.
The RTMW/COCO-WholeBody order is converted to HuiCha's actual 136-point layout:
0:17 body, 17:38 left hand, 38:59 right hand, 59:127 face, 127:136 extras.
This is NOT the standard Halpe-136 order used by MMPose.
"""
from __future__ import annotations
import argparse, json, random, time
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
from rtmlib import RTMPose

MODEL_URL = ('https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/'
             'rtmw-dw-l-m_simcc-cocktail14_270e-256x192_20231122.zip')
CLASS_MAP = {'write': 1, 'stand': 7, 'raise_hand': 8}
CLASS_NAMES = {1: '低头写字', 7: '起立', 8: '抬手'}


def convert_133_to_huicha136(kp: np.ndarray, score: np.ndarray,
                             bbox_xyxy: np.ndarray) -> np.ndarray:
    """Convert real RTMW-133 predictions; derive only the 9 extension points."""
    out = np.zeros((136, 3), dtype=np.float32)
    out[:17, :2] = kp[:17]
    out[:17, 2] = score[:17]
    out[17:38, :2] = kp[91:112]       # left hand, 21 points
    out[17:38, 2] = score[91:112]
    out[38:59, :2] = kp[112:133]      # right hand, 21 points
    out[38:59, 2] = score[112:133]
    out[59:127, :2] = kp[23:91]       # 68 facial points
    out[59:127, 2] = score[23:91]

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


def load_coco(root: Path, annotation_name: str, image_dir: str, prefix: str):
    data = json.loads((root / 'annotations' / annotation_name).read_text(encoding='utf-8'))
    names = {c['id']: c['name'] for c in data['categories']}
    images = {im['id']: im for im in data['images']}
    grouped = {}
    for ann in data['annotations']:
        cls = CLASS_MAP.get(names[ann['category_id']])
        if cls is None or ann.get('iscrowd', 0):
            continue
        x, y, w, h = ann['bbox']
        if w < 4 or h < 4:
            continue
        grouped.setdefault(ann['image_id'], []).append((cls, ann['bbox']))
    rows = []
    for image_id, anns in grouped.items():
        im = images[image_id]
        rows.append({'prefix': prefix, 'image_dir': image_dir, 'image': im,
                     'annotations': anns, 'stem': prefix + Path(im['file_name']).stem})
    return sorted(rows, key=lambda r: r['stem'])


def split_train_test(rows, seed=20261203):
    """Stratify by the rarest useful behavior present in each image."""
    groups = {'stand': [], 'raise_hand': [], 'write': []}
    for row in rows:
        classes = {c for c, _ in row['annotations']}
        group = 'stand' if 7 in classes else ('raise_hand' if 8 in classes else 'write')
        groups[group].append(row)
    train, test = [], []
    rng = random.Random(seed)
    for group_rows in groups.values():
        rng.shuffle(group_rows)
        n_test = max(1, round(len(group_rows) / 6)) if len(group_rows) > 1 else 0
        test.extend(group_rows[:n_test])
        train.extend(group_rows[n_test:])
    return sorted(train, key=lambda r: r['stem']), sorted(test, key=lambda r: r['stem'])


def class_counts(rows):
    c = Counter()
    for row in rows:
        c.update(cls for cls, _ in row['annotations'])
    return {CLASS_NAMES[k]: int(v) for k, v in sorted(c.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    train_rows = load_coco(root, 'instances_train2017.json', 'train2017', 'tr_')
    val_rows = load_coco(root, 'instances_val2017.json', 'val2017', 'va_')
    train_rows, test_rows = split_train_test(train_rows)
    splits = {'train': train_rows, 'val': val_rows, 'test': test_rows}

    for sub in ['labels/behavior/clabehavior', 'labels/keypoints/clabehavior', 'splits']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    frame_map = {}
    for split, rows in splits.items():
        (out / 'splits' / f'{split}.txt').write_text(
            ''.join(f'labels/behavior/clabehavior/{r["stem"]}.txt\n' for r in rows),
            encoding='utf-8')
        for r in rows:
            frame_map[r['stem']] = {'image_dir': r['image_dir'],
                                    'file_name': r['image']['file_name']}

    print('Loading real RTMW-133 pose model...', flush=True)
    model = RTMPose(MODEL_URL, model_input_size=(192, 256),
                    backend='onnxruntime', device='cpu')
    started = time.time()
    done_people = 0
    for split, rows in splits.items():
        for index, row in enumerate(rows, 1):
            stem = row['stem']
            label_path = out / 'labels/behavior/clabehavior' / f'{stem}.txt'
            kp_path = out / 'labels/keypoints/clabehavior' / f'{stem}.npy'
            image_path = root / row['image_dir'] / row['image']['file_name']
            image = cv2.imread(str(image_path))
            if image is None:
                raise RuntimeError(f'Cannot read {image_path}')
            height, width = image.shape[:2]
            sx, sy = width / row['image']['width'], height / row['image']['height']
            lines, boxes = [], []
            for cls, (x, y, w, h) in row['annotations']:
                x1, y1 = max(0.0, x * sx), max(0.0, y * sy)
                x2, y2 = min(float(width), (x + w) * sx), min(float(height), (y + h) * sy)
                if x2 - x1 < 4 or y2 - y1 < 4:
                    continue
                boxes.append([x1, y1, x2, y2])
                cx, cy = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
                lines.append(f'{cls} {cx:.8f} {cy:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n')
            label_path.write_text(''.join(lines), encoding='utf-8')
            if not boxes:
                continue
            if kp_path.exists():
                people = np.load(kp_path, allow_pickle=False)
                if people.shape == (len(boxes), 136, 3):
                    done_people += len(boxes)
                    continue
            keypoints, scores = model(image, boxes)
            people = np.stack([convert_133_to_huicha136(k, s, np.asarray(b))
                               for k, s, b in zip(keypoints, scores, boxes)])
            np.save(kp_path, people.astype(np.float32))
            done_people += len(boxes)
            if index % 5 == 0 or index == len(rows):
                print(f'{split}: {index}/{len(rows)} images; people={done_people}; '
                      f'elapsed={time.time()-started:.1f}s', flush=True)

    report = {
        'source': 'https://github.com/CCNUZFW/Student-behavior-detection-system/tree/master/dataset/coco',
        'license': 'Upstream license not confirmed; academic/non-commercial verification only',
        'pose_model': MODEL_URL,
        'pose_keypoints': 'Real RTMW-133 predictions, converted to HuiCha custom 136-point order',
        'class_map': CLASS_MAP,
        'excluded_classes': ['read', 'lookup', 'turn_head', 'discuss'],
        'excluded_reason': 'No unambiguous one-to-one mapping to the project label space',
        'splits': {name: {'images': len(rows), 'annotation_counts': class_counts(rows)}
                   for name, rows in splits.items()},
        'total_pose_people': done_people,
        'frame_map': frame_map,
    }
    (out / 'prepare_report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'frame_map'},
                     ensure_ascii=False, indent=2), flush=True)

if __name__ == '__main__':
    main()
