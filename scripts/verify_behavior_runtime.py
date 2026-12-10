# -*- coding: utf-8 -*-
"""Verify the exported behavior.npz through the real backend BehaviorClassifier."""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'backend'))
from huicha.decision.behavior import BehaviorClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=ROOT / 'data/clabehavior-ready')
    ap.add_argument('--weights', type=Path, default=ROOT / 'backend/weights/behavior.npz')
    ap.add_argument('--report', type=Path, default=ROOT / 'reports/behavior_runtime_check.json')
    args = ap.parse_args()
    clf = BehaviorClassifier(str(args.weights))
    if not clf.ready:
        raise SystemExit('BehaviorClassifier failed to load the exported weights')
    y, pred, examples = [], [], []
    split_file = args.data / 'splits/test.txt'
    for rel in split_file.read_text(encoding='utf-8').splitlines():
        stem = Path(rel).stem
        labels = (args.data / 'labels/behavior/clabehavior' / f'{stem}.txt')
        people = args.data / 'labels/keypoints/clabehavior' / f'{stem}.npy'
        rows = [line.split() for line in labels.read_text(encoding='utf-8').splitlines() if line.strip()]
        kps = __import__('numpy').load(people, allow_pickle=False)
        if len(rows) != len(kps):
            raise RuntimeError(f'Label/person count mismatch: {stem}')
        for row, kp in zip(rows, kps):
            truth = int(row[0])
            result = clf.predict(kp)
            y.append(truth)
            pred.append(result.label_id)
            if len(examples) < 6:
                examples.append({'sample': stem, 'truth': truth,
                                 'predicted': result.label_id, 'label': result.label,
                                 'probability': round(result.prob, 6)})
    report = {
        'backend_class': 'huicha.decision.behavior.BehaviorClassifier',
        'weights': str(args.weights),
        'ready': clf.ready,
        'weight_shape': list(clf.W.shape),
        'test_samples': len(y),
        'top1_accuracy': round(sum(a == b for a, b in zip(y, pred)) / len(y), 6),
        'predicted_class_counts': {str(k): v for k, v in sorted(Counter(pred).items())},
        'all_predictions_in_three_supported_classes': set(pred).issubset({1, 7, 8}),
        'examples': examples,
        'scope': 'Runtime loading and inference check only; not a 15-class capability claim',
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
