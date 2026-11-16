# -*- coding: utf-8 -*-
"""
cli.py —— 命令行入口

    python -m huicha.cli infer  --video a.mp4 --out out/            # 推理出结果
    python -m huicha.cli demo   --port 8000 --autostart             # 启动演示服务
    python -m huicha.cli train  --data data/splits --out weights/   # 训练行为分类器
    python -m huicha.cli eval   --attention data/labels/attention    # 一键评测
    python -m huicha.cli export --weights weights/ --format onnx    # 导出
    python -m huicha.cli bench  --frames 200                        # 帧率分解
    python -m huicha.cli calib  --samples data/calib/                # 阈值标定
    python -m huicha.cli config --show                             # 查看当前阈值
    python -m huicha.cli doctor                                     # 环境自检
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

#: 项目根目录（backend/ 的上一层）
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
#: scripts/ 目录
SCRIPTS_DIR = os.path.join(ROOT, 'scripts')


def _utf8() -> None:
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def _scripts_python() -> str:
    """
    找得到能跑 scripts/ 的解释器。

    scripts/ 依赖 numpy + sklearn，演示服务依赖 fastapi，
    两边的依赖集合不一定装在同一个环境里。
    """
    for cand in (sys.executable,
                 r'D:\yolo_env\Scripts\python.exe',
                 os.path.join(ROOT, '.venv', 'Scripts', 'python.exe')):
        if not cand or not os.path.exists(cand):
            continue
        try:
            import subprocess as sp
            r = sp.run([cand, '-c', 'import numpy, sklearn'],
                       capture_output=True, timeout=30)
            if r.returncode == 0:
                return cand
        except Exception:
            continue
    return sys.executable


def _run_script(name: str, extra: list) -> int:
    """调用 scripts/ 下的脚本"""
    path = os.path.join(SCRIPTS_DIR, name)
    if not os.path.exists(path):
        print(f'[错误] 找不到脚本：{path}')
        return 1
    py = _scripts_python()
    cmd = [py, path] + extra
    print('执行：' + ' '.join(cmd))
    env = dict(os.environ)
    # ★ 机器上 PYTHONHOME 被污染成了别的 Python 的路径，
    #   不清掉会报 "SRE module mismatch"，脚本根本起不来。
    env.pop('PYTHONHOME', None)
    env.pop('PYTHONPATH', None)
    try:
        return subprocess.call(cmd, env=env)
    except Exception as e:
        print(f'[错误] 执行失败：{e!r}')
        return 1


# ==================================================================
# 子命令
# ==================================================================
def cmd_infer(args) -> int:
    from huicha.pipeline import Pipeline
    p = Pipeline()
    os.makedirs(args.out, exist_ok=True)
    n = 0
    t0 = time.time()
    for res in p.run_video(args.video, args.max_frames):
        n += 1
        if n % 30 == 0:
            print(f'  帧 {n:5d}  在场 {res.present:2d} 人  '
                  f'FPS {res.fps:5.1f}  事件 {len(res.events)}')
    with open(os.path.join(args.out, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump({'frames': n, 'fps': p.snapshot()['fps'],
                   'attendance': p.attendance_rows(),
                   'events': [e.to_dict() for e in p.events]}, f,
                  ensure_ascii=False, indent=2)
    print(f'完成：{n} 帧，耗时 {time.time() - t0:.1f}s，结果写入 {args.out}/result.json')
    return 0


def cmd_demo(args) -> int:
    import uvicorn
    sys.path.insert(0, ROOT)
    from server import app, RUNTIME
    if args.autostart:
        RUNTIME.start(source=args.source)
    print(f'演示服务启动中…  http://{args.host}:{args.port}')
    uvicorn.run(app, host=args.host, port=args.port, log_level='info')
    return 0


def cmd_config(args) -> int:
    from huicha.common import config as cfg
    if args.show:
        print(json.dumps(cfg.all_thresholds(), ensure_ascii=False, indent=2))
        return 0
    if args.set:
        pairs = dict(p.split('=', 1) for p in args.set)
        cfg.save_calib(pairs)
        print(f'已更新：{pairs}')
        return 0
    print('用法：--show 查看；--set key=value 修改（如 --set gaze_gate=38.2）')
    return 1


def cmd_train(args) -> int:
    """训练 15 类行为分类器（转调 scripts/train_behavior.py）"""
    extra = ['--splits', args.data,
             '--out', args.out,
             '--report', args.report]
    if args.max_iter:
        extra += ['--max-iter', str(args.max_iter)]
    return _run_script('train_behavior.py', extra)


def cmd_calib(args) -> int:
    """阈值标定（转调 scripts/calibrate.py）"""
    extra = ['--samples', args.samples,
             '--config', args.config,
             '--report', args.report]
    if args.write:
        extra.append('--write')
    if args.room:
        extra += ['--room', args.room]
    return _run_script('calibrate.py', extra)


def cmd_export(args) -> int:
    """导出模型（ONNX / TensorRT engine / 权重副本）"""
    fmt = args.format.lower()

    if fmt == 'npz':
        # 行为分类器权重：复制一份到目标位置并校验维度
        import numpy as np
        src = args.weights
        if not os.path.exists(src):
            print(f'[错误] 找不到权重文件：{src}')
            return 1
        z = np.load(src, allow_pickle=False)
        for k in ('W', 'b'):
            if k not in z:
                print(f'[错误] 权重文件缺少 {k}：{src}')
                return 1
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        np.savez_compressed(args.output, **{k: z[k] for k in z.files})
        print(f'已导出：{args.output}  W{z["W"].shape} b{z["b"].shape}')
        return 0

    if fmt == 'onnx':
        return _export_onnx(args)

    if fmt == 'engine':
        return _export_engine(args)

    print(f'[错误] 不支持的格式：{args.format}（可选 onnx / engine / npz）')
    return 1


def _export_onnx(args) -> int:
    """把 RTMPose 关键点模型导出成 ONNX"""
    try:
        import torch
    except Exception as e:
        print(f'[错误] 未安装 PyTorch：{e}')
        return 1
    model_cfg = args.model_config or 'configs/rtmpose/halpe136/rtmpose-m_8xb256-420e_coco-256x192.py'
    model_cfg = model_cfg if os.path.isabs(model_cfg) else os.path.join(ROOT, model_cfg)
    if not os.path.exists(model_cfg):
        print(f'[错误] 找不到模型配置：{model_cfg}')
        print('       可用 --model-config 指定绝对路径')
        return 1
    if not os.path.exists(args.weights):
        print(f'[错误] 找不到权重：{args.weights}')
        return 1
    try:
        from mmpose.registry import init_default_scope
        init_default_scope('mmpose')
        from mmpose.apis import init_model
        model = init_model(model_cfg, checkpoint=args.weights, device='cpu')
        model.eval()
    except Exception as e:
        print(f'[错误] 加载 RTMPose 失败：{e!r}')
        print('       确认已安装 mmengine/mmcv/mmdet/mmpose，且权重与配置匹配')
        return 1

    h, w = args.height, args.width
    dummy = torch.zeros(1, 3, h, w, dtype=torch.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    try:
        torch.onnx.export(
            model, dummy, args.output,
            input_names=['images'], output_names=['output'],
            dynamic_axes={'images': {0: 'batch'}, 'output': {0: 'batch'}},
            opset_version=args.opset, do_constant_folding=True)
    except Exception as e:
        print(f'[错误] ONNX 导出失败：{e!r}')
        return 1
    print(f'已导出 ONNX：{args.output}（输入 1×3×{h}×{w}，opset {args.opset}）')
    print('下一步生成 engine：')
    print(f'  trtexec --onnx={args.output} --saveEngine={args.output}.engine --fp16')
    return 0


def _export_engine(args) -> int:
    """用 trtexec 把 ONNX 转成 TensorRT engine"""
    if not os.path.exists(args.onnx):
        print(f'[错误] 找不到 ONNX：{args.onnx}')
        return 1
    out = args.output or (args.onnx + '.engine')
    cmd = ['trtexec', f'--onnx={args.onnx}', f'--saveEngine={out}',
           f'--fp16' if args.precision == 'fp16' else '--int8']
    if args.calib:
        cmd.append(f'--calib={args.calib}')
    exe = _which('trtexec')
    if not exe:
        print('[提示] PATH 里没有 trtexec，请手动执行下面的命令：')
        print('  ' + ' '.join(cmd))
        return 0
    print('执行：' + ' '.join(cmd))
    try:
        return subprocess.call(cmd)
    except Exception as e:
        print(f'[错误] trtexec 执行失败：{e!r}')
        return 1


def _which(name: str):
    from shutil import which
    return which(name)


def cmd_bench(args) -> int:
    import numpy as np
    from huicha.pipeline import Pipeline
    p = Pipeline()
    blank = np.zeros((args.height, args.width, 3), dtype=np.uint8)
    for _ in range(args.warmup):
        p.process_frame(blank)
    t0 = time.time()
    n = args.frames
    for _ in range(n):
        p.process_frame(blank)
    dt = time.time() - t0
    print(f'{n} 帧耗时 {dt:.3f}s  平均 {dt / n * 1000:.2f} ms/帧  FPS {n / dt:.1f}')
    print(f'后端：{p.backend.name}   行为权重就绪：{p.behavior.ready}')
    return 0


def cmd_doctor(args) -> int:
    """环境自检：把「配了但没装」「配了但没权重」这类问题一次暴露出来"""
    import importlib
    print('=' * 62)
    print('慧察环境自检')
    print('=' * 62)

    print('\n[解释器]')
    print(f'  {sys.version.split()[0]}  {sys.executable}')

    print('\n[依赖]')
    for mod, why in (('numpy', '数值计算'), ('cv2', '视频/图像'),
                     ('yaml', '配置'), ('fastapi', '演示服务'),
                     ('uvicorn', '演示服务'), ('sklearn', '训练行为模型'),
                     ('scipy', '统计'), ('torch', 'PyTorch 推理'),
                     ('onnxruntime', 'ONNX 推理'), ('tensorrt', 'TensorRT 推理'),
                     ('face_recognition', '人脸识别'),
                     ('silent_face_anti_spoofing', '活体检测'),
                     ('mmpose', '关键点模型'), ('mmcv', '关键点模型')):
        try:
            importlib.import_module(mod)
            print(f'  [OK]   {mod:28s} {why}')
        except Exception:
            print(f'  [缺]   {mod:28s} {why}')

    print('\n[配置与权重]')
    from huicha.common import config as cfg
    for key, path in (('keypoint.weights', cfg.get('keypoint', 'weights')),
                      ('behavior.weights', cfg.get('behavior', 'weights')),
                      ('face.facebank', cfg.get('face', 'facebank'))):
        p = path if os.path.isabs(path) else os.path.join(ROOT, 'backend', path)
        p2 = path if os.path.isabs(path) else os.path.join(ROOT, path)
        ok = os.path.exists(p) or os.path.exists(p2)
        print(f'  [{"有" if ok else "无"}] {key:20s} {path}')

    print('\n[运行时]')
    try:
        from huicha.pipeline import Pipeline
        p = Pipeline()
        print(f'  关键点后端   : {p.backend.name}')
        print(f'  行为权重就绪 : {p.behavior.ready}')
        print(f'  活体检测可用 : {p.face.liveness_enabled}')
        print(f'  人脸识别模式 : {p.face.mode}')
    except Exception as e:
        print(f'  [错误] 管线初始化失败：{e!r}')

    print('\n[接口]')
    print('  演示服务需要 fastapi + uvicorn；缺了只能跑命令行。')
    print('=' * 62)
    return 0


# ==================================================================
# 真评测
# ==================================================================
def cmd_eval(args) -> int:
    """
    一键评测。

    三个维度（有多少数据评多少，没数据就明确跳过）：
      1. 专注度等级一致性 κ / 相关系数
      2. 15 类行为 Top-1 准确率与关键类召回
      3. 注意力分散事件的 P/R/F1 与误报率
    """
    from huicha.eval import metrics
    report: dict = {}

    if args.attention:
        report['attention'] = _eval_attention(args, metrics)
    if args.behavior:
        report['behavior'] = _eval_behavior(args, metrics)
    if not report:
        print('[提示] 没有指定评测数据。用 --attention <目录> 或 --behavior <目录>')
        print('       可用目录：data/labels/attention/  data/labels/behavior/')
        return 1

    out = args.out or os.path.join(ROOT, 'reports', 'eval.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f'\n评测报告写入 {out}')
    print(json.dumps(report, ensure_ascii=False, indent=2)[:2000])
    return 0


def _eval_attention(args, metrics) -> dict:
    """专注度等级一致性"""
    import numpy as np
    from huicha.assessment.attention import AttentionScorer
    from huicha.assessment.pose import PoseEstimator

    root = args.attention
    if not os.path.isdir(root):
        print(f'[跳过] 专注度标注目录不存在：{root}')
        return {'skipped': f'目录不存在：{root}'}

    scorer = AttentionScorer()
    pose = PoseEstimator()
    kp_root = args.keypoints
    if not os.path.isabs(kp_root):
        kp_root = os.path.join(ROOT, kp_root)

    pred_scores: list = []
    gt_scores: list = []
    pred_levels: list = []
    gt_levels: list = []
    used = 0
    missing = 0

    for csv_path in sorted(_list_files(root, '.csv')):
        video = os.path.splitext(os.path.basename(csv_path))[0]
        rows = []
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            for line in f:
                parts = [x.strip() for x in line.strip().split(',')]
                if len(parts) < 2:
                    continue
                try:
                    idx = int(float(parts[0]))
                except ValueError:
                    continue          # 表头
                score = float(parts[1]) if len(parts) > 1 else 0.0
                level = int(float(parts[2])) if len(parts) > 2 else -1
                rows.append((idx, score, level))
        if not rows:
            continue
        w, h = _video_size(args, root, video)
        for idx, gscore, glevel in rows:
            npy = os.path.join(kp_root, video, f'frame_{idx:06d}.npy')
            if not os.path.exists(npy):
                npy = os.path.join(kp_root, video, f'frame_{idx + 1:06d}.npy')
            if not os.path.exists(npy):
                missing += 1
                continue
            kp = np.load(npy)
            if kp.ndim != 2 or kp.shape[0] < 136:
                missing += 1
                continue
            face68 = pose.extract_face68(kp)
            g = pose.solve_gaze(kp, w, h)
            if face68 is None or g is None:
                missing += 1
                continue
            att = scorer.score(face68, g['pitch'])
            if att is None:
                missing += 1
                continue
            pred_scores.append(att.score)
            gt_scores.append(gscore)
            pred_levels.append(att.level)
            gt_levels.append(glevel if glevel >= 0 else 0)
            used += 1

    if not used:
        return {'skipped': f'没有可用的样本（缺关键点 {missing} 条）'}
    res = metrics.summarize_attention(pred_scores, gt_scores,
                                       pred_levels, gt_levels, n_levels=4)
    res['used'] = used
    res['missing'] = missing
    res['kappa_linear'] = metrics.cohens_kappa(gt_levels, pred_levels,
                                                n_classes=4, weights='linear')
    print(f'[专注度] 样本 {used} 条（缺 {missing} 条）  '
          f'κ={res["kappa"]:.3f}  pearson={res["pearson"]:.3f}  '
          f'spearman={res["spearman"]:.3f}')
    return res


def _eval_behavior(args, metrics) -> dict:
    """15 类行为 Top-1 与关键类召回"""
    import numpy as np
    from huicha.common.types import BEHAVIORS, KP_BODY
    from huicha.common.geometry import bbox_from_kp
    from huicha.decision.behavior import BehaviorClassifier

    root = args.behavior
    if not os.path.isdir(root):
        print(f'[跳过] 行为标注目录不存在：{root}')
        return {'skipped': f'目录不存在：{root}'}

    clf = BehaviorClassifier(args.behavior_weights)
    if not clf.ready:
        return {'skipped': f'行为权重未就绪：{args.behavior_weights}'}

    kp_root = args.keypoints
    if not os.path.isabs(kp_root):
        kp_root = os.path.join(ROOT, kp_root)

    y_true: list = []
    y_pred: list = []
    matched = 0
    unmatched = 0
    for txt in _list_files(root, '.txt'):
        video = os.path.basename(os.path.dirname(txt))
        stem = os.path.splitext(os.path.basename(txt))[0]
        npy = os.path.join(kp_root, video, f'{stem}.npy')
        if not os.path.exists(npy):
            unmatched += 1
            continue
        kp = np.load(npy)
        if kp.ndim != 2 or kp.shape[0] < 136:
            unmatched += 1
            continue
        boxes = []
        for line in open(txt, 'r', encoding='utf-8'):
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                cls = int(float(parts[0]))
                cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            except ValueError:
                continue
            boxes.append((cls, cx, cy, bw, bh))
        if not boxes:
            continue
        people = _split_people(kp)
        for cls, cx, cy, bw, bh in boxes:
            pb = _bbox_to_px(cx, cy, bw, bh, kp)
            best, biou = None, 0.0
            for pb2 in people:
                i = _iou(pb, pb2)
                if i > biou:
                    best, biou = pb2, i
            if best is None or biou < args.iou:
                unmatched += 1
                continue
            idx = people.index(best)
            pred = clf.predict(kp[idx])
            y_true.append(cls)
            y_pred.append(pred.label_id)
            matched += 1

    if not matched:
        return {'skipped': f'没有匹配上的样本（未匹配 {unmatched} 条）'}
    res = metrics.summarize_behavior(y_true, y_pred, BEHAVIORS)
    res['matched'] = matched
    res['unmatched'] = unmatched
    print(f'[行为] 匹配 {matched} 条（未匹配 {unmatched} 条）  '
          f'Top-1={res["top1"] * 100:.1f}%  '
          f'关键类召回={res["key_class_recall"] * 100:.1f}%')
    return res


def _split_people(kp) -> list:
    """把 136 点拆成「每个人」的框（多人时按躯干聚类，这里用简单聚类）"""
    import numpy as np
    from huicha.common.geometry import bbox_from_kp
    from huicha.common.types import KP_BODY
    if kp.shape[0] < 136:
        return []
    # 仿真/单人帧：整段就是一个人
    # 多人帧：按躯干点在 x 上的间隙切分
    body = kp[:17, :2]
    if body[:, 0].max() - body[:, 0].min() < 200:
        return [bbox_from_kp(kp)]
    order = np.argsort(body[:, 0])
    groups = []
    cur = [order[0]]
    for i in order[1:]:
        if abs(body[i][0] - body[cur[-1]][0]) > 80:
            groups.append(cur)
            cur = []
        cur.append(i)
    groups.append(cur)
    out = []
    for g in groups:
        idx = list(g)
        out.append(bbox_from_kp(kp[idx] if len(idx) > 1 else kp))
    return out


def _bbox_to_px(cx, cy, bw, bh, kp) -> tuple:
    """归一化 YOLO 框 → 像素框（用关键点范围推断图像尺寸）"""
    import numpy as np
    w = float(kp[:, 0].max() - kp[:, 0].min())
    h = float(kp[:, 1].max() - kp[:, 1].min())
    return (cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2)


def _iou(a, b) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    sa = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    sb = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (sa + sb - inter)


def _list_files(root: str, ext: str) -> list:
    out = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(ext):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def _video_size(args, root: str, video: str):
    """取视频分辨率（优先读视频，读不到用命令行参数）"""
    raw = os.path.join(ROOT, 'data', 'raw_videos', f'{video}.mp4')
    if os.path.exists(raw):
        try:
            import cv2
            cap = cv2.VideoCapture(raw)
            if cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or args.width
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or args.height
                cap.release()
                return w, h
        except Exception:
            pass
    return args.width, args.height


# ==================================================================
def main(argv=None) -> int:
    _utf8()
    ap = argparse.ArgumentParser(prog='huicha', description='慧察课堂行为智能感知平台')
    sub = ap.add_subparsers(dest='cmd')

    p = sub.add_parser('infer', help='推理视频并输出结果')
    p.add_argument('--video', required=True)
    p.add_argument('--out', default='out')
    p.add_argument('--max-frames', type=int, default=0)
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser('demo', help='启动演示服务')
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--autostart', action='store_true')
    p.add_argument('--source', default='mock', choices=['mock', 'upload', 'camera'])
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser('config', help='查看/修改阈值配置')
    p.add_argument('--show', action='store_true')
    p.add_argument('--set', nargs='*', help='key=value 形式，如 gaze_gate=35.0')
    p.set_defaults(func=cmd_config)

    p = sub.add_parser('train', help='训练 15 类行为分类器')
    p.add_argument('--data', default='data/splits', help='划分文件目录')
    p.add_argument('--out', default='backend/weights/behavior.npz')
    p.add_argument('--report', default='reports/behavior_train.json')
    p.add_argument('--max-iter', type=int, default=0)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser('calib', help='阈值标定')
    p.add_argument('--samples', default='data/calib')
    p.add_argument('--config', default='backend/configs/calib.yaml')
    p.add_argument('--report', default='reports/calibration.json')
    p.add_argument('--room', default='')
    p.add_argument('--write', action='store_true', help='真正写回 calib.yaml')
    p.set_defaults(func=cmd_calib)

    p = sub.add_parser('eval', help='评测（专注度 κ / 行为准确率 / 事件指标）')
    p.add_argument('--attention', default='', help='专注度标注目录')
    p.add_argument('--behavior', default='', help='行为标注目录')
    p.add_argument('--keypoints', default='data/labels/keypoints')
    p.add_argument('--behavior-weights', default='backend/weights/behavior.npz')
    p.add_argument('--iou', type=float, default=0.3)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--out', default='')
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser('export', help='导出模型')
    p.add_argument('--format', default='onnx', choices=['onnx', 'engine', 'npz'])
    p.add_argument('--weights', default='backend/weights/rtmpose-m_136.pth')
    p.add_argument('--model-config', default='')
    p.add_argument('--onnx', default='backend/weights/rtmpose-m_136.onnx')
    p.add_argument('--output', default='')
    p.add_argument('--width', type=int, default=640)
    p.add_argument('--height', type=int, default=640)
    p.add_argument('--opset', type=int, default=11)
    p.add_argument('--precision', default='fp16', choices=['fp16', 'int8'])
    p.add_argument('--calib', default='', help='INT8 校准缓存')
    p.set_defaults(func=cmd_export)

    p = sub.add_parser('bench', help='帧率自测')
    p.add_argument('--frames', type=int, default=100)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser('doctor', help='环境自检')
    p.set_defaults(func=cmd_doctor)

    args = ap.parse_args(argv)
    if not getattr(args, 'func', None):
        ap.print_help()
        return 1
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())
