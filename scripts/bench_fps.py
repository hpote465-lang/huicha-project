# -*- coding: utf-8 -*-
"""
bench_fps.py —— 实时处理帧率分解基准测试

用途
    申请书里有一项指标是「实时处理帧率 ≥ 10/15 FPS」。这个脚本把
    一帧的处理时间**按模块拆开**，回答「时间到底花在哪」：
        1. 关键点推理   perception/keypoint.py::KeypointBackend.infer
        2. 跟踪         perception/tracker.py::Tracker.update
        3. 姿态解算     assessment/pose.py::PoseEstimator.solve_gaze
        4. 专注度评估   assessment/attention.py::AttentionScorer.score
        5. 行为分类     decision/behavior.py::BehaviorClassifier.predict
        6. 人脸识别     perception/face.py::FaceIdentifier.identify
        7. 注意力分散   decision/dispersion.py::DispersionDetector.detect
        8. 其余开销     端到端总时间减去以上各项
    每一项都单独计时，给出 ms/帧、占比、p95（95 分位），
    便于直接看出「该优化哪里」。

    ★ 每个环节的 ms/帧 是**每帧摊销成本**（全量耗时中位数 × 占空比）：
      管线里姿态解算/专注度隔 2 帧跑一次、人脸识别隔 5 帧跑一次，
      不折算的话各环节加起来会超过端到端总时间，占比全是废话。
    ★ 占比的分母是端到端**平均每帧耗时**（不是中位数）：
      管线耗时分布是双峰的（跑姿态解算的帧贵、不跑的帧便宜），
      中位数会落在便宜帧上，与摊销成本不同量纲。

    ★ 为什么先 warmup 再计时：
      首次推理会触发模型加载、显存/内存分配、缓存预热，
      这部分是一次性开销，混进统计会让帧率数字严重失真
      （实测首帧常常比稳态慢几十倍）。
    ★ 为什么同时报中位数、均值与 p95：
      单帧偶尔被 GC、调度抢占打断会造成极端离群值；
      中位数代表「常态帧」，p95 代表「最差的那 5% 帧」，
      实时性承诺应当以 p95 为准；
      均值则是分解表的对账基准（各环节摊销成本之和要对得上它）。

输入
    --video    可选，真实视频路径；不给就用仿真帧（MockKeypointBackend）
    --frames   计时重复次数，默认 200
    --warmup   预热次数，默认 20
    --width    仿真画面宽度，默认 1280
    --height   仿真画面高度，默认 720
    --people   仿真人数，默认 11
    --out      JSON 报告输出路径，默认 reports/bench_fps.json
    --markdown 可选，额外输出一份 Markdown 报告
    --backend  关键点后端：mock / mmpose，默认 mock

输出
    终端        一张对齐的表：环节 / ms/帧 / 占比 / p95，以及端到端 FPS
    reports/bench_fps.json   完整数据（含环境信息、每个环节的统计量）
    --markdown 指定的 Markdown 报告

用法示例
    # 用仿真帧跑一次完整分解（默认参数）
    python D:\\huicha-project\\scripts\\bench_fps.py

    # 在真视频上测，重复 500 次
    python D:\\huicha-project\\scripts\\bench_fps.py \\
        --video D:\\huicha-project\\data\\raw_videos\\class01.mp4 --frames 500

    # 换成 RTMPose 后端并同时出 Markdown 报告
    python D:\\huicha-project\\scripts\\bench_fps.py \\
        --backend mmpose --markdown D:\\huicha-project\\reports\\bench_fps.md
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import json
import platform
import statistics
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:
    sys.exit('[错误] 缺少 numpy，请使用 D:\\yolo_env\\Scripts\\python.exe 运行本脚本')

#: 项目根目录（本脚本位于 <root>/scripts/ 下）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
#: 后端包所在目录，需要放进 sys.path 才能 import huicha.*
BACKEND_DIR = PROJECT_ROOT / 'backend'
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from huicha.assessment.attention import AttentionScorer          # noqa: E402
from huicha.common.config import get as cfg_get                  # noqa: E402
from huicha.assessment.pose import PoseEstimator                # noqa: E402
from huicha.decision.behavior import BehaviorClassifier          # noqa: E402
from huicha.decision.dispersion import DispersionDetector      # noqa: E402
from huicha.perception.face import FaceIdentifier               # noqa: E402
from huicha.perception.keypoint import (                        # noqa: E402
    KeypointBackend, MockKeypointBackend, MMPoseKeypointBackend)
from huicha.perception.tracker import Tracker                   # noqa: E402
from huicha.pipeline import Pipeline                            # noqa: E402

#: 环节的显示名与模块定位（报告与表格共用同一份定义，避免两处不一致）
STAGE_DEFS: List[Tuple[str, str]] = [
    ('关键点推理', 'perception/keypoint.py::KeypointBackend.infer'),
    ('跟踪', 'perception/tracker.py::Tracker.update'),
    ('姿态解算', 'assessment/pose.py::PoseEstimator.solve_gaze'),
    ('专注度评估', 'assessment/attention.py::AttentionScorer.score'),
    ('行为分类', 'decision/behavior.py::BehaviorClassifier.predict'),
    ('人脸识别', 'perception/face.py::FaceIdentifier.identify'),
    ('注意力分散判定', 'decision/dispersion.py::DispersionDetector.detect'),
]


# ---------------------------------------------------------------- 统计工具
def percentile(values: Sequence[float], q: float) -> float:
    """
    线性插值分位数（q 取 0~100）。

    为什么不用 numpy.percentile：这里样本量小且要保证任何 Python 环境
    都能跑，纯标准库实现更稳，也避免 numpy 2.x 在空数组上的行为差异。
    """
    if not values:
        return 0.0
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    pos = (len(s) - 1) * (q / 100.0)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def summarize(samples: Sequence[float]) -> Dict[str, float]:
    """把一组耗时样本压成统计量"""
    if not samples:
        return {'count': 0, 'median_ms': 0.0, 'mean_ms': 0.0,
                'p95_ms': 0.0, 'min_ms': 0.0, 'max_ms': 0.0}
    return {
        'count': len(samples),
        'median_ms': round(statistics.median(samples), 4),
        'mean_ms': round(statistics.fmean(samples), 4),
        'p95_ms': round(percentile(samples, 95), 4),
        'min_ms': round(min(samples), 4),
        'max_ms': round(max(samples), 4),
    }


def time_calls(fn: Callable[[], Any], repeats: int,
               warmup: int) -> List[float]:
    """
    计时调用 fn，返回每次调用的毫秒数。

    ★ 先跑 warmup 次再开始计时：第一次调用往往包含懒加载、
      内存分配、缓存预热等一次性开销，不排除会让统计失真。
    """
    for _ in range(max(0, warmup)):
        fn()
    out: List[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000.0)
    return out


# ---------------------------------------------------------------- 环境信息
def cuda_status() -> Dict[str, Any]:
    """
    探测 CUDA 是否可用。

    ★ 不 import torch：本项目约定禁止 torch 依赖，而且本机多半没装。
      这里用 cv2.cuda 的存在性与设备数来间接判断 —— cv2 是必装依赖，
      比 try-import torch 更轻量也更符合「部署环境」的实际情况。
    """
    info: Dict[str, Any] = {'cuda_available': False, 'device_count': 0,
                            'opencv_cuda': False}
    try:
        import cv2
        if hasattr(cv2, 'cuda'):
            info['opencv_cuda'] = True
            try:
                info['device_count'] = int(cv2.cuda.getCudaEnabledDeviceCount())
                info['cuda_available'] = info['device_count'] > 0
            except Exception:
                info['device_count'] = 0
    except Exception:
        pass
    return info


def environment_info(keypoint_backend: KeypointBackend,
                     behavior: BehaviorClassifier,
                     face: FaceIdentifier) -> Dict[str, Any]:
    """汇总运行环境与依赖就绪状态，写进 JSON 报告"""
    info: Dict[str, Any] = {
        'python_version': platform.python_version(),
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'processor': platform.processor() or '未知',
    }
    try:
        import numpy
        info['numpy_version'] = numpy.__version__
    except Exception:
        info['numpy_version'] = '未安装'
    try:
        import cv2
        info['opencv_version'] = cv2.__version__
    except Exception:
        info['opencv_version'] = '未安装'
    for mod in ('yaml', 'sklearn', 'scipy', 'torch'):
        try:
            m = __import__(mod)
            info[f'{mod}_version'] = getattr(m, '__version__', '已安装')
        except Exception:
            info[f'{mod}_version'] = '未安装'
    info.update(cuda_status())
    info['keypoint_backend'] = keypoint_backend.name
    info['keypoint_backend_available'] = bool(keypoint_backend.available)
    info['behavior_weights_ready'] = bool(behavior.ready)
    info['behavior_weights_path'] = behavior.weights_path
    info['face_mode'] = face.mode
    info['face_bank_size'] = len(face.names)
    info['face_liveness_enabled'] = bool(face.liveness_enabled)
    return info


# ---------------------------------------------------------------- 素材准备
def build_backend(kind: str, n_people: int,
                  frame_size: Tuple[int, int]) -> Tuple[KeypointBackend, str]:
    """
    创建关键点后端。

    :return: (后端实例, 说明文字)
    """
    w, h = frame_size
    if kind == 'mmpose':
        backend = MMPoseKeypointBackend()
        if backend.available:
            return backend, 'MMPose 真实后端已就绪'
        reason = backend.load_error or '未知原因'
        fallback = MockKeypointBackend(n_people=n_people, frame_size=(h, w))
        return fallback, f'MMPose 不可用（{reason}），已回落到 Mock 仿真后端'
    return MockKeypointBackend(n_people=n_people, frame_size=(h, w)), 'Mock 仿真后端'


def make_sim_frame(width: int, height: int) -> np.ndarray:
    """
    造一张「有内容」的仿真帧。

    ★ 为什么要造纹理而不是全黑：
      Mock 后端不看像素，但真实后端（mmpose）要看。
      全黑图在真实模型上会因为找不到人体而返回 0 个检测框，
      测出来的「关键点推理耗时」完全不代表真实负载。
      这里画几个色块 + 噪声，保证检测器有东西可找。
    """
    rng = np.random.RandomState(20261027)
    frame = np.full((height, width, 3), 60, dtype=np.uint8)
    # 模拟课桌与窗：给检测器提供边缘和纹理
    for i in range(6):
        x0 = int(width * (0.05 + 0.16 * i))
        cv_color = (40 + i * 25, 90, 150 - i * 15)
        frame[int(height * 0.55):int(height * 0.80), x0:x0 + int(width * 0.12)] = cv_color
    frame[:int(height * 0.18), :] = (140, 130, 120)
    frame += rng.randint(0, 12, size=frame.shape, dtype=np.uint8)
    return frame


def load_video_frames(path: Path, count: int,
                      width: int, height: int) -> List[np.ndarray]:
    """
    从视频里读帧并统一缩放到 --width × --height。

    ★ 为什么要统一尺寸：管线里的相机内参是「焦距 = 画面宽」，
      如果每帧尺寸不一致，姿态解算算出来的角度就没法横向比较。
    """
    try:
        import cv2
    except ImportError:
        sys.exit('[错误] 缺少 opencv，无法读取视频，请使用 D:\\yolo_env\\Scripts\\python.exe 运行本脚本')
    if not path.exists():
        sys.exit(f'[错误] 视频文件不存在: {path}')
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        sys.exit(f'[错误] 无法打开视频: {path}')
    frames: List[np.ndarray] = []
    try:
        while len(frames) < count:
            ok, frame = cap.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height))
            frames.append(frame)
    finally:
        cap.release()
    if not frames:
        sys.exit(f'[错误] 视频里没读到任何帧: {path}')
    return frames


# ---------------------------------------------------------------- 各环节基准
def benchmark_stages(backend: KeypointBackend, tracker: Tracker,
                     pose: PoseEstimator, attention: AttentionScorer,
                     behavior: BehaviorClassifier, face: FaceIdentifier,
                     dispersion: DispersionDetector,
                     frames: Sequence[np.ndarray],
                     repeats: int, warmup: int,
                     width: int, height: int,
                     intervals: Dict[str, int],
                     requested_people: int) -> Tuple[Dict[str, Any], List[str]]:
    """
    逐环节计时。

    ★ 关键：**按管线真实的「占空比」折算成每帧摊销成本**。
      pipeline.py 里姿态解算/专注度是隔 interval.assessment 帧跑一次、
      人脸识别是隔 interval.identity 帧跑一次；跟踪与行为分类每帧都跑。
      如果不做这个折算，各环节耗时加起来会远远超过端到端总时间
      （实测能到 190%），占比就全是废话了。
      折算方式：某环节每帧摊销成本 = 该环节「跑一次的全量成本」× (1 / interval)。
      interval <= 1 表示每帧都跑，占空比就是 1。

    :param frames:     用于喂给关键点后端的帧序列（仿真或真视频）
    :param repeats:    每环节重复次数
    :param warmup:     每环节的预热次数
    :param intervals:  管线的帧间隔配置 {'keypoint':1,'assessment':2,'identity':5}
    :param requested_people: --people 请求的人数（用于报告对照）
    :return: (各环节统计结果, 跳过的环节说明)
    """
    notes: List[str] = []
    results: Dict[str, Any] = {}

    def duty(interval: int) -> float:
        """某环节每帧被执行的占空比"""
        iv = max(1, int(interval))
        return 1.0 / iv

    # ---------------- ① 关键点推理 ----------------
    # 后端会在多次调用中推进内部时间轴（Mock 后端的姿态随时间变化），
    # 所以每次调用喂不同的帧，模拟真实场景「每帧都是新画面」。
    n_frames = len(frames)
    frame_cursor = {'i': 0}

    def next_frame() -> np.ndarray:
        f = frames[frame_cursor['i'] % n_frames]
        frame_cursor['i'] += 1
        return f

    keypoint_samples = time_calls(lambda: backend.infer(next_frame()),
                                  repeats, warmup)
    results['关键点推理'] = {
        'module': 'perception/keypoint.py::KeypointBackend.infer',
        'stats': summarize(keypoint_samples),
        'duty_cycle': duty(intervals.get('keypoint', 1)),
        'skipped': False,
    }

    # ---------------- 关键点快照（供后续环节复用） ----------------
    # ★ 后续环节必须用「固定的同一批关键点」来测，否则每个环节测的
    #   输入都不一样，耗时不可比（跟踪的耗时随轨迹数变化，
    #   姿态解算随人数变化）。
    kp_batch = backend.infer(frames[0])
    # 记录实际参与计算的人数：Mock 后端会随机让约 8% 的人「缺席」，
    # 所以「请求人数」与「实际人数」不一定相等，报告里要说清楚。
    actual_people = int(len(kp_batch))

    # ---------------- ② 跟踪 ----------------
    tracker_samples = time_calls(lambda: tracker.update(kp_batch),
                                 repeats, warmup)
    results['跟踪'] = {
        'module': 'perception/tracker.py::Tracker.update',
        'stats': summarize(tracker_samples),
        'duty_cycle': duty(intervals.get('keypoint', 1)),
        'skipped': False,
    }

    # ---------------- ③ 姿态解算 ----------------
    # 逐人计时：管线里姿态是「每个人算一次」，报的是每帧总量。
    pose_samples: List[float] = []
    for _ in range(max(1, warmup)):
        for kp in kp_batch:
            pose.solve_gaze(kp, width, height)
    for _ in range(repeats):
        t0 = time.perf_counter()
        for kp in kp_batch:
            pose.solve_gaze(kp, width, height)
        pose_samples.append((time.perf_counter() - t0) * 1000.0)
    results['姿态解算'] = {
        'module': 'assessment/pose.py::PoseEstimator.solve_gaze',
        'stats': summarize(pose_samples),
        'duty_cycle': duty(intervals.get('assessment', 1)),
        'skipped': False,
    }

    # ---------------- ④ 专注度评估 ----------------
    faces68 = [pose.extract_face68(kp) for kp in kp_batch]
    faces68 = [f for f in faces68 if f is not None]
    if faces68:
        att_samples: List[float] = []
        for _ in range(max(1, warmup)):
            for f68 in faces68:
                attention.score(f68, -8.0)
        for _ in range(repeats):
            t0 = time.perf_counter()
            for f68 in faces68:
                attention.score(f68, -8.0)
            att_samples.append((time.perf_counter() - t0) * 1000.0)
        results['专注度评估'] = {
            'module': 'assessment/attention.py::AttentionScorer.score',
            'stats': summarize(att_samples),
            'duty_cycle': duty(intervals.get('assessment', 1)),
            'skipped': False,
        }
    else:
        results['专注度评估'] = {
            'module': 'assessment/attention.py::AttentionScorer.score',
            'stats': summarize([]),
            'duty_cycle': duty(intervals.get('assessment', 1)),
            'skipped': True,
        }
        notes.append('专注度评估：未取到面部 68 点，未纳入统计')

    # ---------------- ⑤ 行为分类 ----------------
    if behavior.ready:
        beh_samples: List[float] = []
        for _ in range(max(1, warmup)):
            for kp in kp_batch:
                behavior.predict(kp)
        for _ in range(repeats):
            t0 = time.perf_counter()
            for kp in kp_batch:
                behavior.predict(kp)
            beh_samples.append((time.perf_counter() - t0) * 1000.0)
        results['行为分类'] = {
            'module': 'decision/behavior.py::BehaviorClassifier.predict',
            'stats': summarize(beh_samples),
            'duty_cycle': 1.0,
            'skipped': False,
        }
    else:
        results['行为分类'] = {
            'module': 'decision/behavior.py::BehaviorClassifier.predict',
            'stats': summarize([]),
            'duty_cycle': 1.0,
            'skipped': True,
        }
        notes.append(
            f'行为分类：权重未就绪（{behavior.weights_path}），未纳入统计')

    # ---------------- ⑥ 人脸识别 ----------------
    if len(kp_batch) > 0:
        face_samples: List[float] = []
        for _ in range(max(1, warmup)):
            for i, kp in enumerate(kp_batch):
                face.identify(kp, track_id=f'ID-{i + 1:02d}', track_index=i)
        for _ in range(repeats):
            t0 = time.perf_counter()
            for i, kp in enumerate(kp_batch):
                face.identify(kp, track_id=f'ID-{i + 1:02d}', track_index=i)
            face_samples.append((time.perf_counter() - t0) * 1000.0)
        results['人脸识别'] = {
            'module': 'perception/face.py::FaceIdentifier.identify',
            'stats': summarize(face_samples),
            'duty_cycle': duty(intervals.get('identity', 1)),
            'skipped': False,
        }
    else:
        results['人脸识别'] = {
            'module': 'perception/face.py::FaceIdentifier.identify',
            'stats': summarize([]),
            'duty_cycle': duty(intervals.get('identity', 1)),
            'skipped': True,
        }
        notes.append('人脸识别：没有检测到人，未纳入统计')

    # ---------------- ⑦ 注意力分散判定 ----------------
    disp_samples: List[float] = []
    for _ in range(max(1, warmup)):
        for i in range(len(kp_batch)):
            dispersion.detect(f'ID-{i + 1:02d}', '测试', 0.55, 12.0, 1.0 / 15.0)
    for _ in range(repeats):
        t0 = time.perf_counter()
        for i in range(len(kp_batch)):
            dispersion.detect(f'ID-{i + 1:02d}', '测试', 0.55, 12.0, 1.0 / 15.0)
        disp_samples.append((time.perf_counter() - t0) * 1000.0)
    results['注意力分散判定'] = {
        'module': 'decision/dispersion.py::DispersionDetector.detect',
        'stats': summarize(disp_samples),
        'duty_cycle': 1.0,
        'skipped': False,
    }

    # 各环节的耗时都是「画面里实际有几个人」的量，
    # 报告里必须写清实际人数，否则数字没法横向比较。
    notes.append(f'参与计算的实际人数：{actual_people} 人'
                 f'（--people 请求 {requested_people} 人）')

    return results, notes


def benchmark_pipeline(backend: KeypointBackend, frames: Sequence[np.ndarray],
                       repeats: int, warmup: int) -> Dict[str, Any]:
    """
    端到端测整条管线的 FPS。

    ★ 必须在**稳态**下测，不能只测「新建管线处理第一帧」：
      pipeline.py 里姿态/专注度隔 interval.assessment 帧才跑一次、
      人脸识别隔 interval.identity 帧才跑一次，而 frame_id 是从 1 开始的
      —— 第一帧两个环节都不执行。
      只测第一帧等于完全漏掉了姿态解算与专注度评估，
      测出来的 FPS 会比真实值高一倍以上，是假数据。
      所以这里连续喂一串帧，让管线跑过完整的执行节奏。

    ★ 耗时分布是**双峰**的：跑姿态解算的帧贵、不跑的帧便宜。
      因此中位数会落在「便宜帧」上（≈ 关键点+跟踪+行为+判定），
      而各环节的摊销成本之和对应的是**平均值**。
      两个量都对，但必须分清：
        · 分解表用「平均每帧耗时」做分母（与摊销成本同量纲）
        · FPS 承诺同时给中位数（常态帧）与 p95（最差帧）
      只报一个数会误导：报中位数会高估，报 p95 会低估。

    ★ 每次测量都用**全新的 Pipeline 实例**：管线内部有跨帧状态
      （跟踪轨迹、注意力累计秒数、身份绑定），复用同一个实例会让
      后面的帧越跑越慢（轨迹越积越多），测出来的 FPS 是假的。
    """
    # 稳态需要至少跑够「最长的帧间隔」个帧位，才能覆盖一整个执行周期。
    # 取 30 帧是稳妥值（覆盖 assessment=2、identity=5 等常见间隔，
    # 也能让跟踪器的轨迹进入稳定状态）。
    run_len = max(30, min(repeats, 120))

    # 预热：让管线进入稳态（跟踪轨迹建好、身份绑定完成）
    for _ in range(max(0, warmup)):
        pipe = Pipeline(backend=backend)
        for i in range(run_len):
            pipe.process_frame(frames[i % len(frames)])

    samples: List[float] = []
    n_frames = len(frames)
    for r in range(repeats):
        pipe = Pipeline(backend=backend)
        # 先跑一段「热身」帧把这根管线的状态推到稳态，这段不计入统计
        for i in range(run_len):
            pipe.process_frame(frames[i % n_frames])
        # 再正式计时：连续跑 run_len 帧，每帧单独计时
        for i in range(run_len):
            frame = frames[i % n_frames]
            t0 = time.perf_counter()
            pipe.process_frame(frame)
            samples.append((time.perf_counter() - t0) * 1000.0)

    stats = summarize(samples)
    stats['run_length'] = run_len
    median_ms = stats['median_ms']
    stats['fps_from_median'] = round(1000.0 / median_ms, 2) if median_ms > 0 else 0.0
    stats['fps_from_p95'] = round(1000.0 / stats['p95_ms'], 2) if stats['p95_ms'] > 0 else 0.0
    stats['fps_from_mean'] = round(1000.0 / stats['mean_ms'], 2) if stats['mean_ms'] > 0 else 0.0
    # 分解表用平均每帧耗时做基准：各环节的摊销成本之和对应的是平均值，
    # 不是中位数（管线的耗时分布是双峰的，用中位数会对不上账）。
    stats['avg_ms'] = round(sum(samples) / len(samples), 4) if samples else 0.0
    stats['fps_from_avg'] = round(1000.0 / stats['avg_ms'], 2) if stats['avg_ms'] > 0 else 0.0
    return stats


# ---------------------------------------------------------------- 报告输出
def build_rows(results: Dict[str, Any], total_ms: float) -> List[Dict[str, Any]]:
    """
    把各环节统计拼成表格行，并算出「其余开销」。

    ★ 每个环节报的是**每帧摊销成本**（全量成本中位数 × 占空比），
      分母 total_ms 是端到端的**平均每帧耗时**。
      两者同量纲，各环节之和才等于总时间、占比之和才接近 100%。

    ★ 「其余开销」= 端到端总时间 − 各环节之和。
      它不是「没用到的代码」，而是管线里的框架开销
      （FrameResult 组装、Person 构造、136 点转 list、历史曲线维护、
      状态清理、字典与列表拷贝等），这些散落在 pipeline.py 里，
      逐个插桩会污染 backend 代码，所以用「差值法」测。
    """
    rows: List[Dict[str, Any]] = []
    accounted = 0.0
    for name, _ in STAGE_DEFS:
        item = results.get(name)
        if item is None:
            continue
        stats = item['stats']
        if item['skipped']:
            rows.append({
                'stage': name,
                'module': item['module'],
                'ms_per_frame': None,
                'p95_ms': None,
                'ratio_pct': None,
                'duty_cycle': item.get('duty_cycle', 1.0),
                'skipped': True,
                'note': '权重/依赖未就绪，未纳入统计',
            })
            continue
        d = float(item.get('duty_cycle', 1.0))
        per_frame = stats['median_ms'] * d
        accounted += per_frame
        rows.append({
            'stage': name,
            'module': item['module'],
            'ms_per_frame': round(per_frame, 4),
            'p95_ms': round(stats['p95_ms'] * d, 4),
            'ratio_pct': None,
            'duty_cycle': d,
            'skipped': False,
            'note': '' if d >= 1.0 else f'每 {int(round(1.0 / d))} 帧执行一次',
        })

    residual = max(0.0, total_ms - accounted)
    rows.append({
        'stage': '其余开销',
        'module': 'pipeline.py 框架开销（组装结果、状态清理、拷贝等）',
        'ms_per_frame': round(residual, 4),
        'p95_ms': None,
        'ratio_pct': None,
        'duty_cycle': 1.0,
        'skipped': False,
        'note': '端到端总时间减去以上各项',
    })

    for r in rows:
        if r['skipped'] or r['ms_per_frame'] is None:
            continue
        r['ratio_pct'] = (round(100.0 * r['ms_per_frame'] / total_ms, 2)
                          if total_ms > 0 else 0.0)
    return rows


def print_table(rows: List[Dict[str, Any]], pipe_stats: Dict[str, Any],
                env: Dict[str, Any], notes: List[str]) -> None:
    """打印对齐的中文表格"""
    header = f"{'环节':<18}{'ms/帧':>10}{'占比':>9}{'p95(ms)':>11}  说明"
    print('')
    print('=' * 78)
    print('慧察课堂 —— 实时处理帧率分解基准测试')
    print('=' * 78)
    print(f"关键点后端 : {env['keypoint_backend']}    "
          f"行为权重就绪 : {'是' if env['behavior_weights_ready'] else '否'}    "
          f"人脸模式 : {env['face_mode']}")
    print(f"Python {env['python_version']} / numpy {env['numpy_version']} / "
          f"OpenCV {env['opencv_version']} / CUDA {'可用' if env['cuda_available'] else '不可用'}")
    print('')
    print('各环节 ms/帧 = 全量耗时中位数 × 占空比（隔 N 帧执行一次即占空比 1/N）；')
    print('占比的分母是端到端「平均每帧耗时」。')
    print('')
    print(header)
    print('-' * 78)
    for r in rows:
        if r['skipped']:
            print(f"{r['stage']:<18}{'—':>10}{'—':>9}{'—':>11}  {r['note']}")
            continue
        ms = r['ms_per_frame']
        p95 = r['p95_ms']
        p95_txt = f'{p95:.3f}' if p95 is not None else '—'
        print(f"{r['stage']:<18}{ms:>10.3f}{r['ratio_pct']:>8.2f}%{p95_txt:>11}  {r['note']}")
    print('-' * 78)
    total = pipe_stats['avg_ms']
    print(f"{'端到端合计':<18}{total:>10.3f}{100.0:>8.2f}%{pipe_stats['p95_ms']:>11.3f}  "
          f"Pipeline.process_frame（平均每帧耗时）")
    print('=' * 78)
    print(f"端到端 FPS（平均，每帧摊销）: {pipe_stats['fps_from_avg']:.2f} FPS")
    print(f"端到端 FPS（中位数，常态帧）: {pipe_stats['fps_from_median']:.2f} FPS")
    print(f"端到端 FPS（p95，最差帧）  : {pipe_stats['fps_from_p95']:.2f} FPS")
    print(f"端到端耗时：中位数 {pipe_stats['median_ms']:.3f} ms / "
          f"平均 {pipe_stats['avg_ms']:.3f} ms / p95 {pipe_stats['p95_ms']:.3f} ms")
    for n in notes:
        print(f"[注] {n}")
    print('')


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    """写 JSON 报告（UTF-8，保留中文）"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_markdown(path: Path, payload: Dict[str, Any]) -> None:
    """写 Markdown 报告"""
    env = payload['environment']
    pipe = payload['end_to_end']
    lines: List[str] = []
    lines.append('# 慧察课堂 —— 实时处理帧率分解基准测试')
    lines.append('')
    lines.append(f"- 生成时间：{payload['generated_at']}")
    lines.append(f"- 关键点后端：`{env['keypoint_backend']}`")
    lines.append(f"- 行为权重就绪：{'是' if env['behavior_weights_ready'] else '否'}")
    lines.append(f"- 人脸识别模式：`{env['face_mode']}`")
    lines.append(f"- 环境：Python {env['python_version']} / numpy {env['numpy_version']} "
                 f"/ OpenCV {env['opencv_version']} / CUDA "
                 f"{'可用' if env['cuda_available'] else '不可用'}")
    lines.append(f"- 计时重复次数：{payload['config']['frames']}，"
                 f"预热次数：{payload['config']['warmup']}，"
                 f"画面 {payload['config']['width']}×{payload['config']['height']}，"
                 f"仿真人数 {payload['config']['people']}")
    lines.append('')
    lines.append('## 一、端到端帧率')
    lines.append('')
    lines.append('| 指标 | 数值 |')
    lines.append('| --- | --- |')
    lines.append(f"| 端到端耗时（平均，每帧摊销） | {pipe['avg_ms']:.3f} ms/帧 |")
    lines.append(f"| 端到端耗时（中位数，常态帧） | {pipe['median_ms']:.3f} ms/帧 |")
    lines.append(f"| 端到端耗时（p95，最差帧） | {pipe['p95_ms']:.3f} ms/帧 |")
    lines.append(f"| **端到端 FPS（平均）** | **{pipe['fps_from_avg']:.2f} FPS** |")
    lines.append(f"| **端到端 FPS（中位数）** | **{pipe['fps_from_median']:.2f} FPS** |")
    lines.append(f"| 端到端 FPS（p95 最差帧） | {pipe['fps_from_p95']:.2f} FPS |")
    lines.append('')
    lines.append('## 二、环节耗时分解')
    lines.append('')
    iv = payload['config'].get('pipeline_intervals', {}) or {}
    lines.append(f"> 各环节的 ms/帧 是**每帧摊销成本**：全量成本 × 占空比。"
                 f"管线帧间隔配置 keypoint={iv.get('keypoint', 1)}、"
                 f"assessment={iv.get('assessment', 1)}、"
                 f"identity={iv.get('identity', 1)}（隔 N 帧执行一次即占空比 1/N）。")
    lines.append('')
    lines.append('| 环节 | 模块 | ms/帧 | 占比 | p95 (ms) | 执行频率 |')
    lines.append('| --- | --- | --- | --- | --- | --- |')
    for r in payload['stages']:
        if r['skipped']:
            lines.append(f"| {r['stage']} | `{r['module']}` | — | — | — | 未纳入统计 |")
            continue
        p95_txt = f"{r['p95_ms']:.3f}" if r['p95_ms'] is not None else '—'
        d = float(r.get('duty_cycle', 1.0))
        freq = '每帧' if d >= 1.0 else f'每 {int(round(1.0 / d))} 帧'
        lines.append(f"| {r['stage']} | `{r['module']}` | {r['ms_per_frame']:.3f} | "
                     f"{r['ratio_pct']:.2f}% | {p95_txt} | {freq} |")
    lines.append('')
    if payload['notes']:
        lines.append('## 三、备注')
        lines.append('')
        for n in payload['notes']:
            lines.append(f'- {n}')
        lines.append('')
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))


# ---------------------------------------------------------------- 主流程
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog='bench_fps.py',
        description='慧察课堂 —— 实时处理帧率分解基准测试（分模块计时，输出 ms/帧、占比、p95）',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--video', type=str, default=None,
                        help='可选，真实视频路径；不给则用仿真帧（Mock 关键点后端）')
    parser.add_argument('--frames', type=int, default=200,
                        help='每个环节的计时重复次数（默认 200）')
    parser.add_argument('--warmup', type=int, default=20,
                        help='每个环节的预热次数，用于排除首次调用的初始化开销（默认 20）')
    parser.add_argument('--width', type=int, default=1280,
                        help='画面宽度（像素，默认 1280）')
    parser.add_argument('--height', type=int, default=720,
                        help='画面高度（像素，默认 720）')
    parser.add_argument('--people', type=int, default=11,
                        help='仿真场景的人数（默认 11）')
    parser.add_argument('--out', type=str, default='reports/bench_fps.json',
                        help='JSON 报告输出路径（默认 reports/bench_fps.json）')
    parser.add_argument('--markdown', type=str, default=None,
                        help='可选，额外输出一份 Markdown 报告到指定路径')
    parser.add_argument('--backend', type=str, default='mock',
                        choices=['mock', 'mmpose'],
                        help='关键点后端：mock 仿真 / mmpose 真实模型（默认 mock）')
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)

    if args.frames <= 0:
        sys.exit('[错误] --frames 必须为正整数')
    if args.warmup < 0:
        sys.exit('[错误] --warmup 不能为负数')
    if args.width <= 0 or args.height <= 0:
        sys.exit('[错误] --width / --height 必须为正整数')
    if args.people <= 0:
        sys.exit('[错误] --people 必须为正整数')

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = PROJECT_ROOT / out_path

    # ---------------- 素材 ----------------
    if args.video:
        video_path = Path(args.video)
        frames = load_video_frames(video_path, max(args.frames, 1),
                                   args.width, args.height)
        source_desc = f'真实视频 {video_path.name}（共 {len(frames)} 帧）'
    else:
        frames = [make_sim_frame(args.width, args.height)]
        source_desc = f'仿真帧 {args.width}×{args.height}'

    # ---------------- 组件 ----------------
    backend, backend_note = build_backend(args.backend, args.people,
                                           (args.width, args.height))
    tracker = Tracker()
    pose = PoseEstimator()
    attention = AttentionScorer()
    behavior = BehaviorClassifier()
    face = FaceIdentifier()
    dispersion = DispersionDetector()

    # 从管线自己读帧间隔配置，保证摊销折算与真实管线一致
    intervals = cfg_get('default', 'interval', {}) or {}

    env = environment_info(backend, behavior, face)
    env['data_source'] = source_desc
    env['backend_note'] = backend_note

    print('')
    print(f'数据来源：{source_desc}')
    print(f'关键点后端：{backend.name}（{backend_note}）')
    print(f'计时次数：{args.frames}，预热次数：{args.warmup}')
    print('正在分模块计时，请稍候...')

    # ---------------- 逐环节 ----------------
    stage_results, notes = benchmark_stages(
        backend, tracker, pose, attention, behavior, face, dispersion,
        frames, args.frames, args.warmup, args.width, args.height, intervals,
        args.people)

    # ---------------- 端到端 ----------------
    pipe_stats = benchmark_pipeline(backend, frames, args.frames, args.warmup)

    rows = build_rows(stage_results, pipe_stats['avg_ms'])

    # ---------------- 输出 ----------------
    payload: Dict[str, Any] = {
        'generated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
        'tool': 'scripts/bench_fps.py',
        'config': {
            'video': args.video,
            'frames': args.frames,
            'warmup': args.warmup,
            'width': args.width,
            'height': args.height,
            'people': args.people,
            'backend': args.backend,
            'data_source': source_desc,
            'pipeline_intervals': intervals,
        },
        'environment': env,
        'stages': rows,
        'stage_details': stage_results,
        'end_to_end': pipe_stats,
        'notes': notes,
    }

    print_table(rows, pipe_stats, env, notes)
    write_json(out_path, payload)
    print(f'JSON 报告已写入：{out_path}')
    if args.markdown:
        md_path = Path(args.markdown)
        if not md_path.is_absolute():
            md_path = PROJECT_ROOT / md_path
        write_markdown(md_path, payload)
        print(f'Markdown 报告已写入：{md_path}')
    print('')


if __name__ == '__main__':
    main()
