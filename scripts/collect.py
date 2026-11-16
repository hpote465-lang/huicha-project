# -*- coding: utf-8 -*-
"""
collect.py —— 课堂视频抽帧 + 质量清洗

用途
    把 data/raw_videos/ 下的课堂录像按指定帧率抽成 JPEG 帧，并自动剔除
    "拍糊了 / 太暗 / 太亮 / 画面不动"的无用帧，避免把垃圾样本喂给后面的
    标注和训练流程。

    每个视频输出：
        out/{视频名}/frame_%06d.jpg     保留帧，帧号从 0 开始连续编号
        out/{视频名}/meta.csv           每帧的质量指标（供标注定阈值 / 复现用）

    质量指标定义：
        sharpness  = 拉普拉斯算子方差（越大越锐利，越小越模糊）
        brightness = 灰度均值（0~255）
        motion     = 与"上一张已保留帧"的灰度绝对差均值（越小画面越静止）
        ts         = 该帧在原视频中的真实时间戳（秒）
        src_frame  = 该帧在原视频解码序列中的帧号（可追溯）

输入
    --videos         视频目录（递归查找）或逗号分隔的视频文件列表（必填）
    --out            输出根目录（默认 D:\\huicha-project\\data\\frames）
    --fps            抽帧帧率（默认 5）
    --min-sharpness  拉普拉斯方差下限，低于此值判 blurry（默认 100）
    --min-bright     亮度下限，低于此值判 too_dark（默认 25）
    --max-bright     亮度上限，高于此值判 too_bright（默认 235）
    --min-motion     相邻保留帧差均值下限，低于此值判 static（默认 2.0）
    --ext            视频扩展名过滤，逗号分隔（默认 mp4,avi,mov,mkv,flv,wmv）
    --max-videos     最多处理几个视频，0 表示不限（调试用）

输出
    out/{视频名}/frame_%06d.jpg
    out/{视频名}/meta.csv
        表头：frame_idx,filename,sharpness,brightness,motion,ts,src_frame
        frame_idx 从 0 连续递增，与文件名里的数字严格一致（保证后续标注脚本能对齐）；
        ts 保留原始时间信息（秒）；src_frame 为原视频帧号。

用法示例
    # 最简：抽整个目录
    python D:\\huicha-project\\scripts\\collect.py --videos D:\\huicha-project\\data\\raw_videos

    # 指定输出目录与更严的清晰度阈值
    python D:\\huicha-project\\scripts\\collect.py --videos D:\\huicha-project\\data\\raw_videos \\
        --out D:\\huicha-project\\data\\frames --fps 5 --min-sharpness 150

    # 只处理前 2 个视频（调试）
    python D:\\huicha-project\\scripts\\collect.py --videos D:\\huicha-project\\data\\raw_videos --max-videos 2

    # 直接给几个视频文件
    python D:\\huicha-project\\scripts\\collect.py --videos "D:\\a.mp4,D:\\b.avi"
"""
from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

import argparse
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# cv2 是本脚本唯一必需的第三方依赖，缺失时给出明确中文提示而不是裸 ImportError
try:
    import cv2
except ImportError:  # pragma: no cover - 依赖缺失路径
    sys.exit(
        '[错误] 缺少 opencv-python，无法抽帧。\n'
        '       请使用项目指定的解释器：\n'
        '       D:\\yolo_env\\Scripts\\python.exe  （Python 3.11，已装 cv2 5.0.0）\n'
        '       不要用系统默认 python（3.8，缺 cv2）。'
    )

try:
    import numpy as np
except ImportError:  # pragma: no cover - 依赖缺失路径
    sys.exit('[错误] 缺少 numpy，无法抽帧。请使用 D:\\yolo_env\\Scripts\\python.exe 运行。')


# ---------------------------------------------------------------- 常量

#: Windows 文件名非法字符，全部替换成下划线
ILLEGAL_NAME_CHARS = re.compile(r'[\\/:*?"<>|]')

#: 拿不到源帧率时使用的兜底值（大多数课堂录像 25fps）
DEFAULT_SRC_FPS = 25.0

#: 过滤原因的中文说明（打印汇总表用）
REASON_LABELS = {
    'blurry': '模糊',
    'too_dark': '过暗',
    'too_bright': '过亮',
    'static': '画面静止',
}

#: meta.csv 表头（顺序固定）
META_HEADER = ['frame_idx', 'filename', 'sharpness', 'brightness', 'motion', 'ts', 'src_frame']


# ---------------------------------------------------------------- 工具函数


def eprint(*args) -> None:
    """stderr 输出（警告/错误用）"""
    print(*args, file=sys.stderr)


def safe_name(name: str) -> str:
    """把字符串转成合法的 Windows 目录名（非法字符换 _，首尾空格/点去掉）"""
    cleaned = ILLEGAL_NAME_CHARS.sub('_', name).strip().rstrip('.')
    return cleaned or 'video'


def find_videos(videos_arg: str, exts: Sequence[str]) -> List[Path]:
    """
    解析 --videos：
      - 逗号分隔的路径列表 → 每个都当作文件（也允许其中某项是目录）
      - 单个目录 → 递归找扩展名匹配的件
    返回按路径排序的视频列表（保证处理顺序稳定、可复现）。
    """
    ext_set = {e.lower().lstrip('.') for e in exts if e.strip()}
    found: List[Path] = []
    seen: set = set()

    raw_items = [s.strip() for s in videos_arg.split(',') if s.strip()]
    if not raw_items:
        raise ValueError('--videos 不能为空')

    for item in raw_items:
        p = Path(item).expanduser()
        if not p.exists():
            eprint(f'[警告] 路径不存在，已跳过：{p}')
            continue
        if p.is_file():
            candidates = [p]
        else:
            # 递归扫描目录，只认扩展名在白名单里的文件
            candidates = sorted(
                f for f in p.rglob('*')
                if f.is_file() and f.suffix.lower().lstrip('.') in ext_set
            )
        for c in candidates:
            key = str(c.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            found.append(c)

    return sorted(found, key=lambda x: str(x).lower())


def extract_frames(video: Path, out_dir: Path, fps: float,
                   min_sharpness: float, min_bright: float, max_bright: float,
                   min_motion: float) -> Dict[str, object]:
    """
    抽一个视频的所有合格帧。

    流程：
      1. 读源帧率 src_fps（拿不到用 DEFAULT_SRC_FPS），step = round(src_fps / fps)
         —— 用"每隔 step 帧取一张"的方式抽帧，保证时间戳均匀且不需要跳读，
         对 VFR（可变帧率）视频也更稳。
      2. 逐帧解码，每 step 帧算一次质量量。
      3. 按 blurry → too_dark → too_bright → static 的顺序判定，记录"第一个"触发的原因。
      4. 保留帧写 JPEG，帧号 out_idx 从 0 连续递增；同时记录真实 ts 与原视频帧号 src_frame。

    返回统计字典：总解码帧数 / 抽帧候选数 / 保留数 / 各原因计数。
    """
    stats: Counter = Counter()
    stats['decoded'] = 0      # 成功解码的帧数
    stats['failed'] = 0       # cap.read() 返回 False（解码失败）的帧数
    stats['candidates'] = 0   # 进入质量判定的候选帧数
    stats['kept'] = 0         # 最终保留帧数
    for reason in REASON_LABELS:
        stats[reason] = 0

    rows: List[List[object]] = []
    out_idx = 0
    prev_gray: Optional[np.ndarray] = None   # 上一张"已保留帧"的灰度图

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        eprint(f'[警告] 无法打开视频（可能是编码不支持或文件损坏）：{video}')
        stats['open_failed'] = True
        return dict(stats)

    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or not np.isfinite(src_fps):
        src_fps = DEFAULT_SRC_FPS
    step = int(round(src_fps / float(fps)))
    if step < 1:
        step = 1
    stats['src_fps'] = float(src_fps)
    stats['step'] = step

    frame_no = 0     # 原视频中的帧号（逐帧递增）
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                # 读到文件末尾或解码失败
                if ok is False and frame is None:
                    stats['failed'] += 1
                break
            stats['decoded'] += 1
            cur_frame_no = frame_no
            frame_no += 1

            if cur_frame_no % step != 0:
                continue
            stats['candidates'] += 1

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            brightness = float(gray.mean())

            # motion：与上一张已保留帧比较；第一张保留帧没有参照，记 -1 且不判 static
            if prev_gray is None:
                motion = -1.0
            else:
                motion = float(cv2.absdiff(gray, prev_gray).mean())

            # ---- 按固定顺序判定，记录第一个触发的原因 ----
            reason = ''
            if sharpness < min_sharpness:
                reason = 'blurry'
            elif brightness < min_bright:
                reason = 'too_dark'
            elif brightness > max_bright:
                reason = 'too_bright'
            elif motion >= 0.0 and motion < min_motion:
                reason = 'static'
            if reason:
                stats[reason] += 1
                continue

            # ---- 保留该帧 ----
            fname = f'frame_{out_idx:06d}.jpg'
            out_path = out_dir / fname
            # 覆盖写（同名文件直接覆盖，行为一致）
            if not cv2.imwrite(str(out_path), frame):
                eprint(f'[警告] 写图片失败，已跳过：{out_path}')
                continue

            rows.append([
                out_idx,
                fname,
                round(sharpness, 4),
                round(brightness, 4),
                round(motion, 4),
                round(cur_frame_no / float(src_fps), 4),
                cur_frame_no,
            ])
            prev_gray = gray
            out_idx += 1
            stats['kept'] += 1
    finally:
        # 无论正常结束还是抛异常，都必须释放解码器（否则文件句柄泄漏）
        cap.release()

    # ---- 写 meta.csv（utf-8-sig 让 Excel 直接打开不乱码）----
    meta_path = out_dir / 'meta.csv'
    with open(meta_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(META_HEADER)
        writer.writerows(rows)

    return dict(stats)


def print_video_stat(video: Path, st: Dict[str, object]) -> None:
    """打印单个视频的统计"""
    print('-' * 74)
    print(f'视频：{video.name}')
    if st.get('open_failed'):
        print('  [失败] 视频无法打开，已跳过')
        return
    print(f'  源帧率：{st.get("src_fps", 0):.2f} fps   抽帧步长：每 {st.get("step", 1)} 帧取 1 张')
    print(f'  总解码帧数：{st["decoded"]}    解码失败：{st["failed"]}    抽帧候选数：{st["candidates"]}')
    print(f'  保留数：{st["kept"]}')
    parts = [f'{REASON_LABELS[k]}={st[k]}' for k in REASON_LABELS]
    print('  过滤统计：' + '  '.join(parts))


def print_summary(all_stats: List[Tuple[Path, Dict[str, object]]]) -> None:
    """打印全部视频的汇总表"""
    print('=' * 74)
    print('抽帧汇总')
    print('=' * 74)
    header = (f'{"视频":<28}{"解码帧":>8}{"候选":>8}{"保留":>8}'
              f'{"模糊":>7}{"过暗":>7}{"过亮":>7}{"静止":>7}')
    print(header)
    total: Counter = Counter()
    for video, st in all_stats:
        if st.get('open_failed'):
            continue
        for k in ('decoded', 'failed', 'candidates', 'kept'):
            total[k] += int(st.get(k, 0))
        for k in REASON_LABELS:
            total[k] += int(st.get(k, 0))
        name = video.name if len(video.name) <= 26 else video.name[:24] + '..'
        print(f'{name:<28}{st.get("decoded", 0):>8}{st.get("candidates", 0):>8}'
              f'{st.get("kept", 0):>8}{st.get("blurry", 0):>7}{st.get("too_dark", 0):>7}'
              f'{st.get("too_bright", 0):>7}{st.get("static", 0):>7}')
    print('-' * 74)
    print(f'{"合计":<28}{total["decoded"]:>8}{total["candidates"]:>8}{total["kept"]:>8}'
          f'{total["blurry"]:>7}{total["too_dark"]:>7}{total["too_bright"]:>7}{total["static"]:>7}')
    print('=' * 74)


# ---------------------------------------------------------------- 主流程


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='课堂视频抽帧 + 质量清洗（模糊/过暗/过亮/静止帧自动剔除）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''示例:
  python collect.py --videos D:\\huicha-project\\data\\raw_videos
  python collect.py --videos D:\\huicha-project\\data\\raw_videos --fps 5 --min-sharpness 150
  python collect.py --videos D:\\huicha-project\\data\\raw_videos --max-videos 2
''')
    p.add_argument('--videos', required=True,
                   help='视频目录（递归查找）或逗号分隔的视频文件列表（必填）')
    p.add_argument('--out', default=r'D:\huicha-project\data\frames',
                   help='输出根目录（默认 D:\\huicha-project\\data\\frames）')
    p.add_argument('--fps', type=float, default=5.0, help='抽帧帧率（默认 5）')
    p.add_argument('--min-sharpness', type=float, default=100.0,
                   help='拉普拉斯方差下限，低于此值判为模糊帧（默认 100）')
    p.add_argument('--min-bright', type=float, default=25.0,
                   help='灰度均值下限，低于此值判为过暗（默认 25）')
    p.add_argument('--max-bright', type=float, default=235.0,
                   help='灰度均值上限，高于此值判为过亮（默认 235）')
    p.add_argument('--min-motion', type=float, default=2.0,
                   help='与上一张保留帧的灰度绝对差均值下限，低于此值判为静止帧（默认 2.0）')
    p.add_argument('--ext', default='mp4,avi,mov,mkv,flv,wmv',
                   help='视频扩展名过滤，逗号分隔（默认 mp4,avi,mov,mkv,flv,wmv）')
    p.add_argument('--max-videos', type=int, default=0,
                   help='最多处理几个视频，0 表示不限（调试用，默认 0）')
    return p


def main() -> None:
    args = build_parser().parse_args()

    if args.fps <= 0:
        sys.exit('[错误] --fps 必须大于 0')
    if args.min_bright > args.max_bright:
        sys.exit(f'[错误] --min-bright({args.min_bright}) 不能大于 --max-bright({args.max_bright})')

    exts = [e.strip() for e in args.ext.split(',') if e.strip()]
    if not exts:
        sys.exit('[错误] --ext 不能为空')

    try:
        videos = find_videos(args.videos, exts)
    except ValueError as e:
        sys.exit(f'[错误] {e}')

    if not videos:
        sys.exit(f'[错误] 在 {args.videos} 下没有找到任何视频文件（扩展名过滤：{args.ext}）')

    if args.max_videos > 0:
        videos = videos[:args.max_videos]
        print(f'[提示] --max-videos={args.max_videos}，本次只处理前 {len(videos)} 个视频')

    out_root = Path(args.out).expanduser()
    out_root.mkdir(parents=True, exist_ok=True)

    print(f'[1/2] 共 {len(videos)} 个视频待处理，输出根目录：{out_root}')
    print(f'      阈值：fps={args.fps} sharpness>={args.min_sharpness} '
          f'brightness∈[{args.min_bright},{args.max_bright}] motion>={args.min_motion}')

    all_stats: List[Tuple[Path, Dict[str, object]]] = []
    for i, video in enumerate(videos, 1):
        print(f'[{i}/{len(videos)}] 处理：{video}')
        video_name = safe_name(video.stem)
        out_dir = out_root / video_name
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            st = extract_frames(video, out_dir, args.fps, args.min_sharpness,
                                args.min_bright, args.max_bright, args.min_motion)
        except Exception as e:  # 单个视频失败不影响整体流程
            eprint(f'[警告] 处理视频出错（已跳过）：{video}\n       原因：{e}')
            continue
        all_stats.append((video, st))
        print_video_stat(video, st)
        print(f'      输出目录：{out_dir}')

    print('[2/2] 生成汇总 ...')
    print_summary(all_stats)
    print('完成。')


if __name__ == '__main__':
    main()
