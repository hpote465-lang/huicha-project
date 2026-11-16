# 慧察课堂视觉项目 —— 8 个独立脚本的共同约定（给 AI 协作代理看的规范）

> 本文件是脚本之间的事实契约。**所有脚本必须严格遵守**，否则数据对不上。
> 代码真源：`D:\huicha-project\backend\huicha\common\types.py` 与 `geometry.py`（只读参考，不要修改）。

## 0. 运行环境

- 解释器：`D:\yolo_env\Scripts\python.exe`（Python 3.11.9，已装 cv2 5.0.0 / numpy 2.4.6 / Pillow 12.3.0 / scikit-learn 1.9.1 / scipy 1.17.1）
- **不要**用系统默认 `python`（那是 3.8.10，缺 cv2）
- 依赖：仅标准库 + numpy + opencv-python + Pillow + scikit-learn + scipy。**禁止 pandas / torch / yaml(PyYAML 可选但要自己写最小解析器)**

## 1. 目录约定（相对项目根 `D:\huicha-project\`）

```
data/raw_videos/                     原始课堂视频
data/frames/{视频名}/frame_%06d.jpg  抽帧结果
data/labels/behavior/{视频名}/frame_%06d.txt   YOLO 格式行为标注
data/labels/attention/{视频名}.csv   专注度标注 frame_idx,score,level
data/labels/keypoints/{视频名}/frame_%06d.npy  关键点 [136,3]
data/labels/faces/{姓名}/encoding.json         人脸库
data/splits/{train,val,test}.txt    划分文件，每行一个样本路径
data/splits/person_groups.json      样本→person_id 映射
data/calib/                          阈值标定样本目录
```

## 2. 15 类课堂行为（ID 顺序固定，**完全一致**，与 `types.py` 的 BEHAVIORS 相同）

```
0 正常坐姿   1 低头写字   2 伸懒腰   3 举右手低   4 举左手低
5 举右手高   6 举左手高   7 起立     8 抬手       9 右转身
10 左转身    11 右转头   12 左转头   13 上课睡觉   14 严重低头
```

15 个中文名的准确字符串（务必逐字复制，脚本里用 `BEHAVIORS` 列表字面量）：

```python
BEHAVIORS = [
    '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
    '举右手高', '举左手高', '起立', '抬手', '右转身',
    '左转身', '右转头', '左转头', '上课睡觉', '严重低头',
]
```

## 3. Halpe-136 关键点索引（与 types.py / demo/web/mock.js 一致）

```
0–16     躯干 17 点（COCO 顺序）
17–37    左手 21 点
38–58    右手 21 点
59–126   面部 68 点（dlib 顺序）
127–135  扩展点（9 点）
```

COCO 躯干 17 点细分：
```
0 nose, 1 left_eye, 2 right_eye, 3 left_ear, 4 right_ear,
5 left_shoulder, 6 right_shoulder, 7 left_elbow, 8 right_elbow,
9 left_wrist, 10 right_wrist, 11 left_hip, 12 right_hip,
13 left_knee, 14 right_knee, 15 left_ankle, 16 right_ankle
```

关键点文件格式：`.npy`，形状 `[136, 3]`，每行 `(x, y, score)`，x/y 为像素坐标。

## 4. 56 维行为特征（train_behavior.py 专用）

**28 个点 × 2 坐标 = 56 维**。点索引（对称选点，两手各 5 点）：

```python
KP_56_INDICES = (
    list(range(0, 17))      # 0-16  躯干 17 点（含踝）
    + list(range(17, 22))   # 17-21 左手腕 + 4 指根
    + list(range(38, 43))   # 38-42 右手腕 + 4 指根
    + [127]                 # 127 头顶
)   # 共 17+5+5+1 = 28 点
```

> ★ 这份点表与 `backend/huicha/common/types.py` 的 `KP_BODY` **完全一致**，
>   训练端与推理端必须同源。

特征构造（与 `backend/huicha/decision/behavior.py::extract_features` 逐字一致）：
1. 取这 28 个点的 xy
2. 由**这 28 个点自身**求外接框 bbox（xyxy）
   —— 不是全部 136 点的外接框！
3. 每个点 `(x,y)` → `((x - x1) / w, (y - y1) / h)`，w/h 取 `max(..., 1e-6)`
4. 再映射到 [-1, 1]：`v = (v - 0.5) / 0.5`
   （★ 这一步容易漏：漏了它，训练端与推理端会差一个仿射变换，
   模型准确率会低到无法解释。实测漏掉会让验证集准确率明显下降。）
5. 展平为 56 维 float32
6. **不用** visibility 掩码（避免推理端与训练端不一致）

> ★ 推理端已把 bbox 收进 `extract_features` 内部（不再接收外部 bbox），
>   就是为了杜绝「训练端一种 bbox、推理端另一种 bbox」这种错位。

## 5. 姿态解算契约（calibrate.py 必须对齐 geometry.py）

- 相机内参：`focal = width`，主点 `(width/2, height/2)`，畸变 0
- **坐标系是相机系**：x 向右、y 向下、z 朝场景深处。三维模型也必须用这个系
  （历史上流传的 6 点模型是「y 向上」的，直接喂给 OpenCV 会让俯仰角带 180° 翻转）
- PnP 用的 6 个 dlib 点下标：`[30, 8, 36, 42, 48, 54]`
  （36 / 42 都是**眼睛外角**。用 36 和 45 会不对称 —— 45 是内角，
  对称模型拟合非对称观测会引入系统性的偏转角偏差）
- 三维模型（已除以 4.5）：
  ```
  nose       (0, 0, 0)
  chin       (0, 330, 65)
  eye_left   (-225, -170, 135)      # 图像左侧眼睛的外角
  eye_right  (225, -170, 135)       # 图像右侧眼睛的外角
  mouth_left (-150, 150, 125)
  mouth_right(150, 150, 125)
  ```
- `depth = tvec[2] * depth_correction`，`depth_correction` 默认 **1.0**
  （1.0 = 几何精确值，此时 `body_azimuth = atan(|x| / z)`，
  就是「人相对镜头光轴的方位角」）
- `body_azimuth = acos(depth / sqrt(x^2 + depth^2))`，单位度
- `gaze_yaw = yaw - body_azimuth` (x<0) 或 `yaw + body_azimuth` (x>=0)
- 欧拉角约定：**pitch 绕 x 轴，为负 = 低头；yaw 绕 y 轴，为正 = 转向画面右侧**

## 6. 通用代码规范

- 文件头 `# -*- coding: utf-8 -*-` + 三引号中文 docstring：**用途 / 输入 / 输出 / 用法示例**
- 顶部加：
  ```python
  import sys
  try:
      sys.stdout.reconfigure(encoding='utf-8')
  except Exception:
      pass
  ```
- 每个脚本有 `def main()` + `if __name__ == '__main__': main()`
- argparse，每个参数都有 help（中文）
- 打印用 f-string，中文不转义
- **不能有 TODO / pass 占位**；确实需要外部数据的地方，用 `parser.error()` 或 `sys.exit('...')` 给出清晰中文错误提示
- 注释写中文，解释"为什么"
- 路径用 `pathlib.Path`，Windows 下用 `str(p)` 传给 cv2

## 7. 验收

每个脚本必须能 `python 脚本名.py --help` 正常输出，不报错。
