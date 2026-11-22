# 慧察 · 课堂专注度评估与行为智能感知平台

> 面向课堂场景的实时视觉分析系统：量化学生专注度、识别 15 类课堂行为、
> 双路判定注意力分散，并支持人脸点名与活体检测。

本仓库按 **《项目申请表》** 的技术路线组织：后端分层与申请书的研究内容一一对应，
前端的数据契约与后端 `common/types.py` 严格同构。

---

## 一、30 秒跑起来

### 后端（演示模式，不需要任何模型权重）

```powershell
# ⚠️ 本机 PYTHONHOME 被污染成了别的 Python 的路径，用任何解释器前先清掉
$env:PYTHONHOME=''; $env:PYTHONPATH=''

cd D:\huicha-project\backend
D:\ETest5\Python38\python.exe server.py --port 8000 --autostart
```

> 演示服务需要 `fastapi` + `uvicorn`。本机只有 `D:\ETest5\Python38\python.exe` 装了这两个包
> （pip 走不通代理，装不了新的）。命令行/脚本用 `D:\yolo_env\Scripts\python.exe`
> （numpy 2.4.6 / cv2 5.0.0 / sklearn / scipy / torch 齐全）。

### 前端

```powershell
cd D:\huicha-project\frontend
npm run dev        # → http://localhost:5174（Vite 已代理 /api 与 /ws 到 8000）
```

生产构建：`npm run build` → 产出 `frontend/dist/`，后端会自动托管（访问 `http://localhost:8000`）。

### 自检

```powershell
cd D:\huicha-project
D:\yolo_env\Scripts\python.exe tools\selftest.py --frames 90   # 后端管线自测
D:\yolo_env\Scripts\python.exe -m huicha.cli doctor             # 环境自检
```

---

## 二、目录结构

```
D:\huicha-project\
├── backend\                 Python 后端（按申请书技术路线分层）
│   ├── server.py            FastAPI：REST + WebSocket + 静态托管
│   ├── configs\             全部阈值与参数（唯一真源）
│   └── huicha\
│       ├── common\          types / geometry / config —— 数据契约与几何
│       ├── perception\      keypoint（关键点）· tracker（跟踪）· face（人脸+活体）· facebank（人脸库）
│       ├── assessment\      pose（姿态）· expression（表情）· fuzzy（模糊评价）· attention（专注度）
│       ├── decision\        behavior（行为）· dispersion（双路判定）· state（状态机）· seatmask
│       ├── deploy\          runtime（PyTorch / ONNX / TensorRT 三后端）
│       ├── eval\            metrics（κ / P-R-F1 / mAP 等）
│       ├── pipeline.py      端到端管线
│       └── cli.py           命令行入口（9 个子命令）
├── frontend\                Vue 3 + Vite + Element Plus + ECharts + Tailwind
├── scripts\                 数据处理与实验脚本（8 个）
├── tools\                   自测与联调脚本
├── data\                    原始视频 / 抽帧 / 标注 / 划分 / 人脸库
│   └── _selftest\           无真实数据时的自测夹具（已入库，可直接复现全部验证）
├── docs\                    ★ 项目文档（申报材料 / 规划文档），见 docs/README.md
├── reports\                 实验报告产物（由脚本生成）
└── archive\早期静态演示\     早期单文件静态 demo，已被 frontend/ 取代，仅作留档
```

> **文档在哪**：`docs/申报材料/`（项目申请表、运行计划、利用率统计表、晚自习方案）
> 与 `docs/规划文档/`（规划书、全周期执行手册）。
> 文档与代码的逐条对应关系见 `docs/README.md`。

---

## 三、数据契约（前后端唯一真源）

**`backend/huicha/common/types.py` 是所有结构的定义处**，前端 `src/data/store.js`
消费的就是它序列化出来的字段。两边改一处必须同步改另一处。

| 概念 | 约定 |
|---|---|
| 关键点 | Halpe-136，`[136,3]`，(x, y, score)。0–16 躯干 / 17–37 左手 / 38–58 右手 / 59–126 面部 68 点 / 127–135 扩展 |
| 行为 | 15 类，顺序即训练标签号，见 `types.py::BEHAVIORS` |
| 专注度 | 0~1，四档 优/良/中/差（阈值在 `configs/attention.yaml`） |
| 表情 | 4 类：自然 / 愉悦 / 困惑 / 惊讶（几何规则判定） |
| 注意力分散 | 双路：视线偏移（gaze）**或** 持续低专注度（low），两路各自独立累计 |
| 特征 | 56 维 = 28 个身体点 × 2 坐标，bbox 由**这 28 个点自身**求，归一化到 [-1,1] |

---

## 四、算法要点

### 4.1 姿态解算的坐标系（踩过的坑）

三维人脸模型必须写在 **相机坐标系**（x 右 / y 下 / z 远）里，
PnP 点表必须是解剖对称的：`[30, 8, 36, 42, 48, 54]`（两只眼睛都取**外角**）。

* 流传的 6 点模型是「y 向上」的，直接喂给 OpenCV 会让俯仰角带约 180° 翻转。
* 用 `[36, 45]`（外角 + 内角）会让对称模型拟合非对称观测，偏转角带系统偏差。

改完这两处后，仿真人脸的姿态角**回解误差 0.01°**（`tools/selftest.py` 可复现）。

### 4.2 专注度 = 模糊综合评价 + 角度得分

1. 面部 68 点 → 四个几何量（嘴张开比、眼睁开比、头部斜率、嘴角比例）
2. 几何量 → 表情（4 条硬规则）
3. **四种模糊算子并行计算**（M(Λ,V)、M(Λ,+)、M(*,V)、M(*,+)），
   按结果的**方差最大**自动择优 —— 算子选择不写死，由数据分布决定
4. 表情得分 ⊕ 头部俯仰角得分（分段线性），按 0.5/0.5 融合
5. 分数 → 四档等级

### 4.3 注意力分散的双路判定

* **路 1 视线偏移**：`gaze_yaw` 超过门限
* **路 2 持续低专注度**：专注度低于门限**且持续超过 N 秒**

两路**跨模块复用**同一个专注度分（管线第 153 行注释写明），
不重复看俯仰角，避免同一个证据被算两遍。
状态机做指数平滑 + 单次限幅 + 超时清零，避免抖动导致误报。

### 4.4 行为分类

28 点 → bbox 归一化 → 56 维 → 逻辑回归（纯 numpy 推理，判据可解释）。
权重由 `scripts/train_behavior.py` 训练后导出为 `backend/weights/behavior.npz`：

```
W[56,15]  b[15]  scaler_mean[56]  scaler_scale[56]  classes[15]
```

推理端算 `W.T @ ((x-mean)/scale) + b`，与 sklearn 的 `coef_.T` 对齐。

---

## 五、命令行

```powershell
cd D:\huicha-project\backend
D:\yolo_env\Scripts\python.exe -m huicha.cli --help
```

| 命令 | 作用 |
|---|---|
| `infer --video a.mp4` | 推理视频，输出 `result.json` |
| `demo --port 8000 --autostart` | 启动演示服务 |
| `train --data data/splits` | 训练行为分类器 → `backend/weights/behavior.npz` |
| `calib --samples data/calib --write` | 阈值标定 → 写回 `configs/calib.yaml` |
| `eval --attention data/labels/attention` | 评测 κ / 行为准确率 / 事件 P-R-F1 |
| `export --format onnx\|engine\|npz` | 导出模型 |
| `bench --frames 200` | 帧率自测 |
| `config --show` / `--set key=value` | 查看/修改阈值 |
| `doctor` | 环境自检（依赖、权重、运行时状态一览） |

---

## 六、脚本（scripts/）

所有脚本共用 `scripts/_CONVENTIONS.md` 里的硬契约（目录、类序、索引、特征构造、坐标系）。

| 脚本 | 作用 |
|---|---|
| `collect.py` | 采集原始视频 → 抽帧 |
| `convert_label.py` | COCO / VOC / LabelMe → YOLO 行为标注 |
| `split_dataset.py` | 按人分组划分 train/val/test（防同一��人跨集泄漏） |
| `kappa_check.py` | 标注一致性检查 |
| `train_behavior.py` | 训练行为分类器 → `behavior.npz` |
| `calibrate.py` | 阈值标定 → `calib.yaml` |
| `bench_fps.py` | 帧率分模块分解 |
| `ablation.py` | 消融实验（模糊算子 / 双路判定 / 归一化 / 平滑 / 透视修正） |

---

## 七、接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | 运行状态 |
| POST | `/api/start` | `{source: mock\|upload\|camera, model, precision}` |
| POST | `/api/stop` | 停止 |
| POST | `/api/upload` | multipart，字段 `file` |
| POST | `/api/camera` | `{device: 0}` 开启摄像头 |
| GET | `/api/camera/devices` | 枚举摄像头 |
| GET | `/api/config` | 读全部阈值 |
| POST | `/api/config` · `/api/settings` | 写阈值（两个路径等价） |
| GET | `/api/roster` | 人脸库列表 + 概览 |
| POST | `/api/roster` | 登记人脸（multipart 图片 / JSON 特征向量） |
| DELETE | `/api/roster/{姓名}` | 删除身份 |
| GET | `/api/attendance` `/api/behaviors` `/api/persons` `/api/events` | 数据查询 |
| GET | `/api/report` `/api/report.csv` `/api/export.csv` | 报告导出 |
| WS | `/ws` | 15 Hz 推帧 |

---

## 八、当前状态：哪些是真的，哪些还是占位

### 已经能用（有实测数据支撑）

- 端到端管线：关键点 → 姿态 → 专注度 → 行为 → 双路判定 → 推送
- 几何算法全部真实实现（PnP 姿态、表情几何量、模糊综合评价、双路判定、状态机）
- 仿真后端**几何自洽**：人体比例正确、脸是刚体、经针孔相机投影，
  PnP 回解误差 0.01°，可以直接用来验证算法
- 全部 REST 接口（含人脸库登记/删除、摄像头、报告导出）
- 前端 5 页 + 人脸库管理页，REST 全部接通，`npm run build` 通过

### 还没有数据支撑（**不能用来写实验结论**）

| 项 | 现状 | 缺什么 |
|---|---|---|
| 关键点模型 | 走 `MockKeypointBackend` | RTMPose Halpe-136 权重 + mmcv/mmdet |
| 行为模型 | 恒返回「正常坐姿」 | 真实标注 → 训练 → `behavior.npz` |
| 人脸识别 | 几何描述子兜底 | `face_recognition` + 真实人脸库 |
| 活体检测 | 接口在、模型不在 | MiniFASNet 权重（当前**不会**拦截翻拍） |
| 阈值标定 | `calib.yaml` 里的值是占位值 | 在自己教室自己机位重跑 `calibrate.py` |
| TensorRT | 代码完整，未验证 | engine 文件 + CUDA 环境 |
| 座位掩膜 | 关闭 | 画一张自己教室的 `configs/seatmap.png` |

> ★ `configs/calib.yaml` 里每个数字旁边都写了「必须自己标定」——
> 正式实验前请跑 `python -m huicha.cli calib --samples data/calib --write`，
> 并把 `calibration:` 元信息块填进技术报告。

---

## 九、结题还差什么

1. **真实数据**（瓶颈）：≥3 类真实课堂视频 + 行为标注 + 专注度标注 + 人脸库
2. **训练行为模型**：跑通 `scripts/train_behavior.py`，拿到 15 类 Top-1 与关键类召回
3. **阈值标定**：在目标教室跑 `scripts/calibrate.py`，更新 `calib.yaml`
4. **模型导出与边缘验证**：ONNX → INT8 → TensorRT，出 FPS 与精度对比表
5. **消融实验**：跑 `scripts/ablation.py`，出各模块贡献度表
6. **交付物**：实验报告、软著材料、演示视频
