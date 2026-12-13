# 慧察 · 匿名课堂行为分析系统

> 真实课堂视频 → YOLOX 人体检测 → RTMW 姿态关键点 → 三类行为识别 → WebSocket → Vue 匿名看板。
> 只统计**人数、临时轨迹、行为**：不显示姓名，不做人脸身份识别，不保存人脸。

> **第一次使用本项目？请先阅读 [《使用说明》](docs/使用说明.md)。**
> 里面有整理后的目录说明、启动/停止方法、六页功能、推荐演示流程和常见问题。
> 本文保留完整技术细节与开发约定。

---

## 0. 能力边界（务必先读）

| 常见说法 | 事实 |
|---|---|
| 行为识别能力 | **仅 3 类已训练**：低头写字（ID 1）、起立（ID 7）、抬手（ID 8）。其余 12 类无训练样本，**不得宣称支持完整 15 类** |
| “准确率 97.09%” | 仅 ClaBehavior 训练/测试划分内的 Top-1，**不是**真实课堂视频准确率（视频无逐人行为真值） |
| 「严重低头」数据 | SCB-Dataset 已备好 4097 个真实姿态样本，但**已验证不可直接并入**（域偏移 0.92，原三类召回从 97% 掉到 88%）。详见 `docs/真实课堂数据集.md` 第十节 |
| 专注度 | 未标定几何输出（接口显式返回 `attention_calibrated=false`），**不能用于考核、处分等决策** |
| 实时性 | 当前实测为**每 10 帧采样**、处理速度 4.65 帧/s（约 1.5 倍实时回放），不是 30fps 全帧实时 |
| 匿名 | 全链路无姓名、无人脸识别；人员仅以 `ID-01` 等本段视频内临时轨迹表示 |
| 未验证项 | TensorRT / GPU 推理 / 全帧实时性能 / 抬手类真实视频专项 / 座位掩膜 |

验收记录见 `docs/最终验收报告.md`；已知问题清单见第九节。

---

## 一、30 秒跑起来

### 一键（推荐）

双击项目根目录 **`start.bat`**：自动拉起后端（8000）+ 前端（5174），健康检查通过后打开浏览器。

```powershell
# 等价命令行方式
powershell -NoProfile -ExecutionPolicy Bypass -File start.ps1     # 前后端都起（默认自动开浏览器）
powershell -NoProfile -ExecutionPolicy Bypass -File start.ps1 -NoFrontend   # 只起后端
powershell -NoProfile -ExecutionPolicy Bypass -File start.ps1 -NoBrowser   # 不自动开浏览器
powershell -NoProfile -ExecutionPolicy Bypass -File stop.ps1      # 一键停止（或双击 stop.bat）
```

### 手动方式

后端（服务端解释器，装有 fastapi / uvicorn / onnxruntime）：

```powershell
$env:PYTHONHOME=''; $env:PYTHONPATH=''   # ★ 本机 PYTHONHOME 被污染过，先清空
cd D:\huicha-project\backend
D:\ETest5\Python38\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```

前端：

```powershell
cd D:\huicha-project\frontend
npm run dev -- --host 127.0.0.1    # → http://127.0.0.1:5174（Vite 代理 /api 与 /ws 到 8000）
```

生产模式：`npm run build` 产出 `frontend/dist/`，直接访问 `http://127.0.0.1:8000`（后端托管）。

在线协议冒烟验收（后端已启动时）：

```powershell
cd D:\huicha-project
node scripts\verify_online.mjs     # → reports\online_websocket_check.json，全部 check 为 true 才算过
```

### 环境事实

| 项 | 值 |
|---|---|
| 服务端解释器 | `D:\ETest5\Python38\python.exe`（fastapi/uvicorn/onnxruntime；pip 走不通代理，装不了新包） |
| 训练/离线解释器 | `D:\yolo_env\Scripts\python.exe`（numpy/cv2/sklearn/scipy/torch 齐全） |
| ONNX 模型缓存 | `C:\Users\Lenovo\.cache\rtmlib\hub\checkpoints`（首次推理自动下载，配置见 `backend/configs/keypoint.yaml`） |
| 默认分析视频 | `data\raw_videos\classroom_cn.mp4`（国内课堂，1920×1080 / 30fps / 1115 帧 / 37.2 秒；来源见 `docs/演示视频来源.md`） |
| 上传视频落盘 | `backend\uploads\` |
| 运行日志 | `reports\server-stdout.log`、`reports\server-stderr.log`、`reports\vite-*.log` |

---

## 二、目录结构

```
D:\huicha-project\
├── start.bat / stop.bat / start.ps1 / stop.ps1   ★ 一键启停（2026-12-08 新增）
├── backend\
│   ├── server.py            FastAPI：REST + WebSocket + 静态托管（真实视频逐帧推理）
│   ├── configs\             全部阈值与参数（唯一真源）
│   │   ├── keypoint.yaml    感知后端 = rtmw_onnx（真实模型失败直接报错，不回退 Mock）
│   │   └── privacy.yaml     匿名模式开关（anonymous: true）
│   ├── weights\behavior.npz 三类行为模型（56 维逻辑回归）
│   ├── uploads\             上传的视频
│   ├── tests\               ★ pytest 自动化测试（136 点映射 / 匿名接口 / 会话存储）
│   └── huicha\
│       ├── common\sessions.py     ★ 匿名会话汇总持久化（只存聚合量）
│       ├── perception\rtmw.py      ★ YOLOX + RTMW ONNX 真实感知，RTMW-133 → 项目 136 点
│       ├── perception\face.py / facebank.py   遗留：匿名模式下不实例化，不在链路中
│       ├── assessment\     专注度 / 表情 / 模糊评价（几何实现，未标定）
│       ├── decision\       behavior / dispersion / state / seatmask
│       ├── deploy\         PyTorch / ONNX / TensorRT 三后端封装（TensorRT 未验证）
│       ├── pipeline.py     端到端管线（含匿名开关）
│       └── cli.py          命令行入口
├── frontend\                Vue 3 + Vite + Element Plus + ECharts + Tailwind（六页匿名看板）
├── scripts\                 数据/训练/验收脚本（_CONVENTIONS.md 是硬契约）
│   ├── run_real_video.py          离线完整视频链路 + 匿名标注回放
│   ├── verify_online.mjs          WebSocket 在线协议验收
│   ├── prepare_clabehavior.py     ClaBehavior → 训练数据准备
│   ├── prepare_scb5.py            SCB-Dataset YOLO 子包 → 训练数据准备
│   └── verify_behavior_runtime.py 行为模型运行时自检
├── data\                    raw_videos / scb5 / scb5-ready / clabehavior(-ready) / sessions
├── docs\                    申报材料 / 规划文档 / 真实课堂数据集.md / 最终验收报告.md
├── reports\                 验收与实验产物（JSON 报告、标注回放、服务日志）
└── archive\                 早期静态 demo 留档（已被 frontend/ 取代）
```

---

## 三、数据契约（前后端唯一真源）

**`backend/huicha/common/types.py` 是所有结构的定义处**，前端 `src/data/store.js` 消费其序列化字段。

| 概念 | 约定 |
|---|---|
| 关键点 | **项目自定义 136 点顺序（不是标准 Halpe 排列）**：0–16 躯干 / 17–37 左手 21 / 38–58 右手 21 / 59–126 面部 68 / 127–135 扩展 9；`[136,3]` = (x, y, score)。RTMW 的 133 点由 `rtmw.py::rtmw133_to_huicha136` 转换（扩展点由颈/髋中点、bbox 上沿等派生） |
| 行为 | 15 类槽位（`types.py::BEHAVIORS`），**已训练 3 类**：1 低头写字 / 7 起立 / 8 抬手；其余 12 类被负偏置抑制 |
| 特征 | 56 维 = 28 个身体点 × 2 坐标；bbox 由这 28 点自身求，归一化到 [-1,1] |
| 轨迹 | `ID-01…`，仅当前视频会话内有效，重启视频即清除；**跨会话同编号不表示同一人** |
| 会话汇总 | 每次停止/换视频自动落盘 `data/sessions/*.json`：时间、帧数、人数、行为计数、ID 级观测统计；**不含图像、骨架、姓名** |
| 专注度 | 0~1 + 四档（阈值在 `configs/attention.yaml`），**未标定** |
| 推帧 | WebSocket `/ws`：**只有新帧到达才推送**；帧含 `frame_jpeg`（真实 JPEG）、`people[].bbox / kp136 / behavior / attention`、`backend`、`behavior_ready`、`attention_calibrated=false` |

---

## 四、隐私边界（匿名模式）

`configs/privacy.yaml`：

```yaml
anonymous: true              # 匿名模式
identity_store: false        # 不保存身份
face_image_retention: false  # 不保存人脸图像
track_scope: current_video_only
```

落到代码与接口：

- `pipeline.py`：匿名模式**不实例化 `FaceIdentifier`**（`self.face = None`），不执行人脸识别与活体检测；
- `/api/health` 如实披露：`face_mode=disabled`、`liveness_enabled=false`；
- `/api/persons`、`/api/attendance`、`/api/events` 输出**没有 name 字段**（`scripts/verify_online.mjs` 逐项断言）；
- **CSV 导出无姓名列**：`/api/report.csv` 表头为「目标ID / 观测帧数 / 平均专注度(未标定) / 到课状态」，`/api/export.csv` 为「时刻 / 目标ID / 事件类型 / 证据值」；
- **人脸库接口在匿名模式下一律 403**：`GET/POST /api/roster`、`DELETE /api/roster/{who}` 由 `_identity_disabled()` 拦截，不会因 `pipeline.face is None` 而 500；
- **会话汇总只存聚合量**：`data/sessions/*.json` 写入前经 `_assert_anonymous()` 闸门，出现 `name/face/encoding/image/kp136/frame_jpeg` 任一字段即拒绝落盘；
- 前端六个页面均不显示学生姓名，原「人脸库」页已改为「隐私与数据」并附带历史会话管理。

> 遗留说明：`facebank.py`、`face.yaml` 等历史人脸库代码仍在仓库中，但**不在匿名主链路**；接口层已用 403 封死，保留只为历史代码可追溯。
> 若要恢复身份功能，必须同时改 `privacy.yaml` 并重启，且这违反项目既定口径——不要这么做。

---

## 五、算法要点

### 5.1 真实感知（`perception/rtmw.py`）

- 人体检测：**YOLOX-tiny HumanArt**（ONNX，输入 416×416，`det_score_thr=0.4`，`max_persons=12`）；
- 姿态：**RTMW-DW-L-M**（SimCC Cocktail14，270e，256×192），ONNX Runtime **CPU / FP32**；
- RTMW 133 点 → 项目 136 点：躯干/手/面按段拷贝，扩展 9 点（头顶、颈、胸、髋等）派生；
- 真实模型加载失败 → **直接报错，不静默回退 Mock**。

### 5.2 行为分类（仅三类）

28 点 → bbox 归一化 → 56 维 → softmax 逻辑回归（纯 numpy 推理，判据可解释）。
权重 `backend/weights/behavior.npz`：

```
W[56,15]  b[15]  scaler_mean[56]  scaler_scale[56]  classes[15]
```

训练数据：ClaBehavior（400 图 COCO）中可明确映射的 1329 个目标，用 **RTMW 真实姿态**推理出 136 点后训练（`write→低头写字(1)`、`stand→起立(7)`、`raise_hand→抬手(8)`）。
test Top-1 **97.09%** —— 仅代表该数据划分，不等于真实课堂准确率（详见 `reports/behavior_train.json` 与 `docs/真实课堂数据集.md` 第七节）。

### 5.3 专注度（未标定）

面部 68 点 → 四个几何量 → 表情规则 → 四种模糊算子并行、按方差自动择优 → 与头部俯仰角得分融合 → 四档。
当前输出**仅证明链路与算法可运行**；阈值未在目标教室标定，`attention_calibrated=false` 全程披露。

### 5.4 历史经验（仿真阶段沉淀，仍然有效）

- 三维人脸模型必须写在**相机坐标系**（x 右 / y 下 / z 远），PnP 点表解剖对称 `[30, 8, 36, 42, 48, 54]`（双眼都取外角），否则俯仰角带 ~180° 翻转或系统偏差（仿真回解误差 0.01° 可复现）；
- 注意力分散双路判定（视线偏移 OR 持续低专注）跨模块**复用同一专注度分**，不重复计证据；
- 状态机指数平滑 + 单次限幅 + 超时清零，抑制抖动误报。

---

## 六、命令行与脚本

```powershell
cd D:\huicha-project\backend
D:\yolo_env\Scripts\python.exe -m huicha.cli --help
```

| 命令 | 作用 |
|---|---|
| `infer --video a.mp4` | 推理视频，输出 `result.json` |
| `train --data data/splits` | 训练行为分类器 → `backend/weights/behavior.npz` |
| `calib --samples data/calib --write` | 阈值标定 → 写回 `configs/calib.yaml`（**尚未在本教室执行**） |
| `eval --attention data/labels/attention` | 评测 κ / 行为准确率 / 事件 P-R-F1 |
| `export --format onnx\|engine\|npz` | 导出模型（TensorRT engine 未验证） |
| `bench --frames 200` | 帧率自测 |
| `config --show` / `--set key=value` | 查看/修改阈值 |
| `doctor` | 环境自检 |

行为模型重训（**必须先过体检**）：

```powershell
# ① 合并多来源数据
D:\ETest5\Python38\python.exe scripts\build_merged_trainset.py `
  --clabehavior data\clabehavior-ready --scb5 data\scb5-ready `
  --scb5-raw data\scb5\SCB_BowTurnHead_20250509\SCB5-Turn-Bow-Head-2024-9-17 `
  --out data\behavior-merged

# ② 体检（源可区分度 > 0.85 时禁止训练）
D:\yolo_env\Scripts\python.exe scripts\diagnose_domain_shift.py `
  --merged-root data\behavior-merged --out reports\domain_shift_check.json

# ③ 训练（类不平衡时加 --balance resample）
D:\yolo_env\Scripts\python.exe scripts\train_behavior.py `
  --splits data\behavior-merged\splits --labels data\behavior-merged\labels\behavior `
  --keypoints data\behavior-merged\labels\keypoints --frames data\behavior-merged\frames `
  --balance resample --out backend\weights\behavior.npz
```

> ★ 验收只看**逐类召回**，不看总准确率：多数类占比高时 91% 的准确率
> 可能对应「低头写字召回 43%」这种完全不可用的模型。

`scripts/`（共用 `_CONVENTIONS.md` 硬契约）：

| 脚本 | 作用 |
|---|---|
| `run_real_video.py` | **离线完整视频链路**：逐帧推理 + 匿名标注回放 + e2e 报告 |
| `verify_online.mjs` | **在线协议验收**：WebSocket 连收 6 帧、JPEG 互异、136 点齐全、无姓名字段 |
| `prepare_clabehavior.py` | ClaBehavior 数据 → 三类训练集 |
| `prepare_scb5.py` | SCB-Dataset YOLO 子包 → 训练集；只映射 `hand-raising→8 / write→1 / BowHead→14`，`read` 与 `TurnHead` 明确排除 |
| `build_merged_trainset.py` | 合并多个就绪数据集（硬链接复用图片，不占额外空间） |
| `diagnose_domain_shift.py` | ★ **合并多来源数据前必做**的体检：输出「源可区分度」与「类不平衡比」，>0.85 判定禁止合并 |
| `verify_behavior_runtime.py` | 行为模型 NPZ 运行时自检 |
| `verify_behavior_smoothing.py` | 量化平滑前后的逐人行为切换次数；只衡量振荡，不衡量准确率 |
| `collect.py / convert_label.py / split_dataset.py / kappa_check.py / train_behavior.py / calibrate.py / bench_fps.py / ablation.py` | 数据采集 / 标注转换 / 划分 / 一致性 / 训练 / 标定 / 帧率 / 消融 |

### 自动化测试

```powershell
cd D:\huicha-project
D:\ETest5\Python38\python.exe -m pytest backend\tests -q      # 当前 18 项全过
```

| 测试文件 | 覆盖内容 |
|---|---|
| `test_rtmw_layout.py` | 133→136 点分段映射、派生的扩展点、低置信度回退、输入不被篡改 |
| `test_sessions.py` | 会话读写/删除、目录穿越防护、**身份与图像字段落盘闸门** |
| `test_server_privacy.py` | roster 三接口 403、health/attendance 无姓名、两个 CSV 表头、停止后只落一份会话且幂等 |
| `test_temporal_behavior.py` | 行为滑窗/驻留平滑、轨迹独立与过期清理、事件本地时间格式 |

> 测试用 `TestClient` + 临时会话目录，**不加载真实模型**，秒级跑完；
> 改动 `rtmw.py` 的点序或 CSV 列时，这里会先报红。

---

## 七、接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` | `ok / running / backend(rtmw_onnx) / face_mode(disabled) / liveness_enabled(false) / behavior_ready / error` |
| POST | `/api/start` | `{"source":"upload"\|"camera", "camera_index":0}`；历史值 `mock` 会被映射为 `upload` 跑真实视频；无默认视频且未上传时返回 400 |
| POST | `/api/stop` | 停止并清除旧帧 |
| POST | `/api/upload` | multipart，字段 `file`；落盘 `uploads/` 后立即真实推理 |
| POST | `/api/camera` · `/api/camera/stop` | 摄像头实时输入 |
| GET | `/api/camera/devices` | 枚举本机摄像头 |
| GET | `/api/config` · POST `/api/config` / `/api/settings` | 阈值读写（两路径等价） |
| GET | `/api/persons` `/api/attendance` `/api/behaviors` `/api/events` | 匿名数据查询（**无 name 字段**） |
| GET | `/api/report` `/api/report.csv` `/api/export.csv` | 报告导出（**CSV 无姓名列**） |
| GET | `/api/sessions` | 已结束的**匿名会话汇总**列表（倒序，不含逐帧明细） |
| GET | `/api/sessions/{id}` | 单会话详情（人数/行为计数/ID 级观测统计） |
| DELETE | `/api/sessions/{id}` | 删除一份会话汇总 |
| WS | `/ws` | 新帧到达才推送；含真实 JPEG 帧、人体框、136 点骨架、行为 |
| GET/POST/DELETE | `/api/roster` | **匿名模式一律 403**（见第四节） |

---

## 八、验收与复现

| 验收项 | 命令 | 产物 |
|---|---|---|
| 自动化测试 | `D:\ETest5\Python38\python.exe -m pytest backend\tests -q` | 18 passed |
| 一键启停 | `start.bat` → 使用 → `stop.bat` | `reports\server-*.log`、`reports\vite-*.log` |
| 在线协议 | `node scripts\verify_online.mjs`（先启动后端） | `reports\online_websocket_check.json` |
| 离线完整视频 | `D:\ETest5\Python38\python.exe scripts\run_real_video.py`（需 rtmlib） | `reports\domestic_classroom_annotated.mp4/.jpg` + `domestic_video_e2e.json` |
| 行为模型自检 | `D:\yolo_env\Scripts\python.exe scripts\verify_behavior_runtime.py` | `reports\behavior_runtime_check.json` |
| 会话落盘 | 启动视频 → `/api/stop` → 打开「隐私与数据」页 | `data\sessions\*.json` + 页面表格 |
| 前端构建 | `cd frontend; npm run build` | `frontend\dist\` |

历次验收汇总与数据：**`docs/最终验收报告.md`**。

---

## 九、已知问题（2026-12-10 更新）

1. 视频无逐人行为真值，**不能声称视频识别准确率为 97.09%**；
2. 已观察到坐着的学生被误判为「起立」；新增的 5 帧行为平滑使真实记录中的标签切换减少 **69.2%**（78→24），但**持续误分类仍未修正**，需真值与模型修正；
3. 当前视频**没有抬手预测**，第三类未经真实视频验证；
4. 最大 5 人 / 5 条轨迹可能含误检或轨迹断裂，未逐帧人工核验；
5. 专注度是未标定几何输出，不能用于考核或处分；
6. TensorRT、GPU ONNX、全帧实时性能均未验证（实测约 0.2–4.6 帧/s，取决于是否含模型加载）；
7. 座位掩膜仍关闭；
8. 服务随会话中断会停止：**接手先检查 8000 / 5174 端口，不要假定服务仍在运行**；
9. **行为数据仍缺 10 类**：已用 SCB-Dataset 补出「严重低头」**4097 个真实 RTMW 姿态样本**（`data/scb5-ready/`），但**已验证不能直接并入训练**——用 56 维特征区分两个数据源的交叉验证准确率 92.1%，合并后原三类召回从 97.09% 掉到 88.37%，故**未替换线上权重**。合并前须先跑 `scripts/diagnose_domain_shift.py` 体检；
10. 从 hf-mirror 下载 SCB 包**极慢**（实测约 0.1–0.14 MB/s，779MB 需数小时），下载脚本支持 `curl -C -` 断点续传；
11. 前端热更新时若编辑工具残留 `.tmpdir` 临时目录，Vite watcher 会因 `EBUSY` 崩溃退出——清理后重启即可。

## 十、后续路线（优先级从高到低）

1. 为真实视频补**逐人行为真值**（帧号 × 轨迹 ID × 真实行为），重点修正「坐姿误判为起立」；
2. 找一段**明确包含抬手动作**的视频做第三类专项验证；
3. 在目标教室做**阈值标定**（`scripts/calibrate.py` → `configs/calib.yaml`），让专注度从几何输出变成可用指标；
4. 「严重低头」数据**已就绪但不可直接合并**（`data/scb5-ready/`，4097 人）。可行路径：
   给真实课堂视频补逐人真值（唯一同分布数据，优先级最高）→ 或用 SCB 训练独立的「低头」模型与三类模型并行输出 → 或做域适应后再合并；
5. 全帧性能与 GPU / TensorRT 路线（`bench_fps.py`、`deploy/runtime.py`）；
6. 剩余类别行为的数据补充与训练（数据选型见 `docs/真实课堂数据集.md`）。

> **两条红线**：不要重新退回 Mock；不要重新加入学生姓名或人脸识别。
