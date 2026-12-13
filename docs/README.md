# 项目文档索引

慧察 · 匿名课堂行为分析系统的全部申报、规划与验收材料。
**代码在仓库根目录，本目录只放文档。**

---

## 申报材料

| 文件 | 说明 |
|---|---|
| `项目申请表_慧察课堂专注度评估平台.docx` | **项目的权威依据**：5 大研究内容、6 项技术指标、团队与进度安排。代码分层与目录结构严格按它组织，改代码前先看这份 |
| `双创中心开放项目运行计划.xlsx` | 双创中心立项的运行计划（经费、周期、任务分工） |
| `附件2_双创分室预计利用率统计表_含慧察.xlsx` | 场地利用率统计，含慧察的部署位置与预估占用 |
| `2026-2027学年秋季学期个性化晚自习实施计划表_含慧察.xlsx` | 晚自习场景的落地方案，含慧察的应用环节 |

## 规划文档

| 文件 | 说明 |
|---|---|
| `慧察项目规划书.docx` | 整体技术路线与里程碑规划 |
| `慧察项目全周期详细执行手册（含资源途径）.docx` | 从立项到结题的全周期执行步骤，含工具/数据/资源的获取途径 |

## 使用者入口

| 文件 | 说明 |
|---|---|
| `使用说明.md` | **先看这份**：目录结构、启动/停止、六页功能、推荐演示流程、自检命令与常见问题 |

## 交付与验收文档（2026-12-08 收口）

| 文件 | 说明 |
|---|---|
| `最终验收报告.md` | **当前真实状态的权威记录**：验收范围、环境、逐项结果（离线视频 / WebSocket 协议 / 浏览器 / 一键启停）、复现命令、已知问题与限制 |
| `真实课堂数据集.md` | 公开课堂数据集选型、15 类映射（历史规划）、ClaBehavior 三类训练链路落地记录、当前数据缺口 |
| `同类项目复用清单.md` | GitHub 同类项目选型、许可证边界、已移植组件与实测结果 |
| `演示视频来源.md` | 当前国内课堂默认视频的来源、规格、许可边界与历史样片说明 |

> ⚠️ **申报材料与规划文档里的阈值、周期、指标数值是计划值，不是实测值。**
> 申报材料中的「人脸点名 / 活体检测 / 15 类行为」为立项时规划；当前系统已按**匿名口径**收口，人脸能力永久移出主链路，行为模型只训练了 3 类。对外表述一律以 `最终验收报告.md` 为准。

---

## 文档承诺与代码实现的对应关系（2026-12-08 更新）

| 文档承诺 | 代码实现 | 状态 |
|---|---|---|
| 关键点检测 | `backend/huicha/perception/rtmw.py` | ✅ **已落地真实模型**：YOLOX-tiny HumanArt + RTMW-DW-L-M（ONNX Runtime CPU/FP32），RTMW-133 → 项目自定义 136 点；默认后端 `rtmw_onnx`，失败不回退 Mock |
| 头部姿态解算 + 透视修正 | `backend/huicha/common/geometry.py` | ✅ 仿真回解误差 0.01°；真实画面上未单独评测 |
| 几何表情识别（4 类） | `backend/huicha/assessment/expression.py` | ✅ 几何规则实现 |
| 模糊综合评价 + 算子自动择优 | `backend/huicha/assessment/fuzzy.py` | ✅ 择优实测生效 |
| 专注度四档评价 | `backend/huicha/assessment/attention.py` | ⚠️ 算法可运行，但**阈值未在本教室标定**，接口显式返回 `attention_calibrated=false`，不可用于评价学生 |
| 课堂行为识别 | `backend/huicha/decision/behavior.py` + `scripts/prepare_clabehavior.py` | ⚠️ **仅 3 类已训练**（低头写字 1 / 起立 7 / 抬手 8），权重 `backend/weights/behavior.npz`；其余 12 类无数据，不得宣称 15 类 |
| 注意力分散双路判定 | `backend/huicha/decision/dispersion.py` | ✅ 代码就绪；依赖未标定的专注度分，结论仅供参考 |
| 人脸识别与点名 | `backend/huicha/perception/face.py` / `facebank.py` | ⏸ **已按匿名口径移出主链路**（`configs/privacy.yaml: anonymous: true`）。代码留档但匿名模式下不实例化，接口无 `name` 字段 |
| 活体检测（翻拍拒绝） | `backend/huicha/perception/face.py::LivenessChecker` | ⏸ 同上，匿名模式不启用（`liveness_enabled=false`） |
| 帧率 | `scripts/run_real_video.py` / `scripts/bench_fps.py` | ⚠️ 真实 ONNX 采样处理 **4.65 帧/s**（每 10 帧采样，≈1.54× 实时回放）；30fps 全帧实时、GPU、TensorRT 均未验证 |
| 阈值标定 | `scripts/calibrate.py` | ⚠️ 代码就绪，`configs/calib.yaml` 仍为占位值，**须在目标教室实测** |
| 消融实验 | `scripts/ablation.py` | ⚠️ 代码就绪，须有标注数据 |
| 部署优化（ONNX/TensorRT） | `backend/huicha/deploy/runtime.py` | ⚠️ ONNX 路径已跑通；TensorRT 缺 engine 与 CUDA 环境 |
| 一键启停 | `start.bat` / `stop.bat` / `start.ps1` / `stop.ps1`（仓库根目录） | ✅ 2026-12-08 实测：启动→健康检查→在线验收→停止全链路通过 |

> 更详细的「哪些能用、哪些是限制」见仓库根目录 `README.md` 第 0 节与第九节，以及 `最终验收报告.md` 第五节。

---

## 文档里的数字与代码的关系

⚠️ **规划文档里的阈值、周期、指标数值是计划值，不是实测值。**
真正的实测结果一律以 `reports/` 下由脚本生成的报告为准：

| 报告 | 生成命令 | 说明 |
|---|---|---|
| `reports/real_video_e2e.json` | `D:\yolo_env\Scripts\python.exe scripts\run_real_video.py` | 真实视频离线全链路（人数 / 轨迹 / 行为计数 / 耗时） |
| `reports/online_websocket_check.json` | `node scripts\verify_online.mjs`（需后端已启动） | WebSocket 在线协议 10 项检查 |
| `reports/behavior_train.json` | `D:\yolo_env\Scripts\python.exe scripts\train_behavior.py` | 行为模型训练指标（97.09% 仅为该划分内测试值） |
| `reports/behavior_runtime_check.json` | `D:\yolo_env\Scripts\python.exe scripts\verify_behavior_runtime.py` | 行为模型 NPZ 运行时自检 |
| `reports/bench_fps.md` | `D:\yolo_env\Scripts\python.exe scripts\bench_fps.py --markdown` | 帧率分模块分解（仿真阶段数据） |
| `reports/ablation.md` | `D:\yolo_env\Scripts\python.exe scripts\ablation.py` | 消融实验（须有标注数据） |

> ⚠️ `reports/ablation.*` 与 `reports/bench_fps.*` 为仿真（Mock）阶段产物，**不代表真实模型性能**。
