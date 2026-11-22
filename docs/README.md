# 项目文档索引

慧察课堂专注度评估与行为智能感知平台的全部申报与规划材料。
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

---

## 这三份文档和代码的对应关系

| 文档承诺 | 代码实现 | 状态 |
|---|---|---|
| 关键点检测（Halpe-136） | `backend/huicha/perception/keypoint.py` | ✅ 代码就绪，缺权重 |
| 头部姿态解算 + 透视修正 | `backend/huicha/common/geometry.py` | ✅ 实测回解误差 0.01° |
| 几何表情识别（4 类） | `backend/huicha/assessment/expression.py` | ✅ |
| 模糊综合评价 + 算子自动择优 | `backend/huicha/assessment/fuzzy.py` | ✅ 择优实测生效 |
| 专注度四档评价 | `backend/huicha/assessment/attention.py` | ✅ |
| 15 类课堂行为识别 | `backend/huicha/decision/behavior.py` + `scripts/train_behavior.py` | ⚠️ 代码就绪，缺标注数据 |
| 注意力分散双路判定 | `backend/huicha/decision/dispersion.py` | ✅ |
| 人脸识别与点名 | `backend/huicha/perception/face.py` / `facebank.py` | ⚠️ 缺 face_recognition 与人脸库 |
| 活体检测（翻拍拒绝） | `backend/huicha/perception/face.py::LivenessChecker` | ⚠️ 代码就绪，缺 MiniFASNet 权重 |
| 帧率 ≥ 10/15 FPS | `scripts/bench_fps.py` | ✅ 仿真下 283 FPS，接真模型待测 |
| 阈值标定 | `scripts/calibrate.py` | ⚠️ 代码就绪，须在目标教室实测 |
| 消融实验 | `scripts/ablation.py` | ✅ 代码就绪，须有标注数据 |
| 部署优化（ONNX/TensorRT） | `backend/huicha/deploy/runtime.py` | ⚠️ 代码就绪，缺 engine |

> 详细的「哪些能用、哪些还是占位」见仓库根目录 `README.md` 第八节。

---

## 文档里的数字与代码的关系

⚠️ **规划文档里的阈值、周期、指标数值是计划值，不是实测值。**
真正的实测结果一律以 `reports/` 下由脚本生成的报告为准：

| 报告 | 生成命令 |
|---|---|
| 行为模型训练报告 | `python -m huicha.cli train` |
| 阈值标定报告 | `python -m huicha.cli calib --samples data/calib --write` |
| 帧率分解报告 | `python scripts/bench_fps.py --markdown` |
| 消融实验报告 | `python scripts/ablation.py` |
| 综合评测报告 | `python -m huicha.cli eval --attention data/labels/attention` |
