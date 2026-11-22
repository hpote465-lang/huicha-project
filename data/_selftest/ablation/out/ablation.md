# 慧察课堂 —— 消融实验报告

- 生成时间：2026-11-16 21:46:57
- 样本总数：**150** 帧（带专注度标注 150 帧，带行为标注 150 帧）
- 指标口径：全部来自 `backend/huicha/eval/metrics.py`（`summarize_attention` / `cohens_kappa(n_classes=4)` / `summarize_behavior` / `event_prf` / `false_alarm_rate`）

## 模糊算子择优

**问题**：四算子并行 + 按结果方差自动择优，比固定用单一算子好在哪？

| 变体 | 改了什么 | 期望影响 | κ | pearson | spearman | top1 | 关键类召回 | 事件P | 事件R | 事件F1 | 误报率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线：四算子并行按方差择优 | 默认行为，不做任何改动 | 基准 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 固定 min_max (M(Λ,V)) | FuzzyEvaluator 只允许 min_max 一个算子参与 | 变差：主因素突出型会把结果推向极端，边界样本易抖动 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 固定 min_add (M(Λ,+)) | FuzzyEvaluator 只允许 min_add 一个算子参与 | 变差：取小求和会低估高分，连续分整体偏低 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 固定 mul_max (M(*,V)) | FuzzyEvaluator 只允许 mul_max 一个算子参与 | 变差：加权后取最大，权重敏感，等级区分度下降 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 固定 mul_add (M(*,+)) | FuzzyEvaluator 只允许 mul_add 一个算子参与 | 变差：经典加权平均最平滑，但分不出明显差异的样本 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |

**结论**：本项用 150 个带标注样本（专注度）、60 个带行为标注样本、25 个真值事件。 实测各变体与基线**指标完全一致**（差异为 0）：「固定 min_max (M(Λ,V))」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.000、误报率 +0.000；「固定 min_add (M(Λ,+))」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.000、误报率 +0.000；「固定 mul_max (M(*,V))」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.000、误报率 +0.000；「固定 mul_add (M(*,+))」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.000、误报率 +0.000 ★ 根因：backend 的 FuzzyEvaluator 用 one-hot 权重向量（表情编号 → 单元素为 1），对 one-hot 权重，min_max/min_add 的 min(w_i,r_i) 与 mul_max/mul_add 的 w_i·r_i 都只保留权重对应的那一行，四个算子结果逐元素相同 → 归一化后方差也相同 → 「按方差择优」退化为任意选取。 逐表情核对（分数 / 方差）：表情0: 四算子完全相同；表情1: 四算子完全相同；表情2: 四算子完全相同；表情3: 四算子完全相同。 实际选中的算子计数：min_max=360。 结论：该设计在本实现下**不产生数值差异**。若要让它真正起作用，需要把表情判定的连续置信度（而非 one-hot）作为权重向量传入 FuzzyEvaluator。

## 双路独立判定

**问题**：视线偏移 OR 持续低专注度 的双路判定，比只用一路强在哪？

| 变体 | 改了什么 | 期望影响 | κ | pearson | spearman | top1 | 关键类召回 | 事件P | 事件R | 事件F1 | 误报率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线：双路取或 | 视线偏移 与 持续低专注度 任一命中即报事件 | 基准 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 仅视线偏移 | 关闭「持续低专注度」一路 | 变差：漏掉「头不动但人在走神」的情况 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 仅持续低专注度 | 关闭「视线偏移」一路 | 变差：漏掉「抬头看窗外但综合分还够」的情况 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.000 | 0.000 | 0.000 | 0.000 |

**结论**：本项用 150 个带标注样本（专注度）、60 个带行为标注样本、25 个真值事件。 实测到指标差异：「仅视线偏移」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.000、误报率 +0.000；「仅持续低专注度」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 -0.233、误报率 -312.000

## bbox 归一化

**问题**：行为特征按人自身外接框归一化，比直接用原始像素坐标好在哪？

| 变体 | 改了什么 | 期望影响 | κ | pearson | spearman | top1 | 关键类召回 | 事件P | 事件R | 事件F1 | 误报率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线：bbox 归一化 | extract_features：28 点自身外接框 → [-1,1] | 基准 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 不归一化（原始像素） | 直接用原始像素坐标做特征 | 变差：前排后排投影尺度差数倍，分类器过拟合近景 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |

**结论**：本项用 150 个带标注样本（专注度）、60 个带行为标注样本、25 个真值事件。 实测各变体与基线**指标完全一致**（差异为 0）：「不归一化（原始像素）」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.000、误报率 +0.000

## 状态机指数平滑

**问题**：状态机用指数平滑累计「持续低专注度秒数」，比直接用瞬时值稳在哪？

| 变体 | 改了什么 | 期望影响 | κ | pearson | spearman | top1 | 关键类召回 | 事件P | 事件R | 事件F1 | 误报率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线：指数平滑 | StateHub.smooth_alpha 取配置值（默认 0.5） | 基准 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 不平滑 (alpha=1) | smooth_alpha=1，等于直接采用瞬时值 | 变差：单帧误检即触发误报 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.091 | 0.600 | 0.159 | 492.000 |

**结论**：本项用 150 个带标注样本（专注度）、60 个带行为标注样本、25 个真值事件。 实测到指标差异：「不平滑 (alpha=1)」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 -0.074、误报率 +180.000

## 透视修正

**问题**：视线角用 gaze_yaw（头相对身体 + 人相对镜头方位角合成），比直接用 PnP 的 yaw 好在哪？

| 变体 | 改了什么 | 期望影响 | κ | pearson | spearman | top1 | 关键类召回 | 事件P | 事件R | 事件F1 | 误报率 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基线：透视修正 gaze_yaw | solve_head_pose 返回的 gaze_yaw | 基准 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.144 | 0.600 | 0.233 | 312.000 |
| 不修正（直接用 PnP yaw） | 用 solve_head_pose 返回的 yaw 原始欧拉角 | 变差：人体侧转时头相对镜头的偏角被算重，误报/漏报 | 0.035 | 0.956 | 0.692 | 0.050 | 0.333 | 0.229 | 0.960 | 0.369 | 315.000 |

**结论**：本项用 150 个带标注样本（专注度）、60 个带行为标注样本、25 个真值事件。 实测到指标差异：「不修正（直接用 PnP yaw）」：κ +0.000、pearson +0.000、top1 +0.000、事件F1 +0.137、误报率 +3.000

## 附：各变体实际生效的参数

```json
{
  "基线：四算子并行按方差择优": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "固定 min_max (M(Λ,V))": {
    "fuzzy_operators": [
      "min_max"
    ],
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "固定 min_add (M(Λ,+))": {
    "fuzzy_operators": [
      "min_add"
    ],
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "固定 mul_max (M(*,V))": {
    "fuzzy_operators": [
      "mul_max"
    ],
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "固定 mul_add (M(*,+))": {
    "fuzzy_operators": [
      "mul_add"
    ],
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "基线：双路取或": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "仅视线偏移": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "gaze",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "仅持续低专注度": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "low",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "基线：bbox 归一化": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "不归一化（原始像素）": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": false,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "基线：指数平滑": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "不平滑 (alpha=1)": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": 1.0,
    "use_perspective": true
  },
  "基线：透视修正 gaze_yaw": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": true
  },
  "不修正（直接用 PnP yaw）": {
    "fuzzy_operators": "auto_by_variance(全部4个)",
    "dual_mode": "both",
    "normalize_bbox": true,
    "smooth_alpha": "config(0.5)",
    "use_perspective": false
  }
}
```
