# 第三方组件与参考来源

本项目只将许可证允许复用的代码纳入实现；无许可证或明确限制使用的仓库仅用于功能调研，不复制其代码。

## Namit-Adhikari / smart-cctv-monitoring-system

- 项目地址：https://github.com/Namit-Adhikari/smart-cctv-monitoring-system
- 上游许可证：**GNU Affero General Public License v3.0（AGPL-3.0）**
- 许可证原文：`licenses/Namit-Adhikari-AGPL-3.0.txt`
- 核查日期：2026-12-10
- 本次参考的上游文件：
  - `frontend/src/components/dashboard/ActivityLog.tsx`
  - `frontend/src/components/dashboard/AlertBanner.tsx`
  - `frontend/src/components/dashboard/StatsCard.tsx`
  - `frontend/src/components/dashboard/VideoSection.tsx`
  - `frontend/src/components/DetectionCanvas.tsx`

### 本项目中的移植与修改

| 本项目文件 | 来源 | 主要修改 |
|---|---|---|
| `frontend/src/components/ActivityFeed.vue` | 参考 `ActivityLog.tsx` 的表格结构 | 从 React/Ant Design 改为 Vue 3 + Tailwind；数据改为真实 WebSocket 帧推导的轨迹出现与行为变化；不使用上游模拟日志 |
| `frontend/src/components/AlertBanner.vue` | 参考 `AlertBanner.tsx` 的事件提示条与过渡效果 | 改为只展示后端真实 `DispersionEvent`；移除上游按连续帧数模拟秒数的逻辑；加入未标定披露 |
| `frontend/src/data/store.js` | 慧察自有实现 | 新增当前会话行为动态记录、重连去重与重播状态清理，无上游代码复制 |
| `frontend/src/views/DashboardView.vue` | 慧察自有实现 | 仅接入上述两个组件 |

### 明确没有搬运的内容

- 上游 `VideoSection.tsx` 中写死的检测框与模拟人物；
- 上游 `AlertBanner.tsx` 中基于连续帧数的模拟计时；
- 上游缺模型时自动退回 synthetic demo 的机制；
- 任何人脸识别、学生姓名或身份库代码。

AGPL-3.0 对修改、分发和网络服务场景有源代码提供义务。当前项目作为本地样品运行；
若以后对外发布或提供网络服务，应按许可证要求提供对应源码与许可说明。

## bilalahmedsiddiqui348-cmyk / Classroom-Behavior-Detection

- 项目地址：https://github.com/bilalahmedsiddiqui348-cmyk/Classroom-Behavior-Detection
- 上游许可证：**MIT License**
- 许可证原文：`licenses/Classroom-Behavior-Detection-MIT.txt`
- 核查日期：2026-12-10
- 参考文件：`multi_person_PERFECT_VERSION.py`

### 本项目中的参考与修改

| 本项目文件 | 参考内容 | 主要修改 |
|---|---|---|
| `backend/huicha/decision/temporal.py` | 滑动窗口内多数表决的稳定化思路 | 增加最小票数、切换驻留、轨迹过期清理；接入慧察匿名 track_id；未复制上游写死的画面区域规则 |
| `backend/huicha/pipeline.py` | 慧察自有实现 | 在行为分类后接入逐轨迹平滑，并在 reset/expire 时同步清理 |
| `scripts/verify_behavior_smoothing.py` | 慧察自有实现 | 用真实逐人记录量化切换次数，不声称准确率提升 |

上游针对特定演示视频写死的坐标区域、 sleeping/reading 等规则**没有采用**。
