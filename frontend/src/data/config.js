/**
 * config.js —— 全局阈值与参数（对应 configs/*.yaml 的前端镜像）
 *
 * ★ 铁律：任何阈值只在 config.js 里定义一次，
 *   画面高亮、设置页编辑、事件判定全部读同一份，
 *   避免"改了设置页但画面判定没跟着变"这类不一致。
 */
import { reactive } from 'vue'

export const config = reactive({
  // —— 注意力分散判定门限 ——
  gazeGate: 38.2,        // 视线偏转角门限（度）
  peepGate: -42.02,      // 俯仰角门限（度）
  attentionGate: 0.45,   // 专注度告警门限（综合分）
  lowDuration: 6,        // 持续时长（秒）
  depthCorrection: 0.2855,

  // —— 状态机 ——
  smoothAlpha: 0.5,      // 指数平滑系数
  maxIncrement: 1,       // 单次限幅（秒）
  reidTimeout: 5,        // ID 超时清零（秒）

  // —— 推理 ——
  backend: 'tensorrt',
  precision: 'fp16',
  kpModel: 'rtmpose-m',
  shortSide: 1280,
  intervalKeypoint: 1,
  intervalAssessment: 2,
  intervalIdentity: 5,
  intervalLiveness: 0
})

/** 某个人当前是否处于注意力分散状态（画面高亮与统计共用） */
export function isDispersed (p) {
  if (!p || !p.present) return false
  const gazeBad = Math.abs(p.gaze || 0) > config.gazeGate
  const lowBad = (p.attention || 0) < config.attentionGate
  return gazeBad || lowBad
}
