/**
 * store.js —— 全局响应式状态 + 数据源调度
 *
 * 数据来源有两条：
 *   1. mock  —— 本地模拟，无后端也能完整演示
 *   2. ws    —— 真实后端 FastAPI 通过 WebSocket 推帧
 * 两者数据结构完全同构，因此组件层完全不感知数据来源。
 *
 * ★ 三种「在线」状态要分清：
 *   store.connected      —— WebSocket 已连上并收到过帧
 *   store.backendOnline  —— REST 接口可达（探活成功）
 *   两者都为 false → 界面显示「演示模式」，操作降级为本地 mock
 */
import { reactive, computed } from 'vue'
import { freshState, tick } from './mock'
import { config } from './config'
import * as api from '../api/api'

/* 预填 40 帧，让专注度曲线与事件表一进入页面就有内容 */
const initial = freshState()
for (let i = 0; i < 40; i++) tick(initial)

export const store = reactive({
  ...initial,
  running: false,
  connected: false,      // WebSocket 是否已连上真实后端
  backendOnline: false,  // REST 接口是否可达
  lastError: '',         // 最近一次后端调用失败的中文错误
  uploading: false,      // 视频是否正在上传
  source: 'mock',
  model: 'rtmpose-m',
  precision: 'fp16'
})

/** 全班平均专注度 */
export const avgAttention = computed(() => {
  const ps = store.people.filter(p => p.present)
  if (!ps.length) return 0
  return ps.reduce((a, p) => a + p.attention, 0) / ps.length
})

/** 全班平均俯仰角 */
export const avgPitch = computed(() => {
  const ps = store.people.filter(p => p.present)
  if (!ps.length) return 0
  return ps.reduce((a, p) => a + p.pitch, 0) / ps.length
})

/** 专注度等级（0优 1良 2中 3差） */
export const attentionLevel = computed(() => {
  const v = avgAttention.value
  return v > 0.72 ? 0 : v > 0.45 ? 1 : v > 0.28 ? 2 : 3
})

/** 主导表情：与等级语义保持一致，避免“等级良却显示困惑”的矛盾 */
export const dominantExpr = computed(() => {
  const v = avgAttention.value
  return v > 0.72 ? 1 : v > 0.50 ? 0 : v > 0.32 ? 2 : 3
})

export const attendanceList = computed(() =>
  store.people.map(p => ({
    name: p.name,
    present: !!p.present,
    trackId: p.track_id,
    attention: p.attention
  }))
)

let timer = null

/** 是否已经同步过一次后端配置（避免每帧都拉） */
let configSynced = false

export function startMock () {
  if (timer) return
  store.running = true
  timer = setInterval(() => { tick(store) }, 900)
}

export function stopMock () {
  store.running = false
  if (timer) { clearInterval(timer); timer = null }
}

export function resetState () {
  const s = freshState()
  Object.keys(s).forEach(k => { store[k] = s[k] })
}

/* ================================================================
 * 后端联调（REST）
 *
 * 设计原则：
 *   - 后端可达 → 真数据；后端不可达 → 降级为本地 mock，界面给出提示
 *   - 每次失败都记 store.lastError（中文），由界面负责弹提示
 * ================================================================ */

/**
 * 探活：判断后端 REST 是否可达
 * @returns {Promise<boolean>}
 */
export async function pingBackend () {
  try {
    await api.getHealth()
    store.backendOnline = true
    store.lastError = ''
    return true
  } catch (e) {
    store.backendOnline = false
    store.lastError = e.message
    return false
  }
}

/**
 * 拉取后端阈值，覆盖本地默认值。
 * 这样「设置页改阈值 → 画面高亮立刻生效」是端到端通的。
 * @returns {Promise<boolean>} 是否成功
 */
export async function syncConfig () {
  try {
    const { data } = await api.getConfig()
    if (data && typeof data === 'object') {
      // 只覆盖真实存在于本地 config 的字段，避免后端多出的字段污染
      Object.keys(config).forEach(k => {
        if (Object.prototype.hasOwnProperty.call(data, k)) {
          config[k] = data[k]
        }
      })
      // 后端独有的字段挂到 config 上，供设置页显示（如 membership / 标定状态）
      Object.keys(data).forEach(k => {
        if (!Object.prototype.hasOwnProperty.call(config, k)) {
          config[k] = data[k]
        }
      })
    }
    store.backendOnline = true
    store.lastError = ''
    return true
  } catch (e) {
    store.backendOnline = false
    store.lastError = e.message
    console.error('[store] 同步配置失败：' + e.message)
    return false
  }
}

/**
 * 启动分析（优先走后端）
 * @param {{source?:string, model?:string, precision?:string, camera_index?:number}} opts
 * @returns {Promise<boolean>} 是否由后端成功接管
 */
export async function startAnalysis (opts = {}) {
  try {
    await api.startAnalysis({
      source: opts.source || store.source,
      model: opts.model || store.model,
      precision: opts.precision || store.precision,
      camera_index: opts.camera_index
    })
    store.source = opts.source || store.source
    store.backendOnline = true
    store.lastError = ''
    // 后端接管后停掉本地 mock，避免两路数据打架
    // ★ 先停 mock 再置 running —— stopMock() 内部会把 running 置 false
    stopMock()
    store.running = true
    return true
  } catch (e) {
    store.lastError = e.message
    console.error('[store] 启动分析失败：' + e.message)
    return false
  }
}

/**
 * 停止分析（优先走后端）
 * @returns {Promise<boolean>}
 */
export async function stopAnalysis () {
  try {
    await api.stopAnalysis()
    store.running = false
    store.backendOnline = true
    store.lastError = ''
    return true
  } catch (e) {
    store.lastError = e.message
    console.error('[store] 停止分析失败：' + e.message)
    return false
  }
}

/**
 * 上传课堂视频
 * @param {File} file
 * @param {(pct:number)=>void} onProgress
 * @returns {Promise<boolean>}
 */
export async function uploadVideo (file, onProgress) {
  store.uploading = true
  try {
    const { data } = await api.uploadVideo(file, onProgress)
    store.backendOnline = true
    store.lastError = ''
    // 后端 /api/upload 内部已经启动了 upload 源的分析
    store.source = 'upload'
    stopMock()
    store.running = true
    return data || true
  } catch (e) {
    store.lastError = e.message
    console.error('[store] 上传视频失败：' + e.message)
    return false
  } finally {
    store.uploading = false
  }
}

/**
 * 开启本机摄像头
 * @param {number} device 设备号
 * @returns {Promise<boolean>}
 */
export async function startCamera (device = 0) {
  try {
    await api.startCamera(device)
    store.source = 'camera'
    store.backendOnline = true
    store.lastError = ''
    stopMock()
    store.running = true
    return true
  } catch (e) {
    store.lastError = e.message
    console.error('[store] 开启摄像头失败：' + e.message)
    return false
  }
}

/**
 * 订阅真实后端 WebSocket
 * @returns {() => void} 取消订阅
 */
/**
 * 后端上报的帧率有时会离谱（首帧 elapsed≈0 时 frame_id/elapsed 能到 1e6）。
 * 这里做一次合理性裁剪，界面上的 FPS 才有参考价值。
 */
function saneFps (v, fallback) {
  const n = Number(v)
  if (!isFinite(n) || n <= 0) return fallback
  if (n > 240) return fallback          // 超过 240 FPS 一律当作异常值
  return n
}

export function connectWS () {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws'
  let ws
  try {
    ws = new WebSocket(`${proto}://${location.host}/ws`)
  } catch (e) {
    store.connected = false
    return () => {}
  }
  ws.onmessage = ev => {
    let d
    try { d = JSON.parse(ev.data) } catch (e) { return }
    if (!d || !d.people) return
    store.connected = true
    store.backendOnline = true
    store.people = d.people
    store.history = d.history || store.history
    store.behCount = d.behCount || store.behCount
    store.events = d.events || store.events
    store.fps = saneFps(d.fps, store.fps)
    store.present = d.present != null ? d.present : store.present
    // WS 连上说明后端在线 → 拉一次后端阈值覆盖本地默认值
    if (!configSynced) {
      configSynced = true
      syncConfig()
    }
  }
  ws.onclose = () => {
    store.connected = false
    store.backendOnline = false
  }
  ws.onerror = () => {
    store.connected = false
    store.backendOnline = false
  }
  return () => { try { ws.close() } catch (e) {} }
}
