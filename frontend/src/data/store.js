import { reactive, computed } from 'vue'
import { getHealth, startAnalysis, stopAnalysis as stopBackend, wsUrl } from '../api/api'

/** 全局实时状态：唯一数据源是 FastAPI + WebSocket，不包含本地模拟人物。 */
export const store = reactive({
  connected: false,
  backendOnline: false,
  lastError: '',
  running: false,
  source: 'upload',
  frame: 0,
  fps: 0,
  people: [],
  history: [],
  behCount: new Array(15).fill(0),
  // 12 类实验模型：null = 开关关闭；数组 = 实验路独立累计（15 槽按真实 ID）
  behCountExp: null,
  experiment12Enabled: true,
  behaviorExpReady: false,
  events: [],
  // 由真实 WebSocket 帧推导的行为动态；不是模拟日志。
  activity: [],
  frameJpeg: '',
  frameWidth: 1920,
  frameHeight: 1080,
  backend: '',
  behaviorReady: false,
  behaviorSmoothWindow: 0,
  attentionCalibrated: false
})

export const avgAttention = computed(() => {
  const p = store.people.filter(x => x.present)
  return p.length ? p.reduce((a, b) => a + Number(b.attention || 0), 0) / p.length : 0
})
export const presentCount = computed(() => store.people.filter(p => p.present).length)

let ws = null
let healthTimer = null
let activitySeq = 0
const behaviorByTrack = new Map()
const behaviorByTrackExp = new Map()

/** 清空当前会话的展示状态，防止重播视频时沿用上一段的帧号与动态。 */
export function resetRealtime () {
  store.frame = 0
  store.people = []
  store.history = []
  store.behCount = new Array(15).fill(0)
  store.behCountExp = null
  store.events = []
  store.activity = []
  store.frameJpeg = ''
  behaviorByTrack.clear()
  behaviorByTrackExp.clear()
}

/** 从真实逐帧数据推导「轨迹出现 / 行为变化」，只保留当前会话最近 40 条。 */
function recordActivity (frame) {
  if (Number(frame.frame_id) === 1) {
    store.activity = []
    behaviorByTrack.clear()
    behaviorByTrackExp.clear()
  }
  const t = Number(frame.history?.at(-1)?.t || 0)
  for (const p of frame.people || []) {
    const track = String(p.track_id || '')
    if (!track) continue
    const next = Number(p.behavior)
    const previous = behaviorByTrack.get(track)
    if (previous === undefined || previous !== next) {
      store.activity.unshift({
        id: ++activitySeq,
        track_id: track,
        from: previous === undefined ? null : previous,
        to: next,
        t,
        model: 'main'
      })
    }
    behaviorByTrack.set(track, next)
    // 实验路动态：仅在开关开启且该目标有实验标签时记录
    if (store.experiment12Enabled && p.behavior_exp != null) {
      const nextExp = Number(p.behavior_exp)
      const prevExp = behaviorByTrackExp.get(track)
      if (prevExp === undefined || prevExp !== nextExp) {
        store.activity.unshift({
          id: ++activitySeq,
          track_id: track,
          from: prevExp === undefined ? null : prevExp,
          to: nextExp,
          t,
          model: 'exp'
        })
      }
      behaviorByTrackExp.set(track, nextExp)
    }
  }
  if (store.activity.length > 40) store.activity = store.activity.slice(0, 40)
}

export function connectWebSocket () {
  if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) return
  try { ws = new WebSocket(wsUrl('/ws')) } catch (e) {
    store.lastError = e.message
    return
  }
  ws.onopen = () => {
    store.connected = true
    store.backendOnline = true
    store.lastError = ''
  }
  ws.onmessage = ev => {
    try {
      const d = JSON.parse(ev.data)
      const incomingFrame = Number(d.frame_id || 0)
      // 同一帧在 WebSocket 重连后可能再发一次，不重复记录动态。
      if (incomingFrame > 0 && incomingFrame === store.frame) return
      // 新会话从 frame_id=1 重新开始；其余旧帧一律丢弃。
      if (incomingFrame > 1 && incomingFrame < store.frame) return
      recordActivity(d)
      store.frame = incomingFrame
      store.fps = Number(d.fps || 0)
      store.people = (d.people || []).map(p => ({ ...p, name: '匿名', present: p.present !== false }))
      store.history = d.history || []
      store.behCount = d.behCount || new Array(15).fill(0)
      store.behCountExp = Array.isArray(d.behCountExp) ? d.behCountExp : null
      if (d.experiment12_enabled !== undefined) {
        store.experiment12Enabled = Boolean(d.experiment12_enabled)
      }
      store.behaviorExpReady = d.behavior_exp_ready === true
      store.events = d.events || []
      if (d.frame_jpeg) store.frameJpeg = d.frame_jpeg
      store.frameWidth = Number(d.frame_width || store.frameWidth)
      store.frameHeight = Number(d.frame_height || store.frameHeight)
      store.backend = d.backend || store.backend
      store.behaviorReady = d.behavior_ready !== false
      store.behaviorSmoothWindow = Number(d.behavior_smooth_window || 0)
      store.attentionCalibrated = d.attention_calibrated === true
      store.connected = true
      store.backendOnline = true
      store.lastError = ''
    } catch (e) {
      console.error('[ws] 数据解析失败', e)
    }
  }
  ws.onclose = () => {
    store.connected = false
    ws = null
    setTimeout(connectWebSocket, 1500)
  }
  ws.onerror = () => { store.connected = false }
}

export async function syncHealth () {
  try {
    const { data } = await getHealth()
    store.backendOnline = true
    store.running = Boolean(data.running)
    store.source = data.source || 'upload'
    store.lastError = data.error || ''
    store.backend = data.backend || store.backend
    store.behaviorReady = data.behavior_ready !== false
    if (data.experiment12_enabled !== undefined) {
      store.experiment12Enabled = Boolean(data.experiment12_enabled)
    }
    if (data.behavior_exp_ready !== undefined) {
      store.behaviorExpReady = Boolean(data.behavior_exp_ready)
    }
  } catch (e) {
    store.backendOnline = false
    store.running = false
  }
}

export function startHealthPolling () {
  if (healthTimer) return
  syncHealth()
  healthTimer = setInterval(syncHealth, 2000)
}

export async function startRealVideo () {
  resetRealtime()
  const { data } = await startAnalysis({ source: 'upload' })
  store.running = true
  store.source = 'upload'
  return data
}

export async function stopAnalysis () {
  await stopBackend()
  store.running = false
}

// 保留旧组件调用签名；实时模式没有模拟时钟。
export function tick () {}
