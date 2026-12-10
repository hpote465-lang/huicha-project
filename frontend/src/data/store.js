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
  events: [],
  frameJpeg: '',
  frameWidth: 1920,
  frameHeight: 1080,
  backend: '',
  behaviorReady: false,
  attentionCalibrated: false
})

export const avgAttention = computed(() => {
  const p = store.people.filter(x => x.present)
  return p.length ? p.reduce((a, b) => a + Number(b.attention || 0), 0) / p.length : 0
})
export const presentCount = computed(() => store.people.filter(p => p.present).length)

let ws = null
let healthTimer = null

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
      if (Number(d.frame_id || 0) < store.frame) return
      store.frame = Number(d.frame_id || 0)
      store.fps = Number(d.fps || 0)
      store.people = (d.people || []).map(p => ({ ...p, name: '匿名', present: p.present !== false }))
      store.history = d.history || []
      store.behCount = d.behCount || new Array(15).fill(0)
      store.events = d.events || []
      if (d.frame_jpeg) store.frameJpeg = d.frame_jpeg
      store.frameWidth = Number(d.frame_width || store.frameWidth)
      store.frameHeight = Number(d.frame_height || store.frameHeight)
      store.backend = d.backend || store.backend
      store.behaviorReady = d.behavior_ready !== false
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
