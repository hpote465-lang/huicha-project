import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const base = 'http://127.0.0.1:8000'
const samples = []
let socketError = ''

async function json (url, options) {
  const r = await fetch(base + url, options)
  const body = await r.json()
  if (!r.ok) throw new Error(`${url}: ${r.status} ${JSON.stringify(body)}`)
  return body
}
async function waitFor (fn, timeout = 30000) {
  const end = Date.now() + timeout
  while (Date.now() < end) {
    const value = await fn()
    if (value) return value
    await new Promise(r => setTimeout(r, 250))
  }
  throw new Error('verification timeout')
}

const health = await waitFor(async () => {
  try { const h = await json('/api/health'); return h.ok ? h : null } catch { return null }
})
if (health.backend !== 'rtmw_onnx' || health.face_mode !== 'disabled' || health.liveness_enabled) {
  throw new Error(`unexpected backend/privacy state: ${JSON.stringify(health)}`)
}

const ws = new WebSocket('ws://127.0.0.1:8000/ws')
ws.onmessage = event => {
  try {
    const data = JSON.parse(event.data)
    const frame = data.type === 'frame' ? data.data : data
    if (frame?.frame_id > 0 && samples.length < 6) samples.push(frame)
  } catch (e) { socketError = String(e) }
}
ws.onerror = () => { socketError = 'WebSocket error' }
await new Promise((resolve, reject) => {
  ws.onopen = resolve
  setTimeout(() => reject(new Error('WebSocket open timeout')), 10000)
})
await json('/api/start', {
  method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify({ source: 'upload' })
})
samples.length = 0
await waitFor(() => samples.length >= 6 || socketError, 30000)
if (socketError) throw new Error(socketError)
await json('/api/stop', { method: 'POST' })
ws.close()

const ids = samples.map(x => x.frame_id)
const uniqueFrames = new Set(samples.map(x => x.frame_jpeg)).size
const people = samples.flatMap(x => x.people || [])
const checks = {
  six_distinct_frames: ids.length === 6 && new Set(ids).size === 6,
  increasing_frame_ids: ids.every((x, i) => i === 0 || x > ids[i - 1]),
  real_jpeg_every_frame: samples.every(x => String(x.frame_jpeg || '').startsWith('data:image/jpeg;base64,')),
  distinct_jpeg_payloads: uniqueFrames === 6,
  real_people_and_boxes: people.length > 0 && people.every(p => p.track_id && p.bbox?.length === 4 && p.kp136?.length === 136),
  no_identity_fields: people.every(p => !('name' in p)),
  behavior_backend_ready: samples.every(x => x.behavior_ready === true),
  true_backend: samples.every(x => x.backend === 'rtmw_onnx'),
  attention_limit_disclosed: samples.every(x => x.attention_calibrated === false)
}
const attendance = await json('/api/attendance')
checks.anonymous_attendance = attendance.attendance.every(x => !('name' in x) && x.track_id)
const report = {
  ok: Object.values(checks).every(Boolean), checks,
  frame_ids: ids, people_in_samples: people.length,
  track_ids: [...new Set(people.map(p => p.track_id))],
  behavior_ids: [...new Set(people.map(p => p.behavior))],
  jpeg_bytes: samples.map(x => Math.floor(x.frame_jpeg.length * 0.75)),
  backend: 'rtmw_onnx', identity: 'disabled', note: 'Six consecutive WebSocket samples; not an accuracy benchmark.'
}
const out = path.join(root, 'reports', 'online_websocket_check.json')
fs.writeFileSync(out, JSON.stringify(report, null, 2))
console.log(JSON.stringify(report, null, 2))
if (!report.ok) process.exitCode = 1
