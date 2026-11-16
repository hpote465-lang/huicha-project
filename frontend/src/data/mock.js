/**
 * mock.js —— 内置模拟数据：没有模型也能把界面完整跑起来
 *
 * ★ 数据结构与真实后端完全一致：
 *   kp136 = [136,3] (x, y, score)，索引遵循 Halpe-136
 *     0–16    躯干 17 点（COCO 顺序）
 *     17–37  左手 21 点
 *     38–58  右手 21 点
 *     59–126 面部 68 点（dlib 顺序）
 *     127–135 扩展点
 *   前端渲染与后端 WebSocket 推送共用这一套结构，接真模型时前端零改动。
 */

export const BEHAVIORS = [
  '正常坐姿', '低头写字', '伸懒腰', '举右手低', '举左手低',
  '举右手高', '举左手高', '起立', '抬手', '右转身',
  '左转身', '右转头', '左转头', '上课睡觉', '严重低头'
]

export const LEVELS = [
  { id: 0, name: '优', color: '#22c55e', cls: 'bg-success-100 text-success-800' },
  { id: 1, name: '良', color: '#0ea5e9', cls: 'bg-primary-100 text-primary-800' },
  { id: 2, name: '中', color: '#f59e0b', cls: 'bg-warning-100 text-warning-800' },
  { id: 3, name: '差', color: '#ef4444', cls: 'bg-error-100 text-error-800' }
]

export const EXPRS = [
  { id: 0, name: '自然' }, { id: 1, name: '愉悦' },
  { id: 2, name: '困惑' }, { id: 3, name: '惊讶' }
]

export const OPS = ['M(Λ,V) 主因素突出型', 'M(Λ,+) 取小求和',
                   'M(*,V) 加权平均型', 'M(*,+) 乘求和']

export const NAMES = ['张思远', '李思彤', '王一鸣', '陈嘉禾', '刘子谦', '赵欣怡',
                      '孙浩然', '周雨桐', '吴俊杰', '郑梦琪', '冯泽楷', '蒋若彤',
                      '韩明轩', '沈嘉懿']

// 摄像机在教室后方：row0 最靠近讲台（画面上方、身形最小），row2 离镜头最近
const ROW_SCALE = [0.76, 0.92, 1.06]
const ROW_Y     = [232, 322, 420]
const ROW_X0    = [250, 215, 195]
const ROW_DX    = [150, 172, 285]
const ROW_N     = [4, 4, 3]

let seed = 20261027
const rnd = () => { seed = (seed * 1103515245 + 12345) & 0x7fffffff; return seed / 0x7fffffff }
const pick = arr => arr[Math.floor(rnd() * arr.length)]

/** 生成 68 点面部关键点（dlib 顺序），围绕头中心构造 */
function makeFace68 (cx, cy, r) {
  const P = []
  for (let i = 0; i < 17; i++) {                       // 0–16 下颌
    const a = Math.PI * (0.08 + (i / 16) * 0.84)
    P.push([cx - Math.cos(a) * r, cy + Math.sin(a) * r * 1.18])
  }
  for (let i = 0; i < 5; i++) {                        // 17–26 双眉
    P.push([cx - r * 0.72 + i * r * 0.18, cy - r * 0.34])
    P.push([cx + r * 0.18 + i * r * 0.18, cy - r * 0.34])
  }
  for (let i = 0; i < 9; i++) {                        // 27–35 鼻部
    P.push([cx - r * 0.1 + (i % 3) * r * 0.06, cy - r * 0.18 + i * r * 0.05])
  }
  for (let i = 0; i < 6; i++) {                        // 36–41 / 42–47 双眼
    P.push([cx - r * 0.42 + (i % 3) * r * 0.14, cy - r * 0.10 + Math.floor(i / 3) * r * 0.09])
    P.push([cx + r * 0.14 + (i % 3) * r * 0.14, cy - r * 0.10 + Math.floor(i / 3) * r * 0.09])
  }
  for (let i = 0; i < 12; i++) {                       // 48–59 外唇
    const a = Math.PI * (0.06 + (i / 11) * 0.88)
    P.push([cx - Math.cos(a) * r * 0.5, cy + r * 0.52 + Math.sin(a) * r * 0.16])
  }
  for (let i = 0; i < 8; i++) {                        // 60–67 内唇
    const a = Math.PI * (0.1 + (i / 7) * 0.8)
    P.push([cx - Math.cos(a) * r * 0.3, cy + r * 0.52 + Math.sin(a) * r * 0.08])
  }
  return P.slice(0, 68)
}

/** 生成手部 21 点 */
function makeHand21 (cx, cy, r, dir) {
  const P = [[cx, cy]]
  for (let f = 0; f < 4; f++) {
    const fx = cx + dir * (6 + f * 4)
    for (let j = 0; j < 4; j++) P.push([fx, cy - 5 + j * 3.2])
  }
  P.push([cx + dir * 8, cy + 4])
  return P.slice(0, 21)
}

function makePerson (idx, row, col) {
  const scale = ROW_SCALE[row]
  const cx = ROW_X0[row] + col * ROW_DX[row] + (rnd() - 0.5) * 22
  const cy = ROW_Y[row] + (rnd() - 0.5) * 12
  const s = scale * 1.06
  const lean = (rnd() - 0.5) * 0.34
  const headDown = rnd() * 0.5

  const P = (dx, dy) => [cx + dx * s, cy + dy * s + lean * dx * s * 0.5]
  const head = P(0, -62 + headDown * 26)

  const body = [
    head,
    P(-5, -66 + headDown * 26), P(5, -66 + headDown * 26),
    P(-11, -64 + headDown * 26), P(11, -64 + headDown * 26),
    P(-19, -44 + headDown * 10), P(19, -44 + headDown * 10),
    P(-28, -22 + headDown * 6), P(28, -22 + headDown * 6),
    P(-30, 0), P(30, 0),
    P(-13, 6), P(13, 6),
    P(-15, 44), P(15, 44),
    P(-16, 80), P(16, 80)
  ]

  const lh = makeHand21(P(-30, 0)[0] - 4 * s, P(-30, 0)[1] + 4 * s, 9 * s, -1)
  const rh = makeHand21(P(30, 0)[0] + 4 * s, P(30, 0)[1] + 4 * s, 9 * s, 1)
  const face = makeFace68(head[0], head[1] + 2 * s, 10 * s)
  const extra = [
    [head[0], head[1] - 12 * s],
    [cx, cy - 44 * s], [cx, cy + 6 * s], [cx, cy + 44 * s],
    [cx - 22 * s, cy - 44 * s], [cx + 22 * s, cy - 44 * s],
    [cx - 15 * s, cy + 6 * s], [cx + 15 * s, cy + 6 * s],
    [cx, cy - 62 * s]
  ]

  const kp136 = []
  body.forEach(p => kp136.push([p[0], p[1], 0.97]))
  lh.forEach(p => kp136.push([p[0], p[1], 0.93]))
  rh.forEach(p => kp136.push([p[0], p[1], 0.93]))
  face.forEach(p => kp136.push([p[0], p[1], 0.88]))
  extra.forEach(p => kp136.push([p[0], p[1], 0.85]))
  while (kp136.length < 136) kp136.push([cx, cy, 0.0])

  return {
    idx,
    track_id: 'ID-' + String(idx + 1).padStart(2, '0'),
    name: NAMES[idx % NAMES.length],
    kp136,
    attention: 0.45 + rnd() * 0.45,
    pitch: -22 + rnd() * 42,
    gaze: (rnd() - 0.5) * 70,
    expression: 0,
    behavior: rnd() < 0.55 ? 1 : pick([0, 11, 12, 2]),
    hasFace: rnd() < 0.85,
    present: rnd() < 0.92
  }
}

export function buildPeople () {
  const ps = []
  let i = 0
  for (let row = 0; row < 3; row++) {
    for (let c = 0; c < ROW_N[row]; c++) ps.push(makePerson(i++, row, c))
  }
  return ps
}

/** 推进一帧模拟数据，返回本帧状态（结构与后端推送一致） */
export function tick (state) {
  state.frame++
  const t = state.frame / 2
  // 课堂节奏：约 44 帧一个"注意力周期"（讲解 → 提问 → 活动 → 回落）
  const phase = (state.frame % 44) / 44
  const cycle = 0.62 + 0.26 * Math.sin(phase * Math.PI * 2 - Math.PI / 2) -
                (phase > 0.72 ? 0.18 : 0)

  let sum = 0
  let cnt = 0
  state.people.forEach(p => {
    if (!p.present) return
    p.attention = Math.max(0.10, Math.min(0.97,
      p.attention * 0.86 + cycle * 0.14 + (rnd() - 0.5) * 0.055 -
      (p.behavior === 13 ? 0.03 : 0)))
    p.pitch = Math.max(-60, Math.min(20, p.pitch + (rnd() - 0.5) * 4))
    p.gaze = Math.max(-70, Math.min(70, p.gaze + (rnd() - 0.5) * 9))
    if (rnd() < 0.02) p.behavior = pick([0, 1, 2, 11, 12, 13, 5])
    state.behCount[p.behavior]++
    sum += p.attention
    cnt++
  })

  state.present = cnt
  state.history.push({ t, v: cnt ? sum / cnt : 0 })
  if (state.history.length > 120) state.history.shift()

  if (state.frame % 9 === 0 && rnd() < 0.62) {
    const p = state.people[Math.floor(rnd() * state.people.length)]
    const isGaze = rnd() < 0.55
    state.events.unshift({
      t: `00:${String(Math.floor(state.frame / 2 / 60)).padStart(2, '0')}:` +
         `${String(Math.floor(state.frame / 2 % 60)).padStart(2, '0')}`,
      name: p.name,
      id: p.track_id,
      source: isGaze ? 'gaze' : 'low',
      label: isGaze ? '视线偏移' : '持续低专注度',
      value: isGaze ? (38 + rnd() * 22).toFixed(1) + '°' : (0.12 + rnd() * 0.14).toFixed(2)
    })
    if (state.events.length > 14) state.events.pop()
  }

  state.fps = 14.4 + rnd() * 2.2
  return state
}

export function freshState () {
  const behCount = new Array(15).fill(0)
  behCount[1] = 240; behCount[0] = 180; behCount[11] = 60
  behCount[12] = 46; behCount[2] = 22; behCount[5] = 14
  behCount[13] = 8; behCount[8] = 12; behCount[14] = 6
  return {
    people: buildPeople(),
    history: [],
    behCount,
    events: [],
    frame: 0,
    present: 0,
    fps: 15.2
  }
}
