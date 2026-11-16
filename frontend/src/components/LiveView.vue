<template>
  <div class="card !p-0" ref="rootEl">
    <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
      <h2 class="panel-title">实时画面</h2>
      <span class="badge badge-info">{{ scene }}</span>
      <span class="ml-auto text-xs text-gray-400">关键点 136 点 · 行为标签叠加</span>
    </div>

    <div class="p-5">
      <div class="monitor" style="aspect-ratio:16/9">
        <!-- 四角框 -->
        <span class="monitor-corner rounded-tl-md top-3 left-3 border-r-0 border-b-0"></span>
        <span class="monitor-corner rounded-tr-md top-3 right-3 border-l-0 border-b-0"></span>
        <span class="monitor-corner rounded-bl-md bottom-3 left-3 border-r-0 border-t-0"></span>
        <span class="monitor-corner rounded-br-md bottom-3 right-3 border-l-0 border-t-0"></span>

        <!-- REC -->
        <div class="absolute top-4 left-5 flex items-center gap-1.5 text-[11px] text-rose-300 tracking-widest z-10">
          <span class="w-2 h-2 rounded-full bg-rose-500 animate-pulse"></span>REC
        </div>
        <!-- 时间戳 -->
        <div class="absolute right-5 bottom-4 font-mono text-[11px] text-cyan-200/70
                    bg-black/45 px-2 py-0.5 rounded border border-white/10 z-10">{{ stamp }}</div>

        <svg viewBox="0 0 960 540" preserveAspectRatio="none" class="absolute inset-0 w-full h-full">
          <defs>
            <linearGradient id="boardGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#16233c" /><stop offset="100%" stop-color="#101a2e" />
            </linearGradient>
            <radialGradient id="roomGlow" cx="50%" cy="18%" r="70%">
              <stop offset="0%" stop-color="#38bdf8" stop-opacity=".16" />
              <stop offset="100%" stop-color="#38bdf8" stop-opacity="0" />
            </radialGradient>
          </defs>

          <rect x="0" y="0" width="960" height="540" fill="url(#roomGlow)" />
          <!-- 黑板 -->
          <rect x="205" y="20" width="550" height="88" rx="6"
                fill="url(#boardGrad)" stroke="#2b3f63" stroke-width="1.5"/>
          <line v-for="(w, i) in [190, 260, 150, 130]" :key="'chalk' + i"
                :x1="[250, 250, 250, 560][i]" :y1="[44, 62, 80, 52][i]"
                :x2="[250, 250, 250, 560][i] + w" :y2="[44, 62, 80, 52][i]"
                stroke="#7dd3fc" stroke-opacity=".38" stroke-width="2.4" stroke-linecap="round"/>
          <line x1="205" y1="112" x2="755" y2="112" stroke="#33456b" stroke-width="2"/>
          <rect x="150" y="138" width="660" height="6" rx="3" fill="#25345a" fill-opacity=".8"/>
          <!-- 地面透视线 -->
          <line v-for="i in 4" :key="'floor' + i" x1="0" :y1="300 + i * 66"
                x2="960" :y2="300 + i * 66" stroke="#38bdf8" stroke-opacity=".07" stroke-width="1"/>

          <g v-for="p in drawn" :key="p.key">
            <!-- 目标高亮框：注意力分散者转为警示色 -->
            <rect :x="p.box[0]" :y="p.box[1]" :width="p.box[2]" :height="p.box[3]"
                  :class="p.alert ? 'bbox-alert' : 'bbox-hl'"/>

            <!-- 肢体 -->
            <line v-for="(l, i) in p.limbs" :key="'limb' + i"
                  :x1="l[0]" :y1="l[1]" :x2="l[2]" :y2="l[3]" class="limb"/>
            <!-- 头 -->
            <circle :cx="p.nose[0]" :cy="p.nose[1]" r="11"
                    fill="#a78bfa" fill-opacity=".16" stroke="#c4b5fd" stroke-opacity=".85" stroke-width="1.8"/>
            <!-- 手部 -->
            <circle v-for="(h, i) in p.hands" :key="'hand' + i"
                    :cx="h[0]" :cy="h[1]" r="3.6" class="kp-hand"/>
            <!-- 面部 -->
            <circle v-for="(f, i) in p.face" :key="'face' + i"
                    :cx="f[0]" :cy="f[1]" r="2.2" class="kp-face"/>
            <!-- 躯干 -->
            <circle v-for="(b, i) in p.bodyPts" :key="'bp' + i"
                    :cx="b[0]" :cy="b[1]" r="3.2" class="kp-body"/>
            <!-- 课桌 -->
            <rect :x="p.desk[0]" :y="p.desk[1]" :width="p.desk[2]" height="6" rx="3"
                  fill="#7dd3fc" fill-opacity=".16"/>

            <!-- 头顶气泡 -->
            <g :transform="`translate(${p.label.x}, ${p.label.y})`">
              <rect :width="p.label.w" height="22" rx="7"
                    fill="#0b1220" fill-opacity=".92" :stroke="p.label.border" stroke-width="1.2"/>
              <text x="9" y="15" font-size="11.5" font-weight="600" :fill="p.label.color">{{ p.label.name }}</text>
              <line :x1="p.label.split" y1="6" :x2="p.label.split" y2="16"
                    stroke="#64748b" stroke-opacity=".7" stroke-width="1"/>
              <text :x="p.label.split + 6" y="15" font-size="11.5" font-weight="700"
                    font-family="JetBrains Mono, Consolas, monospace" :fill="p.label.numColor">{{ p.label.num }}</text>
            </g>
          </g>
        </svg>
      </div>
    </div>
  </div>
</template>

<style scoped>
/* 全屏时铺满视口，背景与卡片一致，避免出现白边 */
.card:fullscreen {
  background: #0d1526;
  border-radius: 0;
  border: none;
  display: flex;
  flex-direction: column;
}
.card:fullscreen::before { display: none; }
.card:fullscreen > :last-child {
  flex: 1;
  display: flex;
  align-items: center;
  justify-content: center;
  padding: 1.5rem;
}
.card:fullscreen .monitor {
  width: 100%;
  max-height: 88vh;
  aspect-ratio: auto;
  height: 88vh;
}
</style>

<script setup>
import { computed, ref } from 'vue'
import { store } from '../data/store'
import { BEHAVIORS } from '../data/mock'
import { isDispersed } from '../data/config'

/* 根节点：供外部（看板「全屏模式」按钮）调用 requestFullscreen */
const rootEl = ref(null)
defineExpose({ rootEl })

/* Halpe-136 索引约定（与后端、与真实模型输出完全一致） */
const KP = {
  NOSE: 0, L_EYE: 1, R_EYE: 2, L_EAR: 3, R_EAR: 4,
  L_SH: 5, R_SH: 6, L_EL: 7, R_EL: 8, L_WR: 9, R_WR: 10,
  L_HIP: 11, R_HIP: 12, L_KN: 13, R_KN: 14, L_ANK: 15, R_ANK: 16,
  LHAND: 17, RHAND: 38, FACE: 59
}
const LIMB_PAIRS = [
  [KP.L_SH, KP.R_SH], [KP.L_SH, KP.L_EL], [KP.L_EL, KP.L_WR],
  [KP.R_SH, KP.R_EL], [KP.R_EL, KP.R_WR],
  [KP.L_SH, KP.L_HIP], [KP.R_SH, KP.R_HIP], [KP.L_HIP, KP.R_HIP],
  [KP.L_HIP, KP.L_KN], [KP.L_KN, KP.L_ANK],
  [KP.R_HIP, KP.R_KN], [KP.R_KN, KP.R_ANK]
]
const BODY_IDX = [KP.L_SH, KP.R_SH, KP.L_EL, KP.R_EL, KP.L_WR, KP.R_WR,
                   KP.L_HIP, KP.R_HIP, KP.L_KN, KP.R_KN]

const scene = '普通授课'

const attColor = v => v > 0.7 ? '#34d399' : v > 0.45 ? '#38bdf8'
                     : v > 0.28 ? '#fbbf24' : '#fb7185'

const drawn = computed(() =>
  store.people.filter(p => p.present)
    .slice()
    .sort((a, b) => a.kp136[KP.NOSE][1] - b.kp136[KP.NOSE][1])
    .map((p, idx) => {
      const kp = p.kp136
      const g = i => kp[i]
      const nose = g(KP.NOSE)
      const hip = g(KP.L_HIP)
      const ank = g(KP.L_ANK)
      const sh = g(KP.L_SH)
      const head = g(KP.L_EAR)

      const limbs = LIMB_PAIRS.map(([a, b]) => [g(a)[0], g(a)[1], g(b)[0], g(b)[1]])
      const hands = [KP.LHAND, KP.LHAND + 5, KP.RHAND, KP.RHAND + 5].map(g)
      const face = [0, 2, 9, 15, 30, 36].map(i => g(KP.FACE + i))
      const bodyPts = BODY_IDX.map(g)

      // 高亮框：由肩宽与身高推算
      const boxW = Math.max(Math.abs(g(KP.L_SH)[0] - g(KP.R_SH)[0]) * 1.5, 44)
      const topY = head[1] - 14
      const botY = ank[1] + 6
      const box = [g(KP.L_SH)[0] - boxW / 2, topY, boxW, botY - topY]

      // 课桌
      const dk = hip[1] + (ank[1] - hip[1]) * 0.46
      const dw = 46 * (ank[1] - hip[1]) / 74
      const desk = [hip[0] - dw, dk, dw * 2]

      // 头顶气泡
      const name = BEHAVIORS[p.behavior] || '未知'
      const isBad = p.behavior === 13 || p.behavior === 14
      const labW = name.length * 12 + 10
      const w = labW + 46
      const label = {
        x: nose[0] - w / 2, y: nose[1] - 40, w, split: labW + 4,
        name, num: p.attention.toFixed(2), numColor: attColor(p.attention),
        bg: '', border: isBad ? 'rgba(251,191,36,.55)' : 'rgba(56,189,248,.45)',
        color: isBad ? '#fcd34d' : '#7dd3fc'
      }

      return { key: p.track_id || idx, nose, limbs, hands, face, bodyPts, box, desk, label,
               alert: isDispersed(p) }
    })
)

const stamp = computed(() => {
  const f = store.frame
  const mm = String(30 + Math.floor(f / 2) % 30).padStart(2, '0')
  const ss = String(f % 60).padStart(2, '0')
  return `2026-10-27  14:${mm}:${ss}`
})
</script>
