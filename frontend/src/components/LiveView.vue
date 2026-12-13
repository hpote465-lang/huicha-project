<template>
  <section class="panel overflow-hidden">
    <div class="panel-head">
      <h2 class="panel-title">课堂实时画面</h2>
      <span class="tag" :class="store.connected ? 'tag-ok' : ''">
        <i class="live-dot" :class="store.connected ? 'bg-board-500' : 'bg-ink-3'"></i>
        {{ store.connected ? '实时分析中' : '等待后端连接' }}
      </span>
      <span class="tag">{{ store.backend || 'rtmw_onnx' }}</span>
      <span class="panel-hint num">采样帧 {{ store.frame }} · {{ store.fps.toFixed(1) }} FPS<span v-if="store.behaviorSmoothWindow > 1"> · {{ store.behaviorSmoothWindow }} 帧行为平滑</span></span>
    </div>

    <div class="stage">
      <img v-if="store.frameJpeg" :src="store.frameJpeg" alt="匿名课堂真实视频帧" class="absolute inset-0 w-full h-full object-contain" />
      <svg v-if="store.frameJpeg" class="absolute inset-0 w-full h-full"
           :viewBox="`0 0 ${store.frameWidth} ${store.frameHeight}`" preserveAspectRatio="xMidYMid meet">
        <g v-for="p in store.people" :key="p.track_id">
          <template v-if="p.bbox && p.bbox.length === 4">
            <rect :x="p.bbox[0]" :y="p.bbox[1]" :width="p.bbox[2]-p.bbox[0]" :height="p.bbox[3]-p.bbox[1]"
                  fill="none" :stroke="color(p)" stroke-width="3" rx="4" />
            <rect :x="p.bbox[0]" :y="Math.max(0,p.bbox[1]-(hasExp(p)?66:40))" width="330" :height="hasExp(p)?66:40" fill="rgba(14,21,18,.88)" rx="3" />
            <text :x="p.bbox[0]+10" :y="Math.max(26,p.bbox[1]-(hasExp(p)?39:13))" fill="#F2F4EE" font-size="22" font-weight="600">
              {{ p.track_id }} · {{ behaviorName(p.behavior) }}
            </text>
            <text v-if="hasExp(p)" :x="p.bbox[0]+10" :y="Math.max(48,p.bbox[1]-12)"
                  :fill="expColor(p)" font-size="18" font-weight="600">
              实验 · {{ behaviorName(p.behavior_exp) }}
            </text>
          </template>
          <template v-if="showPose">
            <template v-for="(b,i) in bones" :key="i">
              <line v-if="valid(p,b[0]) && valid(p,b[1])"
                    :x1="p.kp136[b[0]][0]" :y1="p.kp136[b[0]][1]" :x2="p.kp136[b[1]][0]" :y2="p.kp136[b[1]][1]"
                    :stroke="color(p)" stroke-width="2" stroke-linecap="round" />
            </template>
            <template v-for="j in bodyPoints" :key="j">
              <circle v-if="valid(p,j)" :cx="p.kp136[j][0]" :cy="p.kp136[j][1]" r="4" fill="#F2F4EE" />
            </template>
          </template>
        </g>
      </svg>

      <div v-else class="absolute inset-0 flex flex-col items-center justify-center bg-paper px-6 text-center">
        <div class="w-11 h-11 rounded-panel bg-board-700 text-[#F2F4EE] font-kai text-[22px] flex items-center justify-center">慧</div>
        <div class="mt-4 text-[15px] font-semibold text-ink">课堂视频尚未启动</div>
        <p class="mt-1.5 text-[13px] text-ink-2 max-w-md">
          启动后依次执行人体检测、姿态估计与三类行为识别。系统只输出匿名轨迹，不会生成模拟学生。
        </p>
        <p v-if="store.lastError" class="mt-2 text-[12px] text-cinnabar-600">{{ store.lastError }}</p>
        <button class="btn btn-solid mt-5" :disabled="busy || !store.backendOnline" @click="start">
          {{ busy ? '正在加载真实模型…' : '启动真实课堂视频' }}
        </button>
      </div>
    </div>

    <div class="flex flex-wrap items-center gap-x-5 gap-y-2 px-5 py-3 border-t border-line-soft text-[12px] text-ink-2">
      <span class="font-medium text-ink">当前 {{ store.people.length }} 人</span>
      <span v-for="b in supported" :key="b.id" class="inline-flex items-center gap-1.5">
        <i class="w-2 h-2 rounded-[2px]" :style="{ background: b.color }"></i>{{ b.name }} {{ count(b.id) }}
      </span>
      <template v-if="store.experiment12Enabled">
        <span class="text-ink-3">｜实验（代理标签）</span>
        <span v-for="b in expPresent" :key="'e'+b.id" class="inline-flex items-center gap-1.5">
          <i class="w-2 h-2 rounded-[2px]" :style="{ background: b.color }"></i>{{ b.name }} {{ b.n }}
        </span>
      </template>
      <span class="ml-auto note-red">专注度阈值未标定，仅供观察几何指标</span>
    </div>
  </section>
</template>

<script setup>
import { computed, ref } from 'vue'
import { store, startRealVideo } from '../data/store'
import { BEHAVIORS, BEHAVIOR_COLORS, BEHAVIOR_FALLBACK, EXP_BEHAVIOR_COLORS } from '../data/constants'

defineProps({ showPose: { type: Boolean, default: true } })
const bones = [[0,5],[0,6],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]]
const bodyPoints = [0,5,6,7,8,9,10,11,12]
const supported = [
  { id: 1, name: '低头写字', color: BEHAVIOR_COLORS[1] },
  { id: 7, name: '起立', color: BEHAVIOR_COLORS[7] },
  { id: 8, name: '抬手', color: BEHAVIOR_COLORS[8] }
]
const busy = ref(false)
const valid = (p, j) => p.kp136 && p.kp136[j] && Number(p.kp136[j][2]) >= 0.3
const behaviorName = id => BEHAVIORS[id] || '未知'
const color = p => BEHAVIOR_COLORS[p.behavior] || BEHAVIOR_FALLBACK
const count = id => store.people.filter(p => p.behavior === id).length
const hasExp = p => store.experiment12Enabled && p.behavior_exp != null
const expColor = p => EXP_BEHAVIOR_COLORS[p.behavior_exp] || BEHAVIOR_FALLBACK
/** 当前帧出现的实验类别（按人数降序，最多 5 个） */
const expPresent = computed(() => {
  const m = new Map()
  store.people.forEach(p => {
    if (p.behavior_exp != null) m.set(p.behavior_exp, (m.get(p.behavior_exp) || 0) + 1)
  })
  return [...m.entries()]
    .map(([id, n]) => ({ id, n, name: BEHAVIORS[id], color: EXP_BEHAVIOR_COLORS[id] || BEHAVIOR_FALLBACK }))
    .sort((a, b) => b.n - a.n)
    .slice(0, 5)
})
async function start () {
  busy.value = true
  try { await startRealVideo() } catch (e) { store.lastError = e.message } finally { busy.value = false }
}
</script>
