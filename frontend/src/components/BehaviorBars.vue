<template>
  <div class="card !p-0 overflow-hidden">
    <div class="flex items-center gap-3 px-6 py-4 border-b border-gray-100">
      <h2 class="panel-title">{{ title }}</h2>
      <span class="ml-auto text-xs text-gray-400">{{ hint }}</span>
    </div>
    <div class="p-6">
      <div v-if="!rows.length" class="py-8 text-center text-gray-400 text-sm">
        暂无数据
      </div>
      <div class="flex flex-col gap-2.5">
        <div v-for="b in rows" :key="b.id" class="grid items-center gap-3"
             style="grid-template-columns:84px 1fr 52px">
          <span class="text-[13px] text-gray-600 truncate">{{ b.name }}</span>
          <span class="h-1.5 rounded-full bg-gray-100 overflow-hidden">
            <span class="block h-full rounded-full transition-all duration-500"
                  :style="{ width: b.width + '%', background: b.grad }"></span>
          </span>
          <span class="text-right text-xs text-gray-500 num">{{ b.text }}</span>
        </div>
      </div>
    </div>
  </div>
</template>

<script setup>
import { computed } from 'vue'
import { store } from '../data/store'
import { BEHAVIORS } from '../data/mock'

/**
 * mode = 'instant'     —— 当前帧的行为构成（看板用，随帧变化）
 * mode = 'cumulative'  —— 累计时长占比（统计页用，随时间累积）
 * 两者语义不同，不构成重复
 */
const props = defineProps({
  mode: { type: String, default: 'cumulative' }
})

const GRADS = [
  'linear-gradient(90deg,#38bdf8,#818cf8)',
  'linear-gradient(90deg,#a78bfa,#f472b6)',
  'linear-gradient(90deg,#34d399,#22d3ee)',
  'linear-gradient(90deg,#fbbf24,#fb923c)',
  'linear-gradient(90deg,#fb7185,#f472b6)'
]

const title = computed(() => props.mode === 'instant' ? '当前行为构成' : '课堂行为分布')
const hint = computed(() => props.mode === 'instant'
  ? '本帧快照 · 实时刷新'
  : '15 类 · 累计统计')

const rows = computed(() => {
  if (props.mode === 'instant') {
    const c = new Array(15).fill(0)
    store.people.filter(p => p.present).forEach(p => { c[p.behavior]++ })
    const total = c.reduce((a, b) => a + b, 0) || 1
    return c.map((v, i) => ({ id: i, name: BEHAVIORS[i], v, width: v / total * 100, text: v + '人' }))
      .filter(b => b.v > 0)
      .sort((a, b) => b.v - a.v)
      .slice(0, 5)
      .map((b, i) => ({ ...b, grad: GRADS[i % GRADS.length] }))
  }
  const c = store.behCount || []
  const total = c.reduce((a, b) => a + b, 0) || 1
  return c.map((v, i) => ({ id: i, name: BEHAVIORS[i], v, width: v / total * 100, text: (v / total * 100).toFixed(1) + '%' }))
    .filter(b => b.v > 0)
    .sort((a, b) => b.v - a.v)
    .slice(0, 8)
    .map((b, i) => ({ ...b, grad: GRADS[i % GRADS.length] }))
})
</script>
