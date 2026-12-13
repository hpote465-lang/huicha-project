<template>
  <section class="panel">
    <div class="panel-head">
      <h2 class="panel-title">{{ title }}</h2>
      <span class="panel-hint">{{ hint }}</span>
    </div>
    <div class="panel-body">
      <p v-if="!rows.length" class="py-6 text-center text-[13px] text-ink-3">
        启动课堂视频后显示行为构成
      </p>
      <div v-else class="flex flex-col gap-3">
        <div v-for="b in rows" :key="b.id" class="grid items-center gap-3"
             style="grid-template-columns:88px 1fr 56px">
          <span class="text-[13px] text-ink truncate">{{ b.name }}</span>
          <span class="bar-track">
            <span class="bar-fill" :style="{ width: b.width + '%', background: b.color }"></span>
          </span>
          <span class="text-right text-[12px] text-ink-2 num">{{ b.text }}</span>
        </div>
      </div>
    </div>
  </section>
</template>

<script setup>
import { computed } from 'vue'
import { store } from '../data/store'
import {
  BEHAVIORS, BEHAVIOR_COLORS, BEHAVIOR_FALLBACK,
  EXPERIMENT_BEHAVIOR_IDS, EXP_BEHAVIOR_COLORS
} from '../data/constants'

/**
 * mode = 'instant'     —— 当前帧的行为构成（看板用，随帧变化）
 * mode = 'cumulative'  —— 累计时长占比（统计页用，随时间累积）
 * source = 'main'      —— 3 类主模型（默认，语义不变）
 * source = 'exp'       —— 12 类实验模型（代理标签，须标注实验）
 * 两者语义不同，不构成重复
 */
const props = defineProps({
  mode: { type: String, default: 'cumulative' },
  source: { type: String, default: 'main' }
})

const isExp = computed(() => props.source === 'exp')
const title = computed(() => {
  if (isExp.value) return props.mode === 'instant' ? '实验模型行为构成' : '实验模型行为分布'
  return props.mode === 'instant' ? '当前行为构成' : '课堂行为分布'
})
const hint = computed(() => {
  if (isExp.value) return '12 类实验 · 代理标签 · 未达部署精度'
  return props.mode === 'instant'
    ? '本帧快照 · 实时刷新'
    : '3 类已训练 · 当前会话累计'
})

const rows = computed(() => {
  const instant = props.mode === 'instant'
  const exp = isExp.value
  const c = instant
    ? (() => {
        const arr = new Array(15).fill(0)
        store.people.filter(p => p.present).forEach(p => {
          const id = exp ? p.behavior_exp : p.behavior
          if (id != null && id >= 0 && id < 15) arr[id]++
        })
        return arr
      })()
    : ((exp ? store.behCountExp : store.behCount) || [])
  const total = c.reduce((a, b) => a + b, 0) || 1
  const palette = exp ? EXP_BEHAVIOR_COLORS : BEHAVIOR_COLORS
  return c
    .map((v, i) => ({
      id: i,
      name: BEHAVIORS[i],
      v,
      width: v / total * 100,
      text: instant ? v + ' 人' : (v / total * 100).toFixed(1) + '%',
      color: palette[i] || BEHAVIOR_FALLBACK
    }))
    .filter(b => b.v > 0 && (!exp || EXPERIMENT_BEHAVIOR_IDS.includes(b.id)))
    .sort((a, b) => b.v - a.v)
    .slice(0, instant ? 5 : (exp ? 12 : 8))
})
</script>
