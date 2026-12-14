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
import { store, mergedBehCount } from '../data/store'
import { BEHAVIORS, BEHAVIOR_COLORS, BEHAVIOR_FALLBACK, EXP_BEHAVIOR_COLORS } from '../data/constants'

/**
 * mode = 'instant'     —— 当前帧的行为构成（看板用，随帧变化）
 * mode = 'cumulative'  —— 累计占比（统计页用，随时间累积）
 * 两模型输出类别互不重叠，展示层合并为一张表（1/7/8 主模型，其余 12 类实验模型），
 * 界面不区分来源；实验模型身份与精度限定仅在设置页开关处披露。
 */
const props = defineProps({
  mode: { type: String, default: 'cumulative' }
})

const title = computed(() => props.mode === 'instant' ? '当前行为构成' : '课堂行为分布')
const hint = computed(() => props.mode === 'instant'
  ? '本帧快照 · 实时刷新'
  : '当前会话累计')
const colorOf = i => BEHAVIOR_COLORS[i] || EXP_BEHAVIOR_COLORS[i] || BEHAVIOR_FALLBACK

const rows = computed(() => {
  const instant = props.mode === 'instant'
  const c = instant
    ? (() => {
        const arr = new Array(15).fill(0)
        store.people.filter(p => p.present).forEach(p => {
          if (p.behavior != null && p.behavior >= 0 && p.behavior < 15) arr[p.behavior]++
          if (store.experiment12Enabled && p.behavior_exp != null
              && p.behavior_exp >= 0 && p.behavior_exp < 15) arr[p.behavior_exp]++
        })
        return arr
      })()
    : mergedBehCount()
  const total = c.reduce((a, b) => a + b, 0) || 1
  return c
    .map((v, i) => ({
      id: i,
      name: BEHAVIORS[i],
      v,
      width: v / total * 100,
      text: instant ? v + ' 人' : (v / total * 100).toFixed(1) + '%',
      color: colorOf(i)
    }))
    .filter(b => b.v > 0)
    .sort((a, b) => b.v - a.v)
    .slice(0, instant ? 5 : 15)
})
</script>
